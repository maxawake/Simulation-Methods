#include <vector>
#include <cstdio>
#include <hdf5.h>
#include <string>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>

template <typename T>
struct Grid2D
{
    int nx, ny;
    std::vector<T> data;

    Grid2D(int nx, int ny) : nx(nx), ny(ny), data(nx * ny) {}

    T &operator()(int i, int j)
    {
        return data[i + nx * j];
    }

    const T &operator()(int i, int j) const
    {
        return data[i + nx * j];
    }
};

struct Primitive
{
    Grid2D<double> rho;
    Grid2D<double> u;
    Grid2D<double> v;
    Grid2D<double> p;

    Primitive(int nx, int ny)
        : rho(nx, ny), u(nx, ny), v(nx, ny), p(nx, ny) {}
};

struct Fluid
{
    Grid2D<double> rho;
    Grid2D<double> rho_u;
    Grid2D<double> rho_v;
    Grid2D<double> E;

    Fluid(int nx, int ny)
        : rho(nx, ny), rho_u(nx, ny), rho_v(nx, ny), E(nx, ny) {}
};

void save_fluid_hdf5(const Primitive &U, const std::string &filename)
{
    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = {(hsize_t)U.rho.ny, (hsize_t)U.rho.nx};
    hid_t space = H5Screate_simple(2, dims, NULL);

    auto write_field = [&](const char *name, const Grid2D<double> &G)
    {
        hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, G.data.data());

        H5Dclose(dset);
    };

    write_field("rho", U.rho);
    write_field("u", U.u);
    write_field("v", U.v);
    write_field("E", U.E);

    H5Sclose(space);
    H5Fclose(file);
}

void load_fluid_hdf5(Primitive &U, const std::string &filename)
{
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);

    auto read_field = [&](const char *name, Grid2D<double> &G)
    {
        hid_t dset = H5Dopen(file, name, H5P_DEFAULT);

        hid_t space = H5Dget_space(dset);
        hsize_t dims[2];
        H5Sget_simple_extent_dims(space, dims, NULL);

        if ((int)dims[1] != G.nx || (int)dims[0] != G.ny)
        {
            H5Dclose(dset);
            H5Sclose(space);
            H5Fclose(file);
            throw std::runtime_error("HDF5 grid size mismatch in dataset: " + std::string(name));
        }

        H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                H5P_DEFAULT, G.data.data());

        H5Sclose(space);
        H5Dclose(dset);
    };

    read_field("rho", U.rho);
    read_field("u", U.u);
    read_field("v", U.v);
    read_field("E", U.p);

    H5Fclose(file);
}

struct Parameters
{
    double gamma;
    int nx;
    int ny;
    double dx;
    double dy;
    double dt;
    double CFL;
};

Primitive get_primitive(const Fluid &F, Parameters &params)
{
    Primitive U(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = F.rho(i, j);
            U.rho(i, j) = rho;
            U.u(i, j) = F.rho_u(i, j) / rho;
            U.v(i, j) = F.rho_v(i, j) / rho;
            double E = F.E(i, j);
            double kinetic = 0.5 * rho * (U.u(i, j) * U.u(i, j) + U.v(i, j) * U.v(i, j));
            U.p(i, j) = (params.gamma - 1.0) * (E - kinetic);
        }
    }
    return U;
}

Fluid flux_x(const Primitive &U, const Parameters &params)
{
    Fluid F(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = U.rho(i, j);
            double u = U.u(i, j);
            double v = U.v(i, j);
            double p = U.p(i, j);
            double E = p / (params.gamma - 1.0) + 0.5 * rho * (u * u + v * v);

            F.rho(i, j) = rho * u;
            F.rho_u(i, j) = rho * u * u + p;
            F.rho_v(i, j) = rho * u * v;
            F.E(i, j) = (E + p) * u;
        }
    }
    return F;
}

Fluid flux_y(const Primitive &U, const Parameters &params)
{
    Fluid F(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = U.rho(i, j);
            double u = U.u(i, j);
            double v = U.v(i, j);
            double p = U.p(i, j);
            double E = p / (params.gamma - 1.0) + 0.5 * rho * (u * u + v * v);

            F.rho(i, j) = rho * v;
            F.rho_u(i, j) = rho * u * v;
            F.rho_v(i, j) = rho * v * v + p;
            F.E(i, j) = (E + p) * v;
        }
    }
    return F;
}

double sound_speed(const Primitive &U, int i, int j, const Parameters &params)
{
    return std::sqrt(params.gamma * U.p(i, j) / U.rho(i, j));
}

double timestep(const Primitive &U, const Parameters &params)
{   
    double max_dt = 0.1; // Safety factor
    double min_dt = 1e10;

    std::vector<double> speeds;
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double u = U.u(i, j);
            double v = U.v(i, j);
            double c = sound_speed(U, i, j, params);

            speeds.push_back(std::sqrt(u*u + v*v) + c);
        }
    }
    return max_dt * std::min(params.dx, params.dy) / (*std::max_element(speeds.begin(), speeds.end()));
}

void step(Fluid &F, Parameters &params)
{
    Primitive U = get_primitive(F, params);

    double dt = timestep(U, params);
    params.dt = dt;

    Fluid Fx = flux_x(U, params);
    Fluid Fy = flux_y(U, params);

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            F.rho(i, j) -= dt / params.dx * (Fx.rho(i + 1, j) - Fx.rho(i, j))
                           + dt / params.dy * (Fy.rho(i, j + 1) - Fy.rho(i, j));
            F.rho_u(i, j) -= dt / params.dx * (Fx.rho_u(i + 1, j) - Fx.rho_u(i, j))
                             + dt / params.dy * (Fy.rho_u(i, j + 1) - Fy.rho_u(i, j));
            F.rho_v(i, j) -= dt / params.dx * (Fx.rho_v(i + 1, j) - Fx.rho_v(i, j))
                             + dt / params.dy * (Fy.rho_v(i, j + 1) - Fy.rho_v(i, j));
            F.E(i, j) -= dt / params.dx * (Fx.E(i + 1, j) - Fx.E(i, j))
                         + dt / params.dy * (Fy.E(i, j + 1) - Fy.E(i, j));
        }
    }
}

int main()
{
    Parameters params;
    params.gamma = 1.4;
    params.nx = 100;
    params.ny = 100;
    params.dx = 0.01;
    params.dy = 0.01;
    params.dt = 0.0001;
    Primitive U(params.nx, params.ny);

    /* simulation updates F.rho, F.u, F.v, F.E */

    save_fluid_hdf5(F, "fluid_00042.h5");
}