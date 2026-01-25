#include <vector>
#include <cstdio>
#include <hdf5.h>
#include <string>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>
#include <array>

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

// Primitive variables: [0]=rho, [1]=u, [2]=v, [3]=p
using Primitive = std::array<Grid2D<double>, 4>;

// Conservative variables: [0]=rho, [1]=rho_u, [2]=rho_v, [3]=E
using Conservative = std::array<Grid2D<double>, 4>;

Primitive make_primitive(int nx, int ny)
{
    return {Grid2D<double>(nx, ny), Grid2D<double>(nx, ny),
            Grid2D<double>(nx, ny), Grid2D<double>(nx, ny)};
}

Conservative make_conservative(int nx, int ny)
{
    return {Grid2D<double>(nx, ny), Grid2D<double>(nx, ny),
            Grid2D<double>(nx, ny), Grid2D<double>(nx, ny)};
}

void save_fluid_hdf5(const Primitive &U, const std::string &filename)
{
    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = {(hsize_t)U[0].ny, (hsize_t)U[0].nx};
    hid_t space = H5Screate_simple(2, dims, NULL);

    auto write_field = [&](const char *name, const Grid2D<double> &G)
    {
        hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, G.data.data());

        H5Dclose(dset);
    };

    write_field("rho", U[0]);
    write_field("u", U[1]);
    write_field("v", U[2]);
    write_field("p", U[3]);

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

    read_field("rho", U[0]);
    read_field("u", U[1]);
    read_field("v", U[2]);
    read_field("E", U[3]);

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

Primitive get_primitive(const Conservative &U, Parameters &params)
{
    Primitive Q = make_primitive(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = U[0](i, j);
            Q[0](i, j) = rho;
            Q[1](i, j) = U[1](i, j) / rho;
            Q[2](i, j) = U[2](i, j) / rho;
            double E = U[3](i, j);
            double kinetic = 0.5 * rho * (Q[1](i, j) * Q[1](i, j) + Q[2](i, j) * Q[2](i, j));
            Q[3](i, j) = (params.gamma - 1.0) * (E - kinetic);
        }
    }
    return Q;
}

Conservative flux_x(const Primitive &Q, const Parameters &params)
{
    Conservative F = make_conservative(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = Q[0](i, j);
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double p = Q[3](i, j);
            double E = p / (params.gamma - 1.0) + 0.5 * rho * (u * u + v * v);

            F[0](i, j) = rho * u;
            F[1](i, j) = rho * u * u + p;
            F[2](i, j) = rho * u * v;
            F[3](i, j) = (E + p) * u;
        }
    }
    return F;
}

Conservative flux_y(const Primitive &Q, const Parameters &params)
{
    Conservative F = make_conservative(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = Q[0](i, j);
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double p = Q[3](i, j);
            double E = p / (params.gamma - 1.0) + 0.5 * rho * (u * u + v * v);

            F[0](i, j) = rho * v;
            F[1](i, j) = rho * u * v;
            F[2](i, j) = rho * v * v + p;
            F[3](i, j) = (E + p) * v;
        }
    }
    return F;
}

double sound_speed(const Primitive &Q, int i, int j, const Parameters &params)
{
    return std::sqrt(params.gamma * Q[3](i, j) / Q[0](i, j));
}

double timestep(const Primitive &Q, const Parameters &params)
{
    double max_dt = 0.1; // Safety factor
    double min_dt = 1e-10;

    std::vector<double> speeds;
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double c = sound_speed(Q, i, j, params);

            speeds.push_back(std::sqrt(u * u + v * v) + c);
        }
    }
    float dt = params.CFL * std::min(params.dx, params.dy) / (*std::max_element(speeds.begin(), speeds.end()));
    return dt;
}

inline double minmod(double a, double b)
{
    if (a * b <= 0.0)
        return 0.0;
    double s = (a > 0.0) ? 1.0 : -1.0;
    return s * std::min(std::abs(a), std::abs(b));
}

inline double mc_slope(double dL, double dR)
{
    double a = minmod(2.0 * dL, 0.5 * (dL + dR));
    return minmod(a, 2.0 * dR);
}

inline void reconstruct_cell_x(
    const Primitive &U, int i, int j,
    std::array<double, 4> &UL, std::array<double, 4> &UR)
{
    for (int c = 0; c < 4; ++c)
    {
        double Ui = U[c](i, j);
        double dL = Ui - U[c](i - 1, j);
        double dR = U[c](i + 1, j) - Ui;
        double s = mc_slope(dL, dR);
        UL[c] = Ui - 0.5 * s;
        UR[c] = Ui + 0.5 * s;
    }
}

inline void reconstruct_cell_y(
    const Primitive &U, int i, int j,
    std::array<double, 4> &UL, std::array<double, 4> &UR)
{
    for (int c = 0; c < 4; ++c)
    {
        double Uj = U[c](i, j);
        double dL = Uj - U[c](i, j - 1);
        double dR = U[c](i, j + 1) - Uj;
        double s = mc_slope(dL, dR);
        UL[c] = Uj - 0.5 * s;
        UR[c] = Uj + 0.5 * s;
    }
}

void step(Conservative &F, Parameters &params)
{
    Primitive Q = get_primitive(F, params);

    double dt = timestep(Q, params);
    params.dt = dt;

    Conservative Fx = flux_x(Q, params);
    Conservative Fy = flux_y(Q, params);

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            // reconstruct MUSCL-Hancock
            // UL_face_x = reconstruct_left(F, i, j, 'x', params);
        }
    }
}

Conservative initialize_shock(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            if (i < params.nx / 2)
            {
                U[0](i, j) = 1.0;
                U[1](i, j) = 0.0;
                U[2](i, j) = 0.0;
                double p = 1.0;
                double E = p / (params.gamma - 1.0);
                U[3](i, j) = E;
            }
            else
            {
                U[0](i, j) = 0.125;
                U[1](i, j) = 0.0;
                U[2](i, j) = 0.0;
                double p = 0.1;
                double E = p / (params.gamma - 1.0);
                U[3](i, j) = E;
            }
        }
    }
    return U;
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
    Conservative U = initialize_shock(params);

    double time = 0.0;
    double t_end = 1.0;
    double t_save = 0.01;
    while (time < t_end)
    {
        step(U, params);
        time += params.dt;
        printf("Time: %f\r\n", time);

        if (time > t_save)
        {
            Primitive Q = get_primitive(U, params);
            save_fluid_hdf5(Q, "fluid_" + std::to_string(static_cast<int>(time * 100)) + ".h5");
            t_save += 0.01;
        }
    }

    /* simulation updates F.rho, F.u, F.v, F.E */
}