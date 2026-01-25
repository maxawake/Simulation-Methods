#include <vector>
#include <cstdio>
#include <hdf5.h>
#include <string>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>
#include <array>
#include <sstream>
#include <iomanip>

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

using Flux = std::array<Grid2D<double>, 4>;

using Cell = std::array<double, 4>;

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
    read_field("p", U[3]);

    H5Fclose(file);
}

struct Parameters
{
    double gamma;
    int nx;
    int ny;
    int nghost;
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
            double u = U[1](i, j) / rho;
            double v = U[2](i, j) / rho;
            double e_tot = U[3](i, j) / rho;
            double e_therm = e_tot - 0.5 * (u * u + v * v);
            double p = (params.gamma - 1.0) * rho * e_therm;

            Q[0](i, j) = rho;
            Q[1](i, j) = u;
            Q[2](i, j) = v;
            Q[3](i, j) = p;
        }
    }
    return Q;
}

Cell get_conservative_cell(const Cell &Q, Parameters &params)
{
    double rho = Q[0];
    double u = Q[1];
    double v = Q[2];
    double p = Q[3];
    double E = p / (params.gamma - 1.0) + 0.5 * rho * (u * u + v * v);

    return {rho, rho * u, rho * v, E};
}

Cell get_primitive_cell(const Cell &U, Parameters &params)
{
    double rho = U[0];
    double u = U[1] / rho;
    double v = U[2] / rho;
    double e_tot = U[3] / rho;
    double e_therm = e_tot - 0.5 * (u * u + v * v);
    double p = (params.gamma - 1.0) * rho * e_therm;

    return {rho, u, v, p};
}

Cell flux_x(const Cell &U, Parameters &params)
{
    Cell Q = get_primitive_cell(U, params);
    double rho = Q[0];
    double u = Q[1];
    double v = Q[2];
    double p = Q[3];
    double E = U[3];

    Cell F;
    F[0] = rho * u;
    F[1] = rho * u * u + p;
    F[2] = rho * u * v;
    F[3] = (E + p) * u;

    return F;
}

Cell flux_y(const Cell &U, Parameters &params)
{
    Cell Q = get_primitive_cell(U, params);
    double rho = Q[0];
    double u = Q[1];
    double v = Q[2];
    double p = Q[3];
    double E = U[3];

    Cell F;
    F[0] = rho * v;
    F[1] = rho * u * v;
    F[2] = rho * v * v + p;
    F[3] = (E + p) * v;
    return F;
}

double sound_speed(const Primitive &Q, int i, int j, const Parameters &params)
{
    double p = Q[3](i, j);
    double rho = Q[0](i, j);
    return std::sqrt(params.gamma * p / rho);
}

double timestep(const Primitive &Q, const Parameters &params)
{
    double max_dt = 0.1; // Safety factor
    double min_dt = 1e-10;

    std::vector<double> speeds;
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double c = sound_speed(Q, i, j, params);

            speeds.push_back(std::sqrt(u * u + v * v) + c);
        }
    }
    double dt = params.CFL * std::min(params.dx, params.dy) / (*std::max_element(speeds.begin(), speeds.end()));
    dt = std::min(dt, max_dt);
    dt = std::max(dt, min_dt);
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

inline void reconstruct_x(
    const Primitive &U, int i, int j,
    Cell &UL, Cell &UR)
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

inline void reconstruct_y(
    const Primitive &U, int i, int j,
    Cell &UL, Cell &UR)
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

Cell star_state(const Cell &U, Parameters &params, double S, double SM, int direction)
{
    double E = U[3];
    Cell Q = get_primitive_cell(U, params);
    Cell U_star = {0.0, 0.0, 0.0, 0.0};
    if (direction == 0)
    {
        double rho = Q[0];
        double u = Q[1];
        double v = Q[2];
        double p = Q[3];

        double rho_star = rho * (S - u) / (S - SM);
        double momx = rho_star * SM;
        double momy = rho_star * v;
        double E_star = rho_star * (E / rho + (SM - u) * (SM + p / (rho * (S - u))));

        U_star[0] = rho_star;
        U_star[1] = momx;
        U_star[2] = momy;
        U_star[3] = E_star;
    }
    else if (direction == 1)
    {
        double rho = Q[0];
        double u = Q[1];
        double v = Q[2];
        double p = Q[3];

        double rho_star = rho * (S - v) / (S - SM);
        double momx = rho_star * u;
        double momy = rho_star * SM;
        double E_star = rho_star * (E / rho + (SM - v) * (SM + p / (rho * (S - v))));

        U_star[0] = rho_star;
        U_star[1] = momx;
        U_star[2] = momy;
        U_star[3] = E_star;
    }
    return U_star;
}

Cell riemann_hllc(
    const Cell &QL,
    const Cell &QR,
    Parameters &params,
    int direction)
{
    Cell UL = get_conservative_cell(QL, params);
    Cell UR = get_conservative_cell(QR, params);
    double rhoL = QL[0];
    double uL = QL[1];
    double vL = QL[2];
    double pL = QL[3];
    double EL = UL[3];

    double rhoR = QR[0];
    double uR = QR[1];
    double vR = QR[2];
    double pR = QR[3];
    double ER = UR[3];

    double cL = std::sqrt(params.gamma * pL / rhoL);
    double cR = std::sqrt(params.gamma * pR / rhoR);

    double SL, SM, SR;
    Cell FL, FR;
    if (direction == 0)
    {
        SL = std::min(uL - cL, uR - cR);
        SR = std::max(uL + cL, uR + cR);
        SM = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) / (rhoL * (SL - uL) - rhoR * (SR - uR));
        FL = flux_x(UL, params);
        FR = flux_x(UR, params);
    }
    else
    {
        SL = std::min(vL - cL, vR - cR);
        SR = std::max(vL + cL, vR + cR);
        SM = (pR - pL + rhoL * vL * (SL - vL) - rhoR * vR * (SR - vR)) / (rhoL * (SL - vL) - rhoR * (SR - vR));
        FL = flux_y(UL, params);
        FR = flux_y(UR, params);
    }

    if (SL >= 0.0)
    {
        return FL;
    }
    if (SM >= 0.0)
    {
        Cell U_starL = star_state(UL, params, SL, SM, direction);
        Cell F_starL;
        for (int c = 0; c < 4; ++c)
        {
            F_starL[c] = FL[c] + SL * (U_starL[c] - UL[c]);
        }
        return F_starL;
    }
    if (SR > 0.0)
    {
        Cell U_starR = star_state(UR, params, SR, SM, direction);
        Cell F_starR;
        for (int c = 0; c < 4; ++c)
        {
            F_starR[c] = FR[c] + SR * (U_starR[c] - UR[c]);
        }
        return F_starR;
    }
    return FR;
}

void apply_periodic_bc(Conservative &U, Parameters &params)
{
    for (int c = 0; c < 4; ++c)
    {
        for (int j = 0; j < params.ny; ++j)
        {
            U[c](0, j) = U[c](params.nx - 2, j);
            U[c](params.nx - 1, j) = U[c](1, j);
        }
        for (int i = 0; i < params.nx; ++i)
        {
            U[c](i, 0) = U[c](i, params.ny - 2);
            U[c](i, params.ny - 1) = U[c](i, 1);
        }
    }
}

enum BCType
{
    BC_PERIODIC,
    BC_TRANSMISSIVE,
    BC_REFLECTING
};

struct BCConfig
{
    BCType left;
    BCType right;
    BCType bottom;
    BCType top;
};

void apply_bc(Conservative &U, Parameters &p, BCConfig bc)
{
    int nx = p.nx;
    int ny = p.ny;

    // ---------- LEFT ----------
    for (int j = 0; j < ny; ++j)
    {
        if (bc.left == BC_PERIODIC)
        {
            for (int c = 0; c < 4; ++c)
                U[c](0, j) = U[c](nx - 2, j);
        }
        else if (bc.left == BC_TRANSMISSIVE)
        {
            for (int c = 0; c < 4; ++c)
                U[c](0, j) = U[c](1, j);
        }
        else if (bc.left == BC_REFLECTING)
        {
            U[0](0, j) = U[0](1, j);
            U[1](0, j) = -U[1](1, j); // flip x momentum
            U[2](0, j) = U[2](1, j);
            U[3](0, j) = U[3](1, j);
        }
    }

    // ---------- RIGHT ----------
    for (int j = 0; j < ny; ++j)
    {
        if (bc.right == BC_PERIODIC)
        {
            for (int c = 0; c < 4; ++c)
                U[c](nx - 1, j) = U[c](1, j);
        }
        else if (bc.right == BC_TRANSMISSIVE)
        {
            for (int c = 0; c < 4; ++c)
                U[c](nx - 1, j) = U[c](nx - 2, j);
        }
        else if (bc.right == BC_REFLECTING)
        {
            U[0](nx - 1, j) = U[0](nx - 2, j);
            U[1](nx - 1, j) = -U[1](nx - 2, j);
            U[2](nx - 1, j) = U[2](nx - 2, j);
            U[3](nx - 1, j) = U[3](nx - 2, j);
        }
    }

    // ---------- BOTTOM ----------
    for (int i = 0; i < nx; ++i)
    {
        if (bc.bottom == BC_PERIODIC)
        {
            for (int c = 0; c < 4; ++c)
                U[c](i, 0) = U[c](i, ny - 2);
        }
        else if (bc.bottom == BC_TRANSMISSIVE)
        {
            for (int c = 0; c < 4; ++c)
                U[c](i, 0) = U[c](i, 1);
        }
        else if (bc.bottom == BC_REFLECTING)
        {
            U[0](i, 0) = U[0](i, 1);
            U[1](i, 0) = U[1](i, 1);
            U[2](i, 0) = -U[2](i, 1); // flip y momentum
            U[3](i, 0) = U[3](i, 1);
        }
    }

    // ---------- TOP ----------
    for (int i = 0; i < nx; ++i)
    {
        if (bc.top == BC_PERIODIC)
        {
            for (int c = 0; c < 4; ++c)
                U[c](i, ny - 1) = U[c](i, 1);
        }
        else if (bc.top == BC_TRANSMISSIVE)
        {
            for (int c = 0; c < 4; ++c)
                U[c](i, ny - 1) = U[c](i, ny - 2);
        }
        else if (bc.top == BC_REFLECTING)
        {
            U[0](i, ny - 1) = U[0](i, ny - 2);
            U[1](i, ny - 1) = U[1](i, ny - 2);
            U[2](i, ny - 1) = -U[2](i, ny - 2);
            U[3](i, ny - 1) = U[3](i, ny - 2);
        }
    }
}

void apply_bc_rt(Conservative &U, Parameters &p)
{
    const int nx = p.nx;
    const int ny = p.ny;

    // X periodic
    for (int c = 0; c < 4; ++c)
    {
        for (int j = 0; j < ny; ++j)
        {
            U[c](0, j) = U[c](nx - 2, j); // left ghost = last interior
            U[c](nx - 1, j) = U[c](1, j); // right ghost = first interior
        }
    }

    // Y reflecting walls
    for (int i = 0; i < nx; ++i)
    {
        // bottom ghost j = 0 mirrors j = 1
        U[0](i, 0) = U[0](i, 1);  // rho
        U[1](i, 0) = U[1](i, 1);  // rho*u (tangential, copy)
        U[2](i, 0) = -U[2](i, 1); // rho*v (normal reflect)
        U[3](i, 0) = U[3](i, 1);  // E

        // top ghost j = ny-1 mirrors j = ny-2
        U[0](i, ny - 1) = U[0](i, ny - 2);
        U[1](i, ny - 1) = U[1](i, ny - 2);
        U[2](i, ny - 1) = -U[2](i, ny - 2);
        U[3](i, ny - 1) = U[3](i, ny - 2);
    }
}

void add_gravity(Conservative &U, const Primitive &Q, Parameters &params)
{
    double gx = 0.0;
    double gy = -1.0; // downward gravity

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double rho = Q[0](i, j);
            double u = Q[1](i, j);
            double v = Q[2](i, j);

            // Momentum source
            U[1](i, j) += params.dt * rho * gx;
            U[2](i, j) += params.dt * rho * gy;

            // Energy source
            U[3](i, j) += params.dt * rho * (u * gx + v * gy);
        }
    }
}

void step(Conservative &U, Parameters &params)
{
    Primitive Q = get_primitive(U, params);
    double dt = timestep(Q, params);
    params.dt = dt;

    Conservative Fx = make_conservative(params.nx + 1, params.ny);
    Conservative Fy = make_conservative(params.nx, params.ny + 1);

    Primitive ULx = make_primitive(params.nx, params.ny);
    Primitive URx = make_primitive(params.nx, params.ny);
    Primitive ULy = make_primitive(params.nx, params.ny);
    Primitive URy = make_primitive(params.nx, params.ny);
    ULx = Q;
    URx = Q;
    ULy = Q;
    URy = Q;

    for (int j = 1; j < params.ny - 1; ++j)
        for (int i = 1; i < params.nx - 1; ++i)
        {
            Cell UL, UR;

            reconstruct_x(Q, i, j, UL, UR);
            for (int c = 0; c < 4; c++)
            {
                ULx[c](i, j) = UL[c];
                URx[c](i, j) = UR[c];
            }

            reconstruct_y(Q, i, j, UL, UR);
            for (int c = 0; c < 4; c++)
            {
                ULy[c](i, j) = UL[c];
                URy[c](i, j) = UR[c];
            }
        }

    for (int j = 1; j < params.ny - 1; ++j)
        for (int i = 1; i < params.nx; ++i)
        {
            Cell UL_face, UR_face;
            for (int c = 0; c < 4; c++)
            {
                UL_face[c] = URx[c](i - 1, j);
                UR_face[c] = ULx[c](i, j);
            }
            Cell F = riemann_hllc(UL_face, UR_face, params, 0);
            for (int c = 0; c < 4; c++)
                Fx[c](i, j) = F[c];
        }

    // ---- Y faces ----
    for (int j = 1; j < params.ny; ++j)
        for (int i = 1; i < params.nx - 1; ++i)
        {
            Cell UL_face, UR_face;
            for (int c = 0; c < 4; c++)
            {
                UL_face[c] = URy[c](i, j - 1);
                UR_face[c] = ULy[c](i, j);
            }
            Cell F = riemann_hllc(UL_face, UR_face, params, 1);
            for (int c = 0; c < 4; c++)
                Fy[c](i, j) = F[c];
        }

    Conservative U_new = make_conservative(params.nx, params.ny);
    double dtdx = dt / params.dx;
    double dtdy = dt / params.dy;
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            for (int c = 0; c < 4; ++c)
            {
                U_new[c](i, j) = U[c](i, j) - dtdx * (Fx[c](i + 1, j) - Fx[c](i, j)) - dtdy * (Fy[c](i, j + 1) - Fy[c](i, j));
            }
        }
    }

    Primitive Q_new = get_primitive(U_new, params);
    add_gravity(U_new, Q_new, params);

    U = U_new;
}

Conservative initialize_rayleigh_taylor(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double rho_heavy = 2.0;
    const double rho_light = 1.0;
    const double p0 = 2.5;
    const double g = 1.0; // gravity magnitude
    const double A = 1.0e-2;
    const int mode = 2;
    const double interface_thickness = 0.02;

    const double Lx = (params.nx - 2) * params.dx;
    const double y0 = 0.0; // center interface at y = 0

    // Build coordinate arrays consistent with your solver
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
        x[i] = (i - 1) * params.dx - 0.5 * Lx;

    for (int j = 0; j < params.ny; ++j)
        y[j] = (j - 1) * params.dy - 0.5 * (params.ny - 2) * params.dy;

    // Step 1: compute density field (smooth interface)
    Grid2D<double> rho(params.nx, params.ny);

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double Y = y[j];
            rho(i, j) = 0.5 * (rho_heavy + rho_light) + 0.5 * (rho_heavy - rho_light) * std::tanh((Y - y0) / interface_thickness);
        }
    }

    // Step 2: hydrostatic pressure integration dp/dy = -rho g
    Grid2D<double> p(params.nx, params.ny);

    for (int i = 1; i < params.nx - 1; ++i)
        p(i, 1) = p0;

    for (int j = 2; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double rho_face = 0.5 * (rho(i, j) + rho(i, j - 1));
            double dy = y[j] - y[j - 1];
            p(i, j) = p(i, j - 1) - rho_face * g * dy;
        }
    }

    // Step 3: velocity perturbation near interface
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double X = x[i];
            double Y = y[j];

            double u = 0.0;
            double v = A * std::sin(2.0 * M_PI * mode * (X - x[1]) / Lx) * std::exp(-std::pow((Y - y0) / interface_thickness, 2));

            Cell Q = {rho(i, j), u, v, p(i, j)};
            Cell Uc = get_conservative_cell(Q, params);

            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}

Conservative initialize_shock(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);
    Cell Q = {0.0, 0.0, 0.0, 0.0};
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            if (j < params.ny / 2)
            {
                Q[0] = 1.0;
                Q[1] = 0.0;
                Q[2] = 0.0;
                Q[3] = 1.0;
            }
            else
            {
                Q[0] = 0.125;
                Q[1] = 0.0;
                Q[2] = 0.0;
                Q[3] = 0.1;
            }
            Cell U_cell = get_conservative_cell(Q, params);
            U[0](i, j) = U_cell[0];
            U[1](i, j) = U_cell[1];
            U[2](i, j) = U_cell[2];
            U[3](i, j) = U_cell[3];
        }
    }
    return U;
}

int main()
{
    Parameters params;
    params.gamma = 1.4;
    params.nghost = 1;

    params.nx = 258 + 2 * params.nghost;
    params.ny = 258 + 2 * params.nghost;
    params.CFL = 0.1;
    params.dx = 0.01;
    params.dy = 0.01;
    params.dt = 0.0001;
    // Conservative U = initialize_shock(params);

    BCConfig bc;
    bc.left = BC_PERIODIC;
    bc.right = BC_PERIODIC;
    bc.bottom = BC_REFLECTING;
    bc.top = BC_REFLECTING;

    Conservative U = initialize_rayleigh_taylor(params);
    apply_bc(U, params, bc);

    Primitive Q = get_primitive(U, params);
    save_fluid_hdf5(Q, "initial.h5");

    double time = 0.0;
    double t_end = 20.0;
    double t_every = 0.1;
    double t_save = t_every;
    int plotStep = 0;
    while (time < t_end)
    {
        apply_bc(U, params, bc);
        printf("Time: %f\r\n", time);
        step(U, params);
        time += params.dt;

        if (time > t_save)
        {
            plotStep++;
            Primitive Q = get_primitive(U, params);
            std::ostringstream name;
            name << "frame_" << std::setw(4) << std::setfill('0') << plotStep << ".h5";

            std::string filename = name.str();
            save_fluid_hdf5(Q, filename);
            t_save += t_every;
        }
    }

    /* simulation updates F.rho, F.u, F.v, F.E */
}