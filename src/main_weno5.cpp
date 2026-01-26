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
#include <mpi.h>

template <typename T>
struct Grid2D
{
    int nx, ny;
    std::vector<T> data;

    Grid2D() : nx(0), ny(0), data() {}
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
    double gy;
    double Length;

    // MPI parameters
    int rank;
    int nprocs;
    int ny_local; // local interior size in y (excluding ghost cells)
    int j_start;  // global j index of first interior cell
    int j_end;    // global j index of last interior cell (exclusive)
};

static inline void mpi_check(int err, const char *where)
{
    if (err != MPI_SUCCESS)
    {
        char es[MPI_MAX_ERROR_STRING];
        int n = 0;
        MPI_Error_string(err, es, &n);
        throw std::runtime_error(std::string("MPI error at ") + where + ": " + std::string(es, es + n));
    }
}

void save_fluid_hdf5_parallel(const Primitive &U, const std::string &filename, const Parameters &params)
{
    const int nx_interior = params.nx - 2 * params.nghost;
    const int ny_local = params.ny_local;

    // Gather ny_local from all ranks on root
    std::vector<int> ny_locals;
    if (params.rank == 0)
        ny_locals.resize(params.nprocs);

    mpi_check(MPI_Gather(&ny_local, 1, MPI_INT,
                         (params.rank == 0 ? ny_locals.data() : nullptr), 1, MPI_INT,
                         0, MPI_COMM_WORLD),
              "MPI_Gather(ny_local)");

    // Root computes recvcounts, displacements, and global interior height
    std::vector<int> recvcounts, displs;
    int ny_global_interior = 0;

    if (params.rank == 0)
    {
        recvcounts.resize(params.nprocs);
        displs.resize(params.nprocs);

        displs[0] = 0;
        for (int r = 0; r < params.nprocs; ++r)
        {
            recvcounts[r] = ny_locals[r] * nx_interior;
            if (r > 0)
                displs[r] = displs[r - 1] + recvcounts[r - 1];
            ny_global_interior += ny_locals[r];
        }
    }

    // Local interior buffer (packed contiguous, row-major)
    std::vector<double> local_interior((size_t)ny_local * (size_t)nx_interior);

    auto gather_field = [&](const Grid2D<double> &G, std::vector<double> &global_buf)
    {
        // Extract interior cells (skip ghost cells in both dimensions)
        for (int j = 0; j < ny_local; ++j)
            for (int i = 0; i < nx_interior; ++i)
                local_interior[(size_t)j * (size_t)nx_interior + (size_t)i] =
                    G(i + params.nghost, j + params.nghost);

        mpi_check(MPI_Gatherv(local_interior.data(),
                              (int)local_interior.size(), MPI_DOUBLE,
                              (params.rank == 0 ? global_buf.data() : nullptr),
                              (params.rank == 0 ? recvcounts.data() : nullptr),
                              (params.rank == 0 ? displs.data() : nullptr),
                              MPI_DOUBLE, 0, MPI_COMM_WORLD),
                  "MPI_Gatherv(field)");
    };

    std::vector<double> global_rho, global_u, global_v, global_p;
    if (params.rank == 0)
    {
        global_rho.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_u.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_v.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_p.resize((size_t)ny_global_interior * (size_t)nx_interior);
    }

    gather_field(U[0], global_rho);
    gather_field(U[1], global_u);
    gather_field(U[2], global_v);
    gather_field(U[3], global_p);

    if (params.rank == 0)
    {
        hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("H5Fcreate failed for " + filename);

        hsize_t dims[2] = {(hsize_t)ny_global_interior, (hsize_t)nx_interior};
        hid_t space = H5Screate_simple(2, dims, NULL);

        auto write_field = [&](const char *name, const std::vector<double> &data)
        {
            hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (dset < 0)
                throw std::runtime_error(std::string("H5Dcreate failed: ") + name);

            H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
            H5Dclose(dset);
        };

        write_field("rho", global_rho);
        write_field("u", global_u);
        write_field("v", global_v);
        write_field("p", global_p);

        H5Sclose(space);
        H5Fclose(file);
    }
}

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

double timestep(const Primitive &Q, const Parameters &p)
{
    double inv_dt_max = 0.0;

    // Only local interior in y contributes: j = nghost .. nghost+ny_local-1
    const int j0 = p.nghost;
    const int j1 = p.nghost + p.ny_local; // exclusive
    for (int j = j0; j < j1; ++j)
        for (int i = p.nghost; i < p.nx - p.nghost; ++i)
        {
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double c = std::sqrt(p.gamma * Q[3](i, j) / Q[0](i, j));
            double local = (std::abs(u) + c) / p.dx + (std::abs(v) + c) / p.dy;
            inv_dt_max = std::max(inv_dt_max, local);
        }

    double inv_dt_max_global = 0.0;
    mpi_check(MPI_Allreduce(&inv_dt_max, &inv_dt_max_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
              "MPI_Allreduce(inv_dt_max)");

    double dt = p.CFL / inv_dt_max_global;
    dt = std::min(dt, 0.1);
    dt = std::max(dt, 1e-10);
    return dt;
}

inline double weno5_left(double fm2, double fm1, double f0, double fp1, double fp2)
{
    const double eps = 1e-16;

    double p0 = (1.0 / 3.0) * fm2 - (7.0 / 6.0) * fm1 + (11.0 / 6.0) * f0;
    double p1 = -(1.0 / 6.0) * fm1 + (5.0 / 6.0) * f0 + (1.0 / 3.0) * fp1;
    double p2 = (1.0 / 3.0) * f0 + (5.0 / 6.0) * fp1 - (1.0 / 6.0) * fp2;

    double b0 = (13.0 / 12.0) * std::pow(fm2 - 2.0 * fm1 + f0, 2.0) +
                (1.0 / 4.0) * std::pow(fm2 - 4.0 * fm1 + 3.0 * f0, 2.0);
    double b1 = (13.0 / 12.0) * std::pow(fm1 - 2.0 * f0 + fp1, 2.0) +
                (1.0 / 4.0) * std::pow(fm1 - fp1, 2.0);
    double b2 = (13.0 / 12.0) * std::pow(f0 - 2.0 * fp1 + fp2, 2.0) +
                (1.0 / 4.0) * std::pow(3.0 * f0 - 4.0 * fp1 + fp2, 2.0);

    double a0 = 0.1 / std::pow(eps + b0, 2.0);
    double a1 = 0.6 / std::pow(eps + b1, 2.0);
    double a2 = 0.3 / std::pow(eps + b2, 2.0);

    double s = a0 + a1 + a2;
    return (a0 * p0 + a1 * p1 + a2 * p2) / s;
}

inline double weno5_right(double fm1, double f0, double fp1, double fp2, double fp3)
{
    const double eps = 1e-16;

    double p0 = (1.0 / 3.0) * fp3 - (7.0 / 6.0) * fp2 + (11.0 / 6.0) * fp1;
    double p1 = -(1.0 / 6.0) * fp2 + (5.0 / 6.0) * fp1 + (1.0 / 3.0) * f0;
    double p2 = (1.0 / 3.0) * fp1 + (5.0 / 6.0) * f0 - (1.0 / 6.0) * fm1;

    double b0 = (13.0 / 12.0) * std::pow(fp3 - 2.0 * fp2 + fp1, 2.0) +
                (1.0 / 4.0) * std::pow(fp3 - 4.0 * fp2 + 3.0 * fp1, 2.0);
    double b1 = (13.0 / 12.0) * std::pow(fp2 - 2.0 * fp1 + f0, 2.0) +
                (1.0 / 4.0) * std::pow(fp2 - f0, 2.0);
    double b2 = (13.0 / 12.0) * std::pow(fp1 - 2.0 * f0 + fm1, 2.0) +
                (1.0 / 4.0) * std::pow(3.0 * fp1 - 4.0 * f0 + fm1, 2.0);

    double a0 = 0.1 / std::pow(eps + b0, 2.0);
    double a1 = 0.6 / std::pow(eps + b1, 2.0);
    double a2 = 0.3 / std::pow(eps + b2, 2.0);

    double s = a0 + a1 + a2;
    return (a0 * p0 + a1 * p1 + a2 * p2) / s;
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
    else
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

Cell riemann_hllc(const Cell &QL, const Cell &QR, Parameters &params, int direction)
{
    Cell UL = get_conservative_cell(QL, params);
    Cell UR = get_conservative_cell(QR, params);

    double rhoL = QL[0];
    double uL = QL[1];
    double vL = QL[2];
    double pL = QL[3];

    double rhoR = QR[0];
    double uR = QR[1];
    double vR = QR[2];
    double pR = QR[3];

    double cL = std::sqrt(params.gamma * pL / rhoL);
    double cR = std::sqrt(params.gamma * pR / rhoR);

    double SL, SM, SR;
    Cell FL, FR;
    if (direction == 0)
    {
        SL = std::min(uL - cL, uR - cR);
        SR = std::max(uL + cL, uR + cR);
        SM = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) /
             (rhoL * (SL - uL) - rhoR * (SR - uR));
        FL = flux_x(UL, params);
        FR = flux_x(UR, params);
    }
    else
    {
        SL = std::min(vL - cL, vR - cR);
        SR = std::max(vL + cL, vR + cR);
        SM = (pR - pL + rhoL * vL * (SL - vL) - rhoR * vR * (SR - vR)) /
             (rhoL * (SL - vL) - rhoR * (SR - vR));
        FL = flux_y(UL, params);
        FR = flux_y(UR, params);
    }

    if (SL >= 0.0)
        return FL;

    if (SM >= 0.0)
    {
        Cell U_starL = star_state(UL, params, SL, SM, direction);
        Cell F_starL;
        for (int c = 0; c < 4; ++c)
            F_starL[c] = FL[c] + SL * (U_starL[c] - UL[c]);
        return F_starL;
    }

    if (SR > 0.0)
    {
        Cell U_starR = star_state(UR, params, SR, SM, direction);
        Cell F_starR;
        for (int c = 0; c < 4; ++c)
            F_starR[c] = FR[c] + SR * (U_starR[c] - UR[c]);
        return F_starR;
    }

    return FR;
}

// Exchange y halos between ranks (nghost layers)
void exchange_halo(Conservative &U, const Parameters &p)
{
    const int nx = p.nx;
    const int ny = p.ny;
    const int ng = p.nghost;

    int rank_down = (p.rank > 0) ? p.rank - 1 : MPI_PROC_NULL;
    int rank_up = (p.rank < p.nprocs - 1) ? p.rank + 1 : MPI_PROC_NULL;

    MPI_Status status;
    std::vector<double> send_buf((size_t)nx * 4 * (size_t)ng);
    std::vector<double> recv_buf((size_t)nx * 4 * (size_t)ng);

    // Lower neighbor: send first ng interior rows (j=ng..2ng-1), receive into bottom ghost (j=0..ng-1)
    if (rank_down != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int jsend = ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    send_buf[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i] = U[c](i, jsend);
        }

        mpi_check(MPI_Sendrecv(send_buf.data(), (int)send_buf.size(), MPI_DOUBLE, rank_down, 0,
                               recv_buf.data(), (int)recv_buf.size(), MPI_DOUBLE, rank_down, 1,
                               MPI_COMM_WORLD, &status),
                  "MPI_Sendrecv(down)");

        for (int g = 0; g < ng; ++g)
        {
            int jrecv = g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    U[c](i, jrecv) = recv_buf[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i];
        }
    }

    // Upper neighbor: send last ng interior rows (j=ny-2ng..ny-ng-1), receive into top ghost (j=ny-ng..ny-1)
    if (rank_up != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int jsend = ny - 2 * ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    send_buf[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i] = U[c](i, jsend);
        }

        mpi_check(MPI_Sendrecv(send_buf.data(), (int)send_buf.size(), MPI_DOUBLE, rank_up, 1,
                               recv_buf.data(), (int)recv_buf.size(), MPI_DOUBLE, rank_up, 0,
                               MPI_COMM_WORLD, &status),
                  "MPI_Sendrecv(up)");

        for (int g = 0; g < ng; ++g)
        {
            int jrecv = ny - ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    U[c](i, jrecv) = recv_buf[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i];
        }
    }
}

// RT boundary conditions: periodic in x everywhere, reflecting walls at global y boundaries only
void apply_bc_rt(Conservative &U, const Parameters &p)
{
    const int nx = p.nx;
    const int ny = p.ny;
    const int ng = p.nghost;

    // Periodic in x (all ranks) for ng layers
    for (int c = 0; c < 4; ++c)
        for (int j = 0; j < ny; ++j)
            for (int g = 0; g < ng; ++g)
            {
                U[c](g, j) = U[c](nx - 2 * ng + g, j);
                U[c](nx - ng + g, j) = U[c](ng + g, j);
            }

    // Exchange halos first for interior rank boundaries
    exchange_halo(U, p);

    // Bottom reflecting wall only on rank 0 (ng layers)
    if (p.rank == 0)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jg = g;
                int jr = 2 * ng - 1 - g;
                U[0](i, jg) = U[0](i, jr);
                U[1](i, jg) = U[1](i, jr);
                U[2](i, jg) = -U[2](i, jr);
                U[3](i, jg) = U[3](i, jr);
            }
    }

    // Top reflecting wall only on last rank (ng layers)
    if (p.rank == p.nprocs - 1)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jg = ny - 1 - g;
                int jr = ny - 1 - (2 * ng - 1 - g);
                U[0](i, jg) = U[0](i, jr);
                U[1](i, jg) = U[1](i, jr);
                U[2](i, jg) = -U[2](i, jr);
                U[3](i, jg) = U[3](i, jr);
            }
    }
}

void add_gravity(Conservative &U, double dt, double gy, int nx, int ny)
{
    for (int j = 1; j < ny - 1; ++j)
        for (int i = 1; i < nx - 1; ++i)
        {
            double rho = U[0](i, j);
            double my_old = U[2](i, j);

            double my_new = my_old + rho * gy * dt;
            U[2](i, j) = my_new;

            double v_mid = 0.5 * (my_old + my_new) / rho;
            U[3](i, j) += rho * gy * v_mid * dt;
        }
}

// Flux-only RHS (gravity handled by existing add_gravity to preserve the same source update form)
void compute_rhs_flux(const Conservative &U, Parameters &params, Conservative &rhs)
{
    Primitive Q = get_primitive(U, params);

    for (int c = 0; c < 4; ++c)
        std::fill(rhs[c].data.begin(), rhs[c].data.end(), 0.0);

    Conservative Fx = make_conservative(params.nx + 1, params.ny);
    Conservative Fy = make_conservative(params.nx, params.ny + 1);

    const int ng = params.nghost;

    // X faces at i+1/2 using WENO5 on primitives
    for (int j = ng; j < params.ny - ng; ++j)
        for (int i = ng - 1; i < params.nx - ng; ++i)
        {
            Cell QL, QR;
            for (int c = 0; c < 4; ++c)
            {
                QL[c] = weno5_left(Q[c](i - 2, j), Q[c](i - 1, j), Q[c](i, j), Q[c](i + 1, j), Q[c](i + 2, j));
                QR[c] = weno5_right(Q[c](i - 1, j), Q[c](i, j), Q[c](i + 1, j), Q[c](i + 2, j), Q[c](i + 3, j));
            }
            Cell F = riemann_hllc(QL, QR, params, 0);
            for (int c = 0; c < 4; ++c)
                Fx[c](i + 1, j) = F[c];
        }

    // Y faces at j+1/2 using WENO5 on primitives
    for (int j = ng - 1; j < params.ny - ng; ++j)
        for (int i = ng; i < params.nx - ng; ++i)
        {
            Cell QL, QR;
            for (int c = 0; c < 4; ++c)
            {
                QL[c] = weno5_left(Q[c](i, j - 2), Q[c](i, j - 1), Q[c](i, j), Q[c](i, j + 1), Q[c](i, j + 2));
                QR[c] = weno5_right(Q[c](i, j - 1), Q[c](i, j), Q[c](i, j + 1), Q[c](i, j + 2), Q[c](i, j + 3));
            }
            Cell F = riemann_hllc(QL, QR, params, 1);
            for (int c = 0; c < 4; ++c)
                Fy[c](i, j + 1) = F[c];
        }

    double invdx = 1.0 / params.dx;
    double invdy = 1.0 / params.dy;

    for (int j = ng; j < params.ny - ng; ++j)
        for (int i = ng; i < params.nx - ng; ++i)
            for (int c = 0; c < 4; ++c)
                rhs[c](i, j) = -invdx * (Fx[c](i + 1, j) - Fx[c](i, j)) -
                              invdy * (Fy[c](i, j + 1) - Fy[c](i, j));
}

void axpy(Conservative &Y, const Conservative &X, double a, const Parameters &p)
{
    for (int c = 0; c < 4; ++c)
        for (int j = 0; j < p.ny; ++j)
            for (int i = 0; i < p.nx; ++i)
                Y[c](i, j) += a * X[c](i, j);
}

void lincomb(Conservative &Z, const Conservative &A, double a,
             const Conservative &B, double b, const Parameters &p)
{
    for (int c = 0; c < 4; ++c)
        for (int j = 0; j < p.ny; ++j)
            for (int i = 0; i < p.nx; ++i)
                Z[c](i, j) = a * A[c](i, j) + b * B[c](i, j);
}

void advance_rk3(Conservative &U, Parameters &params)
{
    Primitive Q = get_primitive(U, params);
    double dt = timestep(Q, params);
    params.dt = dt;

    Conservative rhs = make_conservative(params.nx, params.ny);

    Conservative U0 = U;
    Conservative U1 = make_conservative(params.nx, params.ny);
    Conservative U2 = make_conservative(params.nx, params.ny);
    Conservative tmp = make_conservative(params.nx, params.ny);

    // Stage 1: U1 = U0 + dt L(U0)
    compute_rhs_flux(U0, params, rhs);
    U1 = U0;
    axpy(U1, rhs, dt, params);
    add_gravity(U1, dt, params.gy, params.nx, params.ny);
    apply_bc_rt(U1, params);

    // Stage 2: U2 = 3/4 U0 + 1/4 (U1 + dt L(U1))
    compute_rhs_flux(U1, params, rhs);
    tmp = U1;
    axpy(tmp, rhs, dt, params);
    add_gravity(tmp, dt, params.gy, params.nx, params.ny);
    lincomb(U2, U0, 0.75, tmp, 0.25, params);
    apply_bc_rt(U2, params);

    // Stage 3: U = 1/3 U0 + 2/3 (U2 + dt L(U2))
    compute_rhs_flux(U2, params, rhs);
    tmp = U2;
    axpy(tmp, rhs, dt, params);
    add_gravity(tmp, dt, params.gy, params.nx, params.ny);
    lincomb(U, U0, 1.0 / 3.0, tmp, 2.0 / 3.0, params);
    apply_bc_rt(U, params);
}

// Keep original name used by your loop style if desired
void step(Conservative &U, Parameters &params)
{
    advance_rk3(U, params);
}

Conservative initialize_rayleigh_taylor(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double rho_heavy = 2.0;
    const double rho_light = 1.0;
    const double p_ref = 2.5;

    const double A = 1.0e-2;
    const int mode = 2;
    const double h = 0.001; // interface_thickness
    const double y0 = 0.0;

    const double Lx = (params.nx - 2 * params.nghost) * params.dx;
    const double Ly = params.Length;

    // Gravity component in y used by your solver (typically negative)
    const double gy = params.gy;

    // Coordinates
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
        x[i] = (i - params.nghost) * params.dx - 0.5 * Lx;

    for (int j = 0; j < params.ny; ++j)
    {
        int j_global = params.j_start + (j - params.nghost);
        y[j] = (j_global + 0.5) * params.dy - 0.5 * Ly;
    }

    // Density profile parameters: rho(y) = a + b*tanh((y-y0)/h)
    const double a = 0.5 * (rho_heavy + rho_light);
    const double b = 0.5 * (rho_heavy - rho_light);

    auto rho_of_y = [&](double Y) -> double
    {
        return a + b * std::tanh((Y - y0) / h);
    };

    // Analytic primitive integral I(y) = ∫ rho(s) ds
    // I(y) = a*y + b*h*log(cosh((y-y0)/h))
    auto I_of_y = [&](double Y) -> double
    {
        return a * Y + b * h * std::log(std::cosh((Y - y0) / h));
    };

    // Choose reference at the first interior row of rank 0
    const double y_ref = (-0.5 * Ly) + 0.5 * params.dy; // global cell center for global j=nghost
    const double I_ref = I_of_y(y_ref);

    Grid2D<double> rho(params.nx, params.ny);
    Grid2D<double> p(params.nx, params.ny);

    // Fill rho and hydrostatic p using analytic relation dp/dy = rho * gy
    // p(y) = p_ref + gy * ( I(y) - I(y_ref) )
    for (int j = 1; j < params.ny - 1; ++j)
    {
        double Y = y[j];
        double pj = p_ref + gy * (I_of_y(Y) - I_ref);

        for (int i = 1; i < params.nx - 1; ++i)
        {
            rho(i, j) = rho_of_y(Y);
            p(i, j) = pj;
        }
    }

    // Velocity perturbation near interface (same as your original)
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double X = x[i];
            double Y = y[j];

            double u = 0.0;
            double v = A * std::sin(2.0 * M_PI * mode * (X - x[params.nghost]) / Lx) * std::exp(-std::pow((Y - y0) / h, 2));

            Cell Qcell = {rho(i, j), u, v, p(i, j)};
            Cell Uc = get_conservative_cell(Qcell, params);

            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    Parameters params;
    MPI_Comm_rank(MPI_COMM_WORLD, &params.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &params.nprocs);

    params.Length = 1.0;
    params.gamma = 1.4;
    params.nghost = 3;
    params.CFL = 0.2;
    params.dt = 0.0001;
    params.gy = -1.0;

    // Global domain size including ghost layers
    int nx_global = 1024 + 2 * params.nghost;
    int ny_global = 1024 + 2 * params.nghost;

    // Decomposition in y for interior only
    int ny_interior_global = ny_global - 2 * params.nghost;

    params.ny_local = ny_interior_global / params.nprocs;
    int remainder = ny_interior_global % params.nprocs;
    if (params.rank < remainder)
        params.ny_local++;

    // Global starting index of first interior cell for this rank
    params.j_start = params.nghost;
    for (int r = 0; r < params.rank; r++)
    {
        int ny_r = ny_interior_global / params.nprocs;
        if (r < remainder)
            ny_r++;
        params.j_start += ny_r;
    }
    params.j_end = params.j_start + params.ny_local;

    // Local grid sizes including ghosts
    params.nx = nx_global;
    params.ny = params.ny_local + 2 * params.nghost;

    params.dx = params.Length / (nx_global - 2 * params.nghost);
    params.dy = params.Length / (ny_interior_global);

    if (params.rank == 0)
    {
        std::printf("MPI Configuration:\n");
        std::printf("  Number of processes: %d\n", params.nprocs);
        std::printf("  Global interior grid: %d x %d\n", nx_global - 2 * params.nghost, ny_interior_global);
    }
    std::printf("Rank %d: local interior ny=%d, local grid=%d x %d, j_start=%d\n",
                params.rank, params.ny_local, params.nx, params.ny, params.j_start);

    Conservative U = initialize_rayleigh_taylor(params);
    apply_bc_rt(U, params);

    // Save initial condition (gather on root)
    {
        Primitive Q = get_primitive(U, params);
        save_fluid_hdf5_parallel(Q, "initial.h5", params);
    }

    double time = 0.0;
    double t_end = 30.0;
    double t_every = 0.05;
    double t_save = t_every;
    int plotStep = 0;

    while (time < t_end)
    {
        apply_bc_rt(U, params);

        if (params.rank == 0)
            std::printf("Time: %.6f\n", time);

        advance_rk3(U, params);
        time += params.dt;

        if (time > t_save)
        {
            plotStep++;
            Primitive Q = get_primitive(U, params);

            std::ostringstream name;
            name << "frame_" << std::setw(4) << std::setfill('0') << plotStep << ".h5";

            save_fluid_hdf5_parallel(Q, name.str(), params);
            t_save += t_every;
        }
    }

    MPI_Finalize();
    return 0;
}
