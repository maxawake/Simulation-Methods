// Translation of the provided Python/Numpy 2D Euler + HLLC + MUSCL(MC) + tracer advection + gravity.
// Focus: preserve algorithm and structure. Uses contiguous arrays (SoA for U components, plus tracer).
// Plotting is omitted. Add your own output (e.g. HDF5) to visualize.
//
// Build example (Linux):
//   g++ -O3 -std=c++17 rt.cpp -o rt
//
// Notes:
// - Grid indexing matches Python: U[comp, i, j] stored as U[comp](i,j) with i fastest.
// - Ghost cells: ng=1, so interior is i=1..Nx-2, j=1..Ny-2.
// - apply_rt_bc is used (x periodic, y reflecting).
// - rayleigh_taylor_ic is included (heavy-on-top) and discrete hydrostatic pressure integration.

#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>
#include <iostream>

#include <hdf5.h>
#include <string>


static double gamma_g = 5.0 / 3.0;
static double CFL_g = 0.2;

template<typename T>
struct Grid2D {
    int nx, ny;
    std::vector<T> data;

    Grid2D() : nx(0), ny(0) {}
    Grid2D(int nx_, int ny_) : nx(nx_), ny(ny_), data((size_t)nx_ * (size_t)ny_) {}

    inline T& operator()(int i, int j) { return data[(size_t)i + (size_t)nx * (size_t)j]; }
    inline const T& operator()(int i, int j) const { return data[(size_t)i + (size_t)nx * (size_t)j]; }
};

struct Prim {
    double rho;
    double u;
    double v;
    double p;
};

static inline Prim primitive_cell(const std::array<double,4>& U) {
    Prim W;
    W.rho = U[0];
    W.u   = U[1] / W.rho;
    W.v   = U[2] / W.rho;
    double e_tot  = U[3] / W.rho;
    double e_therm = e_tot - 0.5 * (W.u * W.u + W.v * W.v);
    W.p = (gamma_g - 1.0) * W.rho * e_therm;
    return W;
}

static inline std::array<double,4> flux_x_cell(const std::array<double,4>& U) {
    Prim W = primitive_cell(U);
    double E = U[3];
    return { W.rho * W.u,
             W.rho * W.u * W.u + W.p,
             W.rho * W.u * W.v,
             W.u * (E + W.p) };
}

static inline std::array<double,4> flux_y_cell(const std::array<double,4>& U) {
    Prim W = primitive_cell(U);
    double E = U[3];
    return { W.rho * W.v,
             W.rho * W.u * W.v,
             W.rho * W.v * W.v + W.p,
             W.v * (E + W.p) };
}

static inline double sound_speed(double p, double rho) {
    return std::sqrt(gamma_g * p / rho);
}

static inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    double sa = (a > 0.0) ? 1.0 : -1.0;
    return sa * std::min(std::abs(a), std::abs(b));
}

static inline double mc_slope(double dL, double dR) {
    // MC limiter: minmod( 2 dL, 0.5(dL + dR), 2 dR )
    double a = minmod(2.0 * dL, 0.5 * (dL + dR));
    return minmod(a, 2.0 * dR);
}

static inline std::array<double,4> star_state(
    const std::array<double,4>& U,
    double rho, double u, double v, double p,
    double S, double SM, int dirn
) {
    double E = U[3];

    if (dirn == 0) {
        double rho_star = rho * (S - u) / (S - SM);
        double momx = rho_star * SM;
        double momy = rho_star * v;
        double E_star = rho_star * (E / rho + (SM - u) * (SM + p / (rho * (S - u))));
        return {rho_star, momx, momy, E_star};
    } else {
        double rho_star = rho * (S - v) / (S - SM);
        double momx = rho_star * u;
        double momy = rho_star * SM;
        double E_star = rho_star * (E / rho + (SM - v) * (SM + p / (rho * (S - v))));
        return {rho_star, momx, momy, E_star};
    }
}

static inline std::array<double,4> HLLC_x(const std::array<double,4>& UL, const std::array<double,4>& UR) {
    Prim WL = primitive_cell(UL);
    Prim WR = primitive_cell(UR);

    double cL = sound_speed(WL.p, WL.rho);
    double cR = sound_speed(WR.p, WR.rho);

    double SL = std::min(WL.u - cL, WR.u - cR);
    double SR = std::max(WL.u + cL, WR.u + cR);

    double denom = (WL.rho * (SL - WL.u) - WR.rho * (SR - WR.u));
    double SM = (WR.p - WL.p + WL.rho * WL.u * (SL - WL.u) - WR.rho * WR.u * (SR - WR.u)) / denom;

    std::array<double,4> FL = flux_x_cell(UL);
    std::array<double,4> FR = flux_x_cell(UR);

    if (SL >= 0.0) return FL;

    if (SM >= 0.0) {
        std::array<double,4> Ust = star_state(UL, WL.rho, WL.u, WL.v, WL.p, SL, SM, 0);
        return { FL[0] + SL * (Ust[0] - UL[0]),
                 FL[1] + SL * (Ust[1] - UL[1]),
                 FL[2] + SL * (Ust[2] - UL[2]),
                 FL[3] + SL * (Ust[3] - UL[3]) };
    }

    if (SR > 0.0) {
        std::array<double,4> Ust = star_state(UR, WR.rho, WR.u, WR.v, WR.p, SR, SM, 0);
        return { FR[0] + SR * (Ust[0] - UR[0]),
                 FR[1] + SR * (Ust[1] - UR[1]),
                 FR[2] + SR * (Ust[2] - UR[2]),
                 FR[3] + SR * (Ust[3] - UR[3]) };
    }

    return FR;
}

static inline std::array<double,4> HLLC_y(const std::array<double,4>& UL, const std::array<double,4>& UR) {
    Prim WL = primitive_cell(UL);
    Prim WR = primitive_cell(UR);

    double cL = sound_speed(WL.p, WL.rho);
    double cR = sound_speed(WR.p, WR.rho);

    double SL = std::min(WL.v - cL, WR.v - cR);
    double SR = std::max(WL.v + cL, WR.v + cR);

    double denom = (WL.rho * (SL - WL.v) - WR.rho * (SR - WR.v));
    double SM = (WR.p - WL.p + WL.rho * WL.v * (SL - WL.v) - WR.rho * WR.v * (SR - WR.v)) / denom;

    std::array<double,4> FL = flux_y_cell(UL);
    std::array<double,4> FR = flux_y_cell(UR);

    if (SL >= 0.0) return FL;

    if (SM >= 0.0) {
        std::array<double,4> Ust = star_state(UL, WL.rho, WL.u, WL.v, WL.p, SL, SM, 1);
        return { FL[0] + SL * (Ust[0] - UL[0]),
                 FL[1] + SL * (Ust[1] - UL[1]),
                 FL[2] + SL * (Ust[2] - UL[2]),
                 FL[3] + SL * (Ust[3] - UL[3]) };
    }

    if (SR > 0.0) {
        std::array<double,4> Ust = star_state(UR, WR.rho, WR.u, WR.v, WR.p, SR, SM, 1);
        return { FR[0] + SR * (Ust[0] - UR[0]),
                 FR[1] + SR * (Ust[1] - UR[1]),
                 FR[2] + SR * (Ust[2] - UR[2]),
                 FR[3] + SR * (Ust[3] - UR[3]) };
    }

    return FR;
}

static inline void apply_rt_bc(std::array<Grid2D<double>,4>& U) {
    int Nx = U[0].nx;
    int Ny = U[0].ny;

    // x periodic
    for (int j = 0; j < Ny; ++j) {
        for (int c = 0; c < 4; ++c) {
            U[c](0,     j) = U[c](Nx-2, j);
            U[c](Nx-1,  j) = U[c](1,    j);
        }
    }

    // y reflecting
    for (int i = 0; i < Nx; ++i) {
        U[0](i, 0)    = U[0](i, 1);
        U[1](i, 0)    = U[1](i, 1);
        U[2](i, 0)    = -U[2](i, 1);
        U[3](i, 0)    = U[3](i, 1);

        U[0](i, Ny-1) = U[0](i, Ny-2);
        U[1](i, Ny-1) = U[1](i, Ny-2);
        U[2](i, Ny-1) = -U[2](i, Ny-2);
        U[3](i, Ny-1) = U[3](i, Ny-2);
    }
}

static inline double timestep(const std::array<Grid2D<double>,4>& U, int ng, double dx, double dy) {
    int Nx = U[0].nx;
    int Ny = U[0].ny;

    double maxs = 0.0;

    for (int i = ng; i < Nx-ng; ++i) {
        for (int j = ng; j < Ny-ng; ++j) {
            double rho = U[0](i,j);
            double u   = U[1](i,j) / rho;
            double v   = U[2](i,j) / rho;
            double e_tot = U[3](i,j) / rho;
            double e_therm = e_tot - 0.5 * (u*u + v*v);
            double p = (gamma_g - 1.0) * rho * e_therm;

            if (!(rho > 0.0) || !(p > 0.0)) throw std::runtime_error("Nonphysical state: rho<=0 or p<=0");

            double c = sound_speed(p, rho);
            double s = std::sqrt(u*u + v*v) + c;
            maxs = std::max(maxs, s);
        }
    }

    return CFL_g * std::min(dx, dy) / maxs;
}

static inline void add_gravity(std::array<Grid2D<double>,4>& U, int ng, double dt, double g) {
    int Nx = U[0].nx;
    int Ny = U[0].ny;

    for (int i = ng; i < Nx-ng; ++i) {
        for (int j = ng; j < Ny-ng; ++j) {
            double rho = U[0](i,j);
            double my  = U[2](i,j);
            double v   = my / rho;

            U[2](i,j) = my - rho * g * dt;
            U[3](i,j) = U[3](i,j) - rho * v * g * dt;
        }
    }
}

static inline void apply_tracer_bc(Grid2D<double>& T, int ng, double T_top=1.0, double T_bottom=0.0) {
    int Nx = T.nx;
    int Ny = T.ny;

    // x periodic
    for (int j = 0; j < Ny; ++j) {
        T(0,    j) = T(Nx-2, j);
        T(Nx-1, j) = T(1,    j);
    }

    // y constant
    for (int i = 0; i < Nx; ++i) {
        T(i, 0)    = T_bottom;
        T(i, Ny-1) = T_top;
    }
}

static inline void advect_texture(Grid2D<double>& T, const Grid2D<double>& u, const Grid2D<double>& v,
                                  int ng, double dt, double dx, double dy) {
    int Nx = T.nx;
    int Ny = T.ny;

    apply_tracer_bc(T, ng);

    Grid2D<double> Tnew(Nx, Ny);

    for (int i = 0; i < Nx; ++i) {
        for (int j = 0; j < Ny; ++j) {
            int ip = (i + 1) % Nx;
            int im = (i - 1 + Nx) % Nx;
            int jp = (j + 1) % Ny;
            int jm = (j - 1 + Ny) % Ny;

            double Tij = T(i,j);
            double uij = u(i,j);
            double vij = v(i,j);

            double dTdx = (uij > 0.0) ? (Tij - T(im,j)) / dx : (T(ip,j) - Tij) / dx;
            double dTdy = (vij > 0.0) ? (Tij - T(i,jm)) / dy : (T(i,jp) - Tij) / dy;

            Tnew(i,j) = Tij - dt * (uij * dTdx + vij * dTdy);
        }
    }

    T = std::move(Tnew);
    apply_tracer_bc(T, ng);
}

static inline void rayleigh_taylor_ic(
    Grid2D<double>& rho, Grid2D<double>& u, Grid2D<double>& v, Grid2D<double>& p,
    const Grid2D<double>& X, const Grid2D<double>& Y,
    double rho_heavy, double rho_light, double p0, double g, double y0,
    double interface_thickness, double A, int mode, double Lx
) {
    int nx = rho.nx;
    int ny = rho.ny;
    double a = interface_thickness;

    // Heavy on top, light on bottom
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            double yy = Y(i,j);
            rho(i,j) = 0.5*(rho_heavy + rho_light) + 0.5*(rho_heavy - rho_light) * std::tanh((yy - y0)/a);
        }
    }

    // Hydrostatic pressure dp/dy = -rho g, integrated discretely from bottom (j=0)
    for (int i = 0; i < nx; ++i) p(i,0) = p0;

    for (int j = 1; j < ny; ++j) {
        double dy_local = Y(0,j) - Y(0,j-1);
        for (int i = 0; i < nx; ++i) {
            double rho_face = 0.5 * (rho(i,j) + rho(i,j-1));
            p(i,j) = p(i,j-1) - rho_face * g * dy_local;
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            u(i,j) = 0.0;
            v(i,j) = 0.0;
        }
    }

    // Perturb v near interface
    double xmin = X(0,0);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            double xx = X(i,j);
            double yy = Y(i,j);
            double phase = 2.0 * M_PI * (double)mode * (xx - xmin) / Lx;
            double envelope = std::exp(-std::pow((yy - y0)/a, 2.0));
            v(i,j) += A * std::sin(phase) * envelope;
        }
    }
}

static inline std::array<double,4> get_cell(const std::array<Grid2D<double>,4>& U, int i, int j) {
    return { U[0](i,j), U[1](i,j), U[2](i,j), U[3](i,j) };
}
static inline void set_cell(std::array<Grid2D<double>,4>& U, int i, int j, const std::array<double,4>& val) {
    U[0](i,j) = val[0]; U[1](i,j) = val[1]; U[2](i,j) = val[2]; U[3](i,j) = val[3];
}

void save_primitives_hdf5(
    const std::array<Grid2D<double>,4>& U,
    const std::string& filename,
    int ng
) {
    int Nx = U[0].nx;
    int Ny = U[0].ny;

    int nx = Nx - 2*ng;
    int ny = Ny - 2*ng;

    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = { (hsize_t)ny, (hsize_t)nx };
    hid_t space = H5Screate_simple(2, dims, NULL);

    std::vector<double> buffer(nx * ny);

    auto write_dataset = [&](const char* name, auto compute_value) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int I = i + ng;
                int J = j + ng;

                buffer[i + nx * j] = compute_value(I, J);
            }
        }

        hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, buffer.data());

        H5Dclose(dset);
    };

    // rho
    write_dataset("rho", [&](int I, int J) {
        return U[0](I,J);
    });

    // u = mx / rho
    write_dataset("u", [&](int I, int J) {
        double rho = U[0](I,J);
        return U[1](I,J) / rho;
    });

    // v = my / rho
    write_dataset("v", [&](int I, int J) {
        double rho = U[0](I,J);
        return U[2](I,J) / rho;
    });

    // p = (gamma-1) * rho * e_therm
    write_dataset("p", [&](int I, int J) {
        double rho = U[0](I,J);
        double mx  = U[1](I,J);
        double my  = U[2](I,J);
        double E   = U[3](I,J);

        double u = mx / rho;
        double v = my / rho;

        double e_tot   = E / rho;
        double e_therm = e_tot - 0.5 * (u*u + v*v);

        return (gamma_g - 1.0) * rho * e_therm;
    });

    H5Sclose(space);
    H5Fclose(file);
}


int main() {
    double L = 1.0;
    int nx = 256;
    int ny = 256;

    double t = 0.0;
    double t_max = 10.0;

    int ng = 1;
    int Nx = nx + 2*ng;
    int Ny = ny + 2*ng;

    // Build coordinate arrays for interior (no ghosts), like Python X,Y on nx x ny.
    Grid2D<double> X(nx, ny), Y(nx, ny);

    std::vector<double> x(nx), y(ny);
    for (int i = 0; i < nx; ++i) x[i] = -L/2 + (L * (double)i) / (double)(nx - 1);
    for (int j = 0; j < ny; ++j) y[j] = -L/2 + (L * (double)j) / (double)(ny - 1);

    double dx = x[1] - x[0];
    double dy = y[1] - y[0];

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            X(i,j) = x[i];
            Y(i,j) = y[j];
        }
    }

    // RT initial condition on interior arrays
    Grid2D<double> rho0(nx, ny), u0(nx, ny), v0(nx, ny), p0(nx, ny);

    double Lx = x.back() - x.front();
    rayleigh_taylor_ic(rho0, u0, v0, p0, X, Y,
                       2.0, 1.0, 2.5, 1.0, 0.0, 0.02, 1e-2, 2, Lx);

    // Conserved U with ghosts: U[comp] is Nx x Ny
    std::array<Grid2D<double>,4> U = {
        Grid2D<double>(Nx, Ny),
        Grid2D<double>(Nx, Ny),
        Grid2D<double>(Nx, Ny),
        Grid2D<double>(Nx, Ny)
    };

    // Fill interior
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            double rho = rho0(i,j);
            double u   = u0(i,j);
            double v   = v0(i,j);
            double p   = p0(i,j);

            double e_therm = p / ((gamma_g - 1.0) * rho);
            double e_tot   = e_therm + 0.5 * (u*u + v*v);

            int I = i + ng;
            int J = j + ng;

            U[0](I,J) = rho;
            U[1](I,J) = rho * u;
            U[2](I,J) = rho * v;
            U[3](I,J) = rho * e_tot;
        }
    }

    // Tracer on interior but stored with ghosts for convenience
    Grid2D<double> T(Nx, Ny);
    for (int i = 0; i < Nx; ++i) for (int j = 0; j < Ny; ++j) T(i,j) = 0.0;

    // Initialize tracer: top half = 1.0
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int I = i + ng;
            int J = j + ng;
            if (Y(i,j) > 0.0) T(I,J) = 1.0;
        }
    }

    int step = 0;
    int plot_every = 100;

    // Temporary reconstructed states and flux arrays
    std::array<Grid2D<double>,4> ULx = { Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny) };
    std::array<Grid2D<double>,4> URx = { Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny) };
    std::array<Grid2D<double>,4> ULy = { Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny) };
    std::array<Grid2D<double>,4> URy = { Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny) };

    std::array<Grid2D<double>,4> Fx = { Grid2D<double>(Nx+1,Ny), Grid2D<double>(Nx+1,Ny), Grid2D<double>(Nx+1,Ny), Grid2D<double>(Nx+1,Ny) };
    std::array<Grid2D<double>,4> Fy = { Grid2D<double>(Nx,Ny+1), Grid2D<double>(Nx,Ny+1), Grid2D<double>(Nx,Ny+1), Grid2D<double>(Nx,Ny+1) };

    std::array<Grid2D<double>,4> U_new = { Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny), Grid2D<double>(Nx,Ny) };

    double g = 1.0;

    while (t < t_max) {
        apply_rt_bc(U);

        double dt = timestep(U, ng, dx, dy);
        if (t + dt > t_max) dt = t_max - t;

        // reconstruct_x: ULx, URx
        for (int c = 0; c < 4; ++c) {
            // start from copy
            ULx[c].data = U[c].data;
            URx[c].data = U[c].data;

            for (int i = 1; i < Nx-1; ++i) {
                for (int j = 0; j < Ny; ++j) {
                    double dL = U[c](i,j) - U[c](i-1,j);
                    double dR = U[c](i+1,j) - U[c](i,j);
                    double slope = mc_slope(dL, dR);

                    ULx[c](i,j) = U[c](i,j) - 0.5 * slope;
                    URx[c](i,j) = U[c](i,j) + 0.5 * slope;
                }
            }
        }

        // reconstruct_y: ULy, URy
        for (int c = 0; c < 4; ++c) {
            ULy[c].data = U[c].data;
            URy[c].data = U[c].data;

            for (int i = 0; i < Nx; ++i) {
                for (int j = 1; j < Ny-1; ++j) {
                    double dL = U[c](i,j) - U[c](i,j-1);
                    double dR = U[c](i,j+1) - U[c](i,j);
                    double slope = mc_slope(dL, dR);

                    ULy[c](i,j) = U[c](i,j) - 0.5 * slope;
                    URy[c](i,j) = U[c](i,j) + 0.5 * slope;
                }
            }
        }

        // Compute fluxes
        for (int c = 0; c < 4; ++c) {
            std::fill(Fx[c].data.begin(), Fx[c].data.end(), 0.0);
            std::fill(Fy[c].data.begin(), Fy[c].data.end(), 0.0);
        }

        // X fluxes at i+1/2 faces
        for (int i = 1; i < Nx; ++i) {
            for (int j = 1; j < Ny-1; ++j) {
                std::array<double,4> UL_face = { URx[0](i-1,j), URx[1](i-1,j), URx[2](i-1,j), URx[3](i-1,j) };
                std::array<double,4> UR_face = { ULx[0](i,j),   ULx[1](i,j),   ULx[2](i,j),   ULx[3](i,j)   };
                std::array<double,4> F = HLLC_x(UL_face, UR_face);
                for (int c = 0; c < 4; ++c) Fx[c](i,j) = F[c];
            }
        }

        // Y fluxes at j+1/2 faces
        for (int i = 1; i < Nx-1; ++i) {
            for (int j = 1; j < Ny; ++j) {
                std::array<double,4> UL_face = { URy[0](i,j-1), URy[1](i,j-1), URy[2](i,j-1), URy[3](i,j-1) };
                std::array<double,4> UR_face = { ULy[0](i,j),   ULy[1](i,j),   ULy[2](i,j),   ULy[3](i,j)   };
                std::array<double,4> F = HLLC_y(UL_face, UR_face);
                for (int c = 0; c < 4; ++c) Fy[c](i,j) = F[c];
            }
        }

        // Update
        for (int c = 0; c < 4; ++c) U_new[c].data = U[c].data;

        for (int i = 1; i < Nx-1; ++i) {
            for (int j = 1; j < Ny-1; ++j) {
                for (int c = 0; c < 4; ++c) {
                    U_new[c](i,j) = U[c](i,j)
                        - dt / dx * (Fx[c](i+1,j) - Fx[c](i,j))
                        - dt / dy * (Fy[c](i,j+1) - Fy[c](i,j));
                }
            }
        }

        add_gravity(U_new, ng, dt, g);

        U = U_new;
        t += dt;
        step += 1;

        // Primitive fields for tracer advection (on full U grid for simplicity)
        Grid2D<double> ugrid(Nx,Ny), vgrid(Nx,Ny);
        for (int i = 0; i < Nx; ++i) {
            for (int j = 0; j < Ny; ++j) {
                double rho = U[0](i,j);
                ugrid(i,j) = U[1](i,j) / rho;
                vgrid(i,j) = U[2](i,j) / rho;
            }
        }

        advect_texture(T, ugrid, vgrid, ng, dt, dx, dy);

        if (step % plot_every == 0 || t >= t_max) {
            // Replace with real output. Here print a compact diagnostic.
            save_primitives_hdf5(U, "output_step_" + std::to_string(step) + ".h5", ng);
            double rmin = 1e300, rmax = -1e300;
            for (int i = ng; i < Nx-ng; ++i) {
                for (int j = ng; j < Ny-ng; ++j) {
                    rmin = std::min(rmin, U[0](i,j));
                    rmax = std::max(rmax, U[0](i,j));
                }
            }
            std::cout << "step=" << step << " t=" << t << " rho[min,max]=[" << rmin << "," << rmax << "]\n";
        }
    }

    return 0;
}
