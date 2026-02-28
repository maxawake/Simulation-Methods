#pragma once
#include "grid.h"
#include "parameters.h"
#include "fluid.h"
#include "reconstruction.h"
#include "riemann.h"
#include "timestep.h"

void add_gravity(Conservative &U, double dt, double gy, const Parameters &params)
{
    const int ng = params.nghost;
    const int i0 = ng;
    const int i1 = ng + params.nx_local;
    const int j0 = ng;
    const int j1 = ng + params.ny_local;
    
    for (int j = j0; j < j1; ++j)
        for (int i = i0; i < i1; ++i)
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

    const double rho_floor = 1e-10;
    const double p_floor   = 1e-10;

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
            // Clamp density and pressure to avoid NaN in Riemann solver
            QL[0] = std::max(QL[0], rho_floor);
            QR[0] = std::max(QR[0], rho_floor);
            QL[3] = std::max(QL[3], p_floor);
            QR[3] = std::max(QR[3], p_floor);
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
            // Clamp density and pressure to avoid NaN in Riemann solver
            QL[0] = std::max(QL[0], rho_floor);
            QR[0] = std::max(QR[0], rho_floor);
            QL[3] = std::max(QL[3], p_floor);
            QR[3] = std::max(QR[3], p_floor);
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

void advance_rk3(Conservative &U, Parameters &params, BCConfig bc)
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
    //add_gravity(U1, dt, params.gy, params);
    apply_bc(U1, params, bc);

    // Stage 2: U2 = 3/4 U0 + 1/4 (U1 + dt L(U1))
    compute_rhs_flux(U1, params, rhs);
    tmp = U1;
    axpy(tmp, rhs, dt, params);
    //add_gravity(tmp, dt, params.gy, params);
    lincomb(U2, U0, 0.75, tmp, 0.25, params);
    apply_bc(U2, params, bc);

    // Stage 3: U = 1/3 U0 + 2/3 (U2 + dt L(U2))
    compute_rhs_flux(U2, params, rhs);
    tmp = U2;
    axpy(tmp, rhs, dt, params);
    //add_gravity(tmp, dt, params.gy, params);
    lincomb(U, U0, 1.0 / 3.0, tmp, 2.0 / 3.0, params);
    apply_bc(U, params, bc);
}

// Keep original name used by your loop style if desired
void step(Conservative &U, Parameters &params, BCConfig bc)
{
    advance_rk3(U, params, bc);
}