#pragma once

#include <array>
#include <cmath>
#include "grid.h"
#include "parameters.h"

Primitive get_primitive(const Conservative &U, Parameters &params)
{
    Primitive Q = make_primitive(params.nx, params.ny);
    for (int j = 0; j < params.ny; ++j)
    {
        for (int i = 0; i < params.nx; ++i)
        {
            double rho = std::max(U[0](i, j), 1e-12);
            double u = U[1](i, j) / rho;
            double v = U[2](i, j) / rho;
            double e_tot = U[3](i, j) / rho;
            double e_therm = e_tot - 0.5 * (u * u + v * v);
            double p = (params.gamma - 1.0) * rho * std::max(e_therm, 1e-12);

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
    double rho = std::max(U[0], 1e-12);
    double u = U[1] / rho;
    double v = U[2] / rho;
    double e_tot = U[3] / rho;
    double e_therm = e_tot - 0.5 * (u * u + v * v);
    double p = (params.gamma - 1.0) * rho * std::max(e_therm, 1e-12);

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
