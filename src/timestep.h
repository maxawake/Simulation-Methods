#pragma once
#include <algorithm>
#include "grid.h"
#include "parameters.h"
#include <cmath>
#include <mpi.h>

double timestep(const Primitive &Q, const Parameters &p)
{
    double inv_dt_max = 0.0;

    // Local interior: i = nghost .. nghost+nx_local-1, j = nghost .. nghost+ny_local-1
    const int i0 = p.nghost;
    const int i1 = p.nghost + p.nx_local; // exclusive
    const int j0 = p.nghost;
    const int j1 = p.nghost + p.ny_local; // exclusive
    
    for (int j = j0; j < j1; ++j)
        for (int i = i0; i < i1; ++i)
        {
            double u = Q[1](i, j);
            double v = Q[2](i, j);
            double c = std::sqrt(p.gamma * Q[3](i, j) / Q[0](i, j));
            double local = (std::abs(u) + c) / p.dx + (std::abs(v) + c) / p.dy;
            inv_dt_max = std::max(inv_dt_max, local);
        }

    double inv_dt_max_global = 0.0;
    mpi_check(MPI_Allreduce(&inv_dt_max, &inv_dt_max_global, 1, MPI_DOUBLE, MPI_MAX, p.cart_comm),
              "MPI_Allreduce(inv_dt_max)");

    double dt = p.CFL / inv_dt_max_global;
    dt = std::min(dt, 0.1);
    dt = std::max(dt, 1e-10);
    return dt;
}