#pragma once
#include "grid.h"
#include "parameters.h"
#include "communication.h"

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

