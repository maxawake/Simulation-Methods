#pragma once
#include "grid.h"
#include "parameters.h"
#include "communication.h"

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

void apply_bc(Conservative &U, const Parameters &p, BCConfig bc)
{
    const int nx = p.nx;
    const int ny = p.ny;
    const int ng = p.nghost;

    // -------------------------------------------------
    // X boundaries (apply on all ranks)
    // -------------------------------------------------
    for (int j = 0; j < ny; ++j)
        for (int g = 0; g < ng; ++g)
        {
            int il = g;
            int ir = nx - 1 - g;
            int il_src = ng + g;
            int ir_src = nx - 2 * ng + g;

            // LEFT
            if (bc.left == BC_PERIODIC)
                for (int c = 0; c < 4; ++c)
                    U[c](il, j) = U[c](ir_src, j);

            else if (bc.left == BC_TRANSMISSIVE)
                for (int c = 0; c < 4; ++c)
                    U[c](il, j) = U[c](il_src, j);

            else if (bc.left == BC_REFLECTING)
            {
                U[0](il, j) = U[0](il_src, j);
                U[1](il, j) = -U[1](il_src, j);
                U[2](il, j) = U[2](il_src, j);
                U[3](il, j) = U[3](il_src, j);
            }

            // RIGHT
            if (bc.right == BC_PERIODIC)
                for (int c = 0; c < 4; ++c)
                    U[c](ir, j) = U[c](il_src, j);

            else if (bc.right == BC_TRANSMISSIVE)
                for (int c = 0; c < 4; ++c)
                    U[c](ir, j) = U[c](ir_src, j);

            else if (bc.right == BC_REFLECTING)
            {
                U[0](ir, j) = U[0](ir_src, j);
                U[1](ir, j) = -U[1](ir_src, j);
                U[2](ir, j) = U[2](ir_src, j);
                U[3](ir, j) = U[3](ir_src, j);
            }
        }

    // -------------------------------------------------
    // Exchange halos before Y boundaries
    // -------------------------------------------------
    exchange_halo(U, p);

    // -------------------------------------------------
    // BOTTOM boundary (rank 0 only if MPI)
    // -------------------------------------------------
    if (p.rank == 0)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jb = g;
                int jb_src = 2 * ng - 1 - g;

                if (bc.bottom == BC_PERIODIC)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jb) = U[c](i, ny - 2 * ng + g);

                else if (bc.bottom == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jb) = U[c](i, jb_src);

                else if (bc.bottom == BC_REFLECTING)
                {
                    U[0](i, jb) = U[0](i, jb_src);
                    U[1](i, jb) = U[1](i, jb_src);
                    U[2](i, jb) = -U[2](i, jb_src);
                    U[3](i, jb) = U[3](i, jb_src);
                }
            }
    }

    // -------------------------------------------------
    // TOP boundary (last rank only if MPI)
    // -------------------------------------------------
    if (p.rank == p.nprocs - 1)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jt = ny - 1 - g;
                int jt_src = ny - 1 - (2 * ng - 1 - g);

                if (bc.top == BC_PERIODIC)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jt) = U[c](i, ng + g);

                else if (bc.top == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jt) = U[c](i, jt_src);

                else if (bc.top == BC_REFLECTING)
                {
                    U[0](i, jt) = U[0](i, jt_src);
                    U[1](i, jt) = U[1](i, jt_src);
                    U[2](i, jt) = -U[2](i, jt_src);
                    U[3](i, jt) = U[3](i, jt_src);
                }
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

