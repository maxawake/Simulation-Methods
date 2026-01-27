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
    // Exchange MPI halos first (interior rank boundaries)
    // -------------------------------------------------
    exchange_halo(U, p);

    // -------------------------------------------------
    // X boundaries (LEFT: apply only if at global left edge)
    // -------------------------------------------------
    if (p.rank_x == 0)
    {
        for (int j = 0; j < ny; ++j)
            for (int g = 0; g < ng; ++g)
            {
                int il = g;
                int il_src = 2 * ng - 1 - g;  // reflection source
                int il_src_trans = ng;         // transmissive source

                if (bc.left == BC_PERIODIC)
                {
                    // For periodic, we'd need the rightmost interior from the rightmost rank
                    // This requires additional MPI communication, so not implemented here
                    // For now, treat as transmissive
                    for (int c = 0; c < 4; ++c)
                        U[c](il, j) = U[c](il_src_trans, j);
                }
                else if (bc.left == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](il, j) = U[c](il_src_trans, j);

                else if (bc.left == BC_REFLECTING)
                {
                    U[0](il, j) = U[0](il_src, j);
                    U[1](il, j) = -U[1](il_src, j);  // reflect u
                    U[2](il, j) = U[2](il_src, j);
                    U[3](il, j) = U[3](il_src, j);
                }
            }
    }

    // -------------------------------------------------
    // X boundaries (RIGHT: apply only if at global right edge)
    // -------------------------------------------------
    if (p.rank_x == p.px - 1)
    {
        for (int j = 0; j < ny; ++j)
            for (int g = 0; g < ng; ++g)
            {
                int ir = nx - 1 - g;
                int ir_src = nx - 1 - (2 * ng - 1 - g);  // reflection source
                int ir_src_trans = nx - ng - 1;           // transmissive source

                if (bc.right == BC_PERIODIC)
                {
                    // For periodic, need leftmost interior from leftmost rank
                    // Not implemented, treat as transmissive
                    for (int c = 0; c < 4; ++c)
                        U[c](ir, j) = U[c](ir_src_trans, j);
                }
                else if (bc.right == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](ir, j) = U[c](ir_src_trans, j);

                else if (bc.right == BC_REFLECTING)
                {
                    U[0](ir, j) = U[0](ir_src, j);
                    U[1](ir, j) = -U[1](ir_src, j);  // reflect u
                    U[2](ir, j) = U[2](ir_src, j);
                    U[3](ir, j) = U[3](ir_src, j);
                }
            }
    }

    // -------------------------------------------------
    // Y boundaries (BOTTOM: apply only if at global bottom edge)
    // -------------------------------------------------
    if (p.rank_y == 0)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jb = g;
                int jb_src = 2 * ng - 1 - g;  // reflection source
                int jb_src_trans = ng;         // transmissive source

                if (bc.bottom == BC_PERIODIC)
                {
                    // For periodic, need topmost interior from topmost rank
                    // Not implemented, treat as transmissive
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jb) = U[c](i, jb_src_trans);
                }
                else if (bc.bottom == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jb) = U[c](i, jb_src_trans);

                else if (bc.bottom == BC_REFLECTING)
                {
                    U[0](i, jb) = U[0](i, jb_src);
                    U[1](i, jb) = U[1](i, jb_src);
                    U[2](i, jb) = -U[2](i, jb_src);  // reflect v
                    U[3](i, jb) = U[3](i, jb_src);
                }
            }
    }

    // -------------------------------------------------
    // Y boundaries (TOP: apply only if at global top edge)
    // -------------------------------------------------
    if (p.rank_y == p.py - 1)
    {
        for (int i = 0; i < nx; ++i)
            for (int g = 0; g < ng; ++g)
            {
                int jt = ny - 1 - g;
                int jt_src = ny - 1 - (2 * ng - 1 - g);  // reflection source
                int jt_src_trans = ny - ng - 1;           // transmissive source

                if (bc.top == BC_PERIODIC)
                {
                    // For periodic, need bottommost interior from bottommost rank
                    // Not implemented, treat as transmissive
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jt) = U[c](i, jt_src_trans);
                }
                else if (bc.top == BC_TRANSMISSIVE)
                    for (int c = 0; c < 4; ++c)
                        U[c](i, jt) = U[c](i, jt_src_trans);

                else if (bc.top == BC_REFLECTING)
                {
                    U[0](i, jt) = U[0](i, jt_src);
                    U[1](i, jt) = U[1](i, jt_src);
                    U[2](i, jt) = -U[2](i, jt_src);  // reflect v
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

    // Exchange MPI halos first
    exchange_halo(U, p);

    // Periodic in x: apply only at global x boundaries
    if (p.rank_x == 0)
    {
        // Left boundary: for true periodic, need data from rightmost rank
        // Simplified: use transmissive as placeholder
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < ny; ++j)
                for (int g = 0; g < ng; ++g)
                    U[c](g, j) = U[c](ng, j);
    }

    if (p.rank_x == p.px - 1)
    {
        // Right boundary: for true periodic, need data from leftmost rank
        // Simplified: use transmissive as placeholder
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < ny; ++j)
                for (int g = 0; g < ng; ++g)
                    U[c](nx - ng + g, j) = U[c](nx - ng - 1, j);
    }

    // Bottom reflecting wall only on rank_y = 0 (ng layers)
    if (p.rank_y == 0)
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

    // Top reflecting wall only on last rank in y (ng layers)
    if (p.rank_y == p.py - 1)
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
