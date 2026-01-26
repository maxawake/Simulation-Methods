#pragma once
#include <mpi.h>
#include <vector>
#include "grid.h"
#include "parameters.h"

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