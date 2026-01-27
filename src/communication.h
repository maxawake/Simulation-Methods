#pragma once
#include <mpi.h>
#include <vector>
#include "grid.h"
#include "parameters.h"

// Exchange halos in both x and y directions for arbitrary nghost
// This version supports WENO5 (nghost >= 3) and maintains strict conservation
void exchange_halo(Conservative &U, const Parameters &p)
{
    const int nx = p.nx;
    const int ny = p.ny;
    const int ng = p.nghost;
    
    MPI_Status status;
    
    // ========================================================================
    // X-direction halo exchange (left/right neighbors)
    // ========================================================================
    
    // Buffer size: nghost columns * ny rows * 4 components
    std::vector<double> send_buf_x((size_t)ng * (size_t)ny * 4);
    std::vector<double> recv_buf_x((size_t)ng * (size_t)ny * 4);
    
    // Exchange with left neighbor
    // Send: leftmost ng interior columns (i = ng..ng+ng-1)
    // Recv: into left ghost columns (i = 0..ng-1)
    if (p.neighbor_left != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int isend = ng + g;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < ny; ++j)
                    send_buf_x[(size_t)g * (size_t)ny * 4 + (size_t)c * (size_t)ny + (size_t)j] = U[c](isend, j);
        }
        
        mpi_check(MPI_Sendrecv(send_buf_x.data(), (int)send_buf_x.size(), MPI_DOUBLE, p.neighbor_left, 0,
                               recv_buf_x.data(), (int)recv_buf_x.size(), MPI_DOUBLE, p.neighbor_left, 1,
                               p.cart_comm, &status),
                  "MPI_Sendrecv(left)");
        
        for (int g = 0; g < ng; ++g)
        {
            int irecv = g;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < ny; ++j)
                    U[c](irecv, j) = recv_buf_x[(size_t)g * (size_t)ny * 4 + (size_t)c * (size_t)ny + (size_t)j];
        }
    }
    
    // Exchange with right neighbor
    // Send: rightmost ng interior columns (i = nx-2*ng..nx-ng-1)
    // Recv: into right ghost columns (i = nx-ng..nx-1)
    if (p.neighbor_right != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int isend = nx - 2 * ng + g;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < ny; ++j)
                    send_buf_x[(size_t)g * (size_t)ny * 4 + (size_t)c * (size_t)ny + (size_t)j] = U[c](isend, j);
        }
        
        mpi_check(MPI_Sendrecv(send_buf_x.data(), (int)send_buf_x.size(), MPI_DOUBLE, p.neighbor_right, 1,
                               recv_buf_x.data(), (int)recv_buf_x.size(), MPI_DOUBLE, p.neighbor_right, 0,
                               p.cart_comm, &status),
                  "MPI_Sendrecv(right)");
        
        for (int g = 0; g < ng; ++g)
        {
            int irecv = nx - ng + g;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < ny; ++j)
                    U[c](irecv, j) = recv_buf_x[(size_t)g * (size_t)ny * 4 + (size_t)c * (size_t)ny + (size_t)j];
        }
    }
    
    // ========================================================================
    // Y-direction halo exchange (down/up neighbors)
    // ========================================================================
    
    // Buffer size: nx columns * nghost rows * 4 components
    std::vector<double> send_buf_y((size_t)nx * (size_t)ng * 4);
    std::vector<double> recv_buf_y((size_t)nx * (size_t)ng * 4);
    
    // Exchange with down neighbor (lower y)
    // Send: bottommost ng interior rows (j = ng..ng+ng-1)
    // Recv: into bottom ghost rows (j = 0..ng-1)
    if (p.neighbor_down != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int jsend = ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    send_buf_y[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i] = U[c](i, jsend);
        }
        
        mpi_check(MPI_Sendrecv(send_buf_y.data(), (int)send_buf_y.size(), MPI_DOUBLE, p.neighbor_down, 2,
                               recv_buf_y.data(), (int)recv_buf_y.size(), MPI_DOUBLE, p.neighbor_down, 3,
                               p.cart_comm, &status),
                  "MPI_Sendrecv(down)");
        
        for (int g = 0; g < ng; ++g)
        {
            int jrecv = g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    U[c](i, jrecv) = recv_buf_y[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i];
        }
    }
    
    // Exchange with up neighbor (upper y)
    // Send: topmost ng interior rows (j = ny-2*ng..ny-ng-1)
    // Recv: into top ghost rows (j = ny-ng..ny-1)
    if (p.neighbor_up != MPI_PROC_NULL)
    {
        for (int g = 0; g < ng; ++g)
        {
            int jsend = ny - 2 * ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    send_buf_y[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i] = U[c](i, jsend);
        }
        
        mpi_check(MPI_Sendrecv(send_buf_y.data(), (int)send_buf_y.size(), MPI_DOUBLE, p.neighbor_up, 3,
                               recv_buf_y.data(), (int)recv_buf_y.size(), MPI_DOUBLE, p.neighbor_up, 2,
                               p.cart_comm, &status),
                  "MPI_Sendrecv(up)");
        
        for (int g = 0; g < ng; ++g)
        {
            int jrecv = ny - ng + g;
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < nx; ++i)
                    U[c](i, jrecv) = recv_buf_y[(size_t)g * (size_t)nx * 4 + (size_t)c * (size_t)nx + (size_t)i];
        }
    }
}
