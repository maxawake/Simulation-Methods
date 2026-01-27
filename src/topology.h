#pragma once
#include <mpi.h>
#include <cmath>
#include <algorithm>
#include "parameters.h"
#include "serialization.h"

// Choose px, py such that px * py = nprocs and subdomains are as square as possible
// Strategy: minimize aspect ratio |px/py - 1|
void choose_processor_grid(int nprocs, int &px, int &py)
{
    px = 1;
    py = nprocs;
    
    double best_ratio = (double)nprocs;
    
    for (int p = 1; p * p <= nprocs; ++p)
    {
        if (nprocs % p == 0)
        {
            int q = nprocs / p;
            double ratio = std::max((double)p / q, (double)q / p);
            
            if (ratio < best_ratio)
            {
                best_ratio = ratio;
                px = p;
                py = q;
            }
        }
    }
}

// Initialize 2D Cartesian MPI topology
void initialize_cartesian_topology(Parameters &params, int nx_global, int ny_global)
{
    // Choose processor grid dimensions
    choose_processor_grid(params.nprocs, params.px, params.py);
    
    // Create Cartesian communicator
    int dims[2] = {params.py, params.px};  // [y, x] ordering for row-major
    int periods[2] = {0, 0};  // non-periodic
    int reorder = 1;  // allow reordering for better topology
    
    mpi_check(MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &params.cart_comm),
              "MPI_Cart_create");
    
    // Get this rank's coordinates in the Cartesian grid
    mpi_check(MPI_Comm_rank(params.cart_comm, &params.rank),
              "MPI_Comm_rank");
    
    int coords[2];
    mpi_check(MPI_Cart_coords(params.cart_comm, params.rank, 2, coords),
              "MPI_Cart_coords");
    
    params.rank_y = coords[0];
    params.rank_x = coords[1];
    
    // Get neighbors
    mpi_check(MPI_Cart_shift(params.cart_comm, 1, 1, &params.neighbor_left, &params.neighbor_right),
              "MPI_Cart_shift(x)");
    mpi_check(MPI_Cart_shift(params.cart_comm, 0, 1, &params.neighbor_down, &params.neighbor_up),
              "MPI_Cart_shift(y)");
    
    // Decompose global interior domain
    int nx_interior = nx_global - 2 * params.nghost;
    int ny_interior = ny_global - 2 * params.nghost;
    
    // X decomposition
    params.nx_local = nx_interior / params.px;
    int remainder_x = nx_interior % params.px;
    if (params.rank_x < remainder_x)
        params.nx_local++;
    
    params.i_start = params.nghost;
    for (int r = 0; r < params.rank_x; ++r)
    {
        int nx_r = nx_interior / params.px;
        if (r < remainder_x)
            nx_r++;
        params.i_start += nx_r;
    }
    params.i_end = params.i_start + params.nx_local;
    
    // Y decomposition
    params.ny_local = ny_interior / params.py;
    int remainder_y = ny_interior % params.py;
    if (params.rank_y < remainder_y)
        params.ny_local++;
    
    params.j_start = params.nghost;
    for (int r = 0; r < params.rank_y; ++r)
    {
        int ny_r = ny_interior / params.py;
        if (r < remainder_y)
            ny_r++;
        params.j_start += ny_r;
    }
    params.j_end = params.j_start + params.ny_local;
    
    // Local grid sizes including ghosts
    params.nx = params.nx_local + 2 * params.nghost;
    params.ny = params.ny_local + 2 * params.nghost;
    
    // Print topology info
    if (params.rank == 0)
    {
        std::printf("MPI 2D Cartesian Topology:\n");
        std::printf("  Total processes: %d\n", params.nprocs);
        std::printf("  Processor grid: %d x %d (px x py)\n", params.px, params.py);
        std::printf("  Global interior: %d x %d\n", nx_interior, ny_interior);
        std::printf("  Ghost layers: %d\n", params.nghost);
    }
    
    MPI_Barrier(params.cart_comm);
    
    std::printf("Rank %d: coords=(%d,%d), local_interior=(%d,%d), local_grid=(%d,%d), i_start=%d, j_start=%d\n",
                params.rank, params.rank_x, params.rank_y,
                params.nx_local, params.ny_local,
                params.nx, params.ny,
                params.i_start, params.j_start);
    
    MPI_Barrier(params.cart_comm);
}
