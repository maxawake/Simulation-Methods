#include <vector>
#include <cstdio>
#include <hdf5.h>
#include <string>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>
#include <array>
#include <sstream>
#include <iomanip>
#include <mpi.h>

#include "grid.h"
#include "serialization.h"
#include "parameters.h"
#include "fluid.h"
#include "init.h"
#include "boundaries.h"
#include "solver.h"
#include "timestep.h"
#include "simulation.h"


int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    Parameters params;
    MPI_Comm_rank(MPI_COMM_WORLD, &params.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &params.nprocs);

    params.Length = 1.0;
    params.gamma = 1.4;
    params.nghost = 3;
    params.CFL = 0.2;
    params.dt = 0.0001;
    params.gy = -1.0;

    // Global domain size including ghost layers
    int nx_global = 1024 + 2 * params.nghost;
    int ny_global = 1024 + 2 * params.nghost;

    // Decomposition in y for interior only
    int ny_interior_global = ny_global - 2 * params.nghost;

    params.ny_local = ny_interior_global / params.nprocs;
    int remainder = ny_interior_global % params.nprocs;
    if (params.rank < remainder)
        params.ny_local++;

    // Global starting index of first interior cell for this rank
    params.j_start = params.nghost;
    for (int r = 0; r < params.rank; r++)
    {
        int ny_r = ny_interior_global / params.nprocs;
        if (r < remainder)
            ny_r++;
        params.j_start += ny_r;
    }
    params.j_end = params.j_start + params.ny_local;

    // Local grid sizes including ghosts
    params.nx = nx_global;
    params.ny = params.ny_local + 2 * params.nghost;

    params.dx = params.Length / (nx_global - 2 * params.nghost);
    params.dy = params.Length / (ny_interior_global);

    if (params.rank == 0)
    {
        std::printf("MPI Configuration:\n");
        std::printf("  Number of processes: %d\n", params.nprocs);
        std::printf("  Global interior grid: %d x %d\n", nx_global - 2 * params.nghost, ny_interior_global);
    }
    std::printf("Rank %d: local interior ny=%d, local grid=%d x %d, j_start=%d\n",
                params.rank, params.ny_local, params.nx, params.ny, params.j_start);

    Conservative U = initialize_riemann_2d(params);
    //Conservative U = initialize_sedov_taylor(params);
    // Conservative U = initialize_rayleigh_taylor(params);

    BCConfig bc;
    bc.left = BC_TRANSMISSIVE;
    bc.right = BC_TRANSMISSIVE;
    bc.bottom = BC_TRANSMISSIVE;
    bc.top = BC_TRANSMISSIVE;

    apply_bc(U, params, bc);

    // Save initial condition (gather on root)
    {
        Primitive Q = get_primitive(U, params);
        save_fluid_hdf5_parallel(Q, "initial.h5", params);
    }

    params.t_end = 1.0;
    params.t_every = 0.01;

    run_simulation(U, params, bc);

    MPI_Finalize();
    return 0;
}
