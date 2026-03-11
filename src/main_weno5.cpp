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
#include "topology.h"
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
    
    // Get basic MPI info first
    int rank_world, nprocs_world;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_world);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs_world);
    params.nprocs = nprocs_world;

    // Physical and numerical parameters
    params.Length = 1.0;
    params.gamma = 1.4;
    params.nghost = 3;
    params.CFL = 0.01;
    params.dt = 0.0001;
    params.gy = -1.0;

    // Global domain size (interior cells only, will add ghosts later)
    int nx_global_interior = 128;
    int ny_global_interior = 128;
    
    int nx_global = nx_global_interior + 2 * params.nghost;
    int ny_global = ny_global_interior + 2 * params.nghost;

    // Set grid spacing based on global interior dimensions
    params.dx = params.Length / nx_global_interior;
    params.dy = params.Length / ny_global_interior;

    // Initialize 2D Cartesian topology and compute local extents
    initialize_cartesian_topology(params, nx_global, ny_global);

    // Initialize the problem
    Conservative U = initialize_riemann_2d(params);
    //Conservative U = initialize_sedov_taylor(params);
    //Conservative U = initialize_anisotropic_sedov_taylor(params);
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
    params.t_every = 0.001;

    run_simulation(U, params, bc);

    MPI_Finalize();
    return 0;
}
