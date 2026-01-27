
#pragma once
#include <iomanip>
#include <sstream>
#include "grid.h"
#include "parameters.h"
#include "fluid.h"
#include "serialization.h"
#include "boundaries.h"
#include "solver.h"
#include "timestep.h"

void run_simulation(Conservative &U, Parameters &params, BCConfig bc)
{
    double time = 0.0;
    double t_end = params.t_end;
    double t_every = params.t_every;
    double t_save = t_every;

    int plotStep = 0;

    printf("--- Starting simulation ---\n");
    while (time < t_end)
    {
        apply_bc(U, params, bc);

        if (params.rank == 0)
            std::printf("Time: %.6f\n", time);

        advance_rk3(U, params, bc);
        time += params.dt;

        if (time > t_save)
        {
            plotStep++;
            Primitive Q = get_primitive(U, params);

            std::ostringstream name;
            name << "frame_" << std::setw(4) << std::setfill('0') << plotStep << ".h5";

            save_fluid_hdf5_parallel(Q, name.str(), params);
            t_save += t_every;
        }
    }
    printf("--- Simulation complete ---\n");
}