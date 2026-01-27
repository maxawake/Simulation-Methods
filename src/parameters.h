#pragma once
#include <mpi.h>

struct Parameters
{
    double gamma;
    int nx;
    int ny;
    int nghost;
    double dx;
    double dy;
    double dt;
    double CFL;
    double gy;
    double Length;

    double t_end;
    double t_every;

    // MPI 2D Cartesian topology
    MPI_Comm cart_comm;
    int rank;
    int nprocs;
    
    // Cartesian grid dimensions (px * py = nprocs)
    int px;  // number of processes in x direction
    int py;  // number of processes in y direction
    
    // This rank's position in the Cartesian grid
    int rank_x;
    int rank_y;
    
    // Neighbors in the Cartesian grid (MPI_PROC_NULL if boundary)
    int neighbor_left;
    int neighbor_right;
    int neighbor_down;
    int neighbor_up;
    
    // Local interior extents (excluding ghost cells)
    int nx_local;  // local interior size in x
    int ny_local;  // local interior size in y
    
    // Global starting indices for this rank's interior cells
    int i_start;  // global i index of first interior cell
    int i_end;    // global i index of last interior cell (exclusive)
    int j_start;  // global j index of first interior cell
    int j_end;    // global j index of last interior cell (exclusive)
};
