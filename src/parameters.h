#pragma once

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

    // MPI parameters
    int rank;
    int nprocs;
    int ny_local; // local interior size in y (excluding ghost cells)
    int j_start;  // global j index of first interior cell
    int j_end;    // global j index of last interior cell (exclusive)
};
