#pragma once
#include <array>
#include <vector>
#include <hdf5.h>
#include <string>
#include <stdexcept>
#include "grid.h"
#include "parameters.h"

void save_fluid_hdf5(const Primitive &U, const std::string &filename)
{
    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = {(hsize_t)U[0].ny, (hsize_t)U[0].nx};
    hid_t space = H5Screate_simple(2, dims, NULL);

    auto write_field = [&](const char *name, const Grid2D<double> &G)
    {
        hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, G.data.data());

        H5Dclose(dset);
    };

    write_field("rho", U[0]);
    write_field("u", U[1]);
    write_field("v", U[2]);
    write_field("p", U[3]);

    H5Sclose(space);
    H5Fclose(file);
}

void load_fluid_hdf5(Primitive &U, const std::string &filename)
{
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);

    auto read_field = [&](const char *name, Grid2D<double> &G)
    {
        hid_t dset = H5Dopen(file, name, H5P_DEFAULT);

        hid_t space = H5Dget_space(dset);
        hsize_t dims[2];
        H5Sget_simple_extent_dims(space, dims, NULL);

        if ((int)dims[1] != G.nx || (int)dims[0] != G.ny)
        {
            H5Dclose(dset);
            H5Sclose(space);
            H5Fclose(file);
            throw std::runtime_error("HDF5 grid size mismatch in dataset: " + std::string(name));
        }

        H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                H5P_DEFAULT, G.data.data());

        H5Sclose(space);
        H5Dclose(dset);
    };

    read_field("rho", U[0]);
    read_field("u", U[1]);
    read_field("v", U[2]);
    read_field("p", U[3]);

    H5Fclose(file);
}


static inline void mpi_check(int err, const char *where)
{
    if (err != MPI_SUCCESS)
    {
        char es[MPI_MAX_ERROR_STRING];
        int n = 0;
        MPI_Error_string(err, es, &n);
        throw std::runtime_error(std::string("MPI error at ") + where + ": " + std::string(es, es + n));
    }
}

void save_fluid_hdf5_parallel(const Primitive &U, const std::string &filename, const Parameters &params)
{
    const int nx_interior = params.nx - 2 * params.nghost;
    const int ny_local = params.ny_local;

    // Gather ny_local from all ranks on root
    std::vector<int> ny_locals;
    if (params.rank == 0)
        ny_locals.resize(params.nprocs);

    mpi_check(MPI_Gather(&ny_local, 1, MPI_INT,
                         (params.rank == 0 ? ny_locals.data() : nullptr), 1, MPI_INT,
                         0, MPI_COMM_WORLD),
              "MPI_Gather(ny_local)");

    // Root computes recvcounts, displacements, and global interior height
    std::vector<int> recvcounts, displs;
    int ny_global_interior = 0;

    if (params.rank == 0)
    {
        recvcounts.resize(params.nprocs);
        displs.resize(params.nprocs);

        displs[0] = 0;
        for (int r = 0; r < params.nprocs; ++r)
        {
            recvcounts[r] = ny_locals[r] * nx_interior;
            if (r > 0)
                displs[r] = displs[r - 1] + recvcounts[r - 1];
            ny_global_interior += ny_locals[r];
        }
    }

    // Local interior buffer (packed contiguous, row-major)
    std::vector<double> local_interior((size_t)ny_local * (size_t)nx_interior);

    auto gather_field = [&](const Grid2D<double> &G, std::vector<double> &global_buf)
    {
        // Extract interior cells (skip ghost cells in both dimensions)
        for (int j = 0; j < ny_local; ++j)
            for (int i = 0; i < nx_interior; ++i)
                local_interior[(size_t)j * (size_t)nx_interior + (size_t)i] =
                    G(i + params.nghost, j + params.nghost);

        mpi_check(MPI_Gatherv(local_interior.data(),
                              (int)local_interior.size(), MPI_DOUBLE,
                              (params.rank == 0 ? global_buf.data() : nullptr),
                              (params.rank == 0 ? recvcounts.data() : nullptr),
                              (params.rank == 0 ? displs.data() : nullptr),
                              MPI_DOUBLE, 0, MPI_COMM_WORLD),
                  "MPI_Gatherv(field)");
    };

    std::vector<double> global_rho, global_u, global_v, global_p;
    if (params.rank == 0)
    {
        global_rho.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_u.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_v.resize((size_t)ny_global_interior * (size_t)nx_interior);
        global_p.resize((size_t)ny_global_interior * (size_t)nx_interior);
    }

    gather_field(U[0], global_rho);
    gather_field(U[1], global_u);
    gather_field(U[2], global_v);
    gather_field(U[3], global_p);

    if (params.rank == 0)
    {
        hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("H5Fcreate failed for " + filename);

        hsize_t dims[2] = {(hsize_t)ny_global_interior, (hsize_t)nx_interior};
        hid_t space = H5Screate_simple(2, dims, NULL);

        auto write_field = [&](const char *name, const std::vector<double> &data)
        {
            hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (dset < 0)
                throw std::runtime_error(std::string("H5Dcreate failed: ") + name);

            H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
            H5Dclose(dset);
        };

        write_field("rho", global_rho);
        write_field("u", global_u);
        write_field("v", global_v);
        write_field("p", global_p);

        H5Sclose(space);
        H5Fclose(file);
    }
}