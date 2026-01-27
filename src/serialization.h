#pragma once
#include <array>
#include <vector>
#include <algorithm>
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
    // For 2D decomposition, we gather all local interior data to rank 0
    // Each rank has nx_local x ny_local interior cells
    
    const int nx_local = params.nx_local;
    const int ny_local = params.ny_local;
    const int ng = params.nghost;
    
    // Gather topology information on root
    std::vector<int> all_nx_local, all_ny_local;
    std::vector<int> all_i_start, all_j_start;
    std::vector<int> all_rank_x, all_rank_y;
    
    if (params.rank == 0)
    {
        all_nx_local.resize(params.nprocs);
        all_ny_local.resize(params.nprocs);
        all_i_start.resize(params.nprocs);
        all_j_start.resize(params.nprocs);
        all_rank_x.resize(params.nprocs);
        all_rank_y.resize(params.nprocs);
    }
    
    mpi_check(MPI_Gather(&nx_local, 1, MPI_INT,
                         (params.rank == 0 ? all_nx_local.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(nx_local)");
    mpi_check(MPI_Gather(&ny_local, 1, MPI_INT,
                         (params.rank == 0 ? all_ny_local.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(ny_local)");
    mpi_check(MPI_Gather(&params.i_start, 1, MPI_INT,
                         (params.rank == 0 ? all_i_start.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(i_start)");
    mpi_check(MPI_Gather(&params.j_start, 1, MPI_INT,
                         (params.rank == 0 ? all_j_start.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(j_start)");
    mpi_check(MPI_Gather(&params.rank_x, 1, MPI_INT,
                         (params.rank == 0 ? all_rank_x.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(rank_x)");
    mpi_check(MPI_Gather(&params.rank_y, 1, MPI_INT,
                         (params.rank == 0 ? all_rank_y.data() : nullptr), 1, MPI_INT,
                         0, params.cart_comm),
              "MPI_Gather(rank_y)");
    
    // Compute global interior dimensions on root
    int nx_global_interior = 0;
    int ny_global_interior = 0;
    
    if (params.rank == 0)
    {
        for (int r = 0; r < params.nprocs; ++r)
        {
            nx_global_interior = std::max(nx_global_interior, all_i_start[r] + all_nx_local[r] - ng);
            ny_global_interior = std::max(ny_global_interior, all_j_start[r] + all_ny_local[r] - ng);
        }
    }
    
    // Pack local interior data
    std::vector<double> local_interior((size_t)nx_local * (size_t)ny_local);
    
    auto gather_field = [&](const Grid2D<double> &G, std::vector<double> &global_buf)
    {
        // Pack local interior cells (row-major)
        for (int j = 0; j < ny_local; ++j)
            for (int i = 0; i < nx_local; ++i)
                local_interior[(size_t)j * (size_t)nx_local + (size_t)i] =
                    G(i + ng, j + ng);
        
        // Use MPI_Gatherv with computed recvcounts and displs
        std::vector<int> recvcounts, displs;
        if (params.rank == 0)
        {
            recvcounts.resize(params.nprocs);
            displs.resize(params.nprocs);
            
            int offset = 0;
            for (int r = 0; r < params.nprocs; ++r)
            {
                recvcounts[r] = all_nx_local[r] * all_ny_local[r];
                displs[r] = offset;
                offset += recvcounts[r];
            }
        }
        
        // Temporary receive buffer on root (will be re-arranged)
        std::vector<double> recv_buf;
        if (params.rank == 0)
        {
            int total_count = 0;
            for (int r = 0; r < params.nprocs; ++r)
                total_count += recvcounts[r];
            recv_buf.resize(total_count);
        }
        
        mpi_check(MPI_Gatherv(local_interior.data(), (int)local_interior.size(), MPI_DOUBLE,
                              (params.rank == 0 ? recv_buf.data() : nullptr),
                              (params.rank == 0 ? recvcounts.data() : nullptr),
                              (params.rank == 0 ? displs.data() : nullptr),
                              MPI_DOUBLE, 0, params.cart_comm),
                  "MPI_Gatherv(field)");
        
        // Root re-arranges data into global grid
        if (params.rank == 0)
        {
            for (int r = 0; r < params.nprocs; ++r)
            {
                int i_offset = all_i_start[r] - ng;  // offset in global grid
                int j_offset = all_j_start[r] - ng;
                
                for (int jj = 0; jj < all_ny_local[r]; ++jj)
                {
                    for (int ii = 0; ii < all_nx_local[r]; ++ii)
                    {
                        int global_i = i_offset + ii;
                        int global_j = j_offset + jj;
                        
                        double val = recv_buf[displs[r] + jj * all_nx_local[r] + ii];
                        global_buf[(size_t)global_j * (size_t)nx_global_interior + (size_t)global_i] = val;
                    }
                }
            }
        }
    };
    
    std::vector<double> global_rho, global_u, global_v, global_p;
    if (params.rank == 0)
    {
        size_t total_size = (size_t)ny_global_interior * (size_t)nx_global_interior;
        global_rho.resize(total_size);
        global_u.resize(total_size);
        global_v.resize(total_size);
        global_p.resize(total_size);
    }
    
    gather_field(U[0], global_rho);
    gather_field(U[1], global_u);
    gather_field(U[2], global_v);
    gather_field(U[3], global_p);
    
    // Write HDF5 file on root
    if (params.rank == 0)
    {
        hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("H5Fcreate failed for " + filename);
        
        hsize_t dims[2] = {(hsize_t)ny_global_interior, (hsize_t)nx_global_interior};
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