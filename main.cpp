#include <vector>
#include <cstdio>
#include <hdf5.h>
#include <string>
#include <stdexcept>
template<typename T>
struct Grid2D {
    int nx, ny;
    std::vector<T> data;

    Grid2D(int nx, int ny) : nx(nx), ny(ny), data(nx * ny) {}

    T& operator()(int i, int j) {
        return data[i + nx * j];
    }

    const T& operator()(int i, int j) const {
        return data[i + nx * j];
    }
};

struct Primitive {
    Grid2D<double> rho;
    Grid2D<double> u;
    Grid2D<double> v;
    Grid2D<double> p;

    Primitive(int nx, int ny)
        : rho(nx, ny), u(nx, ny), v(nx, ny), p(nx, ny) {}
};

struct Conservative {
    Grid2D<double> rho;
    Grid2D<double> rho_u;
    Grid2D<double> rho_v;
    Grid2D<double> E;

    Conservative(int nx, int ny)
        : rho(nx, ny), rho_u(nx, ny), rho_v(nx, ny), E(nx, ny) {}
};

void save_fluid_hdf5(const Primitive& F, const std::string& filename) {
    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[2] = { (hsize_t)F.rho.ny, (hsize_t)F.rho.nx };
    hid_t space = H5Screate_simple(2, dims, NULL);

    auto write_field = [&](const char* name, const Grid2D<double>& G) {
        hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                 H5P_DEFAULT, G.data.data());

        H5Dclose(dset);
    };

    write_field("rho", F.rho);
    write_field("u",   F.u);
    write_field("v",   F.v);
    write_field("E",   F.E);

    H5Sclose(space);
    H5Fclose(file);
}

void load_fluid_hdf5(Fluid& F, const std::string& filename) {
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);

    auto read_field = [&](const char* name, Grid2D<double>& G) {
        hid_t dset = H5Dopen(file, name, H5P_DEFAULT);

        hid_t space = H5Dget_space(dset);
        hsize_t dims[2];
        H5Sget_simple_extent_dims(space, dims, NULL);

        if ((int)dims[1] != G.nx || (int)dims[0] != G.ny) {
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

    read_field("rho", F.rho);
    read_field("u",   F.u);
    read_field("v",   F.v);
    read_field("E",   F.E);

    H5Fclose(file);
}

struct Primitive

int main() {
    int nx = 100;
    int ny = 100;
    Fluid F(nx, ny);

/* simulation updates F.rho, F.u, F.v, F.E */

    save_fluid_hdf5(F, "fluid_00042.h5");
}