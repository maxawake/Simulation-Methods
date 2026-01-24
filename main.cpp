#include <vector>
#include <cstdio>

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

struct Fluid {
    Grid2D<double> rho;
    Grid2D<double> u;
    Grid2D<double> v;
    Grid2D<double> E;

    Fluid(int nx, int ny)
        : rho(nx, ny), u(nx, ny), v(nx, ny), E(nx, ny) {}
};


int main() {

}