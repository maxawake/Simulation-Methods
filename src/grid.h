#pragma once
#include <array>
#include <vector>

template <typename T>
struct Grid2D
{
    int nx, ny;
    std::vector<T> data;

    Grid2D() : nx(0), ny(0), data() {}
    Grid2D(int nx, int ny) : nx(nx), ny(ny), data(nx * ny) {}

    T &operator()(int i, int j)
    {
        return data[i + nx * j];
    }

    const T &operator()(int i, int j) const
    {
        return data[i + nx * j];
    }
};

// Primitive variables: [0]=rho, [1]=u, [2]=v, [3]=p
using Primitive = std::array<Grid2D<double>, 4>;

// Conservative variables: [0]=rho, [1]=rho_u, [2]=rho_v, [3]=E
using Conservative = std::array<Grid2D<double>, 4>;

using Cell = std::array<double, 4>;

Primitive make_primitive(int nx, int ny)
{
    return {Grid2D<double>(nx, ny), Grid2D<double>(nx, ny),
            Grid2D<double>(nx, ny), Grid2D<double>(nx, ny)};
}

Conservative make_conservative(int nx, int ny)
{
    return {Grid2D<double>(nx, ny), Grid2D<double>(nx, ny),
            Grid2D<double>(nx, ny), Grid2D<double>(nx, ny)};
}
