#pragma once
#include <cmath>
#include "grid.h"
#include "parameters.h"
#include "fluid.h"

Conservative initialize_rayleigh_taylor(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double rho_heavy = 2.0;
    const double rho_light = 1.0;
    const double p_ref = 2.5;

    const double A = 1.0e-2;
    const int mode = 2;
    const double h = 0.001; // interface_thickness
    const double y0 = 0.0;

    const double Lx = (params.nx - 2 * params.nghost) * params.dx;
    const double Ly = params.Length;

    // Gravity component in y used by your solver (typically negative)
    const double gy = params.gy;

    // Coordinates
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
        x[i] = (i - params.nghost) * params.dx - 0.5 * Lx;

    for (int j = 0; j < params.ny; ++j)
    {
        int j_global = params.j_start + (j - params.nghost);
        y[j] = (j_global + 0.5) * params.dy - 0.5 * Ly;
    }

    // Density profile parameters: rho(y) = a + b*tanh((y-y0)/h)
    const double a = 0.5 * (rho_heavy + rho_light);
    const double b = 0.5 * (rho_heavy - rho_light);

    auto rho_of_y = [&](double Y) -> double
    {
        return a + b * std::tanh((Y - y0) / h);
    };

    // Analytic primitive integral I(y) = ∫ rho(s) ds
    // I(y) = a*y + b*h*log(cosh((y-y0)/h))
    auto I_of_y = [&](double Y) -> double
    {
        return a * Y + b * h * std::log(std::cosh((Y - y0) / h));
    };

    // Choose reference at the first interior row of rank 0
    const double y_ref = (-0.5 * Ly) + 0.5 * params.dy; // global cell center for global j=nghost
    const double I_ref = I_of_y(y_ref);

    Grid2D<double> rho(params.nx, params.ny);
    Grid2D<double> p(params.nx, params.ny);

    // Fill rho and hydrostatic p using analytic relation dp/dy = rho * gy
    // p(y) = p_ref + gy * ( I(y) - I(y_ref) )
    for (int j = 1; j < params.ny - 1; ++j)
    {
        double Y = y[j];
        double pj = p_ref + gy * (I_of_y(Y) - I_ref);

        for (int i = 1; i < params.nx - 1; ++i)
        {
            rho(i, j) = rho_of_y(Y);
            p(i, j) = pj;
        }
    }

    // Velocity perturbation near interface (same as your original)
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double X = x[i];
            double Y = y[j];

            double u = 0.0;
            double v = A * std::sin(2.0 * M_PI * mode * (X - x[params.nghost]) / Lx) * std::exp(-std::pow((Y - y0) / h, 2));

            Cell Qcell = {rho(i, j), u, v, p(i, j)};
            Cell Uc = get_conservative_cell(Qcell, params);

            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}
