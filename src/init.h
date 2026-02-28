#pragma once
#include <cmath>
#include "grid.h"
#include "parameters.h"
#include "fluid.h"


Conservative initialize_riemann_2d(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double Lx = params.Length;  // Global domain length
    const double Ly = params.Length;

    // Choose an off-center split location.
    // Example: fx=0.35, fy=0.60 means the cross is not in the middle.
    const double fx = 0.75;
    const double fy = 0.75;
    const double x_split = -0.5 * Lx + fx * Lx;
    const double y_split = -0.5 * Ly + fy * Ly;

    // Liska–Wendroff Case 3 (Table 4.3): (rho, u, v, p)
    // Upper-left (x < x_split, y >= y_split)
    Cell Q_UL = {0.5323, 1.206, 0.0,   0.3};
    // Upper-right (x >= x_split, y >= y_split)
    Cell Q_UR = {1.5,    0.0,   0.0,   1.5};
    // Lower-left (x < x_split, y < y_split)
    Cell Q_LL = {0.138,  1.206, 1.206, 0.029};
    // Lower-right (x >= x_split, y < y_split)
    Cell Q_LR = {0.5323, 0.0,   1.206, 0.3};

    // Coordinates (same style as your code)
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
    {
        int i_global = params.i_start + (i - params.nghost);
        x[i] = i_global * params.dx - 0.5 * Lx;
    }

    for (int j = 0; j < params.ny; ++j)
    {
        int j_global = params.j_start + (j - params.nghost);
        y[j] = (j_global + 0.5) * params.dy - 0.5 * Ly;
    }

    // Fill four zones
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            const double X = x[i];
            const double Y = y[j];

            Cell Q;
            if (Y >= y_split)
            {
                Q = (X < x_split) ? Q_UL : Q_UR;
            }
            else
            {
                Q = (X < x_split) ? Q_LL : Q_LR;
            }

            Cell Uc = get_conservative_cell(Q, params);
            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}

Conservative initialize_sedov_taylor(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double rho0 = 1.0;     // ambient density
    const double p0   = 1.0e-5;  // ambient pressure (small)
    const double E0   = 1.0;     // total explosion energy
    const double r0   = 2.0 * params.dx; // deposition radius

    const double gamma = params.gamma;

    const double Lx = params.Length;  // Global domain length
    const double Ly = params.Length;

    // Coordinates
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
    {
        int i_global = params.i_start + (i - params.nghost);
        x[i] = i_global * params.dx - 0.5 * Lx;
    }

    for (int j = 0; j < params.ny; ++j)
    {
        int j_global = params.j_start + (j - params.nghost);
        y[j] = (j_global + 0.5) * params.dy - 0.5 * Ly;
    }

    Grid2D<double> rho(params.nx, params.ny);
    Grid2D<double> p(params.nx, params.ny);

    // Initialize uniform background
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            rho(i, j) = rho0;
            p(i, j)   = p0;
        }
    }

    // Compute total volume of injection region (2D disk)
    double V = M_PI * r0 * r0;

    // Energy density added in injection region
    double e_inj = E0 / V;

    // Deposit explosion energy as pressure
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double X = x[i];
            double Y = y[j];
            double r = std::sqrt(X * X + Y * Y);

            if (r < r0)
            {
                // Convert energy density to pressure: e = p / (gamma - 1)
                double p_explosion = (gamma - 1.0) * e_inj;
                p(i, j) += p_explosion;
            }
        }
    }

    // Convert to conservative variables
    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double u = 0.0;
            double v = 0.0;

            Cell Qcell = {rho(i, j), u, v, p(i, j)};
            Cell Uc = get_conservative_cell(Qcell, params);

            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}

Conservative initialize_anisotropic_sedov_taylor(Parameters &params)
{
    Conservative U = make_conservative(params.nx, params.ny);

    const double rho_halo = 0.1;     // background halo density
    const double rho0     = 10.0;     // disk component 1 amplitude
    const double rho1     = 100.0;     // disk component 2 amplitude

    const double H0 = 0.05;          // scale height 1
    const double H1 = 0.01;          // scale height 2

    const double p0   = 1.0e-2;      // ambient pressure
    const double E0   = 10.0;         // explosion energy
    const double r0   = 2.0 * params.dx;

    const double gamma = params.gamma;

    const double Lx = params.Length;
    const double Ly = params.Length;

    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
    {
        int i_global = params.i_start + (i - params.nghost);
        x[i] = i_global * params.dx - 0.5 * Lx;
    }

    for (int j = 0; j < params.ny; ++j)
    {
        int j_global = params.j_start + (j - params.nghost);
        y[j] = (j_global + 0.5) * params.dy - 0.5 * Ly;
    }

    Grid2D<double> rho(params.nx, params.ny);
    Grid2D<double> p(params.nx, params.ny);

    auto sech2 = [](double z)
    {
        double c = std::cosh(z);
        return 1.0 / (c * c);
    };

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double Y = y[j];

            double rho_disk =
                rho_halo
                + rho0 * sech2(Y / H0)
                + rho1 * sech2(Y / H1);

            rho(i, j) = rho_disk;
            p(i, j)   = p0;
        }
    }

    double V = M_PI * r0 * r0;
    double e_inj = E0 / V;

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double X = x[i];
            double Y = y[j];
            double r = std::sqrt(X * X + Y * Y);

            if (r < r0)
            {
                double p_explosion = (gamma - 1.0) * e_inj;
                p(i, j) += p_explosion;
            }
        }
    }

    for (int j = 1; j < params.ny - 1; ++j)
    {
        for (int i = 1; i < params.nx - 1; ++i)
        {
            double u = 0.0;
            double v = 0.0;

            Cell Qcell = {rho(i, j), u, v, p(i, j)};
            Cell Uc = get_conservative_cell(Qcell, params);

            for (int c = 0; c < 4; ++c)
                U[c](i, j) = Uc[c];
        }
    }

    return U;
}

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

    const double Lx = params.Length;  // Global domain length
    const double Ly = params.Length;

    // Gravity component in y used by your solver (typically negative)
    const double gy = params.gy;

    // Coordinates
    std::vector<double> x(params.nx);
    std::vector<double> y(params.ny);

    for (int i = 0; i < params.nx; ++i)
    {
        int i_global = params.i_start + (i - params.nghost);
        x[i] = i_global * params.dx - 0.5 * Lx;
    }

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
