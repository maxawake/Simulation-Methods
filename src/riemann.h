#pragma once
#include <array>
#include <cmath>
#include "grid.h"
#include "parameters.h"
#include "fluid.h"

Cell star_state(const Cell &U, Parameters &params, double S, double SM, int direction)
{
    double E = U[3];
    Cell Q = get_primitive_cell(U, params);
    Cell U_star = {0.0, 0.0, 0.0, 0.0};
    if (direction == 0)
    {
        double rho = Q[0];
        double u = Q[1];
        double v = Q[2];
        double p = Q[3];

        double rho_star = rho * (S - u) / (S - SM);
        double momx = rho_star * SM;
        double momy = rho_star * v;
        double E_star = rho_star * (E / rho + (SM - u) * (SM + p / (rho * (S - u))));

        U_star[0] = rho_star;
        U_star[1] = momx;
        U_star[2] = momy;
        U_star[3] = E_star;
    }
    else
    {
        double rho = Q[0];
        double u = Q[1];
        double v = Q[2];
        double p = Q[3];

        double rho_star = rho * (S - v) / (S - SM);
        double momx = rho_star * u;
        double momy = rho_star * SM;
        double E_star = rho_star * (E / rho + (SM - v) * (SM + p / (rho * (S - v))));

        U_star[0] = rho_star;
        U_star[1] = momx;
        U_star[2] = momy;
        U_star[3] = E_star;
    }
    return U_star;
}

Cell riemann_hllc(const Cell &QL, const Cell &QR, Parameters &params, int direction)
{
    Cell UL = get_conservative_cell(QL, params);
    Cell UR = get_conservative_cell(QR, params);

    double rhoL = QL[0];
    double uL = QL[1];
    double vL = QL[2];
    double pL = QL[3];

    double rhoR = QR[0];
    double uR = QR[1];
    double vR = QR[2];
    double pR = QR[3];

    double cL = std::sqrt(params.gamma * pL / rhoL);
    double cR = std::sqrt(params.gamma * pR / rhoR);

    double SL, SM, SR;
    Cell FL, FR;
    if (direction == 0)
    {
        SL = std::min(uL - cL, uR - cR);
        SR = std::max(uL + cL, uR + cR);
        SM = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) /
             (rhoL * (SL - uL) - rhoR * (SR - uR));
        FL = flux_x(UL, params);
        FR = flux_x(UR, params);
    }
    else
    {
        SL = std::min(vL - cL, vR - cR);
        SR = std::max(vL + cL, vR + cR);
        SM = (pR - pL + rhoL * vL * (SL - vL) - rhoR * vR * (SR - vR)) /
             (rhoL * (SL - vL) - rhoR * (SR - vR));
        FL = flux_y(UL, params);
        FR = flux_y(UR, params);
    }

    if (SL >= 0.0)
        return FL;

    if (SM >= 0.0)
    {
        Cell U_starL = star_state(UL, params, SL, SM, direction);
        Cell F_starL;
        for (int c = 0; c < 4; ++c)
            F_starL[c] = FL[c] + SL * (U_starL[c] - UL[c]);
        return F_starL;
    }

    if (SR > 0.0)
    {
        Cell U_starR = star_state(UR, params, SR, SM, direction);
        Cell F_starR;
        for (int c = 0; c < 4; ++c)
            F_starR[c] = FR[c] + SR * (U_starR[c] - UR[c]);
        return F_starR;
    }

    return FR;
}