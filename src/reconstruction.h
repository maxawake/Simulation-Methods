#pragma once
#include <cmath>

inline double weno5_left(double fm2, double fm1, double f0, double fp1, double fp2)
{
    const double eps = 1e-16;

    double p0 = (1.0 / 3.0) * fm2 - (7.0 / 6.0) * fm1 + (11.0 / 6.0) * f0;
    double p1 = -(1.0 / 6.0) * fm1 + (5.0 / 6.0) * f0 + (1.0 / 3.0) * fp1;
    double p2 = (1.0 / 3.0) * f0 + (5.0 / 6.0) * fp1 - (1.0 / 6.0) * fp2;

    double b0 = (13.0 / 12.0) * std::pow(fm2 - 2.0 * fm1 + f0, 2.0) +
                (1.0 / 4.0) * std::pow(fm2 - 4.0 * fm1 + 3.0 * f0, 2.0);
    double b1 = (13.0 / 12.0) * std::pow(fm1 - 2.0 * f0 + fp1, 2.0) +
                (1.0 / 4.0) * std::pow(fm1 - fp1, 2.0);
    double b2 = (13.0 / 12.0) * std::pow(f0 - 2.0 * fp1 + fp2, 2.0) +
                (1.0 / 4.0) * std::pow(3.0 * f0 - 4.0 * fp1 + fp2, 2.0);

    double a0 = 0.1 / std::pow(eps + b0, 2.0);
    double a1 = 0.6 / std::pow(eps + b1, 2.0);
    double a2 = 0.3 / std::pow(eps + b2, 2.0);

    double s = a0 + a1 + a2;
    return (a0 * p0 + a1 * p1 + a2 * p2) / s;
}

inline double weno5_right(double fm1, double f0, double fp1, double fp2, double fp3)
{
    const double eps = 1e-16;

    double p0 = (1.0 / 3.0) * fp3 - (7.0 / 6.0) * fp2 + (11.0 / 6.0) * fp1;
    double p1 = -(1.0 / 6.0) * fp2 + (5.0 / 6.0) * fp1 + (1.0 / 3.0) * f0;
    double p2 = (1.0 / 3.0) * fp1 + (5.0 / 6.0) * f0 - (1.0 / 6.0) * fm1;

    double b0 = (13.0 / 12.0) * std::pow(fp3 - 2.0 * fp2 + fp1, 2.0) +
                (1.0 / 4.0) * std::pow(fp3 - 4.0 * fp2 + 3.0 * fp1, 2.0);
    double b1 = (13.0 / 12.0) * std::pow(fp2 - 2.0 * fp1 + f0, 2.0) +
                (1.0 / 4.0) * std::pow(fp2 - f0, 2.0);
    double b2 = (13.0 / 12.0) * std::pow(fp1 - 2.0 * f0 + fm1, 2.0) +
                (1.0 / 4.0) * std::pow(3.0 * fp1 - 4.0 * f0 + fm1, 2.0);

    double a0 = 0.1 / std::pow(eps + b0, 2.0);
    double a1 = 0.6 / std::pow(eps + b1, 2.0);
    double a2 = 0.3 / std::pow(eps + b2, 2.0);

    double s = a0 + a1 + a2;
    return (a0 * p0 + a1 * p1 + a2 * p2) / s;
}

