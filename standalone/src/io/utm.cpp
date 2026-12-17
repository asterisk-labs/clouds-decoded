// UTM inverse derived from PROJ's src/projections/tmerc.cpp as of PROJ 9.4
// (https://github.com/OSGeo/PROJ): gatg, clenS, clens and the coefficient
// tables of its sixth-order Poder/Engsager "exact" transverse Mercator.
// Preserve its operation order for pyproj parity.
//
// That code came to tmerc.cpp from PROJ's etmerc projection, which carries
// this notice:
//
// Copyright (c) 2008   Gerald I. Evenden
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The code in this file is largly based upon procedures:
//
// Written by: Knud Poder and Karsten Engsager
//
// Based on math from: R.Koenig and K.H. Weise, "Mathematische
// Grundlagen der hoeheren Geodaesie und Kartographie,
// Springer-Verlag, Berlin/Goettingen" Heidelberg, 1951.
//
// Modified and used here by permission of Reference Networks
// Division, Kort og Matrikelstyrelsen (KMS), Copenhagen, Denmark
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include "io_internal.hpp"

namespace cd::io {

namespace {

constexpr int kOrder = 6;

// Geodetic <-> Gaussian latitude (real Clenshaw sum with precomputed
// cos/sin of 2B).
double gatg(const double* p1, int len, double B, double cos_2B, double sin_2B) {
  double h = 0, h1, h2 = 0;
  const double two_cos_2B = 2 * cos_2B;
  const double* p = p1 + len;
  h1 = *--p;
  while (p - p1) {
    h = -h2 + two_cos_2B * h1 + *--p;
    h2 = h1;
    h1 = h;
  }
  return B + h * sin_2B;
}

// Complex Clenshaw summation.
void clenS(const double* a, int size, double sin_arg_r, double cos_arg_r, double sinh_arg_i, double cosh_arg_i,
           double* R, double* I) {
  const double* p = a + size;
  double r = 2 * cos_arg_r * cosh_arg_i;
  double i = -2 * sin_arg_r * sinh_arg_i;
  double hi1 = 0, hr1 = 0, hi = 0, hr2, hi2;
  double hr = *--p;
  for (; a - p;) {
    hr2 = hr1;
    hi2 = hi1;
    hr1 = hr;
    hi1 = hi;
    hr = -hr2 + r * hr1 - i * hi1 + *--p;
    hi = -hi2 + i * hr1 + r * hi1;
  }
  r = sin_arg_r * cosh_arg_i;
  i = cos_arg_r * sinh_arg_i;
  *R = r * hr - i * hi;
  *I = r * hi + i * hr;
}

// Real Clenshaw summation.
double clens(const double* a, int size, double arg_r) {
  const double* p = a + size;
  const double r = 2 * std::cos(arg_r);
  double hr1 = 0, hr2;
  double hr = *--p;
  for (; a - p;) {
    hr2 = hr1;
    hr1 = hr;
    hr = -hr2 + r * hr1 + *--p;
  }
  return std::sin(arg_r) * hr;
}

struct Tmerc {
  double Qn, Zb;
  double cgb[kOrder], cbg[kOrder], utg[kOrder], gtu[kOrder];

  Tmerc(double es, double k0, double phi0) {
    const double f = es / (1 + std::sqrt(1 - es));  // flattening
    const double n = f / (2 - f);                   // third flattening
    double np = n;
    cgb[0] = n * (2 + n * (-2 / 3.0 + n * (-2 + n * (116 / 45.0 + n * (26 / 45.0 + n * (-2854 / 675.0))))));
    cbg[0] = n * (-2 + n * (2 / 3.0 + n * (4 / 3.0 + n * (-82 / 45.0 + n * (32 / 45.0 + n * (4642 / 4725.0))))));
    np *= n;
    cgb[1] = np * (7 / 3.0 + n * (-8 / 5.0 + n * (-227 / 45.0 + n * (2704 / 315.0 + n * (2323 / 945.0)))));
    cbg[1] = np * (5 / 3.0 + n * (-16 / 15.0 + n * (-13 / 9.0 + n * (904 / 315.0 + n * (-1522 / 945.0)))));
    np *= n;
    cgb[2] = np * (56 / 15.0 + n * (-136 / 35.0 + n * (-1262 / 105.0 + n * (73814 / 2835.0))));
    cbg[2] = np * (-26 / 15.0 + n * (34 / 21.0 + n * (8 / 5.0 + n * (-12686 / 2835.0))));
    np *= n;
    cgb[3] = np * (4279 / 630.0 + n * (-332 / 35.0 + n * (-399572 / 14175.0)));
    cbg[3] = np * (1237 / 630.0 + n * (-12 / 5.0 + n * (-24832 / 14175.0)));
    np *= n;
    cgb[4] = np * (4174 / 315.0 + n * (-144838 / 6237.0));
    cbg[4] = np * (-734 / 315.0 + n * (109598 / 31185.0));
    np *= n;
    cgb[5] = np * (601676 / 22275.0);
    cbg[5] = np * (444337 / 155925.0);

    np = n * n;
    Qn = k0 / (1 + n) * (1 + np * (1 / 4.0 + np * (1 / 64.0 + np / 256.0)));
    utg[0] = n * (-0.5 + n * (2 / 3.0 + n * (-37 / 96.0 + n * (1 / 360.0 + n * (81 / 512.0 + n * (-96199 / 604800.0))))));
    gtu[0] = n * (0.5 + n * (-2 / 3.0 + n * (5 / 16.0 + n * (41 / 180.0 + n * (-127 / 288.0 + n * (7891 / 37800.0))))));
    utg[1] = np * (-1 / 48.0 + n * (-1 / 15.0 + n * (437 / 1440.0 + n * (-46 / 105.0 + n * (1118711 / 3870720.0)))));
    gtu[1] = np * (13 / 48.0 + n * (-3 / 5.0 + n * (557 / 1440.0 + n * (281 / 630.0 + n * (-1983433 / 1935360.0)))));
    np *= n;
    utg[2] = np * (-17 / 480.0 + n * (37 / 840.0 + n * (209 / 4480.0 + n * (-5569 / 90720.0))));
    gtu[2] = np * (61 / 240.0 + n * (-103 / 140.0 + n * (15061 / 26880.0 + n * (167603 / 181440.0))));
    np *= n;
    utg[3] = np * (-4397 / 161280.0 + n * (11 / 504.0 + n * (830251 / 7257600.0)));
    gtu[3] = np * (49561 / 161280.0 + n * (-179 / 168.0 + n * (6601661 / 7257600.0)));
    np *= n;
    utg[4] = np * (-4583 / 161280.0 + n * (108847 / 3991680.0));
    gtu[4] = np * (34729 / 80640.0 + n * (-3418889 / 1995840.0));
    np *= n;
    utg[5] = np * (-20648693 / 638668800.0);
    gtu[5] = np * (212378941 / 319334400.0);

    const double Z = gatg(cbg, kOrder, phi0, std::cos(2 * phi0), std::sin(2 * phi0));
    Zb = -Qn * (Z + clens(gtu, kOrder, 2 * Z));
  }

  // Normalized (x, y on the unit ellipsoid) -> (lam, phi) in radians
  // relative to the central meridian.
  bool inverse(double x, double y, double& lam, double& phi) const {
    double Cn = (y - Zb) / Qn;
    double Ce = x / Qn;
    if (!(std::fabs(Ce) <= 2.623395162778)) return false;  // 150 degrees
    const double sin_arg_r = std::sin(2 * Cn);
    const double cos_arg_r = std::cos(2 * Cn);
    const double exp_2_Ce = std::exp(2 * Ce);
    const double half_exp_2_Ce = 0.5 * exp_2_Ce;
    const double half_inv_exp_2_Ce = 0.5 / exp_2_Ce;
    const double sinh_arg_i = half_exp_2_Ce - half_inv_exp_2_Ce;
    const double cosh_arg_i = half_exp_2_Ce + half_inv_exp_2_Ce;
    double dCn, dCe;
    clenS(utg, kOrder, sin_arg_r, cos_arg_r, sinh_arg_i, cosh_arg_i, &dCn, &dCe);
    Cn += dCn;
    Ce += dCe;
    const double sin_Cn = std::sin(Cn);
    const double cos_Cn = std::cos(Cn);
    const double sinh_Ce = std::sinh(Ce);
    Ce = std::atan2(sinh_Ce, cos_Cn);
    const double modulus_Ce = std::hypot(sinh_Ce, cos_Cn);
    Cn = std::atan2(sin_Cn, modulus_Ce);
    const double tmp = 2 * modulus_Ce / (sinh_Ce * sinh_Ce + 1);
    const double sin_2_Cn = sin_Cn * tmp;
    const double cos_2_Cn = tmp * modulus_Ce - 1.;
    phi = gatg(cgb, kOrder, Cn, cos_2_Cn, sin_2_Cn);
    lam = Ce;
    return true;
  }
};

}  // namespace

void utm_to_wgs84(int epsg, double x, double y, double& lat_deg, double& lon_deg) {
  int zone = 0;
  bool south = false;
  if (epsg > 32600 && epsg <= 32660) {
    zone = epsg - 32600;
  } else if (epsg > 32700 && epsg <= 32760) {
    zone = epsg - 32700;
    south = true;
  } else {
    throw std::runtime_error("read_safe: EPSG:" + std::to_string(epsg) + " is not WGS 84 / UTM (326xx, 327xx)");
  }
  constexpr double a = 6378137.0;
  constexpr double rf = 298.257223563;
  const double f = 1 / rf;
  const double es = 2 * f - f * f;
  static const Tmerc tm(es, 0.9996, 0.0);

  const double lam0 = ((zone - 1) + .5) * std::numbers::pi / 30. - std::numbers::pi;
  const double x0 = 500000.;
  const double y0 = south ? 10000000. : 0.;
  const double ra = 1. / a;
  double lam = 0, phi = 0;
  if (!tm.inverse((x - x0) * ra, (y - y0) * ra, lam, phi))
    throw std::runtime_error("read_safe: scene centre outside the UTM projection domain");
  lam += lam0;
  if (std::fabs(lam) > std::numbers::pi + 1e-12) lam = std::remainder(lam, 2 * std::numbers::pi);  // PROJ adjlon
  const double rad_to_deg = 1.0 / 0.017453292519943296;  // PROJ unitconvert rad -> deg
  lat_deg = phi * rad_to_deg;
  lon_deg = lam * rad_to_deg;
}

}  // namespace cd::io
