// Batched CPU controls for the same scalar event. No relaxed floating-point flags.
#include <cstddef>
#include <cmath>

using Size = std::size_t;
static constexpr double eps = 5e-12;
static constexpr double xmax = .18070663892364860;  // upper bound on sech(1.5)^2
static constexpr double a = .6931471805599453094;
extern "C" {

void series(Size n, const double* r, const double* t, const double* bound, signed char* out) {
  const double* lower = bound;
  const double* upper = bound + 13;
  for (Size i = 0; i < n; ++i) {
    double s = t[i];
    if (s >= a + eps) {out[i] = 1; continue;}
    if (s < a*.5-eps) {out[i] = -1; continue;}
    double k = 1. / (1. + r[i]);
    double v = r[i] * k;
    double lo = 0., hi = 0.;
    signed char decision = 0;
    for (int j = 0; j < 12; ++j) {
      lo += k * lower[j];
      hi += k * upper[j];
      k *= v;
      if (s < lo + k * lower[j+1] - eps) {decision = -1; break;}
      if (s >= hi + k * upper[j+1] / (1. - v*xmax) + eps) {decision = 1; break;}
    }
    out[i] = decision;
  }
}

// Horner evaluation of the same top and bottom envelopes after all terms.
void horner(Size n, const double* __restrict r, const double* __restrict t,
            const double* __restrict c, signed char* __restrict out) {
  for (Size i = 0; i < n; ++i) {
    double k = 1. / (1. + r[i]);
    double v = r[i] * k;
    double lo = c[12], hi = c[25] / (1. - v*xmax);
    for (int j = 11; j >= 0; --j) {
      lo = c[j] + v * lo;
      hi = c[j+13] + v * hi;
    }
    out[i] = (t[i] >= k*hi+eps) - (t[i] < k*lo-eps);
  }
}

// Already-known discrete shapes. This is a practical direct upper bound on throughput.
void lookup(Size n, const double* r, const double* t, const double* c, signed char* out) {
  for (Size i = 0; i < n; ++i) {
    int index = int(65.0*r[i]+0.5);
    out[i] = (t[i] >= c[index]+eps) - (t[i] < c[index]-eps);
  }
}

// Piecewise-linear interpolation. H'' lies in [0,2a]. This upper/lower bracket
// excludes error in table construction. Entries are independently checked offline.
void table(Size n, const double* r, const double* t, const double* c, signed char* out) {
  for (Size i = 0; i < n; ++i) {
    double p = 65536.0*r[i];
    int j = (p >= 65536.) ? 65535 : int(p);
    double x = p-j;
    double hi = c[j] + (c[j+1]-c[j])*x;
    double lo = hi - (a/(65536.*65536.))*x*(1.-x);
    out[i] = (t[i] >= hi+eps) - (t[i] < lo-eps);
  }
}

void quad(Size n, const double* __restrict r, const double* __restrict t,
          const double* __restrict c, signed char* __restrict out) {
  for (Size i = 0; i < n; ++i) {
    double h = 0.;
    for (int j = 0; j < 32; ++j) h += c[j] / (1.+r[i]*c[j+32]);
    out[i] = t[i] >= h ? 1 : -1;
  }
}
}
