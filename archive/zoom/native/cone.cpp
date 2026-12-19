// Compare a batched projection to a guaranteed uniform radius before refining.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>

namespace py = pybind11;
namespace {
constexpr int N = 384, R = 8, D = 8, J = 8, K = 9;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using F = Buf<double>;
using S = Buf<float>;
using I = Buf<int>;

inline void need(bool test) {
  if (!test)
    throw std::invalid_argument(
        "Check direction, setting, projections and record");
}

template <class T> inline double dot(const double *x, const T *y) {
  double sum[8] = {};
  for (int j = 0; j < N; j += 8)
    for (int k = 0; k < 8; ++k)
      sum[k] += x[j + k] * y[j + k];
  double r = 0.;
  for (double v : sum)
    r += v;
  return r;
}

template <int P> inline std::array<double, P> bernstein(double x) {
  std::array<double, P> v{};
  v[0] = 1.;
  // The orders are known to the compiler, including for x exactly 0 or 1.
  for (int i = 1; i < P; ++i) {
    for (int j = i; j > 0; --j)
      v[j] = v[j - 1] * x + v[j] * (1. - x);
    v[0] *= (1. - x);
  }
  return v;
}

struct Interval {
  double lo = -1., hi = 1.;
  void add(double mid, double radius) {
    need(std::isfinite(mid) && std::isfinite(radius) && radius >= 0.);
    mid = std::clamp(mid, -1., 1.);
    lo = std::max(lo, mid - radius);
    hi = std::min(hi, mid + radius);
    need(lo <= hi);
  }
};

inline void refine(Interval &v, const double *q, const float *basis,
                   const float *cp, const std::array<double, D> &w, int n) {
  double a[K] = {};
  for (int j = 0; j < D; ++j)
    for (int i = 0; i < K; ++i)
      a[i] += w[j] * cp[K * j + i];
  double length = 0., sum = 0.;
  for (int i = 0; i < R; ++i) {
    length += a[i] * a[i];
    sum += a[i] * dot(q, basis + i * n * N);
  }
  length = std::sqrt(length);
  need(std::isfinite(length) && std::isfinite(sum) && a[R] >= 0. &&
       std::isfinite(a[R]));
  if (length > a[R])
    v.add(sum / length, 2. * a[R] / length + 3.e-10);
}

template <int H, int P>
I scan(const F &t, const F &z, const S &basis, const S &ctrl, const S &panel,
       const S &prod, F &detail) {
  const int m = int(t.size()), n = int(basis.shape(1));
  I answer({m, 4});
  std::vector<Interval> range(n);
  std::vector<int> active(n);
  for (int r = 0; r < m; ++r) {
    const double *q = z.data(r);
    const double u = t.data()[r] * 2.;
    need(u >= 0. && u <= J && std::abs(dot(q, q) - 1.) <= 2.e-10);
    int j = std::min(int(u), J - 1);
    auto w = bernstein<P>(u - j);
    const float *d = prod.data(r);
    const float *c = panel.data(j);
    double *log = detail.size() ? detail.mutable_data(r) : nullptr;
    double best = -1.;
    for (int i = 0; i < n; ++i, c += H * P + 1) {
      Interval v;
      const double e = c[H * P];
      need(std::isfinite(e) && e > 0.);
      if (e < 4.) {
        double coeff[H] = {};
        for (int l = 0; l < P; ++l)
          for (int k = 0; k < H; ++k)
            coeff[k] += w[l] * c[H * l + k];
        double sum = 0.;
        for (int k = 0; k < H; ++k)
          sum += coeff[k] * d[k * n + i];
        v.add(sum, e);
      }
      range[i] = v;
      best = std::max(best, v.lo);
      if (log) {
        log[4 * i] = v.lo;
        log[4 * i + 1] = v.hi;
      }
    }
    int s = 0;
    for (int i = 0; i < n; ++i)
      if (range[i].hi >= best)
        active[s++] = i;
    need(s > 0);
    int left = s, win = active[0];
    if (s > 1) {
      auto full = bernstein<D>(u - j);
      for (int a = 0; a < s; ++a) {
        int i = active[a];
        refine(range[i], q, basis.data(0, i), ctrl.data(j, i), full, n);
        best = std::max(best, range[i].lo);
      }
      left = 0;
      for (int a = 0; a < s; ++a) {
        int i = active[a];
        if (range[i].hi >= best) {
          ++left;
          win = i;
        }
      }
      need(left > 0);
    }
    if (log)
      for (int i = 0; i < n; ++i) {
        log[4 * i + 2] = range[i].lo;
        log[4 * i + 3] = range[i].hi;
      }
    int *out = answer.mutable_data(r);
    out[0] = left == 1 ? win : -1;
    out[1] = s;
    out[2] = left;
    out[3] = H * n + (s > 1 ? R * s : 0);
  }
  return answer;
}

template <int H>
I choose(int p, const F &t, const F &z, const S &basis, const S &ctrl,
         const S &panel, const S &prod, F &detail) {
  if (p == 4)
    return scan<H, 4>(t, z, basis, ctrl, panel, prod, detail);
  if (p == 6)
    return scan<H, 6>(t, z, basis, ctrl, panel, prod, detail);
  return scan<H, 8>(t, z, basis, ctrl, panel, prod, detail);
}

py::object point(int k, int p, const F &t, const F &z, const S &basis,
                 const S &ctrl, const S &panel, const S &prod, bool audit) {
  need((k == 2 || k == 3 || k == 4 || k == 6 || k == 8) &&
       (p == 4 || p == 6 || p == 8));
  need(t.ndim() == 1 && t.size() >= 1 && t.size() <= 100000 && z.ndim() == 2 &&
       z.shape(0) == t.size() && z.shape(1) == N);
  need(basis.ndim() == 3 && basis.shape(0) == R && basis.shape(2) == N &&
       basis.shape(1) >= 2 && basis.shape(1) <= 20000 &&
       basis.shape(1) * t.size() <= 30000000);
  const int n = int(basis.shape(1));
  need(ctrl.ndim() == 4 && ctrl.shape(0) == J && ctrl.shape(1) == n &&
       ctrl.shape(2) == D && ctrl.shape(3) == K);
  need(panel.ndim() == 3 && panel.shape(0) == J && panel.shape(1) == n &&
       panel.shape(2) == k * p + 1);
  need(prod.ndim() == 2 && prod.shape(0) == t.size() && prod.shape(1) == k * n);
  F detail({audit ? int(t.size()) : 0, n, 4});
  I ans;
  switch (k) {
  case 2:
    ans = choose<2>(p, t, z, basis, ctrl, panel, prod, detail);
    break;
  case 3:
    ans = choose<3>(p, t, z, basis, ctrl, panel, prod, detail);
    break;
  case 4:
    ans = choose<4>(p, t, z, basis, ctrl, panel, prod, detail);
    break;
  case 6:
    ans = choose<6>(p, t, z, basis, ctrl, panel, prod, detail);
    break;
  default:
    ans = choose<8>(p, t, z, basis, ctrl, panel, prod, detail);
  }
  if (audit)
    return py::make_tuple(ans, detail);
  return ans;
}

I matrix(const F &t, const S &prod) {
  need(t.ndim() == 1 && t.size() > 0 && t.size() <= 100000 &&
       prod.ndim() == 2 && prod.shape(0) == t.size() &&
       prod.shape(1) % 11 == 0 && prod.shape(1) >= 22 &&
       prod.shape(1) <= 220000);
  int n = int(prod.shape(1)) / 11;
  I ans(t.size());
  for (int i = 0; i < t.size(); ++i) {
    double x = t.data()[i] * .5 - 1.;
    need(x >= -1. && x <= 1.);
    const float *z = prod.data(i);
    double best = -1.e300;
    int which = -1;
    for (int j = 0; j < n; ++j, z += 11) {
      double next = 0., last = 0.;
      for (int k = 10; k > 0; --k) {
        double r = z[k] + 2. * x * next - last;
        last = next;
        next = r;
      }
      double score = z[0] + x * next - last;
      need(std::isfinite(score));
      if (score > best) {
        best = score;
        which = j;
      }
    }
    ans.mutable_data()[i] = which;
  }
  return ans;
}
} // namespace

PYBIND11_MODULE(_cone, m) {
  m.def("point", &point);
  m.def("matrix", &matrix);
}
