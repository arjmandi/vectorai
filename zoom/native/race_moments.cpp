// Moments of the rate of the first blocking clock, without a time grid.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
constexpr int K = 10, M = 8;
using Poly = std::array<double, K + 1>;
inline void compensated(double &total, double &correction, double term) {
  double rest = term - correction, next = total + rest;
  correction = (next - total) - rest;
  total = next;
}
using Rates = std::array<double, M>;
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Constants {
  std::array<Poly, K + 1> binom{};
  Constants() {
    for (int i = 0; i <= K; i++) {
      binom[i][0] = binom[i][i] = 1;
      for (int j = 1; j < i; j++)
        binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
  }
};
static const auto C = Constants().binom;

// F_j(S,s)=E[exp(-s M_S)(A M_S)^j/j!]. No alternating terms.
struct Clocks {
  std::vector<Poly> dp;
  std::vector<double> sum;
  std::vector<Rates> dual;
  Rates r{};
  int m, full;
  double scale = 1;
  explicit Clocks(int size)
      : dp(1 << size), sum(1 << size), dual((K + 1) * (1 << size)), m(size),
        full((1 << size) - 1) {}
  void build() {
    for (int mask = 1; mask <= full; mask++) {
      int p = __builtin_ctz(mask);
      sum[mask] = r[p] + sum[mask ^ (1 << p)];
    }
  }
  const Poly &at(double s, int k, bool derivatives) {
    dp[0][0] = 1;
    for (int mask = 1; mask <= full; mask++) {
      double den = s + sum[mask];
      for (int j = 0; j <= k; j++) {
        double v = j ? scale * dp[mask][j - 1] : 0.;
        for (unsigned sub = mask; sub; sub &= sub - 1) {
          int p = __builtin_ctz(sub);
          v += r[p] * dp[mask ^ (1 << p)][j];
        }
        dp[mask][j] = v / den;
        if (derivatives) {
          auto &cur = dual[(K + 1) * mask + j];
          for (int i = 0; i < m; i++) {
            if (!((mask >> i) & 1)) {
              cur[i] = 0;
              continue;
            }
            double a = r[i] * (dp[mask ^ (1 << i)][j] - dp[mask][j]);
            if (j)
              a += scale * dual[(K + 1) * mask + j - 1][i];
            for (unsigned sub = mask; sub; sub &= sub - 1) {
              int p = __builtin_ctz(sub);
              a += r[p] * dual[(K + 1) * (mask ^ (1 << p)) + j][i];
            }
            cur[i] = a / den;
          }
        }
      }
    }
    return dp[full];
  }
  const Rates &d(int j) const { return dual[(K + 1) * full + j]; }
};

struct Event {
  double p = 0, a = 1;
  int order = 1;
  Poly kappa{};
  void init(double v) {
    p = -std::expm1(-v);
    a = std::exp(-v);
  }
  void prepare(int k) {
    if (k <= order)
      return;
    // Beyond order one Bernoulli(1-a) has the cumulants of -Bernoulli(a).
    double q = std::min(p, a);
    kappa[1] = q;
    for (int j = 2; j <= k; ++j) {
      double v = 0;
      for (int i = 1; i < j; ++i)
        v += C[j - 1][i - 1] * kappa[i];
      kappa[j] = q * (1. - v);
    }
    if (a < p)
      for (int j = 3; j <= k; j += 2)
        kappa[j] = -kappa[j];
    order = k;
  }
};
struct Table {
  std::vector<Event> saved, spill;
  double b;
  explicit Table(double price) : saved(4096), b(price) {}
  Event *get(int c) {
    if (c >= int(saved.size())) {
      spill.emplace_back();
      spill.back().init(c / b);
      return &spill.back();
    }
    Event &e = saved[c];
    if (!e.p)
      e.init(c / b);
    return &e;
  }
};

inline Poly central(const Poly &cum, int k) {
  Poly a{};
  a[0] = 1;
  for (int j = 2; j <= k; j++)
    for (int i = 2; i <= j; i++)
      a[j] += C[j - 1][i - 1] * cum[i] * a[j - i];
  return a;
}
struct Site {
  double rate;
  Event *event;
};

struct Studio {
  int n, m;
  double eps;
  Clocks grid;
  Table bank;
  std::vector<Site> v;
  explicit Studio(int n, int m, double eps, double b)
      : n(n), m(m), eps(eps), grid(m), bank(b), v(n - m) {}
  double solve(const double *z, const int *cost, double *g, double *info,
               int fixed) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::fill(g, g + n, nan);
    std::fill(info, info + 6, nan);
    info[0] = -1;
    double l = z[0], h = z[0];
    int spills = 0;
    for (int j = 0; j < n; j++) {
      if (!std::isfinite(z[j]) || cost[j] < 1)
        throw std::invalid_argument("Check inputs");
      l = std::min(l, z[j]);
      h = std::max(h, z[j]);
      spills += j >= m && cost[j] >= 4096;
    }
    if (h - l > 120)
      throw std::invalid_argument("Very large log rate range");
    if (m == n) {
      std::fill(g, g + n, 0.);
      std::fill(info, info + 6, 0.);
      info[2] = 1;
      return 1.;
    }
    double smallest = 1.;
    for (int j = 0; j < m; j++)
      smallest = std::min(smallest, grid.r[j] = std::exp(z[j] - h));
    grid.build();
    bank.spill.clear();
    bank.spill.reserve(spills);
    double mu = 0, second = 0, variance = 0, maximum = 0;
    double mu_error = 0, second_error = 0, variance_error = 0;
    for (int j = m; j < n; j++) {
      Event *e = bank.get(cost[j]);
      double r = std::exp(z[j] - h), w = r * e->p;
      compensated(mu, mu_error, w);
      compensated(second, second_error, w * r);
      compensated(variance, variance_error, w * r * e->a);
      maximum = std::max(maximum, r);
      v[j - m] = {r, e};
    }
    double a = grid.scale = std::max({mu, maximum, smallest});
    info[3] = mu * mu / second;
    info[4] = maximum / a;
    info[5] = variance / a / a;
    int k = fixed;
    if (fixed < 0) {
      double lower = grid.at(mu, 0, false)[0];
      info[2] = lower;
      if (!(lower > 1e-250))
        return nan;
      double target = eps * lower;
      // Allocate half to a possible low-rate tail for every permitted order.
      double bad = target / (2 * (K + m + 2));
      double cut = mu - std::sqrt(2 * second * (-std::log(bad)));
      if (cut <= 0) {
        cut = 0.;
        bad = 0.;
      }
      if (a > 1.e17 * (cut + smallest))
        return nan;
      Poly bound{};
      bound[2] = variance / a / a;
      for (int j = 3; j <= K; j++)
        bound[j] = bound[j - 1] * maximum / a;
      auto upper = central(bound, K);
      auto &t = grid.at(cut, K, false);
      for (int degree = 1; degree < K; degree += 2) {
        double moment = upper[degree + 1];
        double pos = (m + degree + 2) * moment;
        double neg = 2 * (degree + 1) * (maximum / a) *
                     std::pow(moment, degree / (degree + 1.));
        double err = std::max(pos, neg) * t[degree + 1] + (K + m + 2) * bad;
        info[1] = err / lower;
        if (err <= target) {
          k = degree;
          break;
        }
      }
      if (k < 0)
        return nan;
    }
    int order = std::max(0, k);
    // Keep A fixed while differentiating. It cancels in every term.
    Poly cum{}, correction{};
    if (order >= 2) {
      for (auto &site : v) {
        site.event->prepare(order);
        double mult = site.rate / a, p = mult * mult;
        for (int j = 2; j <= order; j++) {
          compensated(cum[j], correction[j], site.event->kappa[j] * p);
          p *= mult;
        }
      }
    }
    Poly moment = central(cum, order);
    const auto &t = grid.at(mu, order + 1, true);
    info[0] = order;
    info[2] = t[0];
    Poly coef{};
    double prob = 0;
    std::fill(g, g + m, 0.);
    for (int j = 0; j <= order; j++) {
      double sign = j % 2 ? -1. : 1.;
      prob += sign * moment[j] * t[j];
      for (int p = 0; p < m; p++)
        g[p] += sign * moment[j] * grid.d(j)[p];
      coef[1] -= sign * (j + 1) * moment[j] * t[j + 1];
      for (int i = 2; i <= j; i++)
        coef[i] += i * sign * t[j] * C[j][i] * moment[j - i];
    }
    if (!(prob > 0. && std::isfinite(prob))) {
      info[0] = -1;
      std::fill(g, g + n, nan);
      return nan;
    }
    for (int p = 0; p < m; p++)
      g[p] /= prob;
    for (int i = m; i < n; i++) {
      auto &site = v[i - m];
      double mult = site.rate / a;
      double w = coef[1] * site.event->p * mult, p = mult * mult;
      for (int j = 2; j <= order; j++) {
        w += coef[j] * site.event->kappa[j] * p;
        p *= mult;
      }
      g[i] = w / prob;
    }
    return prob;
  }
};

py::tuple run(Matrix<double> z, Matrix<int> cost, int m, double b, double tol,
              int k) {
  if (z.ndim() != 2 || cost.ndim() != 2 || cost.shape(0) != z.shape(0) ||
      cost.shape(1) != z.shape(1) || z.shape(0) < 1 || z.shape(1) > 5000000 ||
      m < 1 || m > M || z.shape(1) < m || !(b >= 1e-4 && b <= 1e9) ||
      !(tol >= 1e-13 && tol <= 0.25) || k < -1 || k >= K)
    throw std::invalid_argument(
        "Invalid field shape, patience, tolerance or degree");
  int rows = z.shape(0), n = z.shape(1);
  py::array_t<double> prob(rows), grad({rows, n}), info({rows, 6});
  {
    py::gil_scoped_release release;
    Studio net(n, m, tol / (2 * (m + 1)), b);
    for (int i = 0; i < rows; i++)
      prob.mutable_data()[i] =
          net.solve(z.data(i, 0), cost.data(i, 0), grad.mutable_data(i, 0),
                    info.mutable_data(i, 0), k);
  }
  return py::make_tuple(prob, grad, info);
}
PYBIND11_MODULE(_race_moments, m) { m.def("run", &run); }
