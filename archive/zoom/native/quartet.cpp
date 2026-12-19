// An adaptive four-clique sum for nonnegative edge affinities.
// Retired rows contribute to all four columns. Only memberships are certified.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
template <class T>
using A = py::array_t<T, py::array::c_style | py::array::forcecast>;
using D = A<double>;
using I = A<int>;
using Vec = std::vector<double>;
using Keys = std::vector<int>;

static long long choose(int n, int degree) {
  long long t = 1;
  for (int k = 1; k <= degree; ++k)
    t = t * (n - k + 1) / k;
  return t;
}

struct Trial {
  int m;
  Vec h, cube, degree, rest, upper, accumulated, lower, block;
  Keys id, rank;
  double factor;
  Trial(int n)
      : m(n), h(n * n), cube(n * n), degree(n), rest(n), upper(n),
        accumulated(n), lower(n), block(n), id(n), rank(n) {}
  void start(const double *x, double c) {
    factor = c;
    if (!std::isfinite(c) || c < 0 || c > 1.00001)
      throw std::invalid_argument("Check count weight");
    std::iota(id.begin(), id.end(), 0);
    std::iota(rank.begin(), rank.end(), 0);
    std::fill(accumulated.begin(), accumulated.end(), 0.);
    for (int i = 0; i < m; ++i) {
      h[i * m + i] = cube[i * m + i] = 0.;
      for (int j = i + 1; j < m; ++j) {
        double a = x[i * m + j];
        if (a < 0 || a > 1.e20 || !std::isfinite(a))
          throw std::invalid_argument("Check affinities");
        h[i * m + j] = h[j * m + i] = a;
        cube[i * m + j] = cube[j * m + i] = a * a * a;
      }
    }
  }

  // Three perfect matchings bound the product of six affinities AM-GM.
  void bound(int begin, bool tight) {
    std::fill(rest.begin(), rest.end(), 0.);
    if (m - begin < 4 || factor == 0)
      return;
    double total = 0;
    for (int i = begin; i < m; ++i) {
      const auto v = cube.data() + id[i] * m;
      double d = 0;
      for (int j = begin; j < m; ++j)
        d += v[id[j]];
      degree[id[i]] = d;
      total += d * .5;
    }
    // Positive slack for cancellation in total - d_i - d_j + edge.
    double protect = total * 5.e-11;
    for (int a = begin; a < m; ++a) {
      int i = id[a];
      double other = total - degree[i] + protect;
      double cap = 0;
      if (tight) {
        auto c = cube.data() + i * m;
        for (int b = begin; b < m; ++b) {
          int j = id[b];
          cap += c[j] * std::max(0., other - degree[j] + c[j]);
        }
      } else
        cap = degree[i] * std::max(0., other);
      rest[i] = factor * cap * (1. + 5.e-11) / 3.;
    }
  }

  void swap(int a, int b) {
    if (a == b)
      return;
    std::swap(id[a], id[b]);
    for (int k = 0; k < m; ++k)
      std::swap(h[m * a + k], h[m * b + k]);
    for (int k = 0; k < m; ++k)
      std::swap(h[m * k + a], h[m * k + b]);
  }
  void expand(int i) {
    double base = 0;
    auto wi = h.data() + i * m;
    for (int j = i + 1; j < m - 2; ++j) {
      double pair = 0;
      auto wj = h.data() + j * m;
      for (int k = j + 1; k < m; ++k)
        block[k] = wi[k] * wj[k];
      for (int k = j + 1; k < m - 1; ++k) {
        double tri = wi[j] * block[k], add = 0;
        auto wk = h.data() + k * m;
        for (int l = k + 1; l < m; ++l) {
          double x = tri * block[l] * wk[l];
          accumulated[l] += x;
          add += x;
        }
        accumulated[k] += add;
        pair += add;
      }
      accumulated[j] += pair;
      base += pair;
    }
    accumulated[i] += base;
  }
  void promote(int begin, int target) {
    auto p = std::find(id.begin() + begin, id.end(), target);
    if (p == id.end())
      throw std::runtime_error("Missing active row");
    int j = p - id.begin();
    swap(begin, j);
    std::swap(accumulated[begin], accumulated[j]);
    expand(begin);
  }

  // Physical position in h and accumulated can differ from immutable vertex ID.
  void scores(const double *first) {
    for (int i = 0; i < m; ++i) {
      auto u = id[i];
      lower[u] = first[u] + factor * accumulated[i];
      upper[u] = lower[u] + rest[u];
      if (!std::isfinite(upper[u]) || first[u] < 0)
        throw std::invalid_argument("Invalid base");
    }
    std::sort(rank.begin(), rank.end(), [&](int a, int b) {
      return lower[a] > lower[b] || (lower[a] == lower[b] && a < b);
    });
  }
};

static D envelope(D weights, bool tight) {
  if (weights.ndim() != 3 || weights.shape(0) == 0 ||
      weights.shape(1) != weights.shape(2) || weights.shape(1) < 4 ||
      weights.shape(1) > 1024)
    throw std::invalid_argument("Check batch shape");
  int n = weights.shape(0), m = weights.shape(1);
  D out({n, m});
  Trial s(m);
  for (int j = 0; j < n; ++j) {
    s.start(weights.data() + j * m * m, 1.);
    s.bound(0, tight);
    std::copy(s.rest.begin(), s.rest.end(), out.mutable_data() + j * m);
  }
  return out;
}

static py::tuple decide(D weights, D prior, D factor, I depths, int how,
                        int period, bool tight) {
  if (weights.ndim() != 3 || weights.shape(0) == 0 ||
      weights.shape(1) != weights.shape(2) || weights.shape(1) < 4 ||
      weights.shape(1) > 1024 || prior.ndim() != 2 ||
      prior.shape(0) != weights.shape(0) ||
      prior.shape(1) != weights.shape(1) || factor.ndim() != 1 ||
      factor.size() != weights.shape(0) || depths.ndim() != 1 ||
      !depths.size() || how < 0 || how > 2 || period < 1)
    throw std::invalid_argument("Check shape and policy");
  int n = weights.shape(0), m = weights.shape(1);
  for (int i = 0; i < depths.size(); ++i)
    if (depths.data()[i] <= 0 || depths.data()[i] > m)
      throw std::invalid_argument("Invalid depth");
  D lows({n, m}), highs({n, m});
  A<long long> stats({n, 4});
  auto report = stats.mutable_unchecked<2>();
  Trial a(m);
  for (int row = 0; row < n; ++row) {
    auto x = weights.data() + row * m * m;
    auto first = prior.data() + row * m;
    a.start(x, factor.data()[row]);
    int begin = 0, checks = 0;
    bool fallback = false;
    for (;;) {
      a.bound(begin, tight);
      a.scores(first);
      ++checks;
      int candidate = -1;
      double impact = -1.;
      bool complete = true;
      for (int u = 0; u < depths.size(); ++u) {
        int k = depths.data()[u];
        if (k == m)
          continue;
        double border = a.lower[a.rank[k - 1]];
        for (int t = k; t < m; ++t) {
          int v = a.rank[t];
          double slack = 2.e-13 + 2.e-9 * (border + a.upper[v]);
          if (a.upper[v] + slack >= border) {
            complete = false;
            if (a.rest[v] > 0) {
              double urgency = (a.upper[v] + slack - border) / (border + slack);
              if (urgency > impact) {
                impact = urgency;
                candidate = v;
              }
            }
          }
        }
      }
      if (complete)
        break;
      if (m - begin < 4 || candidate < 0) {
        // Very small gaps can be smaller than the numerical safety pad.
        // Ask the caller to use the original dense accumulation order.
        fallback = true;
        break;
      }
      int next = std::min(m - 3, begin + period);
      for (; begin < next; ++begin) {
        int target = a.id[begin];
        if (how == 2 && candidate >= 0) {
          target = candidate;
          candidate = -1;
        } else if (how != 0) {
          for (int i = begin + 1; i < m; ++i)
            if (a.rest[a.id[i]] > a.rest[target])
              target = a.id[i];
        }
        a.promote(begin, target);
      }
    }
    std::copy(a.lower.begin(), a.lower.end(), lows.mutable_data() + row * m);
    std::copy(a.upper.begin(), a.upper.end(), highs.mutable_data() + row * m);
    report(row, 0) = begin;
    report(row, 1) = checks;
    report(row, 2) = choose(m, 4) - choose(m - begin, 4);
    report(row, 3) = fallback;
  }
  return py::make_tuple(lows, highs, stats);
}
PYBIND11_MODULE(_quartet, m) {
  m.def("envelope", &envelope);
  m.def("decide", &decide);
}
