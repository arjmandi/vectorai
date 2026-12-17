// Score a continuous chapter trajectory with no access to the source vectors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>

namespace py = pybind11;
namespace {
constexpr int N = 384, R = 8, D = 8, J = 8, K = 9;
constexpr double slack = 2.e-10;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using F = Buf<double>;
using S = Buf<float>;
using B = Buf<bool>;
using I = Buf<int>;
using Vec = std::array<double, R>;
using Vert = std::array<double, K>;
using Part = std::array<Vert, D>;

void need(bool test) {
  if (!test)
    throw std::invalid_argument(
        "Check chapter vectors, coefficients and limits");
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

void check_z(const F &z, int n) {
  need(z.ndim() == 2 && z.shape(1) == N && z.shape(0) >= 1 &&
       z.size() <= 50000000);
  need(2 <= n && n <= 20000 && z.shape(0) * n <= 30000000);
  for (int q = 0; q < z.shape(0); ++q)
    need(std::abs(dot(z.data(q), z.data(q)) - 1.) <= 2.e-10);
}

void inputs(const F &z, const S &basis, const F &control) {
  need(basis.ndim() == 3 && basis.shape(1) == R && basis.shape(2) == N);
  check_z(z, basis.shape(0));
  need(control.ndim() == 4 && control.shape(0) == basis.shape(0) &&
       control.shape(1) == J && control.shape(2) == D && control.shape(3) == K);
}

int piece(double t, Vec &w) {
  need(t >= 0. && t <= 4.);
  t *= J * .25;
  int i = std::min(int(t), J - 1);
  double x = t - i, y = 1. - x;
  double a = x * x, b = y * y, c = a * a, d = b * b;
  w = {d * b * y,       7. * x * d * b,  21. * a * d * y, 35. * a * x * d,
       35. * c * b * y, 21. * c * x * b, 7. * c * a * y,  c * a * x};
  return i;
}

struct Position {
  const float *basis;
  double a[R], left[R], length, delta;
  double sum = 0., lo = -1., hi = 1.;
  bool live = true;
  Position(const float *v, const double *ctrl, const Vec &w) : basis(v) {
    double tmp[K] = {};
    for (int l = 0; l < D; ++l)
      for (int k = 0; k < K; ++k)
        tmp[k] += w[l] * ctrl[K * l + k];
    double s = 0.;
    for (int k = R - 1; k >= 0; --k) {
      left[k] = s;
      a[k] = tmp[k];
      s += a[k] * a[k];
    }
    length = std::sqrt(s);
    delta = tmp[R];
    need(std::isfinite(length) && delta >= 0 && std::isfinite(delta));
  }

  void advance(const double *q, int k, bool bound) {
    sum += a[k] * dot(q, basis + k * N);
    if (!bound || length <= delta)
      return;
    double radius = (std::sqrt(left[k]) + 2 * delta) / length + slack;
    double mid = std::clamp(sum / length, -1., 1.);
    lo = std::max(lo, mid - radius);
    hi = std::min(hi, mid + radius);
    need(lo <= hi + 1.e-12 && std::isfinite(sum));
  }
};

py::tuple point(const F &t, const F &z, const S &basis, const F &control,
                bool adaptive) {
  inputs(z, basis, control);
  need(t.ndim() == 1 && t.size() == z.shape(0));
  const int count = t.size(), n = basis.shape(0);
  I bill({count, 2});
  F scores({count, n});
  B live({count, n});
  std::vector<Position> p;
  p.reserve(n);
  for (int i = 0; i < count; ++i) {
    p.clear();
    Vec w;
    int j = piece(t.data()[i], w);
    for (int c = 0; c < n; ++c)
      p.emplace_back(basis.data(c), control.data(c, j), w);
    int reads = 0, depth = 0;
    for (int k = 0; k < R; ++k) {
      ++depth;
      bool bound = adaptive || k == R - 1;
      double best = -1.;
      for (auto &v : p)
        if (v.live) {
          v.advance(z.data(i), k, bound);
          ++reads;
          best = std::max(best, v.lo);
        }
      if (bound) {
        int survivors = 0;
        for (auto &v : p) {
          if (v.hi < best)
            v.live = false;
          survivors += v.live;
        }
        need(survivors > 0);
        if (survivors == 1)
          break;
      }
    }
    bill.mutable_data(i)[0] = reads;
    bill.mutable_data(i)[1] = depth;
    for (int c = 0; c < n; ++c) {
      live.mutable_data(i)[c] = p[c].live;
      scores.mutable_data(i)[c] =
          std::clamp(p[c].sum / std::max(p[c].length, 1.e-250), -1., 1.);
    }
  }
  return py::make_tuple(live, bill, scores);
}

// Orthogonal-polynomial comparison. Compute projections only once per query,
// even if several values of the parameter are displayed.
F direct(const F &t, const F &z, const S &coeff) {
  need(coeff.ndim() == 3 && coeff.shape(2) == N && coeff.shape(1) <= 11 &&
       coeff.shape(1) >= 1);
  const int n = coeff.shape(0), k = coeff.shape(1);
  check_z(z, n);
  need(t.ndim() == 1 && t.size() == z.shape(0));
  F score({int(t.size()), n});
  for (int i = 0; i < t.size(); ++i) {
    double x = t.data()[i] * .5 - 1.;
    need(std::abs(x) <= 1.);
    double w[11] = {1., x};
    for (int j = 2; j < k; ++j)
      w[j] = 2. * x * w[j - 1] - w[j - 2];
    for (int c = 0; c < n; ++c) {
      double value = 0.;
      for (int j = 0; j < k; ++j)
        value += w[j] * dot(z.data(i), coeff.data(c, j));
      score.mutable_data(i)[c] = value;
    }
  }
  return score;
}

I raster(int count, const F &z, const S &coeff) {
  need(coeff.ndim() == 3 && coeff.shape(2) == N && coeff.shape(1) <= 11 &&
       coeff.shape(1) >= 1 && count >= 2 && count <= 100000);
  int n = coeff.shape(0), k = coeff.shape(1);
  check_z(z, n);
  need(z.shape(0) * count <= 10000000 && z.shape(0) * count * n <= 500000000);
  I winners({int(z.shape(0)), count});
  std::vector<double> basis(k * count);
  for (int v = 0; v < count; ++v) {
    double x = 2. * v / (count - 1) - 1.;
    double *w = basis.data() + k * v;
    w[0] = 1.;
    if (k > 1)
      w[1] = x;
    for (int j = 2; j < k; ++j)
      w[j] = 2. * x * w[j - 1] - w[j - 2];
  }
  std::vector<double> table(n * k);
  for (int i = 0; i < z.shape(0); ++i) {
    for (int j = 0; j < n * k; ++j)
      table[j] = dot(z.data(i), coeff.data() + j * N);
    for (int v = 0; v < count; ++v) {
      const double *w = basis.data() + v * k;
      int winner = -1;
      double best = -std::numeric_limits<double>::infinity();
      for (int c = 0; c < n; ++c) {
        double value = 0.;
        for (int j = 0; j < k; ++j)
          value += w[j] * table[c * k + j];
        if (value > best) {
          winner = c;
          best = value;
        }
      }
      need(winner >= 0);
      winners.mutable_data(i)[v] = winner;
    }
  }
  return winners;
}

// Continuous path. All times are integers in units of 4/32768. Retiring a
// chapter eliminates it from every subinterval of the current segment.
constexpr int maxdepth = 12, length = J << maxdepth;
struct Segment {
  int chapter;
  Part v;
  double hi;

  double lower(const Vec &z) {
    Vec test{};
    for (const auto &row : v)
      for (int k = 0; k < R; ++k)
        test[k] += row[k];
    double norm = 0.;
    for (double c : test)
      norm += c * c;
    hi = 1.;
    if (norm < 1.e-200)
      return -1.;
    double scale = 1. / std::sqrt(norm);
    for (auto &c : test)
      c *= scale;
    double lo = 1., upper = -1.;
    for (const auto &a : v) {
      double num = 0., low = 0., sq = 0.;
      for (int k = 0; k < R; ++k) {
        num += z[k] * a[k];
        low += a[k] * test[k];
        sq += a[k] * a[k];
      }
      const double e = a[R];
      low -= e;
      if (low <= 0.)
        return -1.;
      const double high = std::sqrt(sq) + e;
      lo = std::min(lo, (num - e) / (num - e <= 0. ? low : high));
      upper = std::max(upper, (num + e) / (num + e >= 0. ? low : high));
    }
    hi = std::min(1., upper + slack);
    lo = std::max(-1., lo - slack);
    need(lo <= hi);
    return lo;
  }

  void split(Segment &a, Segment &b) const {
    a.chapter = b.chapter = chapter;
    auto tmp = v;
    for (int i = 0; i < D; ++i) {
      a.v[i] = tmp[0];
      b.v[D - 1 - i] = tmp[D - 1 - i];
      for (int j = 0; j < D - 1 - i; ++j)
        for (int k = 0; k < K; ++k)
          tmp[j][k] = (tmp[j][k] + tmp[j + 1][k]) * .5;
    }
  }
};

using Leaf = std::array<int, 5>;
struct Search {
  int limit;
  bool adaptive;
  std::vector<Vec> dots;
  std::array<std::vector<Segment>, maxdepth + 1> next, right;
  std::vector<Leaf> leaves;
  int *cost;

  Search(int max, bool active, int n) : limit(max), adaptive(active), dots(n) {
    need(max >= 0 && max <= maxdepth);
    for (int d = 0; d <= max; ++d) {
      next[d].reserve(n);
      right[d].reserve(n);
    }
  }

  void visit(std::vector<Segment> &v, int depth, int start) {
    const int width = 1 << (maxdepth - depth);
    double best = -1.;
    int live = 0, choice = -1;
    if (adaptive || depth == limit) {
      cost[2 * depth] += 1;
      cost[2 * depth + 1] += int(v.size());
      for (auto &p : v)
        best = std::max(best, p.lower(dots[p.chapter]));
      for (const auto &p : v)
        if (p.hi >= best) {
          ++live;
          choice = p.chapter;
        }
      need(live > 0);
      if (live == 1 || depth == limit) {
        need(leaves.size() < 15000000);
        leaves.push_back(
            {start, start + width, live == 1 ? choice : -1, live, depth});
        return;
      }
    } else {
      live = int(v.size());
    }
    auto &left_child = next[depth + 1];
    auto &right_child = right[depth + 1];
    left_child.resize(live);
    right_child.resize(live);
    int i = 0;
    for (const auto &p : v)
      if (!adaptive || p.hi >= best) {
        p.split(left_child[i], right_child[i]);
        ++i;
      }
    visit(left_child, depth + 1, start);
    visit(right_child, depth + 1, start + width / 2);
  }

  void run(const double *q, const S &basis, const F &control, int *counts) {
    cost = counts;
    std::fill_n(cost, (limit + 1) * 2, 0);
    int n = int(dots.size());
    for (int c = 0; c < n; ++c) {
      for (int k = 0; k < R; ++k) {
        dots[c][k] = dot(q, basis.data(c, k));
        need(std::isfinite(dots[c][k]));
      }
    }
    next[0].resize(n);
    for (int j = 0; j < J; ++j) {
      for (int c = 0; c < n; ++c) {
        auto &p = next[0][c];
        p.chapter = c;
        for (int l = 0; l < D; ++l)
          std::copy_n(control.data(c, j, l), K, p.v[l].begin());
      }
      visit(next[0], 0, j << maxdepth);
    }
  }
};

py::tuple path(const F &z, const S &basis, const F &control, int level,
               bool active) {
  inputs(z, basis, control);
  need(level >= 0 && level <= maxdepth);
  int count = z.shape(0), n = basis.shape(0);
  need(std::int64_t(n) * (J << level) <= 1000000000);
  for (int i = 0; i < control.size(); ++i)
    need(std::isfinite(control.data()[i]) &&
         (i % K != R || control.data()[i] >= 0));
  I costs({count, level + 1, 2});
  I ptr(count + 1);
  Search s(level, active, n);
  ptr.mutable_data()[0] = 0;
  for (int i = 0; i < count; ++i) {
    s.run(z.data(i), basis, control, costs.mutable_data(i));
    ptr.mutable_data()[i + 1] = int(s.leaves.size());
  }
  I leaves({int(s.leaves.size()), 5});
  for (size_t j = 0; j < s.leaves.size(); ++j)
    std::copy_n(s.leaves[j].data(), 5, leaves.mutable_data(j));
  return py::make_tuple(ptr, leaves, costs);
}

// Increasing grid, shared by every query. No assumption about stored winners.
I lookup(int count, const I &ptr, const I &leaves) {
  need(ptr.ndim() == 1 && ptr.size() >= 2 && ptr.size() <= 1000000 &&
       leaves.ndim() == 2 && leaves.shape(1) == 5 && ptr.data()[0] == 0 &&
       count >= 2 && count <= 100000 && ptr.size() * count <= 20000000);
  I answer({int(ptr.size()) - 1, count});
  for (int i = 0; i + 1 < ptr.size(); ++i) {
    int pos = ptr.data()[i], end = ptr.data()[i + 1];
    need(pos >= 0 && end <= leaves.shape(0) && pos < end &&
         leaves.data(pos)[0] == 0 && leaves.data(end - 1)[1] == length);
    for (int j = 0; j < count; ++j) {
      int tick = int(std::int64_t(j) * length / (count - 1));
      while (pos + 1 < end && leaves.data(pos)[1] <= tick)
        ++pos;
      answer.mutable_data(i)[j] = leaves.data(pos)[2];
    }
  }
  return answer;
}
} // namespace

PYBIND11_MODULE(_bend, m) {
  m.def("point", &point);
  m.def("direct", &direct);
  m.def("raster", &raster);
  m.def("path", &path);
  m.def("lookup", &lookup);
}
