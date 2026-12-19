// Calculate total discounted utility on a path of independent inspection
// probabilities. The off/on law is common to all candidates. For the count
// polynomial of the rivals, an ODD transform length prevents a zero divisor.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
constexpr int MAX_M = 160;
constexpr int MAX_B = 512;
constexpr int MAX_F = MAX_M / 2;
struct Atom {
  double ratio, off, on;
  int ordinal;
  bool free;
};
struct Event {
  double height, mass;
  int atom;
};
struct Frame {
  double payoff;
  std::array<double, MAX_F> rx, ry, ix, iy;
};
struct Grid {
  int m, k, nfreq, bins;
  double singular = 0., constant = 0.;
  std::vector<double> law0, law1, d, time;
  std::vector<Atom> atoms;
  std::vector<double> init_x, init_y;
  std::vector<Frame> tab;
  Grid(int size, Vec off, Vec on, Vec disc, Vec times)
      : m(size), k(int(disc.size())), nfreq(size / 2), bins(int(off.size())) {
    if (m < 1 || m > 64 || off.ndim() != 1 || on.ndim() != 1 || bins < 1 ||
        bins > MAX_B || bins != on.size() || disc.ndim() != 1 || k < 1 ||
        k > 32 || times.ndim() != 1 || times.size() < 1 ||
        times.size() > 2048 || times.size() * (bins + 1) > 65000)
      throw std::invalid_argument("Check field or grid dimensions");
    k = std::min(m, k);
    d.assign(disc.data(), disc.data() + k);
    d.push_back(0.);
    for (int j = 0; j < k; ++j) {
      if (!std::isfinite(d[j]) || d[j] < d[j + 1])
        throw std::invalid_argument("Expected nonincreasing discounts");
    }
    time.assign(times.data(), times.data() + times.size());
    for (double t : time)
      if (!(t >= 0. && t <= 1.))
        throw std::invalid_argument("Invalid time");
    law0.assign(off.data(), off.data() + bins);
    law1.assign(on.data(), on.data() + bins);
    for (int j = 0; j < bins; ++j) {
      double a = law0[j], b = law1[j];
      if (!(a >= 0. && b >= 0.) || !std::isfinite(a + b))
        throw std::invalid_argument("Invalid law");
      if (!a) {
        singular += b;
        continue;
      }
      if (b > 0.) {
        if (!std::isfinite(b / a))
          throw std::invalid_argument("Unsupported likelihood ratio");
        atoms.push_back({b / a, a, b, j, false});
      }
    }
    for (const auto &v : {law0, law1}) {
      double mass = std::accumulate(v.begin(), v.end(), 0.);
      if (std::abs(mass - 1.) > 1e-11)
        throw std::invalid_argument("Normalize the laws");
    }
    if (std::any_of(time.begin(), time.end(), [](double t) { return t < 1.; }))
      atoms.push_back({1., 1., 1., bins, true});
    std::sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) {
      return a.ratio > b.ratio || (a.ratio == b.ratio && a.ordinal < b.ordinal);
    });
    int n = 2 * nfreq + 1;
    double pi = std::acos(-1.);
    constant = std::accumulate(d.begin(), d.end(), 0.) / n;
    init_x.resize(nfreq);
    init_y.resize(nfreq);
    std::array<std::complex<double>, MAX_F> root{};
    for (int j = 0; j < nfreq; ++j) {
      double angle = 2. * pi * (j + 1) / n;
      root[j] = std::polar(1., angle) - 1.;
      std::complex<double> val = 0.;
      for (int i = 0; i < k; ++i)
        val += std::polar(d[i], -angle * i);
      init_x[j] = val.real() * 2. / n;
      init_y[j] = val.imag() * 2. / n;
    }
    tab.resize(time.size() * atoms.size());
    int ptr = 0;
    for (double t : time) {
      double p = 0.;
      for (auto &a : atoms) {
        double rate = a.free ? 1. - t : t;
        double next = p + rate * a.off;
        Frame &f = tab[ptr++];
        f.payoff = rate * a.on;
        for (int j = 0; j < nfreq; ++j) {
          auto inverse = 1. / (1. + p * root[j]);
          auto update = (1. + next * root[j]) * inverse;
          f.rx[j] = update.real();
          f.ry[j] = update.imag();
          f.ix[j] = inverse.real();
          f.iy[j] = -inverse.imag();
        }
        p = next;
      }
    }
  }

  // The usual insertion hinge written as a positive sum on both sides.
  void starts(const double *p, double *gradient, double &base) const {
    std::array<int, MAX_M> perm;
    std::iota(perm.begin(), perm.begin() + m, 0);
    std::sort(perm.begin(), perm.begin() + m,
              [&](int i, int j) { return p[i] > p[j]; });
    base = 0.;
    for (int i = 0; i < k; ++i)
      base += p[perm[i]] * d[i];
    for (int r = 0; r < m; ++r) {
      int i = perm[r];
      double v = p[i], rate = 0.;
      for (int j = 0; j < std::min(k, m - 1); ++j) {
        double u = p[perm[j + (j >= r)]];
        // At a tie either expression gives the variation distance.
        double s = 0.;
        if (u < v) {
          for (int h = 0; h < bins; ++h)
            s += std::max(u * law0[h] - v * law1[h], 0.);
        } else {
          for (int h = 0; h < bins; ++h)
            s += std::max(v * law1[h] - u * law0[h], 0.);
        }
        rate += (d[j] - d[j + 1]) * s;
      }
      gradient[i] = rate;
    }
  }

  template <int K>
  double value(const std::vector<Event> &events, int r, double outside) const {
    const int nk = K ? K : nfreq;
    std::array<double, MAX_F> x, y;
    std::copy_n(init_x.data(), nk, x.data());
    std::copy_n(init_y.data(), nk, y.data());
    double total = outside * time[r] * d[0];
    if (events.empty())
      return total;
    auto frames = tab.data() + r * atoms.size();
    for (const auto &e : events) {
      const auto &f = frames[e.atom];
      if (!f.payoff)
        continue;
      double sum = constant;
      // Grouping four terms allows vectorization without fast-math.
      double sx = 0., sy = 0., sz = 0., sw = 0.;
      int j = 0;
      for (; j + 3 < nk; j += 4) {
        sx += x[j] * f.ix[j] + y[j] * f.iy[j];
        sy += x[j + 1] * f.ix[j + 1] + y[j + 1] * f.iy[j + 1];
        sz += x[j + 2] * f.ix[j + 2] + y[j + 2] * f.iy[j + 2];
        sw += x[j + 3] * f.ix[j + 3] + y[j + 3] * f.iy[j + 3];
      }
      sum += (sx + sy) + (sz + sw);
      for (; j < nk; ++j)
        sum += x[j] * f.ix[j] + y[j] * f.iy[j];
      total += sum * e.mass * f.payoff;
      for (int l = 0; l < nk; ++l) {
        double re = x[l], im = y[l];
        x[l] = re * f.rx[l] - im * f.ry[l];
        y[l] = re * f.ry[l] + im * f.rx[l];
      }
    }
    return total;
  }

  py::tuple run(Vec prior) const {
    if (prior.ndim() != 2 || prior.shape(0) < 1 || prior.shape(1) != m ||
        prior.shape(0) * int64_t(time.size()) > 50000000)
      throw std::invalid_argument("Invalid input shape");
    int n = int(prior.shape(0));
    Vec v({n, int(time.size())}), grad({n, m}), base(n);
    {
      py::gil_scoped_release release;
      std::vector<Event> events;
      events.reserve(m * atoms.size());
      for (int row = 0; row < n; ++row) {
        const double *p = prior.data() + row * m;
        double certain = 0., mass = 0.;
        events.clear();
        for (int j = 0; j < m; ++j) {
          if (!std::isfinite(p[j]) || p[j] < 0.)
            throw std::invalid_argument("Invalid mass");
          if (!p[j])
            continue;
          mass += p[j];
          certain += p[j] * singular;
          for (int l = 0; l < int(atoms.size()); ++l)
            events.push_back({p[j] * atoms[l].ratio, p[j], l});
        }
        if (mass > 1. + 1e-11)
          throw std::invalid_argument("Invalid mass sum");
        starts(p, grad.mutable_data() + row * m, base.mutable_data()[row]);
        // A tie among candidates has no effect on total discounted reward.
        // Keep per-site events in original order for the Fourier update.
        std::sort(events.begin(), events.end(),
                  [](const Event &a, const Event &b) {
                    return a.height > b.height ||
                           (a.height == b.height && a.atom < b.atom);
                  });
        for (int l = 0; l < int(time.size()); ++l) {
          double ans = time[l] == 0.
                           ? base.data()[row]
                           : (nfreq == 16 ? value<16>(events, l, certain)
                                          : value<0>(events, l, certain));
          v.mutable_data()[row * time.size() + l] = ans;
        }
      }
    }
    return py::make_tuple(base, grad, v);
  }
};

// Projection onto a capped simplex. At every update the sign of the residual
// proves that all currently clamped members on one side must stay clamped.
void one(int n, const double *x, const double *lo, const double *hi,
         double target, double *y) {
  if (!std::isfinite(target))
    throw std::invalid_argument("Nonfinite target");
  std::array<int, MAX_M> active;
  double low = 0., high = 0.;
  for (int j = 0; j < n; ++j) {
    if (!std::isfinite(x[j]) || !std::isfinite(lo[j]) ||
        !std::isfinite(hi[j]) || lo[j] > hi[j] + 1e-13)
      throw std::invalid_argument("Invalid projection box");
    active[j] = j;
    low += lo[j];
    high += hi[j];
  }
  const double eps = 2e-15 * (1 + std::abs(target));
  if (target < low - 1e-10 || target > high + 1e-10)
    throw std::invalid_argument("Empty slice");
  if (target <= low) {
    std::copy_n(lo, n, y);
    return;
  }
  if (target >= high) {
    std::copy_n(hi, n, y);
    return;
  }
  for (int count = n; count > 0;) {
    double shift = target;
    for (int j = 0; j < count; ++j)
      shift -= x[active[j]];
    shift /= count;
    double sum = 0.;
    for (int j = 0; j < count; ++j) {
      int i = active[j];
      y[i] = std::max(lo[i], std::min(hi[i], x[i] + shift));
      sum += y[i];
    }
    if (std::abs(sum - target) < eps)
      return;
    bool reduce = sum > target;
    int next = 0;
    for (int j = 0; j < count; ++j) {
      int i = active[j];
      if ((reduce && x[i] + shift <= lo[i]) ||
          (!reduce && x[i] + shift >= hi[i]))
        target -= y[i];
      else
        active[next++] = i;
    }
    if (next == count)
      return;
    count = next;
  }
}
Vec project(Vec x, Vec lo, Vec hi, Vec target) {
  if (x.ndim() != 2 || x.shape(0) < 1 || x.shape(1) < 1 || x.shape(1) > MAX_M ||
      x.shape(0) > 50000000 || lo.ndim() != 2 || hi.ndim() != 2 ||
      target.ndim() != 1 || lo.shape(0) != x.shape(0) ||
      lo.shape(1) != x.shape(1) || hi.shape(0) != x.shape(0) ||
      hi.shape(1) != x.shape(1) || target.size() != x.shape(0))
    throw std::invalid_argument("Check box dimensions");
  Vec y({x.shape(0), x.shape(1)});
  int n = int(x.shape(1));
  {
    py::gil_scoped_release release;
    for (long j = 0; j < x.shape(0); ++j) {
      long i = j * n;
      one(n, x.data() + i, lo.data() + i, hi.data() + i, target.data()[j],
          y.mutable_data() + i);
    }
  }
  return y;
}
} // namespace
PYBIND11_MODULE(_conserve, m) {
  py::class_<Grid>(m, "Grid")
      .def(py::init<int, Vec, Vec, Vec, Vec>())
      .def("run", &Grid::run);
  m.def("project", &project);
}
