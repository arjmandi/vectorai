// All marginals from jumps in a site's own multiplier of a shared Fourier
// integral. The paid outcome and the skip atom are present even at depths zero
// and one.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
using Z = std::complex<double>;
constexpr int WIDTH = 64;
constexpr int FREQ = WIDTH / 2;

struct Atom {
  double ratio, mass;
  int tie;
  bool skip;
};
struct Event {
  double price;
  int ordinal, site;
};
inline bool before(const Event &a, const Event &b) {
  return a.price < b.price || (a.price == b.price && a.ordinal < b.ordinal);
}
// Group by the exponent and four leading mantissa bits. Equal coarse keys
// are always compared at full precision. The tail and degenerate cases
// use the comparison sort. The numerical result never uses a rounded key.
inline void ordered(std::vector<Event> &events) {
  const int count = int(events.size());
  if (count < 64 || count > 1100 || !std::numeric_limits<double>::is_iec559 ||
      sizeof(double) != sizeof(uint64_t)) {
    std::sort(events.begin(), events.end(), before);
    return;
  }
  constexpr int BINS = 512;
  int bins[BINS] = {}, group[1100];
  Event scratch[1100];
  for (int j = 0; j < count; ++j) {
    uint64_t raw = 0;
    std::memcpy(&raw, &events[j].price, sizeof(double));
    int b = std::clamp(int(raw >> 48) - (1023 - 24) * 16, 0, BINS - 1);
    group[j] = b;
    ++bins[b];
  }
  int used = 0;
  for (int &b : bins) {
    if (b > 48) {
      std::sort(events.begin(), events.end(), before);
      return;
    }
    int x = b;
    b = used;
    used += x;
  }
  for (int j = 0; j < count; ++j)
    scratch[bins[group[j]]++] = events[j];
  for (int j = 0; j < count; ++j) {
    auto x = scratch[j];
    int i = j;
    while (i > 0 && before(x, events[i - 1])) {
      events[i] = events[i - 1];
      --i;
    }
    events[i] = x;
  }
}
struct alignas(32) Components {
  double x[FREQ], y[FREQ];
};
struct alignas(32) Transition {
  Components jump, ratio;
};

struct Solver {
  int m, l, points;
  bool reduce;
  double singular = 0., factor = 0.;
  std::vector<Atom> atoms;
  std::vector<double> movement;
  std::vector<Components> first;
  std::vector<Transition> table;

  Solver(int size, Vec off, Vec on, Vec disc, Vec times, Vec weights)
      : m(size), l(size / 2), points(int(times.size())),
        reduce(weights.size() > 0) {
    if (size < 1 || size > WIDTH || off.ndim() != 1 || on.ndim() != 1 ||
        off.size() < 1 || off.size() > 512 || off.size() != on.size() ||
        disc.ndim() != 1 || disc.size() < 1 || disc.size() > 32 ||
        times.ndim() != 1 || points < 1 || points > 1024 ||
        weights.ndim() != 1 || (reduce && weights.size() != times.size()) ||
        times.size() * (off.size() + 1) > 65536)
      throw std::invalid_argument("Check solver dimensions");
    const int bins = int(off.size());
    for (int i = 0; i < bins; ++i) {
      const double a = off.data()[i], b = on.data()[i];
      if (!(a >= 0. && b >= 0.) || !std::isfinite(a + b))
        throw std::invalid_argument("Invalid atom");
      if (!a) {
        singular += b;
        continue;
      }
      if (!std::isfinite(b / a))
        throw std::invalid_argument("Unsupported likelihood ratio");
      atoms.push_back({b / a, a, i, false});
    }
    auto check = [](const Vec &v) {
      if (std::abs(std::accumulate(v.data(), v.data() + v.size(), 0.) - 1.) >
          1e-11)
        throw std::invalid_argument("Unnormalized law or integration weights");
    };
    check(off);
    check(on);
    if (reduce)
      check(weights);
    atoms.push_back({1., 0., bins, true});
    std::sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) {
      return a.ratio < b.ratio || (a.ratio == b.ratio && a.tie < b.tie);
    });
    // At an atom, a paid event below the prior increases the chance of
    // flipping sides of the threshold. An event above the prior reduces it.
    bool ahead = true;
    size_t skip = 0;
    double before = 0., after = 0.;
    for (auto item : atoms) {
      if (item.skip) {
        skip = movement.size();
        ahead = false;
      }
      if (ahead)
        before += item.mass;
      else
        after += item.mass;
      movement.push_back(ahead ? item.mass : -item.mass);
    }
    movement[skip] = after - before;
    int k = std::min<int>(m, disc.size());
    const int count = 2 * l + 1;
    double mean = 0.;
    for (int i = 0; i < k; ++i) {
      double d = disc.data()[i];
      if (!(d >= 0.) || !std::isfinite(d) || (i && d > disc.data()[i - 1]))
        throw std::invalid_argument("Invalid discount sequence");
      mean += d / count;
    }
    // Integral of delta_i over height is -p_i times singular mass.
    factor = (disc.data()[0] - mean) * singular;
    first.resize(points);
    table.resize(points * atoms.size());
    const double pi = std::acos(-1.);
    for (int h = 0; h < points; ++h) {
      double t = times.data()[h];
      double wt = reduce ? weights.data()[h] : 1.;
      if (!(t >= 0. && t <= 1. && wt >= 0.) || !std::isfinite(wt))
        throw std::invalid_argument("Check abscissae and weights");
      for (int j = 0; j < l; ++j) {
        double angle = 2 * pi * (j + 1) / count;
        Z root = std::polar(1., angle), z = root - 1.;
        Z f = 0.;
        for (int rank = 0; rank < k; ++rank)
          f += std::polar(disc.data()[rank], -angle * rank);
        // At the left boundary all sites exceed the threshold.
        Z start = (2. * wt / count) * f * std::polar(1., angle * m);
        first[h].x[j] = start.real();
        first[h].y[j] = start.imag();
        Z after = 1.;
        // Compute small tail masses directly, without 1 - cdf.
        double paid = 0., free = 0.;
        for (int a = int(atoms.size()) - 1; a >= 0; --a) {
          auto atom = atoms[a];
          // (delta_before/F_before - delta_after/F_after) in stable form.
          Z jump = atom.skip ? -(1. + paid * z) : atom.mass * (1. + free * z);
          paid += atom.mass;
          if (atom.skip)
            free = 1.;
          Z before = 1. + ((1. - t) * free + t * paid) * z;
          auto &s = table[h * atoms.size() + a];
          Z ratio = after / before;
          jump /= before * after;
          s.ratio.x[j] = ratio.real();
          s.ratio.y[j] = ratio.imag();
          s.jump.x[j] = jump.real();
          s.jump.y[j] = -jump.imag();
          after = before;
        }
      }
    }
  }

  template <int K>
  void sweep(const std::vector<Event> &order, int h, double *dest) const {
    int n = K ? K : l;
    const Transition *step = table.data() + h * atoms.size();
    Components p = first[h];
    Components sum{};
    double prev = 0.;
    for (const auto &item : order) {
      const auto &s = step[item.ordinal];
      const double w = item.price - prev;
      prev = item.price;
      for (int i = 0; i < n; ++i) {
        double x = p.x[i], y = p.y[i];
        sum.x[i] += w * x;
        sum.y[i] += w * y;
        p.x[i] = x * s.ratio.x[i] - y * s.ratio.y[i];
        p.y[i] = x * s.ratio.y[i] + y * s.ratio.x[i];
      }
      double a = 0., b = 0., c = 0., d = 0.;
      int j = 0;
      for (; j + 3 < n; j += 4) {
        a += sum.x[j] * s.jump.x[j] + sum.y[j] * s.jump.y[j];
        b += sum.x[j + 1] * s.jump.x[j + 1] + sum.y[j + 1] * s.jump.y[j + 1];
        c += sum.x[j + 2] * s.jump.x[j + 2] + sum.y[j + 2] * s.jump.y[j + 2];
        d += sum.x[j + 3] * s.jump.x[j + 3] + sum.y[j + 3] * s.jump.y[j + 3];
      }
      double ans = (a + b) + (c + d);
      for (; j < n; ++j)
        ans += sum.x[j] * s.jump.x[j] + sum.y[j] * s.jump.y[j];
      dest[item.site] += ans;
    }
  }
#if defined(__aarch64__) && defined(__ARM_NEON)
  // Half the positive frequencies at once to keep their products and
  // accumulated integrals in registers on 64-bit ARM.
  void packed(const std::vector<Event> &order, int h, double *dest) const {
    const Transition *step = table.data() + h * atoms.size();
    for (int start = 0; start < 16; start += 8) {
      float64x2_t px[4], py[4], sx[4], sy[4];
      for (int i = 0; i < 4; ++i) {
        px[i] = vld1q_f64(first[h].x + start + 2 * i);
        py[i] = vld1q_f64(first[h].y + start + 2 * i);
        sx[i] = sy[i] = vdupq_n_f64(0.);
      }
      double prev = 0.;
      for (const auto &item : order) {
        const auto &s = step[item.ordinal];
        const double w = item.price - prev;
        prev = item.price;
        float64x2_t v[4];
        for (int i = 0; i < 4; ++i) {
          const int j = start + 2 * i;
          auto x = px[i], y = py[i];
          sx[i] = vfmaq_n_f64(sx[i], x, w);
          sy[i] = vfmaq_n_f64(sy[i], y, w);
          auto cx = vld1q_f64(s.ratio.x + j);
          auto cy = vld1q_f64(s.ratio.y + j);
          px[i] = vfmsq_f64(vmulq_f64(cx, x), cy, y);
          py[i] = vfmaq_f64(vmulq_f64(cx, y), cy, x);
          auto ax = vld1q_f64(s.jump.x + j);
          auto ay = vld1q_f64(s.jump.y + j);
          v[i] = vfmaq_f64(vmulq_f64(ax, sx[i]), ay, sy[i]);
        }
        dest[item.site] +=
            vaddvq_f64(vaddq_f64(vaddq_f64(v[0], v[1]), vaddq_f64(v[2], v[3])));
      }
    }
  }
#endif

  void evaluate(const double *p, std::vector<Event> &events,
                double *out) const {
    double total = 0.;
    events.clear();
    for (int i = 0; i < m; ++i) {
      double x = p[i];
      if (!std::isfinite(x) || !(x >= 0. && x <= 1. + 1e-11))
        throw std::invalid_argument("Invalid probability");
      total += x;
      for (int h = 0; h < int(atoms.size()); ++h) {
        double price = x * atoms[h].ratio;
        if (!std::isfinite(price))
          throw std::invalid_argument("Score overflow");
        events.push_back({price, h, i});
      }
    }
    if (total > 1. + 1e-11)
      throw std::invalid_argument("Invalid mass sum");
    ordered(events);
    for (int j = 0; j < points; ++j) {
      double *y = out + (reduce ? 0 : j * m);
      if (!reduce || !j) {
        for (int i = 0; i < m; ++i)
          y[i] = p[i] * factor;
      }
      if (l == 16)
#if defined(__aarch64__) && defined(__ARM_NEON)
        packed(events, j, y);
#else
        sweep<16>(events, j, y);
#endif
      else
        sweep<0>(events, j, y);
    }
  }
  Vec compute(Vec input) const {
    int outputs = reduce ? 1 : points;
    if (input.ndim() != 2 || input.shape(0) < 1 || input.shape(1) != m ||
        input.shape(0) * int64_t(m) * outputs > 50000000)
      throw std::invalid_argument("Check input shape");
    int n = int(input.shape(0));
    Vec ans({n, outputs, m});
    {
      py::gil_scoped_release release;
      std::vector<Event> events;
      events.reserve(atoms.size() * m);
      for (int i = 0; i < n; ++i)
        evaluate(input.data() + i * m, events,
                 ans.mutable_data() + i * outputs * m);
    }
    return ans;
  }

  void radii(const std::vector<Event> &events, const double *table, int levels,
             double *fees) const {
    std::fill_n(fees, m, 0.);
    double prev = 0., total = 0., integral = 0.;
    int rivals = m;
    const double scale = double(levels) / (m - 1);
    for (const auto &item : events) {
      int key = std::clamp(int((total + 2.e-11) * scale) + 1, 0, levels);
      double worst = table[rivals * (levels + 1) + key];
      integral += (item.price - prev) * worst;
      prev = item.price;
      double change = movement[item.ordinal];
      // Discrete integration by parts of the nonnegative conditional bound.
      fees[item.site] -= change * integral;
      total += change;
      rivals -= atoms[item.ordinal].skip;
    }
  }
  py::tuple bounded(Vec input, Vec bound) const {
    if (!reduce || m < 2 || input.ndim() != 2 || input.shape(0) < 1 ||
        input.shape(1) != m || input.shape(0) * int64_t(m) > 50000000 ||
        bound.ndim() != 2 || bound.shape(0) != m + 1 || bound.shape(1) < 2 ||
        bound.shape(1) > 65537)
      throw std::invalid_argument("Check inputs to conditional bound");
    int n = int(input.shape(0));
    Vec ans({n, m}), risk({n, m});
    {
      py::gil_scoped_release release;
      std::vector<Event> events;
      events.reserve(atoms.size() * m);
      for (int i = 0; i < n; ++i) {
        evaluate(input.data() + i * m, events, ans.mutable_data() + i * m);
        radii(events, bound.data(), int(bound.shape(1)) - 1,
              risk.mutable_data() + i * m);
      }
    }
    return py::make_tuple(ans, risk);
  }
};
} // namespace
PYBIND11_MODULE(_harmonic, m) {
  py::class_<Solver>(m, "Solver")
      .def(py::init<int, Vec, Vec, Vec, Vec, Vec>())
      .def("compute", &Solver::compute)
      .def("bounded", &Solver::bounded);
}
