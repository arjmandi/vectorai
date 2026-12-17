// Progressive signed directions. All indexed values are copied into the code.
// No pointer to the original half-precision matrix survives construction.
#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using U = uint16_t;
using B = uint8_t;
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using Half = Buf<U>;
using Byte = Buf<B>;
using Address = Buf<int32_t>;
using Query = Buf<double>;

constexpr int D = 384, K = 8, Start = 4, End = 11, P = End - Start + 1,
              States = 1024, Limit = 0x3c00;
constexpr int Plane = D / 8;
constexpr double Guard = 1e-10;
void check(bool v) {
  if (!v)
    throw std::invalid_argument(
        "Check direction, request, dimensions and lossless prefix code");
}
struct Lookup {
  std::array<double, 0x4401> value{};
  Lookup() {
    for (int i = 0; i <= 0x4400; ++i) {
      int exp = i >> 10, mant = i & 1023;
      value[i] = exp ? std::ldexp(double(1024 + mant), exp - 25)
                     : std::ldexp(double(mant), -24);
    }
    check(value[Limit] == 1 && value[0x4400] == 4);
  }
  double get(U v) const { return v & 0x8000 ? -value[v & 0x7fff] : value[v]; }
  U radius(double e) const {
    check(e >= 0 && e <= 16);
    auto p = std::lower_bound(value.begin(), value.end(), std::sqrt(e));
    check(p != value.end());
    if (*p * *p < e)
      ++p;
    while (p != value.begin() && *(p - 1) * *(p - 1) >= e)
      --p;
    check(p != value.end() && *p * *p >= e);
    return static_cast<U>(p - value.begin());
  }
};
const Lookup lut;

struct Test {
  int m, r;
  const double *q;
  const int32_t *x;
  Test(const Query &queries, const Address &addresses, int cells) {
    check(queries.ndim() == 2 && addresses.ndim() == 2 &&
          queries.shape(1) == D && queries.shape(0) == addresses.shape(0));
    check(addresses.size() > 0 && addresses.size() < 100000000 &&
          addresses.shape(0) <= 1000000);
    m = addresses.shape(0);
    r = addresses.shape(1);
    q = queries.data();
    x = addresses.data();
    for (int i = 0; i < m * r; i++)
      check(x[i] >= 0 && x[i] < cells / K);
    for (int i = 0; i < m; i++) {
      double v = 0;
      for (int j = 0; j < D; ++j) {
        double u = q[i * D + j];
        v += u * u;
      }
      check(v <= 1.01);
    }
  }
};

inline double exact(const U *x, const double *q) {
  double dot = 0;
  for (int i = 0; i < D; ++i)
    dot += q[i] * lut.get(x[i]);
  return dot;
}

struct Vector {
  std::array<U, D> prefix{};
  template <class Raw> void first(const Raw &data) {
    for (int i = 0; i < D / 2; ++i) {
      B t = data[i];
      prefix[2 * i] = t & 15;
      prefix[2 * i + 1] = t >> 4;
    }
  }
  template <class Raw> void more(const Raw &data, int d) {
    for (int j = 0; j < Plane; ++j) {
      int b = data[(d - 1) * Plane + j];
      for (int i = 0; i < 8; ++i) {
        U &v = prefix[8 * j + i];
        v = (v << 1) | ((b >> i) & 1);
      }
    }
  }
};

// A separately callable direct scan. Its trusted path uses the same canonical
// double left fold as the exact tail.
Byte direct(const Half &raw, const Query &q, const Address &ix, bool validate) {
  check(raw.ndim() == 2 && raw.shape(1) == D && raw.shape(0) > 0 &&
        raw.shape(0) % K == 0 && raw.shape(0) < 10000000);
  Test t(q, ix, int(raw.shape(0)));
  if (validate)
    for (py::ssize_t i = 0; i < raw.size(); ++i)
      check((raw.data()[i] & 0x7fff) <= Limit);
  Byte out({t.m, t.r});
  for (int p = 0; p < t.m * t.r; ++p) {
    int winner = 0;
    double best = -std::numeric_limits<double>::infinity();
    auto a = raw.data() + size_t(t.x[p]) * K * D;
    for (int j = 0; j < K; ++j) {
      auto v = exact(a + j * D, t.q + (p / t.r) * D);
      if (v > best) {
        winner = j;
        best = v;
      }
    }
    out.mutable_data()[p] = static_cast<B>(winner);
  }
  return out;
}

// An optimized scan included in addition to the canonical reduction order.
// The parallel reductions are checked, not assumed equal at numerical ties.
inline double parallel(const U *x, const double *q) {
#if defined(__aarch64__)
  float64x2_t a = vdupq_n_f64(0), b = a, c = a, d = a;
  for (int i = 0; i < D; i += 8) {
    uint16x8_t t = vld1q_u16(x + i);
    auto h = vreinterpretq_f16_u16(t);
    auto lo = vcvt_f32_f16(vget_low_f16(h));
    auto hi = vcvt_f32_f16(vget_high_f16(h));
    a = vaddq_f64(a,
                  vmulq_f64(vcvt_f64_f32(vget_low_f32(lo)), vld1q_f64(q + i)));
    b = vaddq_f64(
        b, vmulq_f64(vcvt_f64_f32(vget_high_f32(lo)), vld1q_f64(q + i + 2)));
    c = vaddq_f64(
        c, vmulq_f64(vcvt_f64_f32(vget_low_f32(hi)), vld1q_f64(q + i + 4)));
    d = vaddq_f64(
        d, vmulq_f64(vcvt_f64_f32(vget_high_f32(hi)), vld1q_f64(q + i + 6)));
  }
  return vaddvq_f64(vaddq_f64(vaddq_f64(a, b), vaddq_f64(c, d)));
#else
  std::array<double, 8> lane{};
  for (int i = 0; i < D; ++i)
    lane[i & 7] += lut.get(x[i]) * q[i];
  double s = 0;
  for (double a : lane)
    s += a;
  return s;
#endif
}

class Scan {
  std::vector<U> values;

public:
  explicit Scan(const Half &raw) {
    check(raw.ndim() == 2 && raw.shape(1) == D && raw.shape(0) > 0 &&
          raw.shape(0) % K == 0 && raw.shape(0) < 10000000);
    for (py::ssize_t i = 0; i < raw.size(); ++i)
      check((raw.data()[i] & 0x7fff) <= Limit);
    values.assign(raw.data(), raw.data() + raw.size());
  }
  Byte search(const Query &q, const Address &ix, bool fast) const {
    Test t(q, ix, int(values.size() / D));
    Byte out({t.m, t.r});
    for (int p = 0; p < t.m * t.r; ++p) {
      int best = 0;
      double top = -std::numeric_limits<double>::infinity();
      auto query = t.q + (p / t.r) * D;
      auto base = values.data() + size_t(t.x[p]) * K * D;
      for (int j = 0; j < K; ++j) {
        double v =
            fast ? parallel(base + j * D, query) : exact(base + j * D, query);
        if (v > top) {
          top = v;
          best = j;
        }
      }
      out.mutable_data()[p] = static_cast<B>(best);
    }
    return out;
  }
};

class Bank {
  using Head = std::array<B, Plane * End>;
  using Bounds = std::array<U, P>;
  std::vector<Head> head;
  std::vector<Bounds> radii;
  std::vector<float> squared;
  std::vector<uint32_t> address;
  std::vector<B> tails;
  std::array<U, States> low;
  std::array<B, States> bits;
  std::array<double, States * 4> means;
  int fixed = 0;

  static size_t slot(size_t cell, int stride) {
    return cell * size_t(stride) * Plane;
  }
  void restore(size_t cell, const Vector &v, U *out) const {
    const size_t start = fixed ? slot(cell, fixed) : address[cell];
    size_t off = start;
    uint32_t carry = 0;
    int filled = 0;
    for (int i = 0; i < D; ++i) {
      U x = v.prefix[i];
      int b = x & (States - 1), w = bits[b];
      while (filled < w) {
        check(off < tails.size());
        carry |= uint32_t(tails[off++]) << filled;
        filled += 8;
      }
      int u = low[b] + int(carry & ((1u << w) - 1));
      check(u <= Limit);
      out[i] = static_cast<U>(u | ((x >> 10) << 15));
      carry >>= w;
      filled -= w;
    }
    check(filled < 8 && carry == 0);
  }

  void ingest(const U *a, size_t j, const U *labels) {
    if (!fixed) {
      check(tails.size() < std::numeric_limits<uint32_t>::max());
      address[j] = static_cast<uint32_t>(tails.size());
    }
    uint32_t carry = 0;
    int fill = 0;
    double xx = 0;
    std::array<double, P> err{};
    Head &h = head[j];
    h.fill(0);
    for (int i = 0; i < D; ++i) {
      U rank = a[i] & 0x7fff;
      check(rank <= Limit);
      U z = labels[rank];
      U key = z | ((a[i] >> 15) << 10);
      B nibble = key >> (End - Start);
      h[i >> 1] |= nibble << ((i & 1) * 4);
      for (int d = Start + 1; d <= End; ++d)
        h[(d - 1) * Plane + (i >> 3)] |= ((key >> (End - d)) & 1) << (i & 7);
      carry |= uint32_t(rank - low[z]) << fill;
      fill += bits[z];
      while (fill >= 8) {
        tails.push_back(B(carry & 255));
        carry >>= 8;
        fill -= 8;
      }
      double x = lut.get(a[i]);
      xx += x * x;
      for (int d = Start; d <= End; ++d) {
        double a0 = means[(1 << d) + (key >> (End - d))];
        double delta = x - a0;
        err[d - Start] += delta * delta;
      }
    }
    if (fill > 0)
      tails.push_back(B(carry));
    if (fixed)
      check(tails.size() == slot(j + 1, fixed));
    check(xx <= 1.01);
    squared[j] = float(xx);
    for (int d = 0; d < P; ++d)
      radii[j][d] = lut.radius(err[d]);
  }

  void interval(size_t cell, const Vector &v, int depth, const double *q,
                double qq, bool cap, double &floor, double &ceiling) const {
    double qa = 0, aa = 0;
    auto y = means.data() + (1 << depth);
    for (int i = 0; i < D; ++i) {
      double a = y[v.prefix[i]];
      qa += q[i] * a;
      if (cap)
        aa += a * a;
    }
    U mark = radii[cell][depth - Start];
    double u = lut.value[mark];
    double radius = std::sqrt(qq) * u + Guard;
    double lo = qa - radius, hi = qa + radius;
    if (cap && aa > 0) {
      double l = lut.value[mark ? mark - 1 : 0];
      double t = std::clamp(qa / aa, -2., 2.);
      double centre =
          qa + .5 * t * (double(squared[cell]) - aa - .5 * (u * u + l * l));
      double wide = .5 * std::abs(t) * (2e-7 + .5 * (u * u - l * l));
      double norm = std::sqrt(std::max(0., qq + t * (t * aa - 2 * qa)) + Guard);
      double width = norm * u + wide + Guard;
      lo = std::max(centre - width, lo);
      hi = std::min(centre + width, hi);
    }
    // Every earlier interval is still valid. Intersect them for free.
    floor = std::max(floor, lo);
    ceiling = std::min(ceiling, hi);
    check(floor <= ceiling);
  }

public:
  Bank(const Half &raw, const Half &labels, const Half &bases,
       const Byte &widths, const Half &table, int f) {
    check(raw.ndim() == 2 && raw.shape(1) == D && raw.shape(0) > 0 &&
          raw.shape(0) % K == 0);
    check(raw.shape(0) <= 4000000 && 0 <= f && f <= 14);
    check(labels.size() == Limit + 1 && bases.size() == States &&
          widths.size() == States && table.size() == States * 4);
    fixed = f;
    size_t n = size_t(raw.shape(0));
    head.resize(n);
    radii.resize(n);
    squared.resize(n);
    if (!fixed)
      address.resize(n);
    tails.reserve(slot(n, fixed ? fixed : 6));
    for (int b = 0; b < States; ++b) {
      low[b] = bases.data()[b];
      bits[b] = widths.data()[b];
      check(low[b] <= Limit + 1 && bits[b] <= 14 &&
            (!fixed || int(bits[b]) == fixed));
    }
    for (int i = 0; i <= Limit; ++i) {
      auto b = labels.data()[i];
      check(b < States && low[b] <= i && i - low[b] < (1 << bits[b]));
    }
    for (int i = 0; i < States * 4; ++i) {
      U t = table.data()[i];
      check((t & 0x7fff) <= Limit);
      means[i] = lut.get(t);
    }
    for (size_t j = 0; j < n; ++j)
      ingest(raw.data() + j * D, j, labels.data());
  }
  Half recover() const {
    Half result({int(head.size()), D});
    for (size_t k = 0; k < head.size(); ++k) {
      Vector v;
      v.first(head[k]);
      for (int d = Start + 1; d <= End; ++d)
        v.more(head[k], d);
      restore(k, v, result.mutable_data() + k * D);
    }
    return result;
  }
  py::dict size() const {
    py::dict r;
    r["head"] = head.size() * sizeof(Head);
    r["suffix"] = tails.size();
    r["offsets"] = address.size() * sizeof(uint32_t);
    r["bounds"] = radii.size() * sizeof(Bounds);
    r["norm"] = squared.size() * sizeof(float);
    return r;
  }
  py::tuple search(const Query &q, const Address &ix, bool cap) const {
    Test test(q, ix, int(head.size()));
    Byte out({test.m, test.r});
    Byte depth({test.m, test.r, K});
    for (int row = 0; row < test.m; ++row) {
      const auto vector = test.q + row * D;
      double qq = 0;
      for (int i = 0; i < D; ++i)
        qq += vector[i] * vector[i];
      for (int pos = 0; pos < test.r; ++pos) {
        int s = row * test.r + pos;
        size_t block = size_t(test.x[s]) * K;
        std::array<Vector, K> code;
        std::array<bool, K> alive;
        std::array<double, K> high, lowers;
        alive.fill(true);
        high.fill(4.);
        lowers.fill(-4.);
        int only = 0, count = K;
        auto used = depth.mutable_data() + s * K;
        for (int d = Start; d <= End && count > 1; ++d) {
          double threshold = -4.;
          for (int i = 0; i < K; ++i) {
            if (!alive[i])
              continue;
            size_t a = block + i;
            if (d == Start)
              code[i].first(head[a]);
            else
              code[i].more(head[a], d);
            interval(a, code[i], d, vector, qq, cap, lowers[i], high[i]);
            threshold = std::max(threshold, lowers[i]);
            used[i] = B(d);
          }
          count = 0;
          for (int i = 0; i < K; ++i) {
            if (!alive[i])
              continue;
            if (high[i] < threshold)
              alive[i] = false;
            else {
              ++count;
              only = i;
            }
          }
          check(count > 0);
        }
        if (count > 1) {
          double best = -std::numeric_limits<double>::infinity();
          std::array<U, D> x;
          for (int i = 0; i < K; ++i) {
            if (!alive[i])
              continue;
            restore(block + i, code[i], x.data());
            used[i] = End + 1;
            double value = exact(x.data(), vector);
            if (value > best) {
              best = value;
              only = i;
            }
          }
        }
        out.mutable_data()[s] = B(only);
      }
    }
    return py::make_tuple(out, depth);
  }
};
} // namespace
PYBIND11_MODULE(_willow, m) {
  py::class_<Scan>(m, "Scan")
      .def(py::init<const Half &>())
      .def("search", &Scan::search);
  py::class_<Bank>(m, "Bank")
      .def(py::init<const Half &, const Half &, const Half &, const Byte &,
                    const Half &, int>())
      .def("recover", &Bank::recover)
      .def("size", &Bank::size)
      .def("search", &Bank::search);
  m.def("direct", [](const Half &x, const Query &q, const Address &a) {
    return direct(x, q, a, true);
  });
}
