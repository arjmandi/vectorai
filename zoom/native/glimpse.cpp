// Read a stream of stem identifiers. The order field sees each key only once.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using F = Buf<float>;
using I = Buf<int>;

constexpr int M = 19, H = 4, C = 22, P = C + 4 + 6 * H, W = P + 2 * H;
void require(bool b) {
  if (!b)
    throw std::invalid_argument("Check posting indices, mode and stream");
}

struct Flow {
  double x = 0., y = 0., energy = 0., area = 0.;
  void add(double u, double v) {
    area += x * v - y * u;
    energy += u * u + v * v;
    x += u;
    y += v;
  }
};

struct Step {
  double v[C] = {};
  double mass = 0., early = 0., first = 0.;
  Flow f[H];
  void push(double prior, const float *r, bool fresh, double delta,
            bool moments, bool stream) {
    v[0] += prior * delta;
    v[3] += double(r[2]) * delta;
    v[4] += double(r[0]) * delta;
    v[5] += double(r[1]) * delta;
    v[6] += double(r[6]) * delta;
    v[7] += double(r[7]) * delta;
    v[8] += double(r[3]) * delta;
    v[9] += double(r[5]) * delta;
    v[10] += double(r[4]) * delta;
    if (!fresh)
      return;
    v[1] += r[0];
    v[2] += r[1];
    v[11] += r[6];
    v[12] += r[7];
    v[13] += r[3];
    v[14] += r[5];
    v[15] += r[4];
    v[16] += 1.;
    v[17] += 1. - r[8];
    v[18] = std::max(v[18], double(r[3]));
    v[19] = std::max(v[19], double(r[6]));
    v[20] += std::max(0., double(r[7]));
    if (!moments)
      return;
    const double a = r[3] * (1. - .9 * r[8]);
    mass += a;
    early += a * r[9];
    first += a * r[10];
    if (stream)
      for (int h = 0; h < H; ++h)
        f[h].add(a * r[11 + 2 * h], a * r[12 + 2 * h]);
  }
  void result(double *o, double ln, int width) const {
    std::copy_n(v, C - 1, o);
    o[C - 1] = ln;
    if (width == C)
      return;
    const double z = 1. / (1. + mass);
    o[C] = early;
    o[C + 1] = first;
    o[C + 2] = early * z;
    o[C + 3] = first * z;
    for (int h = 0; h < H; ++h) {
      const auto &a = f[h];
      auto t = o + C + 4 + 6 * h;
      double coh = a.x * a.x + a.y * a.y - a.energy;
      t[0] = a.x;
      t[1] = a.y;
      t[2] = a.x * z;
      t[3] = a.y * z;
      t[4] = coh * z;
      t[5] = coh * z * z;
      if (width == W) {
        o[P + 2 * h] = 2. * a.area * z;
        o[P + 2 * h + 1] = 2. * a.area * z * z;
      }
    }
  }
};

struct Reader {
  int n, keys, mode;
  std::vector<int> ptr, chapter, count, dirty;
  std::vector<double> prior, logs, single;
  std::vector<float> data;
  std::vector<Step> state;
  using Term = std::array<double, 2 * H>;
  std::vector<std::vector<Term>> trace;
  long long visits = 0, unique = 0;
  bool enumerate;

  Reader(const I &len, const I &ix, const I &ids, const D &a, const F &r,
         int which, bool brute)
      : mode(which), enumerate(brute) {
    require(which == 0 || which == 1 || which == 2 || which == 3 ||
            which == C || which == P || which == W);
    require(!brute || which == W);
    require(len.ndim() == 1 && len.size() >= 2 && len.size() <= 4096);
    require(ix.ndim() == 1 && ix.size() > 1 && ix.size() <= 10000001 &&
            *ix.data() == 0);
    require(ids.ndim() == 1 && ids.size() > 0 && ids.size() <= 100000000);
    require(r.ndim() == 2 && r.shape(0) == ids.size() && r.shape(1) == M);
    require(a.ndim() == 1 && a.size() == ids.size());
    n = len.size();
    keys = ix.size() - 1;
    logs.resize(n);
    count.resize(keys);
    for (int j = 0; j < n; ++j) {
      require(len.data()[j] > 0);
      logs[j] = std::log(double(len.data()[j]));
    }
    ptr.assign(ix.data(), ix.data() + ix.size());
    chapter.assign(ids.data(), ids.data() + ids.size());
    require(ptr.back() == ids.size());
    for (int j = 0; j < keys; ++j)
      require(ptr[j] < ptr[j + 1]);
    for (int j : chapter)
      require(j >= 0 && j < n);
    if (which <= 3) {
      single.resize(n);
      prior.resize(ids.size());
      for (int i = 0; i < ids.size(); ++i)
        prior[i] = which == 0 ? a.data()[i] : r.data()[M * i + which - 1];
    } else {
      prior.assign(a.data(), a.data() + a.size());
      data.assign(r.data(), r.data() + r.size());
      state.resize(n);
      if (brute)
        trace.resize(n);
    }
    for (double x : prior)
      require(std::isfinite(x));
    for (float x : data)
      require(std::isfinite(x));
  }

  void begin() {
    for (int j : dirty)
      count[j] = 0;
    dirty.clear();
    std::fill(state.begin(), state.end(), Step{});
    std::fill(single.begin(), single.end(), 0.);
    for (auto &t : trace)
      t.clear();
    visits = unique = 0;
  }

  void consume(const int *z, int m) {
    for (int j = 0; j < m; ++j) {
      const int i = z[j];
      require(i >= 0 && i < keys && count[i] < 10000000);
      int k = ++count[i];
      if (k == 1)
        dirty.push_back(i);
      if (k > 1 && (mode == 1 || mode == 2))
        continue;
      const double delta = k == 1 ? 1. : std::log(double(k) / double(k - 1));
      int start = ptr[i], end = ptr[i + 1];
      visits += end - start;
      if (k == 1)
        unique += end - start;
      if (mode <= 3) {
        for (int p = start; p < end; ++p)
          single[chapter[p]] += delta * prior[p];
      } else {
        for (int p = start; p < end; ++p) {
          const int c = chapter[p];
          const float *r = data.data() + M * p;
          state[c].push(prior[p], r, k == 1, delta, mode != C, !enumerate);
          if (enumerate && k == 1) {
            double amp = r[3] * (1. - .9 * r[8]);
            Term t;
            for (int h = 0; h < 2 * H; ++h)
              t[h] = amp * r[11 + h];
            for (int h = 0; h < H; ++h) {
              state[c].f[h].x += t[2 * h];
              state[c].f[h].y += t[2 * h + 1];
            }
            trace[c].push_back(t);
          }
        }
      }
    }
  }

  void finish(double *out) const {
    if (mode <= 3) {
      std::copy(single.begin(), single.end(), out);
      return;
    }
    for (int j = 0; j < n; ++j) {
      auto q = out + j * mode;
      state[j].result(q, logs[j], mode);
      if (enumerate) {
        double area[H] = {}, coh[H] = {};
        auto &v = trace[j];
        for (size_t t = 1; t < v.size(); ++t)
          for (size_t i = 0; i < t; ++i)
            for (int h = 0; h < H; ++h) {
              const auto a = v[i].data() + 2 * h, b = v[t].data() + 2 * h;
              area[h] += a[0] * b[1] - a[1] * b[0];
              coh[h] += a[0] * b[0] + a[1] * b[1];
            }
        const double z = 1. / (1. + state[j].mass);
        for (int h = 0; h < H; ++h) {
          q[C + 4 + 6 * h + 4] = 2. * coh[h] * z;
          q[C + 4 + 6 * h + 5] = 2. * coh[h] * z * z;
          q[P + 2 * h] = 2. * area[h] * z;
          q[P + 2 * h + 1] = 2. * area[h] * z * z;
        }
      }
    }
  }

  D step(const I &items) {
    require(items.ndim() == 1 && items.size() < 10000000);
    consume(items.data(), int(items.size()));
    D out({n, mode > 3 ? mode : 1});
    finish(out.mutable_data());
    return out;
  }

  // Each end pointer is relative to the beginning of the concatenated buffer.
  py::tuple batch(const I &items, const I &end) {
    require(items.ndim() == 1 && items.size() < 10000000);
    require(end.ndim() == 2 && end.size() > 0 && end.size() * n <= 5000000);
    int m = int(end.shape(0)), stops = int(end.shape(1)), a = 0;
    D out({m, stops, n, mode > 3 ? mode : 1});
    I bill({m, stops, 3});
    for (int i = 0; i < m; ++i) {
      begin();
      for (int j = 0; j < stops; ++j) {
        int b = end.data(i)[j];
        require(b >= a && b <= items.size());
        if (b > a)
          consume(items.data() + a, b - a);
        finish(out.mutable_data(i, j));
        int *w = bill.mutable_data(i, j);
        w[0] = dirty.size();
        w[1] = int(unique);
        require(visits <= 2147483647LL);
        w[2] = int(visits);
        a = b;
      }
    }
    require(a == items.size());
    return py::make_tuple(out, bill);
  }

  long long bytes() const {
    return (ptr.size() + chapter.size()) * sizeof(int) +
           (prior.size() + logs.size()) * sizeof(double) +
           data.size() * sizeof(float);
  }
  py::tuple charges() const {
    return py::make_tuple(dirty.size(), unique, visits);
  }
};
} // namespace

PYBIND11_MODULE(_glimpse, m) {
  py::class_<Reader>(m, "Reader",py::module_local())
      .def(py::init<const I &, const I &, const I &, const D &, const F &, int,
                    bool>())
      .def("begin", &Reader::begin)
      .def("step", &Reader::step)
      .def("batch", &Reader::batch)
      .def("bytes", &Reader::bytes)
      .def("charges", &Reader::charges);
}
