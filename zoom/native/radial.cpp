// O(d) work per position, no book-length array of d-dimensional responses.
// With vocabulary/query dot products as rows the same scan computes all scores.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using D = Buf<double>;
using I = Buf<int32_t>;
using F = Buf<float>;

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("Invalid field, token or word geometry");
}

struct Text {
  const int *id, *offset;
  int n;
  Text(const I &ids, const I &ptr, int rows) {
    require(ids.ndim() == 1 && ptr.ndim() == 1 && ptr.size() > 1 &&
            ptr.size() <= INT32_MAX && ids.size() < INT32_MAX);
    id = ids.data();
    offset = ptr.data();
    n = int(ptr.size() - 1);
    require(!offset[0] && offset[n] == ids.size());
    for (int i = 0; i < n; ++i)
      require(offset[i] <= offset[i + 1]);
    for (int i = 0; i < ids.size(); ++i)
      require(id[i] >= 0 && id[i] < rows);
  }
  int blocks(const I &ends) const {
    require(ends.ndim() == 1 && ends.size() > 0 && ends.size() <= n);
    int prev = 0;
    for (int i = 0; i < ends.size(); ++i) {
      require(ends.data()[i] > prev && ends.data()[i] <= n);
      prev = ends.data()[i];
    }
    require(prev == n);
    return int(ends.size());
  }
};

template <typename T> int width(const Buf<T> &x) {
  require(x.ndim() == 2 && x.shape(0) > 0 && x.shape(0) < INT32_MAX &&
          x.shape(1) > 0 && x.shape(1) <= 32768);
  return int(x.shape(1));
}

template <typename T>
void add(double *__restrict a, const T *__restrict b, int d) {
  for (int j = 0; j < d; ++j)
    a[j] += b[j];
}
void subtract(double *__restrict a, const double *__restrict b, int d) {
  for (int j = 0; j < d; ++j)
    a[j] -= b[j];
}
void step(double *__restrict a, const double *__restrict b, int d, double rho) {
  for (int j = 0; j < d; ++j)
    a[j] = rho * a[j] + b[j];
}

inline double magnitude(const double *x, int d) {
  double sums[8] = {};
  for (int i = 0; i < d; ++i)
    sums[i % 8] += x[i] * x[i];
  double total = 0;
  for (double v : sums)
    total += v;
  require(std::isfinite(total));
  return std::sqrt(total);
}

// Sum a contiguous stream over any list of spans. The same routine evaluates
// the dual action for small query dimension in place of embedding dimension.
template <typename T>
D sums(const Buf<T> &vectors, const I &ids, const I &ptr, const I &lo,
       const I &hi) {
  int d = width(vectors);
  Text s(ids, ptr, int(vectors.shape(0)));
  require(lo.ndim() == 1 && hi.ndim() == 1 && lo.size() == hi.size() &&
          lo.size() > 0 && lo.size() < INT32_MAX);
  D result({int(lo.size()), d});
  for (int k = 0; k < lo.size(); ++k) {
    int a = lo.data()[k], b = hi.data()[k];
    require(0 <= a && a < b && b <= s.n);
    double *v = result.mutable_data(k, 0);
    std::fill_n(v, d, 0.);
    for (int i = s.offset[a]; i < s.offset[b]; ++i)
      add(v, vectors.data(s.id[i], 0), d);
  }
  return result;
}

template <typename T, class Use>
void scan(const Buf<T> &table, const Text &s, int d, const I &ends,
          const I &box, const D &decay, Use use) {
  int p = s.blocks(ends);
  require(box.ndim() == 1 && decay.ndim() == 1 &&
          box.size() + decay.size() > 0 && box.size() <= 128 &&
          decay.size() <= 128);
  for (int i = 0; i < box.size(); ++i)
    require(box.data()[i] >= 0 && box.data()[i] < INT32_MAX / 2);
  for (int i = 0; i < decay.size(); ++i)
    require(decay.data()[i] > 0 && decay.data()[i] < 1);
  std::vector<double> x, left, state(d);
  int a = 0;
  for (int j = 0; j < p; ++j) {
    const int b = ends.data()[j], n = b - a;
    x.assign(size_t(n) * d, 0.);
    for (int i = 0; i < n; ++i) {
      double *u = x.data() + size_t(i) * d;
      for (int h = s.offset[a + i]; h < s.offset[a + i + 1]; ++h)
        add(u, table.data(s.id[h], 0), d);
    }
    for (int k = 0; k < box.size(); ++k) {
      int r = std::min(n, box.data()[k]);
      std::fill(state.begin(), state.end(), 0.);
      for (int i = 0; i < r; ++i)
        add(state.data(), x.data() + size_t(i) * d, d);
      for (int i = 0; i < n; ++i) {
        if (i > r)
          subtract(state.data(), x.data() + size_t(i - r - 1) * d, d);
        if (i < n - r)
          add(state.data(), x.data() + size_t(i + r) * d, d);
        use(k, a + i, state.data());
      }
    }
    if (decay.size())
      left.resize(size_t(n) * d);
    for (int k = 0; k < decay.size(); ++k) {
      double rho = decay.data()[k];
      std::fill(state.begin(), state.end(), 0.);
      for (int i = 0; i < n; ++i) {
        double *v = left.data() + size_t(i) * d;
        step(state.data(), x.data() + size_t(i) * d, d, rho);
        std::copy_n(state.data(), d, v);
      }
      std::fill(state.begin(), state.end(), 0.);
      for (int i = n - 1; i >= 0; --i) {
        double *v = left.data() + size_t(i) * d;
        const double *u = x.data() + size_t(i) * d;
        for (int l = 0; l < d; ++l) {
          double right = rho * state[l];
          v[l] += right;
          state[l] = u[l] + right;
        }
        use(int(box.size()) + k, a + i, v);
      }
    }
    a = b;
  }
}

D norms(const F &table, const I &ids, const I &ptr, const I &ends, const I &box,
        const D &decay) {
  int d = width(table);
  Text s(ids, ptr, int(table.shape(0)));
  require(box.size() <= 128 && decay.size() <= 128);
  D result({int(box.size() + decay.size()), s.n});
  auto v = result.mutable_unchecked<2>();
  scan(table, s, d, ends, box, decay,
       [&](int k, int i, const double *response) {
         v(k, i) = magnitude(response, d);
       });
  return result;
}

py::tuple peaks(const D &table, const I &ids, const I &ptr, const I &ends,
                const I &box, const D &decay, const D &norm, const I &cores) {
  int d = width(table);
  Text s(ids, ptr, int(table.shape(0)));
  int cells = s.blocks(cores);
  require(box.size() <= 128 && decay.size() <= 128);
  const int count = int(box.size() + decay.size());
  require(norm.ndim() == 2 && norm.shape(0) == count && norm.shape(1) == s.n);
  std::vector<int> cell(s.n);
  int u = 0;
  for (int i = 0; i < s.n; ++i) {
    if (i >= cores.data()[u])
      ++u;
    cell[i] = u;
  }
  D result({count, d, cells});
  I addr({count, d, cells});
  std::fill_n(result.mutable_data(), result.size(),
              -std::numeric_limits<double>::infinity());
  auto v = result.mutable_unchecked<3>();
  auto w = addr.mutable_unchecked<3>();
  auto r = norm.unchecked<2>();
  scan(table, s, d, ends, box, decay,
       [&](int k, int i, const double *response) {
         const int c = cell[i];
         double den = r(k, i);
         require(den >= 0 && std::isfinite(den));
         double factor = den > 0 ? 1. / den : 0.;
         for (int q = 0; q < d; ++q) {
           double val = factor * response[q];
           require(std::isfinite(val));
           if (val > v(k, q, c) || (val == v(k, q, c) && i < w(k, q, c))) {
             v(k, q, c) = val;
             w(k, q, c) = i;
           }
         }
       });
  return py::make_tuple(result, addr);
}
} // namespace

PYBIND11_MODULE(_radial, m) {
  m.def("sums", &sums<float>);
  m.def("projections", &sums<double>);
  m.def("norms", &norms);
  m.def("peaks", &peaks);
}
