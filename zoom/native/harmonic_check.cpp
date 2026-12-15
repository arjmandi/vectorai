// Check an entire collection of greedy receipts at each active resolution.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
using D = Matrix<double>;
using I = Matrix<int64_t>;
using B = Matrix<bool>;
namespace {
inline bool first(double x, int i, double y, int j) {
  return x > y || (x == y && i < j);
}

py::tuple decisions(D centre, D low, D high, I fees, I budget, int block,
                    B previous, B active) {
  auto x = centre.unchecked<2>(), l = low.unchecked<2>(),
       h = high.unchecked<2>();
  auto cost = fees.unchecked<2>();
  auto caps = budget.unchecked<1>();
  auto old = previous.unchecked<2>();
  auto todo = active.unchecked<1>();
  const int n = x.shape(0), m = x.shape(1);
  if (block < 1 || block > 4096 || n < 1 || m < 1 || m > 256 ||
      int64_t(n) * m > 50000000 || h.shape(0) != n || h.shape(1) != m ||
      l.shape(0) != n || l.shape(1) != m || cost.shape(0) != n ||
      cost.shape(1) != m || old.shape(0) != n || old.shape(1) != m ||
      caps.shape(0) != (n + block - 1) / block ||
      todo.shape(0) != caps.shape(0))
    throw std::invalid_argument("Check bidding dimensions");
  B receipt({n, m}), next(n);
  auto output = receipt.mutable_unchecked<2>();
  auto flagged = next.mutable_unchecked<1>();
  {
    py::gil_scoped_release release;
    std::fill_n(&flagged(0), n, false);
    std::vector<int> order(m * block);
    std::vector<double> adversary(m * block);
    for (int start = 0; start < n; start += block) {
      const int g = start / block, length = std::min(block, n - start) * m;
      bool *paid = &output(start, 0);
      if (!todo(g)) {
        std::copy_n(&old(start, 0), length, paid);
        continue;
      }
      const double *v = &x(start, 0), *lo = &l(start, 0), *hi = &h(start, 0);
      const int64_t *fee = &cost(start, 0);
      for (int j = 0; j < length; ++j) {
        if (!(0. <= lo[j] && lo[j] <= v[j] && v[j] <= hi[j]) ||
            !std::isfinite(hi[j]) || fee[j] < 1 ||
            fee[j] > (int64_t(1) << 60) / length)
          throw std::invalid_argument("Invalid price range or cost");
      }
      auto arrange = [&](const double *score) {
        std::sort(order.begin(), order.begin() + length, [&](int i, int j) {
          return first(score[i], i, score[j], j);
        });
      };
      std::iota(order.begin(), order.begin() + length, 0);
      arrange(v);
      int64_t left = caps(g);
      if (left < 0)
        throw std::invalid_argument("Negative allowance");
      for (int j = 0; j < length; ++j) {
        int i = order[j];
        paid[i] = fee[i] <= left;
        if (paid[i])
          left -= fee[i];
        adversary[i] = paid[i] ? lo[i] : hi[i];
      }
      arrange(adversary.data());
      int outsider = -1;
      int64_t forced = 0;
      bool found = false;
      auto dispute = [&](int i) {
        if (hi[i] > lo[i]) {
          flagged(start + i / m) = true;
          found = true;
        }
      };
      for (int j = 0; j < length; ++j) {
        int i = order[j];
        if (paid[i]) {
          if (outsider >= 0 && first(hi[i], i, lo[outsider], outsider))
            dispute(i);
          forced += fee[i];
        } else if (fee[i] <= caps(g) - forced) {
          dispute(i);
          if (outsider < 0 || first(lo[outsider], outsider, lo[i], i))
            outsider = i;
        }
      }
      if (outsider >= 0 && !found)
        throw std::runtime_error("Ambiguity without a nontrivial interval");
    }
  }
  return py::make_tuple(receipt, next);
}
} // namespace
PYBIND11_MODULE(_harmonic_check, m) { m.def("decisions", &decisions); }
