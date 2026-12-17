// Pay only for selected cells. Strict separation makes the recurrence correct
// when completing an interval can have a negative effect.
#include <algorithm>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::int64_t;
using Wide = __int128;
using Data = py::array_t<I, py::array::c_style>;
using Bits = py::array_t<bool>;
void require(bool valid) {
  if (!valid)
    throw std::invalid_argument(
        "Invalid signed interval menu or arithmetic bounds");
}

py::tuple solve(Data prices, Data extent, Data signed_value, Data capacities) {
  require(prices.ndim() == 1 && prices.size() < 10000000 &&
          extent.ndim() == 2 && extent.shape(1) == 2 &&
          extent.shape(0) < 10000000 && signed_value.ndim() == 1 &&
          signed_value.size() == extent.shape(0) && capacities.ndim() == 1 &&
          capacities.size() > 0 && capacities.size() <= 8193);
  const int n = int(prices.size()), m = int(signed_value.size()),
            q = int(capacities.size());
  for (int j = 0; j < q; ++j) {
    I cap = capacities.data()[j];
    require(0 <= cap && cap <= 8192 && (!j || cap > capacities.data()[j - 1]));
  }
  int width = int(capacities.data()[q - 1]) + 1;
  I count = I(n + 1) * width;
  require(count <= 20000000);
  for (int i = 0; i < n; ++i)
    require(prices.data()[i] > 0 && prices.data()[i] <= (I(1) << 60));
  Wide limit = 0;
  std::vector<int> head(n + 1, -1), next(m);
  for (int i = 0; i < m; ++i) {
    const auto *edge = extent.data(i);
    require(0 <= edge[0] && edge[0] < edge[1] && edge[1] <= n);
    Wide mass = signed_value.data()[i];
    limit += mass > 0 ? mass : -mass;
    next[i] = head[edge[1]];
    head[edge[1]] = i;
  }
  require((limit + 1) * width < (Wide(1) << 61));
  std::vector<I> value(count, 0), first(n, 0);
  std::vector<int> trace(count, -1);
  I visits = 0, segments = 0;
  for (int r = 1; r <= n; ++r) {
    const int row = r * width;
    std::copy_n(value.data() + row - width, width, value.data() + row);
    for (int t = head[r]; t >= 0; t = next[t])
      first[extent.data(t)[0]] += signed_value.data()[t];
    I cost = 0, gain = 0;
    for (int a = r - 1; a >= 0; --a) {
      cost += prices.data()[a];
      if (cost >= width)
        break;
      gain += first[a];
      if (gain <= 0)
        continue;
      // [a,r) is maximal, so a-1 must be excluded. Smaller cost breaks value
      // ties.
      I add = gain * width - cost;
      int ix = std::max(a - 1, 0) * width;
      segments++;
      visits += width - cost;
      for (int budget = int(cost); budget < width; ++budget) {
        I candidate = value[ix + budget - cost] + add;
        if (candidate > value[row + budget]) {
          value[row + budget] = candidate;
          trace[row + budget] = a;
        }
      }
    }
  }
  Bits chosen({q, n});
  Data rewards(q), spent(q);
  for (int j = 0; j < q; ++j) {
    int b = int(capacities.data()[j]), r = n;
    I adjusted = value[r * width + b];
    bool *mask = chosen.mutable_data(j);
    if (n)
      std::fill_n(mask, n, false);
    while (r > 0) {
      int a = trace[r * width + b];
      if (a < 0) {
        --r;
        continue;
      }
      require(a < r);
      for (int t = a; t < r; ++t) {
        require(prices.data()[t] <= b);
        b -= int(prices.data()[t]);
        mask[t] = true;
      }
      r = std::max(a - 1, 0);
    }
    I pay = capacities.data()[j] - b;
    require((adjusted + pay) % width == 0);
    rewards.mutable_data()[j] = (adjusted + pay) / width;
    spent.mutable_data()[j] = pay;
  }
  return py::make_tuple(chosen, rewards, spent, count, segments, visits);
}
} // namespace
PYBIND11_MODULE(_gardenia, m) {
  m.def("solve", &solve, py::arg("prices").noconvert(),
        py::arg("extent").noconvert(), py::arg("signed_value").noconvert(),
        py::arg("capacities").noconvert());
}
