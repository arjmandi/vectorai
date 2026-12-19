// Pool guarded hulls before the cap. Never spend the cap on duplicates.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
template <class T>
using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Run = std::pair<int, int>;
using Runs = std::vector<Run>;
using Ints = std::vector<int>;
using Vec = std::vector<double>;
void need(bool x) {
  if (!x)
    throw std::invalid_argument("Invalid projected interval");
}
struct Pool {
  Ints ids;
  Runs runs;
  int n;
  Pool(const Input<int> &parts, const Input<int> &left,
       const Input<int> &right) {
    auto x = parts.unchecked<2>();
    auto a = left.unchecked<1>();
    auto b = right.unchecked<1>();
    need(x.shape(1) >= 2 && a.shape(0) == b.shape(0));
    n = x.shape(0);
    ids.resize(n, -1);
    std::vector<std::pair<Run, int>> sorted;
    sorted.reserve(n);
    for (int i = 0; i < n; ++i) {
      need(0 <= x(i, 0) && x(i, 0) < x(i, 1) && x(i, 1) < b.shape(0));
      int u = a(x(i, 0)), v = b(x(i, 1));
      need(u >= 0 && u <= x(i, 0) && x(i, 1) <= v && v < b.shape(0));
      if (v - u <= 224)
        sorted.push_back({{u, v}, i});
    }
    std::sort(sorted.begin(), sorted.end());
    for (auto &t : sorted) {
      if (runs.empty() || runs.back() != t.first)
        runs.push_back(t.first);
      ids[t.second] = int(runs.size()) - 1;
    }
  }
  auto reduce(const Input<double> &values, int cap) const {
    auto w = values.unchecked<1>();
    need(w.shape(0) == n && cap > 0 && cap < 1024);
    Vec y(runs.size(), 0.);
    double total = 0., possible = 0.;
    for (int i = 0; i < n; ++i) {
      need(std::isfinite(w(i)) && w(i) >= 0.);
      total += w(i);
      if (ids[i] >= 0) {
        y[ids[i]] += w(i);
        possible += w(i);
      }
    }
    Ints index;
    for (int i = 0; i < (int)y.size(); ++i)
      if (y[i] > 0)
        index.push_back(i);
    int active = index.size();
    if (active > cap) {
      std::nth_element(
          index.begin(), index.begin() + cap, index.end(),
          [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); });
      index.resize(cap);
      std::sort(index.begin(), index.end());
    }
    Runs bounds;
    Vec result;
    double retained = 0.;
    for (int j : index) {
      bounds.push_back(runs[j]);
      result.push_back(y[j]);
      retained += y[j];
    }
    return std::make_tuple(bounds, result, total, possible, retained, active);
  }
};
} // namespace
PYBIND11_MODULE(_tarragon_pool, m) {
  py::class_<Pool>(m, "Pool")
      .def(py::init<const Input<int> &, const Input<int> &,
                    const Input<int> &>())
      .def("reduce", &Pool::reduce);
}
