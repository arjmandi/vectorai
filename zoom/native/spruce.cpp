// Exact finite numerical tree inference. The Python compiler supplies postorder
// nodes, a shared predicate table and per-tree leaf values in their stored
// order.
#include <algorithm>
#include <array>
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
using F = Buf<float>;
using I = Buf<int>;
using Byte = std::uint8_t;
constexpr int W = 64;
constexpr int MAXLEAF = 64;

void check(bool v) {
  if (!v)
    throw std::invalid_argument(
        "Check numerical tree layout and finite inputs");
}

struct Branch {
  int predicate, left, right;
};
struct Tree {
  int begin, end, size, offset;
};
struct Test {
  int column;
  float threshold;
};

class Forest {
  int width;
  std::vector<Test> cond;
  std::vector<Branch> branches;
  std::vector<Tree> trees;
  std::vector<double> leaves;

public:
  Forest(int features, const I &columns, const F &limits, const I &nodes,
         const I &cuts, const D &scores)
      : width(features) {
    check(width > 0 && width <= 4096);
    check(columns.ndim() == 1 && limits.ndim() == 1 &&
          columns.size() == limits.size() && columns.size() <= 50000);
    check(nodes.ndim() == 2 && nodes.shape(1) == 3 &&
          nodes.shape(0) <= 1000000);
    check(cuts.ndim() == 1 && cuts.size() >= 2 && cuts.size() <= 50001 &&
          cuts.data()[0] == 0 &&
          cuts.data()[cuts.size() - 1] == nodes.shape(0));
    check(scores.ndim() == 1 &&
          scores.size() == nodes.shape(0) + cuts.size() - 1);
    for (py::ssize_t i = 0; i < columns.size(); i++) {
      auto c = columns.data()[i];
      auto a = limits.data()[i];
      check(c >= 0 && c < width && std::isfinite(a));
      cond.push_back({c, a});
    }
    int offset = 0;
    for (py::ssize_t j = 1; j < cuts.size(); j++) {
      int a = cuts.data()[j - 1], b = cuts.data()[j];
      check(b >= a && b <= nodes.shape(0) && b - a < MAXLEAF);
      int n = b - a + 1;
      for (int i = a; i < b; ++i) {
        const int *p = nodes.data(i);
        check(p[0] >= 0 && p[0] < int(cond.size()));
        for (int u = 1; u <= 2; u++)
          check(p[u] >= -n && p[u] < i - a);
        auto loc = [](int pos) { return pos < 0 ? -1 - pos : MAXLEAF + pos; };
        branches.push_back({p[0], loc(p[1]), loc(p[2])});
      }
      trees.push_back({a, b, n, offset});
      offset += n;
    }
    check(offset == scores.size());
    leaves.assign(scores.data(), scores.data() + scores.size());
    for (double v : leaves)
      check(std::isfinite(v));
  }

  D predict(const F &x) const {
    check(x.ndim() == 2 && x.shape(1) == width && x.shape(0) < 100000000);
    int n = int(x.shape(0));
    D result(n);
    std::vector<std::array<float, W>> values(width);
    std::vector<std::array<Byte, W>> pass(cond.size());
    std::array<std::array<Byte, W>, MAXLEAF * 2> id;
    for (int k = 0; k < MAXLEAF; k++)
      id[k].fill(Byte(k));
    for (int a = 0; a < n; a += W) {
      int count = std::min(n - a, W);
      auto out = result.mutable_data(a);
      std::fill_n(out, count, 0.);
      for (int j = 0; j < count; j++) {
        const float *p = x.data(a + j);
        for (int f = 0; f < width; f++) {
          check(std::isfinite(p[f]));
          values[f][j] = p[f];
        }
      }
      for (std::size_t k = 0; k < cond.size(); k++) {
        const auto &v = values[cond[k].column];
        auto &flag = pass[k];
        const float t = cond[k].threshold;
        for (int j = 0; j < W; j++)
          flag[j] = v[j] <= t ? Byte(255) : Byte(0);
      }
      for (const auto &t : trees) {
        for (int k = t.begin; k < t.end; k++) {
          const auto &b = branches[k];
          const auto &flag = pass[b.predicate];
          const auto &l = id[b.left];
          const auto &r = id[b.right];
          auto &y = id[MAXLEAF + k - t.begin];
          for (int j = 0; j < W; j++)
            y[j] = Byte((l[j] & flag[j]) | (r[j] & ~flag[j]));
        }
        auto vals = leaves.data() + t.offset;
        const auto &i = id[t.size == 1 ? 0 : MAXLEAF + t.size - 2];
        for (int j = 0; j < count; j++)
          out[j] += vals[i[j]];
      }
    }
    return result;
  }
};
} // namespace
PYBIND11_MODULE(_spruce, m) {
  py::class_<Forest>(m, "Forest")
      .def(py::init<int, const I &, const F &, const I &, const I &,
                    const D &>())
      .def("predict", &Forest::predict, py::arg("features").noconvert());
}
