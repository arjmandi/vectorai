// Pareto frontier of two source alignments, scored by both lengths and shared
// addresses.
#include <cstdint>
#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
namespace py = pybind11;

struct Point {
  int a, b, z, parent;
  bool covers(const Point &other) const {
    return a >= other.a && b >= other.b && z >= other.z;
  }
};
struct Step {
  int prev, position, kind;
};
using Cell = std::vector<Point>;
using Word = std::vector<int>;
using Result = std::tuple<int, int, int, Word, Word>;
static void add(Cell &bucket, Point p, std::vector<Step> &steps, int kind,
                int pos) {
  for (auto &q : bucket)
    if (q.covers(p))
      return;
  size_t i = 0;
  for (size_t j = 0; j < bucket.size(); ++j) {
    if (!p.covers(bucket[j]))
      bucket[i++] = bucket[j];
  }
  bucket.resize(i);
  if (kind) {
    if (steps.size() >= size_t(std::numeric_limits<int>::max()))
      throw std::overflow_error("too many steps");
    steps.push_back(Step{p.parent, pos, kind});
    p.parent = static_cast<int>(steps.size()) - 1;
  }
  bucket.push_back(p);
}

static py::tuple frontier(const Word &s, const Word &t, const Word &r) {
  if (t.size() > 20000 || r.size() > 20000 || s.size() > 2000000 ||
      (t.size() + 1) * (r.size() + 1) > 2000000)
    throw std::invalid_argument("Check alignment extent");
  const int m = t.size(), n = r.size(), width = n + 1;
  const auto size = (m + 1) * width;
  std::vector<Cell> prev(size), curr(size);
  for (auto &c : prev)
    c.push_back({0, 0, 0, -1});
  std::vector<Step> steps;
  uint64_t visits = 0, largest = 0;
  std::vector<int> match_t(m + 1), match_r(n + 1);
  for (int k = 0; k < int(s.size()); ++k) {
    bool any = false;
    for (int i = 1; i <= m; ++i) {
      match_t[i] = s[k] == t[i - 1];
      any |= match_t[i];
    }
    for (int j = 1; j <= n; ++j) {
      match_r[j] = s[k] == r[j - 1];
      any |= match_r[j];
    }
    if (!any)
      continue;
    for (int i = 0; i <= m; ++i)
      for (int j = 0; j <= n; ++j) {
        int pos = i * width + j;
        Cell &node = curr[pos];
        node = prev[pos];
        if (i)
          for (auto x : curr[pos - width])
            add(node, x, steps, 0, k);
        if (j)
          for (auto x : curr[pos - 1])
            add(node, x, steps, 0, k);
        if (match_t[i] && match_r[j]) {
          for (auto x : prev[pos - width - 1]) {
            ++x.a;
            ++x.b;
            ++x.z;
            add(node, x, steps, 3, k);
          }
        }
        if (match_t[i])
          for (auto x : prev[pos - width]) {
            ++x.a;
            add(node, x, steps, 1, k);
          }
        if (match_r[j])
          for (auto x : prev[pos - 1]) {
            ++x.b;
            add(node, x, steps, 2, k);
          }
        visits += node.size();
        if (node.size() > largest)
          largest = node.size();
      }
    curr.swap(prev);
  }
  std::vector<Result> answer;
  for (auto p : prev.back()) {
    Word a, b;
    for (int k = p.parent; k >= 0; k = steps[k].prev) {
      if (steps[k].kind & 1)
        a.push_back(steps[k].position);
      if (steps[k].kind & 2)
        b.push_back(steps[k].position);
    }
    std::reverse(a.begin(), a.end());
    std::reverse(b.begin(), b.end());
    answer.emplace_back(p.a, p.b, p.z, std::move(a), std::move(b));
  }
  return py::make_tuple(answer, visits, largest, steps.size());
}
PYBIND11_MODULE(_two_alignments, m) { m.def("frontier", &frontier); }
