// Standalone optimality test. No calls to the price or segmentation code.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <pybind11/numpy.h>
#include <queue>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::int64_t;
using Z = __int128;
using Data = py::array_t<I, py::array::c_style>;
constexpr I top = I(1) << 60;
void insist(bool ok) {
  if (!ok)
    throw std::invalid_argument("No valid certificate of the proposed rates");
}

struct Cell {
  I l, r, u, v;
  int rank;
};
struct Job {
  int a, b;
  Z remaining;
  I den;
};
struct Earlier {
  bool operator()(const Job &x, const Job &y) const {
    return x.b == y.b ? x.a > y.a : x.b > y.b;
  }
};

py::tuple verify(Data table, Data spans, Data mass) {
  insist(table.ndim() == 2 && table.shape(1) == 4 && spans.ndim() == 2 &&
         spans.shape(1) == 2 && mass.ndim() == 1 &&
         spans.shape(0) == mass.size() && mass.size() <= 10000000 &&
         table.shape(0) <= 2 * mass.size());
  int n = int(table.shape(0)), m = int(mass.size());
  std::vector<Cell> cells(n);
  int groups = 0;
  for (int j = 0; j < n; ++j) {
    const I *p = table.data(j);
    insist(0 <= p[0] && p[0] < p[1] && p[1] <= top && p[2] > 0 && p[3] > 0 &&
           p[2] <= top && p[3] <= top && std::gcd(p[2], p[3]) == 1);
    if (j) {
      const auto &last = cells[j - 1];
      Z diff = Z(last.u) * p[3] - Z(last.v) * p[2];
      insist(diff > 0 || (diff == 0 && last.l < p[0]));
      groups += int(diff > 0);
    } else
      groups = 1;
    cells[j] = {p[0], p[1], p[2], p[3], groups};
  }
  std::sort(cells.begin(), cells.end(),
            [](auto &a, auto &b) { return a.l < b.l; });
  std::vector<int> before(n), after(n), stack;
  std::vector<I> size(n + 1);
  // A larger rank means a strictly cheaper place to put work.
  for (int i = 0; i < n; ++i) {
    if (i)
      insist(cells[i].l >= cells[i - 1].r);
    size[i + 1] = size[i] + (cells[i].r - cells[i].l);
    while (!stack.empty() && cells[stack.back()].rank <= cells[i].rank)
      stack.pop_back();
    before[i] = stack.empty() ? -1 : stack.back();
    stack.push_back(i);
  }
  stack.clear();
  for (int i = n - 1; i >= 0; --i) {
    while (!stack.empty() && cells[stack.back()].rank <= cells[i].rank)
      stack.pop_back();
    after[i] = stack.empty() ? n : stack.back();
    stack.push_back(i);
  }
  std::vector<Job> jobs;
  Z sum = 0;
  for (int j = 0; j < m; ++j) {
    const I *p = spans.data(j);
    I w = mass.data()[j];
    insist(0 <= p[0] && p[0] < p[1] && p[1] <= top && w >= 0);
    sum += w;
    if (!w)
      continue;
    int a = int(std::lower_bound(cells.begin(), cells.end(), p[0],
                                 [](const Cell &c, I x) { return c.l < x; }) -
                cells.begin());
    int b = int(std::lower_bound(cells.begin(), cells.end(), p[1],
                                 [](const Cell &c, I x) { return c.r < x; }) -
                cells.begin()) +
            1;
    insist(a < b && b <= n && cells[a].l == p[0] && cells[b - 1].r == p[1] &&
           size[b] - size[a] == p[1] - p[0]);
    jobs.push_back({a, b, w, 0});
  }
  insist(sum <= top);
  std::sort(jobs.begin(), jobs.end(), [](auto a, auto b) { return a.a < b.a; });
  std::priority_queue<Job, std::vector<Job>, Earlier> heap;
  int next = 0, pieces = 0, peak = 0;
  // Scale a job's volume upon its first use. Later EDF preemptions must
  // preserve the same rate on all its assignments, and hence the denominator.
  for (int i = 0; i < n; ++i) {
    auto &c = cells[i];
    while (next < int(jobs.size()) && jobs[next].a == i)
      heap.push(jobs[next++]);
    peak = std::max(peak, int(heap.size()));
    Z available = Z(c.r - c.l) * c.u;
    while (available > 0) {
      insist(!heap.empty());
      auto job = heap.top();
      heap.pop();
      if (job.den == 0) {
        job.den = c.v;
        job.remaining *= c.v;
      }
      insist(job.b > i && job.a <= i && job.den == c.v && before[i] < job.a &&
             after[i] >= job.b);
      Z use = std::min(job.remaining, available);
      job.remaining -= use;
      available -= use;
      pieces++;
      if (job.remaining)
        heap.push(job);
    }
  }
  insist(heap.empty() && next == int(jobs.size()));
  return py::make_tuple(groups, pieces, peak);
}
} // namespace
PYBIND11_MODULE(_bind_audit, m) {
  m.def("verify", &verify, py::arg("table").noconvert(),
        py::arg("spans").noconvert(), py::arg("mass").noconvert());
}
