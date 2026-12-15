// Scheduling of whole paragraphs in disjoint chains.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
struct Job {
  int row, first, stop, cost;
  double v, w;
};
struct Earlier {
  bool operator()(const Job &a, const Job &b) const {
    const double x = a.v / a.w, y = b.v / b.w;
    if (x != y)
      return x > y;
    if (a.row != b.row)
      return a.row < b.row;
    return a.first < b.first;
  }
};
struct Later {
  bool operator()(const Job &a, const Job &b) const { return Earlier{}(b, a); }
};

static py::tuple run(Matrix<int> price, Matrix<double> gain, Matrix<int> lo,
                     Matrix<int> hi, double patience, int kind) {
  if (price.ndim() != 2 || price.size() < 1 || price.size() > 10000000 ||
      gain.ndim() != 2 || gain.shape(0) != price.shape(0) ||
      gain.shape(1) != price.shape(1) || lo.ndim() != 1 || hi.ndim() != 1 ||
      lo.size() != price.shape(0) || hi.size() != price.shape(0) ||
      !(patience == 0. || (patience >= 1 && patience <= 1.e14)) || kind < 0 ||
      kind > 2)
    throw std::invalid_argument("Check inputs to trail scheduler");
  auto c = price.unchecked<2>();
  auto u = gain.unchecked<2>();
  int n = c.shape(0), d = c.shape(1);
  std::vector<Job> jobs, stack;
  std::vector<std::pair<int, int>> path;
  int chunks = 0;
  bool discount = patience > 0;
  auto make = [&](int i, int j) {
    const int amount = c(i, j);
    const double decay = discount ? std::exp(-amount / patience) : 1.;
    const double w = discount ? -std::expm1(-amount / patience) : amount;
    return Job{i, j, j + 1, amount, decay * u(i, j), w};
  };
  for (int i = 0; i < n; ++i) {
    const int first = lo.data()[i], stop = hi.data()[i];
    if (first < 0 || first > stop || stop > d)
      throw std::invalid_argument("Check range");
    stack.clear();
    int total = 0;
    for (int j = first; j < stop; ++j) {
      if (c(i, j) <= 0 || c(i, j) > 1000000 ||
          !(u(i, j) >= 0. && u(i, j) <= 1.e9))
        throw std::invalid_argument("Bad cost or gain");
      total += c(i, j);
      if (total > 100000000)
        throw std::invalid_argument("Chain too large");
      Job job = make(i, j);
      if (kind)
        continue;
      while (!stack.empty() &&
             stack.back().v / stack.back().w < job.v / job.w) {
        const Job a = stack.back();
        stack.pop_back();
        const double carry = discount ? std::exp(-a.cost / patience) : 1.;
        job = Job{i,
                  a.first,
                  job.stop,
                  a.cost + job.cost,
                  a.v + carry * job.v,
                  a.w + carry * job.w};
      }
      stack.push_back(job);
    }
    jobs.insert(jobs.end(), stack.begin(), stack.end());
  }
  if (kind == 0) {
    std::sort(jobs.begin(), jobs.end(), Earlier{});
    chunks = jobs.size();
    for (auto &b : jobs)
      for (int j = b.first; j < b.stop; j++)
        path.emplace_back(b.row, j);
  } else {
    std::priority_queue<Job, std::vector<Job>, Later> q;
    auto push = [&](int i, int j) {
      if (j >= hi.data()[i])
        return;
      Job a = make(i, j);
      if (kind == 2) {
        a.w = 1.;
        a.v = u(i, j);
      }
      q.push(a);
    };
    for (int i = 0; i < n; i++)
      push(i, lo.data()[i]);
    while (!q.empty()) {
      Job job = q.top();
      q.pop();
      path.emplace_back(job.row, job.first);
      push(job.row, job.stop);
    }
    chunks = path.size();
  }
  py::array_t<int> out({int(path.size()), 2});
  auto v = out.mutable_unchecked<2>();
  for (size_t j = 0; j < path.size(); j++) {
    v(j, 0) = path[j].first;
    v(j, 1) = path[j].second;
  }
  return py::make_tuple(out, chunks);
}
PYBIND11_MODULE(_allotment, m) { m.def("run", &run); }
