// Factor a transition through shared terms without forming a square matrix.
// All probabilities are column oriented. A document can jump only to a
// different document. Mass sent outside the candidate set is never
// renormalized.
#include <algorithm>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ind = py::array_t<int, py::array::c_style | py::array::forcecast>;

static Vec solve(const Ind &ptr, const Ind &words, const Ind &other,
                 const Vec &rates, const Vec &initial, int steps) {
  using std::invalid_argument;
  using std::vector;
  if (initial.ndim() != 2 || ptr.ndim() != 1 || words.ndim() != 1 ||
      other.ndim() != 1 || rates.ndim() != 2 || steps < 0 || steps > 128 ||
      ptr.size() < 2 || initial.shape(0) != ptr.size() - 1 ||
      rates.shape(0) != words.size() || rates.shape(1) != initial.shape(1) ||
      initial.shape(1) < 1 || ptr.size() > 2000001 || other.size() > 5000000 ||
      words.size() > 50000000 || initial.shape(1) > 32 ||
      initial.size() * (steps + 1) > 100000000 ||
      (other.size() + words.size()) * initial.shape(1) > 100000000)
    throw invalid_argument("Invalid transfer array dimensions");
  const int n = initial.shape(0), c = initial.shape(1), m = other.size();
  const int *p = ptr.data(), *id = words.data(), *d = other.data();
  const double *w = rates.data(), *start = initial.data();
  if (p[0] != 0 || p[n] != words.size())
    throw invalid_argument("Invalid local offsets");
  vector<int> degree(m);
  for (int j = 0; j < m; ++j) {
    if (d[j] < 1)
      throw invalid_argument("Empty jump neighborhood");
  }
  for (int i = 0; i < n; ++i) {
    if (p[i] < 0 || p[i + 1] < p[i] || p[i + 1] > words.size())
      throw invalid_argument("Nonmonotone local offsets");
    for (int e = p[i]; e < p[i + 1]; ++e) {
      if (id[e] < 0 || id[e] >= m || (e > p[i] && id[e] <= id[e - 1]))
        throw invalid_argument("Expected unique sorted clues");
      if (++degree[id[e]] - 1 > d[id[e]])
        throw invalid_argument("Fewer neighbors than the known locations");
    }
    for (int k = 0; k < c; ++k) {
      if (!std::isfinite(start[i * c + k]) || start[i * c + k] < 0 ||
          start[i * c + k] > 1)
        throw invalid_argument("Invalid initial mass");
      double sum = 0;
      for (int e = p[i]; e < p[i + 1]; ++e) {
        if (!std::isfinite(w[e * c + k]) || w[e * c + k] < 0)
          throw invalid_argument("Invalid link rate");
        sum += w[e * c + k] * d[id[e]];
      }
      if (sum > 1.0 + 1.e-10)
        throw invalid_argument("The transition creates mass");
    }
  }
  Vec result({steps + 1, n, c});
  double *current = result.mutable_data();
  std::copy(start, start + n * c, current);
  vector<double> buf((size_t)m * c);
  for (int r = 0; r < steps; ++r) {
    std::fill(buf.begin(), buf.end(), 0.0);
    for (int i = 0; i < n; ++i) {
      for (int e = p[i]; e < p[i + 1]; ++e) {
        double *at = buf.data() + id[e] * c;
        for (int k = 0; k < c; ++k)
          at[k] += w[e * c + k] * current[i * c + k];
      }
    }
    double *next = current + n * c;
    std::fill(next, next + n * c, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int e = p[i]; e < p[i + 1]; ++e) {
        const double *at = buf.data() + id[e] * c;
        for (int k = 0; k < c; ++k)
          next[i * c + k] +=
              std::max(0.0, at[k] - w[e * c + k] * current[i * c + k]);
      }
    }
    current = next;
  }
  return result;
}

PYBIND11_MODULE(_motif_walk, m) { m.def("solve", &solve); }
