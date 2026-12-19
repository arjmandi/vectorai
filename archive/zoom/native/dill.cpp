// Exact occurrence increments for a finite conditional law over answers.
// The caller supplies only the permitted replies. A separate diagnostic invokes
// the same code with a single reference after the positions have been sealed.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
namespace {
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Seq = std::vector<int>;
using Bag = std::vector<Seq>;
constexpr int rules = 6;
constexpr int caps[] = {8, 12, 16, 24, 32, 48};
constexpr int N = 24 + 2 * rules;
struct Winner {
  double merit = -1.e100;
  int i = 0, j = 0;
  inline void add(double z, int a, int b) {
    if (z > merit + 1.e-11 ||
        (std::abs(z - merit) <= 1.e-11 &&
         (b - a > j - i || (b - a == j - i && a < i)))) {
      merit = z; i = a; j = b;
    }
  }
};
struct Tally {
  Winner w[N];
  inline void add(int i, int j, double lexical, double rare, const double* scores) {
    int k = j - i;
    for (int c = 5; c >= 0 && caps[c] >= k; --c) {
      w[c].add(-i, i, j);
      w[6 + c].add(k, i, j);
      w[12 + c].add(lexical, i, j);
      w[18 + c].add(rare, i, j);
    }
    for (int a = 0; a < 2 * rules; ++a) w[24 + a].add(scores[a], i, j);
  }
};
void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid highlight arrays");
}

py::tuple search(const Bag &tokens, const Seq &question,
                 const std::vector<double> &rarity,
                 Matrix<int> windows, Matrix<int> boundaries, const Bag &docs,
                 Matrix<double> laws) {
  auto win = windows.unchecked<2>();
  auto edge = boundaries.unchecked<2>();
  auto mass = laws.unchecked<3>();
  int n = mass.shape(0), v = rarity.size(), r = docs.size();
  need(n > 0 && win.shape(1) == 4 && edge.shape(1) == 2 &&
       edge.shape(0) == static_cast<int>(tokens.size()) && r > 0 &&
       mass.shape(1) == r && mass.shape(2) == rules);
  auto valid = [&](int t) { need(t >= 0 && t < v); };
  Seq q(v), lens(r), novel(r);
  for (int t : question) { valid(t); ++q[t]; }
  for (const auto& row : tokens) for (int t : row) valid(t);
  // index[t][c - 1] holds the replies with at least c copies of type t.
  std::vector<Bag> index(v);
  Seq counts(v);
  for (int h = 0; h < r; ++h) {
    lens[h] = docs[h].size();
    for (int t : docs[h]) {
      valid(t);
      if (!q[t]) ++novel[h];
      int x = counts[t]++;
      if (x == static_cast<int>(index[t].size())) index[t].emplace_back();
      index[t][x].push_back(h);
    }
    for (int t : docs[h]) counts[t] = 0;
  }
  std::vector<std::array<Tally, 2>> best(n);
  Seq have(r), fresh(r);
  Seq reset;
  for (int m = 0; m < win.shape(0); ++m) {
    int node = win(m, 0), pos = win(m, 1), a = win(m, 2), b = win(m, 3);
    need(node >= 0 && node < n && pos >= 0 && pos <= 1000000000 &&
         0 <= a && a < b && b <= static_cast<int>(tokens.size()) && b - a <= 224);
    for (int i = a; i < b; ++i) {
      if (!edge(i, 0)) continue;
      int length = 0, extra = 0, overlap = 0;
      double rare = 0;
      std::fill(have.begin(), have.end(), 0);
      std::fill(fresh.begin(), fresh.end(), 0);
      reset.clear();
      for (int j = i; j < std::min(b, i + 48); ++j) {
        for (int t : tokens[j]) {
          int x = counts[t]++;
          ++length;
          if (!x) reset.push_back(t);
          if (!q[t]) ++extra;
          if (x < q[t]) { ++overlap; rare += rarity[t]; }
          if (x < static_cast<int>(index[t].size())) {
            for (int h : index[t][x]) { ++have[h]; fresh[h] += !q[t]; }
          }
        }
        if (!edge(j, 1)) continue;
        double scores[2 * rules]{};
        for (int h = 0; h < r; ++h) {
          if (!have[h]) continue;
          double z = (2.0 * have[h]) / (length + lens[h]);
          double y = fresh[h] ? (2.0 * fresh[h]) / (extra + novel[h]) : 0.;
          for (int k = 0; k < rules; ++k) {
            double p = mass(node, h, k);
            scores[2*k] += p * z;
            scores[2*k+1] += p * y;
          }
        }
        int start = pos + i - a, end = pos + j + 1 - a;
        double f = 2.0 / std::max(1., length + static_cast<double>(question.size()));
        best[node][0].add(start, end, f*overlap, f*rare, scores);
        if (edge(i, 0) == 2 && edge(j, 1) == 2)
          best[node][1].add(start, end, f*overlap, f*rare, scores);
      }
      for (int t : reset) counts[t] = 0;
    }
  }
  Matrix<int> loc({n, 2, N, 2});
  Matrix<double> score({n, 2, N});
  auto ids = loc.mutable_unchecked<4>();
  auto z = score.mutable_unchecked<3>();
  for (int i = 0; i < n; ++i) for (int g = 0; g < 2; ++g)
    for (int k = 0; k < N; ++k) {
      const auto& w = best[i][g].w[k];
      ids(i,g,k,0) = w.i; ids(i,g,k,1) = w.j;
      z(i,g,k) = w.i == w.j ? 0. : w.merit;
    }
  return py::make_tuple(loc, score);
}
} // namespace
PYBIND11_MODULE(_dill, m) { m.def("search", &search); }
