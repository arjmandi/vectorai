// Orbit of one reference in an entire stored book. Diagnostic only.
#include <algorithm>
#include <array>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
namespace {
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Seq = std::vector<int>;
void need(bool x) {
  if (!x)
    throw std::invalid_argument("Invalid book or reference");
}
constexpr int caps[] = {48, 112, 224};
struct Win {
  int matches = 0, size = 1, a = 0, b = 0;
  inline void add(int c, int d, int left, int right) {
    if (c * size > matches * d) {
      matches = c;
      size = d;
      a = left;
      b = right;
    }
  }
};
struct Range {
  Win full, novel;
  bool exact = false;
};
py::tuple run(I tokens, I offsets, I lower, I upper, I pieces, I target,
              I novel) {
  for (auto &t : {tokens, offsets, lower, upper, pieces, target, novel})
    need(t.ndim() == 1);
  int n = offsets.size() - 1, m = target.size(), v = novel.size(),
      L = tokens.size();
  need(n > 0 && n <= 5000000 && L <= 10000000 && m > 0 && m <= 512 && v >= 2);
  const int *x = tokens.data(), *p = offsets.data(), *left = lower.data(),
            *right = upper.data();
  const int *part = pieces.data(), *y = target.data(), *fresh = novel.data();
  need(p[0] == 0 && p[n] == L && lower.size() == n + 1 &&
       upper.size() == n + 1 && pieces.size() == n);
  Seq total(v, 0), f(n + 1, 0), count(v, 0), hits;
  int r = 0;
  std::vector<Seq> places(v);
  for (int j = 0; j < v; ++j)
    need(fresh[j] == 0 || fresh[j] == 1);
  for (int j = 0; j < m; ++j) {
    need(y[j] > 0 && y[j] < v);
    ++total[y[j]];
    r += fresh[y[j]];
    places[y[j]].push_back(j);
  }
  for (int i = 0; i < n; ++i) {
    need(p[i] <= p[i + 1] && left[i] >= 0 && left[i] <= i &&
         right[i + 1] >= i + 1 && right[i + 1] <= n);
    need(i == 0 || part[i] >= part[i - 1]);
    bool hit = false;
    f[i + 1] = f[i];
    for (int a = p[i]; a < p[i + 1]; ++a) {
      need(x[a] > 0 && x[a] < v);
      hit |= total[x[a]] != 0;
      f[i + 1] += fresh[x[a]];
    }
    if (hit)
      hits.push_back(i);
  }
  Range best[4][3];
  // Four families: guarded chunk, guarded book, raw chunk, raw book.
  py::array_t<int> dist({m, m + 1});
  std::fill(dist.mutable_data(), dist.mutable_data() + m * (m + 1), 225);
  auto cost = dist.mutable_unchecked<2>();
  Seq touched;
  for (int h = 0; h < (int)hits.size(); ++h) {
    int i = hits[h], a = left[i];
    // A previous matching word inside the mandatory closure owns the whole
    // start.
    bool guard = (h == 0 || hits[h - 1] < a) && i - a < 224;
    int c = 0, u = 0;
    for (int j = h; j < (int)hits.size(); ++j) {
      int k = hits[j], b = k + 1;
      if (b - i > 224)
        break;
      for (int q = p[k]; q < p[b]; ++q) {
        int t = x[q];
        if (!total[t])
          continue;
        if (!count[t])
          touched.push_back(t);
        if (++count[t] <= total[t]) {
          ++c;
          u += fresh[t];
        }
      }
      auto score = [&](int row, int start, int stop) {
        int w = stop - start;
        if (w > 224)
          return;
        int d = m + p[stop] - p[start], e = r + f[stop] - f[start];
        bool exact = 2 * c == d && std::equal(y, y + m, x + p[start]);
        int first = row + (part[start] != part[stop - 1]);
        for (int id = first; id <= row + 1; ++id) {
          for (int z = 2; z >= 0 && w <= caps[z]; --z) {
            auto &o = best[id][z];
            o.full.add(c, d, start, stop);
            o.novel.add(u, e, start, stop);
            o.exact |= exact;
          }
        }
      };
      score(2, i, b);
      if (guard && (j + 1 == (int)hits.size() || hits[j + 1] >= right[b]))
        score(0, a, right[b]);
    }
    for (int t : touched)
      count[t] = 0;
    touched.clear();
    // Shortest guarded quotation matching each nonempty reference substring.
    if (!guard || p[a] != p[i])
      continue;
    for (int from : places[x[p[i]]]) {
      int to = from;
      for (int b = i + 1; b <= n && b - a <= 224 && part[b - 1] == part[a];
           ++b) {
        int l = p[b - 1];
        for (; l < p[b] && to < m && y[to] == x[l]; ++l)
          ++to;
        if (l < p[b])
          break;
        int end = right[b];
        if (p[end] == p[b] && part[end - 1] == part[a])
          cost(from, to) = std::min(cost(from, to), end - a);
        if (to >= m)
          break;
      }
    }
  }
  py::array_t<int> wins({4, 3, 7});
  auto outs = wins.mutable_unchecked<3>();
  for (int j = 0; j < 4; ++j)
    for (int z = 0; z < 3; ++z) {
      auto &b = best[j][z];
      outs(j, z, 0) = b.full.a;
      outs(j, z, 1) = b.full.b;
      outs(j, z, 2) = b.novel.a;
      outs(j, z, 3) = b.novel.b;
      outs(j, z, 4) = b.exact;
      outs(j, z, 5) = b.full.matches;
      outs(j, z, 6) = b.novel.matches;
    }
  return py::make_tuple(wins, dist);
}

// Paths may take a literal reference interval or supply its next token
// externally. Track exact costs by number of supplied words and at most K
// source pieces.
I gaps(I dist, I cost) {
  need(dist.ndim() == 2 && dist.shape(0) == cost.size() && cost.ndim() == 1);
  int m = cost.size(), d = m + 1;
  need(m >= 1 && m <= 512 && dist.shape(1) == d);
  auto t = dist.unchecked<2>();
  auto c = cost.unchecked<1>();
  for (int i = 0; i < m; ++i) {
    need(c(i) == 1 || c(i) == 0);
    for (int j = i + 1; j <= m; ++j)
      need(t(i, j) > 0);
  }
  const int limits[] = {1, 2, 4, 8, -1};
  I out({5, 3});
  auto o = out.mutable_unchecked<2>();
  for (int h = 0; h < 5; ++h) {
    int K = std::min(limits[h], m);
    bool any = K < 0;
    if (any)
      K = 0;
    Seq s(d * d * (K + 1), 225);
    auto state = [&](int i, int k) { return s.data() + (i * (K + 1) + k) * d; };
    state(0, 0)[0] = 0;
    for (int i = 0; i < m; ++i) {
      for (int k = 0; k <= K; ++k) {
        int *src = state(i, k), *dst = state(i + 1, k);
        for (int r = 0; r <= i; ++r)
          dst[r + c(i)] = std::min(dst[r + c(i)], src[r]);
        if (!any && k == K)
          continue;
        for (int j = i + 1; j <= m; ++j) {
          int price = t(i, j);
          if (price > 224)
            continue;
          int *b = state(j, any ? 0 : k + 1);
          for (int r = 0; r <= i; ++r)
            b[r] = std::min(b[r], src[r] + price);
        }
      }
    }
    for (int j = 0; j < 3; ++j) {
      int r = 0;
      for (; r <= m; ++r) {
        bool ok = false;
        for (int u = 0; u <= K; ++u)
          ok |= state(m, u)[r] <= caps[j];
        if (ok)
          break;
      }
      need(r <= m);
      o(h, j) = r;
    }
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_cilantro, m) {
  m.def("run", &run);
  m.def("gaps", &gaps);
}
