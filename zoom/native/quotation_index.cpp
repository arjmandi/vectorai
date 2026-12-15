// Online quotations use at most sixteen runs. Never allocate a book-wide power
// set.
#include "window_index.hpp"
#include <cmath>

namespace quote {
namespace py = pybind11;
using std::invalid_argument;
using std::vector;
using win::Direct;
using win::Ints;
using win::Wide;
using Real = py::array_t<double, py::array::c_style>;
static constexpr int limit = 16;

int rank(int r) {
  if (r < 1 || r > limit)
    throw invalid_argument("Expected one to sixteen quotation runs");
  return 1 << r;
}

Real capture(const Real &start, const Real &p, const Real &term,
             const Real &share) {
  if (start.ndim() != 1 || start.size() < 1 || start.size() > 64 ||
      term.ndim() != 1 || term.size() != start.size() || share.ndim() != 2 ||
      share.shape(0) != start.size() || p.ndim() != 2 ||
      p.shape(0) != start.size() || p.shape(1) != start.size())
    throw invalid_argument("Check forward field");
  int n = (int)start.size(), r = (int)share.shape(1), z = rank(r);
  auto at = start.unchecked<1>();
  auto end = term.unchecked<1>();
  auto h = p.unchecked<2>();
  auto a = share.unchecked<2>();
  // Mass leaving a node is indexed by the SET of runs touched, not the last
  // run.
  vector<vector<double>> left(n);
  vector<double> final(z, 0.);
  double total = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(at(i)) || at(i) < 0 || !std::isfinite(end(i)) ||
        end(i) < 0)
      throw invalid_argument("Invalid initial mass or termination");
    total += at(i);
    int high = 1;
    double part = 0, sum = end(i);
    for (int j = 0; j < n; ++j) {
      if (!std::isfinite(h(i, j)) || h(i, j) < 0 || (j <= i && h(i, j) > 0))
        throw invalid_argument("Invalid transition");
      sum += h(i, j);
    }
    for (int t = 0; t < r; ++t) {
      if (!std::isfinite(a(i, t)) || a(i, t) < 0)
        throw invalid_argument("Invalid exposure");
      if (a(i, t) > 0)
        high = 2 << t;
      part += a(i, t);
    }
    int count = 1;
    for (int j = 0; j < i; ++j)
      if (h(j, i) > 0)
        count = std::max(count, (int)left[j].size());
    vector<double> incoming(count, 0);
    incoming[0] = at(i);
    for (int j = 0; j < i; ++j)
      if (h(j, i) > 0) {
        const double scale = h(j, i);
        for (int m = 0; m < (int)left[j].size(); ++m)
          incoming[m] += scale * left[j][m];
      }
    auto &b = left[i];
    b.assign(std::max(count, high), 0);
    if (std::abs(sum - 1) > 1.e-9 || std::abs(part - 1) > 1.e-9)
      throw invalid_argument("Flow must conserve mass");
    for (int t = 0; t < r; ++t)
      if (a(i, t) > 0) {
        const int bit = 1 << t;
        const double scale = a(i, t);
        for (int m = 0; m < count; ++m)
          b[m | bit] += scale * incoming[m];
      }
    for (int m = 0; m < (int)b.size(); ++m)
      final[m] += end(i) * b[m];
  }
  // A path is missed iff all its observed quotes belong to the complement.
  for (int bit = 1; bit < z; bit *= 2)
    for (int j = 0; j < z; j += 2 * bit)
      for (int t = j; t < j + bit; ++t)
        final[t + bit] += final[t];
  double all = final[z - 1];
  if (std::abs(all - total) > 1.e-7 * (1 + total))
    throw std::runtime_error("Miscalculated total path mass");
  Real values(z);
  for (int m = 0; m < z; ++m)
    values.mutable_data()[m] = all - final[(z - 1) ^ m];
  return values;
}

Ints exact(const Ints &words, const Ints &request, const Ints &lengths) {
  win::checkseq(lengths);
  win::checkseq(words);
  win::checkseq(request);
  int r = (int)lengths.size(), z = rank(r);
  if (request.size() > 65536)
    throw invalid_argument("Reference too large for quote analysis");
  vector<int> first(1, 0);
  for (int j = 0; j < r; ++j) {
    int len = lengths.data()[j];
    if (len < 0 || len > words.size() - first.back())
      throw invalid_argument("Bad quote boundaries");
    first.push_back(first.back() + len);
  }
  if (words.size() != first.back())
    throw invalid_argument("Missing source words");
  Direct d(words, request, false);
  Ints result(z);
  int *out = result.mutable_data();
  out[0] = 0;
  if (d.blocks == 0) {
    std::fill(out, out + z, 0);
    return result;
  }
  // A depth-first traversal shares the LCS rows for common selected prefixes.
  vector<Wide> state((r + 1) * d.blocks, 0);
  auto visit = [&](auto &recur, int mask, int next, int level) -> void {
    const Wide *here = state.data() + level * d.blocks;
    Wide *child = state.data() + (level + 1) * d.blocks;
    for (int i = next; i < r; ++i) {
      int q = mask | (1 << i);
      std::copy(here, here + d.blocks, child);
      for (int x = first[i]; x < first[i + 1]; ++x) {
        if (d.which[x] < 0)
          continue;
        auto pattern = d.mask.data() + d.which[x];
        Wide carry = 1, borrow = 0;
        for (int t = 0; t < d.blocks; ++t) {
          Wide v = child[t], a = v | pattern[t], b = (v << 1) | carry;
          carry = v >> 63;
          Wide diff = a - b - borrow;
          borrow = (a < b) || ((a == b) && borrow);
          child[t] = a & ~diff;
        }
      }
      int v = 0;
      for (int k = 0; k < d.blocks; ++k)
        v += __builtin_popcountll(child[k]);
      out[q] = v;
      if (i + 1 < r)
        recur(recur, q, i + 1, level + 1);
    }
  };
  visit(visit, 0, 0, 0);
  return result;
}

py::tuple incremental(const Ints &lengths, const Ints &capacity,
                      const Real &utility) {
  win::checkseq(lengths);
  win::checkseq(capacity);
  const int r = (int)lengths.size(), z = rank(r), k = (int)capacity.size();
  if (k < 1 || k > 100000 || utility.ndim() != 2 || utility.shape(1) != z)
    throw invalid_argument("Incompatible utility");
  int n = (int)utility.shape(0);
  vector<int> size(z, 0), first(z, 0);
  for (int j = 0; j < r; ++j)
    if (lengths.data()[j] < 1 || lengths.data()[j] > 1000000)
      throw invalid_argument("Check quote costs");
  const int *c = capacity.data();
  if (!std::is_sorted(c, c + k) || c[0] < 0)
    throw invalid_argument("Increasing capacities required");
  for (int m = 1; m < z; ++m) {
    int l = m & -m;
    size[m] = size[m ^ l] + lengths.data()[__builtin_ctz(l)];
    first[m] = (int)(std::lower_bound(c, c + k, size[m]) - c);
  }
  if (first[z - 1] >= k)
    throw invalid_argument("Final offer must fit");
  Ints result({n, k}), orders({n, r});
  Real best(n), envelope({n, k});
  vector<double> dp(z);
  vector<int> trace(z);
  for (int i = 0; i < n; ++i) {
    const double *v = utility.data() + i * z;
    double *high = envelope.mutable_data() + i * k;
    for (int j = 0; j < k; ++j)
      high[j] = v[0];
    for (int m = 0; m < z; ++m) {
      if (!std::isfinite(v[m]))
        throw invalid_argument("Non-finite score");
      high[first[m]] = std::max(high[first[m]], v[m]);
    }
    for (int j = 1; j < k; ++j)
      high[j] = std::max(high[j], high[j - 1]);
    dp[z - 1] = (k - first[z - 1]) * v[z - 1];
    // Ties choose the earliest next quotation. Values can be non-integral.
    for (int m = z - 2; m >= 0; --m) {
      double top = -std::numeric_limits<double>::infinity();
      int pick = 0;
      for (int add = (z - 1) ^ m; add; add &= add - 1) {
        int flag = add & -add;
        int next = m | flag;
        auto score = dp[next] + (first[next] - first[m]) * v[m];
        if (score > top) {
          top = score;
          pick = flag;
        }
      }
      dp[m] = top;
      trace[m] = pick;
    }
    int m = 0, step = 0;
    for (int j = 0; j < r; ++j) {
      int next = m | trace[m];
      orders.mutable_data()[i * r + j] = __builtin_ctz(trace[m]);
      while (step < first[next])
        result.mutable_data()[i * k + step++] = m;
      m = next;
    }
    while (step < k)
      result.mutable_data()[i * k + step++] = m;
    best.mutable_data()[i] = dp[0];
  }
  return py::make_tuple(orders, result, best, envelope);
}

Real coverage(const Ints &tags, const Real &mass, int r) {
  int z = rank(r);
  win::checkseq(tags);
  if (mass.ndim() != 1 || mass.size() != tags.size())
    throw invalid_argument("Check coverage weights");
  vector<double> sums(z);
  for (int i = 0; i < tags.size(); ++i) {
    int j = tags.data()[i];
    if (j < 0 || j >= z || !std::isfinite(mass.data()[i]) || mass.data()[i] < 0)
      throw invalid_argument("Invalid term contribution");
    sums[j] += mass.data()[i];
  }
  for (int j = 1; j < z; j *= 2)
    for (int start = 0; start < z; start += j * 2)
      for (int i = start; i < start + j; ++i)
        sums[i + j] += sums[i];
  Real out(z);
  for (int i = 0; i < z; ++i)
    out.mutable_data()[i] = sums[z - 1] - sums[(z - 1) ^ i];
  return out;
}
} // namespace quote

PYBIND11_MODULE(_quotation_index, m) {
  using namespace quote;
  m.def("capture", &capture);
  m.def("exact", &exact);
  m.def("incremental", &incremental);
  m.def("coverage", &coverage);
}
