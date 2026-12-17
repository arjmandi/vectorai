// Two matched controls for pricing single-unit changes in an ordered match.
#include <algorithm>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
namespace {
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using B = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using U = uint64_t;

void check(const I &words, const I &ptr, const I &target, const B &visible) {
  if (words.ndim() != 1 || target.ndim() != 1 || ptr.ndim() != 1 ||
      visible.ndim() != 2 || !visible.size() ||
      ptr.size() != visible.shape(1) + 1 || words.size() > 10000000 ||
      target.size() > 100000 || visible.size() > 30000000 ||
      ptr.data()[0] != 0 || ptr.data()[ptr.size() - 1] != words.size() ||
      !std::is_sorted(ptr.data(), ptr.data() + ptr.size()))
    throw std::invalid_argument("Check inputs to marginal scores");
}

// Drop globally impossible matches before stepping through the dense rows.
py::tuple dense(const I &words, const I &ptr, const I &target,
                const B &visible) {
  check(words, ptr, target, visible);
  const int n = visible.shape(1), draws = visible.shape(0), m = target.size(),
            length = m + 1;
  if ((n + 1LL) * length > 50000000)
    throw std::invalid_argument("Dense table too large");
  const int *y = target.data(), *p = ptr.data();
  std::unordered_set<int> known;
  for (int j = 0; j < m; ++j)
    known.insert(y[j]);
  std::vector<int> x, offsets(n + 1);
  x.reserve(words.size());
  for (int i = 0; i < n; ++i) {
    for (int k = p[i]; k < p[i + 1]; ++k)
      if (known.count(words.data()[k]))
        x.push_back(words.data()[k]);
    offsets[i + 1] = x.size();
  }
  auto apply = [&](int *row, int i) {
    for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
      int diagonal = 0;
      for (int j = 1; j <= m; ++j) {
        const int old = row[j];
        row[j] = x[k] == y[j - 1] ? diagonal + 1 : std::max(old, row[j - 1]);
        diagonal = old;
      }
    }
  };
  I out({draws, n}), base(draws);
  std::vector<int> prefix((n + 1) * length), temp(length), suffix(length);
  for (int d = 0; d < draws; ++d) {
    const bool *on = visible.data(d);
    for (int i = 0; i < n; ++i) {
      int *r = prefix.data() + i * length;
      std::copy_n(r, length, r + length);
      if (on[i])
        apply(r + length, i);
    }
    const int whole = prefix[n * length + m];
    base.mutable_data()[d] = whole;
    std::fill(suffix.begin(), suffix.end(), 0);
    for (int i = n - 1; i >= 0; --i) {
      const int *left = prefix.data() + i * length;
      if (!on[i]) {
        std::copy_n(left, length, temp.data());
        apply(temp.data(), i);
        left = temp.data();
      }
      int alt = 0;
      for (int j = 0; j <= m; ++j)
        alt = std::max(alt, left[j] + suffix[j]);
      out.mutable_data(d)[i] = on[i] ? whole - alt : alt - whole;
      if (on[i]) {
        for (int k = offsets[i + 1] - 1; k >= offsets[i]; --k) {
          int diagonal = 0;
          for (int j = m - 1; j >= 0; --j) {
            const int old = suffix[j];
            suffix[j] =
                x[k] == y[j] ? diagonal + 1 : std::max(old, suffix[j + 1]);
            diagonal = old;
          }
        }
      }
    }
    if (suffix[0] != whole)
      throw std::runtime_error("Mismatched reverse match");
  }
  return py::make_tuple(out, base);
}

// Allison-Dix, a shared prefix and no saved suffix rows. A change that does not
// affect the row at this boundary cannot alter the final match.
void step(std::vector<U> &row, const U *mask) {
  U carry = 1, debt = 0;
  for (size_t j = 0; j < row.size(); ++j) {
    U u = row[j], any = u | mask[j], shifted = (u << 1) | carry;
    carry = u >> 63;
    U sub = any - shifted, result = sub - debt;
    debt = (any < shifted) || (sub < debt);
    row[j] = any & ~result;
  }
}
int value(const std::vector<U> &row) {
  int r = 0;
  for (U v : row)
    r += __builtin_popcountll(v);
  return r;
}

py::tuple replay(const I &words, const I &ptr, const I &target,
                 const B &visible) {
  check(words, ptr, target, visible);
  const int n = visible.shape(1), draws = visible.shape(0), m = target.size(),
            blocks = std::max(1, (m + 63) / 64);
  const int *p = ptr.data();
  std::unordered_map<int, std::vector<U>> masks;
  for (int j = 0; j < m; ++j) {
    auto &v = masks[target.data()[j]];
    if (v.empty()) {
      if (masks.size() * blocks > 30000000)
        throw std::invalid_argument("Reference masks too large");
      v.resize(blocks);
    }
    v[j / 64] |= U(1) << (j % 64);
  }
  std::vector<const U *> use, seen;
  std::vector<int> offsets(n + 1);
  use.reserve(words.size());
  for (int i = 0; i < n; ++i) {
    for (int k = p[i]; k < p[i + 1]; ++k) {
      auto hit = masks.find(words.data()[k]);
      if (hit != masks.end())
        use.push_back(hit->second.data());
    }
    offsets[i + 1] = use.size();
  }
  std::vector<U> prefix(blocks), plus(blocks), other(blocks);
  I out({draws, n}), base(draws);
  for (int d = 0; d < draws; ++d) {
    const bool *on = visible.data(d);
    seen.clear();
    for (int i = 0; i < n; ++i)
      if (on[i])
        seen.insert(seen.end(), use.begin() + offsets[i],
                    use.begin() + offsets[i + 1]);
    std::fill(prefix.begin(), prefix.end(), 0);
    for (auto mask : seen)
      step(prefix, mask);
    const int whole = value(prefix);
    base.mutable_data()[d] = whole;
    std::fill(prefix.begin(), prefix.end(), 0);
    size_t tail = 0;
    for (int i = 0; i < n; ++i) {
      plus = prefix;
      for (int k = offsets[i]; k < offsets[i + 1]; ++k)
        step(plus, use[k]);
      if (on[i])
        tail += offsets[i + 1] - offsets[i];
      int gain = 0;
      if (plus != prefix) {
        other = on[i] ? prefix : plus;
        for (size_t k = tail; k < seen.size(); ++k)
          step(other, seen[k]);
        gain = on[i] ? whole - value(other) : value(other) - whole;
      }
      if (on[i])
        prefix.swap(plus);
      out.mutable_data(d)[i] = gain;
    }
    if (value(prefix) != whole)
      throw std::runtime_error("Mismatched final match");
  }
  return py::make_tuple(out, base);
}
} // namespace
PYBIND11_MODULE(_ordered_alternatives, m) {
  m.def("dense", &dense);
  m.def("replay", &replay);
}
