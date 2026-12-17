// All whole-unit insertion and deletion gains for an arbitrary set of visible
// units. Prefix and suffix score rows use one bit per reference position.
#include <algorithm>
#include <array>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
namespace {
using U = uint64_t;
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using B = py::array_t<bool, py::array::c_style | py::array::forcecast>;
struct Gain {
  int8_t delta, peak;
};

// The high bit of the suffix byte corresponds to the low bit of the prefix
// byte.
const auto &table() {
  static const std::array<Gain, 65536> changes = [] {
    std::array<Gain, 65536> result;
    for (int u = 0; u < 256; ++u)
      for (int v = 0; v < 256; ++v) {
        int value = 0, best = 0;
        for (int k = 0; k < 8; ++k) {
          value += ((u >> k) & 1) - ((v >> (7 - k)) & 1);
          best = std::max(value, best);
        }
        result[(u << 8) | v] = Gain{int8_t(value), int8_t(best)};
      }
    return result;
  }();
  return changes;
}

int amount(const U *v, int n) {
  int total = 0;
  for (int i = 0; i < n; ++i)
    total += __builtin_popcountll(v[i]);
  return total;
}

int splice(const U *left, const U *right, int blocks, int end) {
  const auto &change = table();
  int high = end;
  for (int b = 0; b < blocks; ++b) {
    U x = left[b], y = right[blocks - 1 - b];
    if (!x || !y) {
      end += __builtin_popcountll(x) - __builtin_popcountll(y);
      high = std::max(high, end);
      continue;
    }
    for (int k = 0; k < 8; ++k) {
      const Gain z = change[((x & 255) << 8) | (y >> 56)];
      high = std::max(high, end + z.peak);
      end += z.delta;
      x >>= 8;
      y <<= 8;
    }
  }
  return high;
}

void advance(U *row, const U *mask, int blocks) {
  if (!mask)
    return;
  U carry = 1, borrow = 0;
  for (int k = 0; k < blocks; ++k) {
    const U old = row[k], x = old | mask[k], y = (old << 1) | carry;
    carry = old >> 63;
    const U sub = x - y, diff = sub - borrow;
    borrow = (x < y) || (sub < borrow);
    row[k] = x & ~diff;
  }
}

py::tuple all(const I &words, const I &ptr, const I &target, const B &visible) {
  if (words.ndim() != 1 || target.ndim() != 1 || ptr.ndim() != 1 ||
      visible.ndim() != 2 || !visible.size() ||
      ptr.size() != visible.shape(1) + 1 || ptr.data()[0] != 0 ||
      words.size() > 10000000 || target.size() > 100000 ||
      visible.size() > 30000000 || ptr.data()[ptr.size() - 1] != words.size())
    throw std::invalid_argument("Check inputs to whole-unit margins");
  const int n = visible.shape(1), draws = visible.shape(0), m = target.size();
  const int blocks = std::max(1, (m + 63) / 64);
  if ((n + 1LL) * blocks > 30000000)
    throw std::invalid_argument("Prefix array too large");
  const int *p = ptr.data();
  for (int i = 0; i < n; ++i)
    if (p[i] > p[i + 1])
      throw std::invalid_argument("Broken unit boundaries");
  std::unordered_map<int, std::vector<U>> masks;
  for (int j = 0; j < m; ++j) {
    auto &v = masks[target.data()[j]];
    if (v.empty()) {
      if (masks.size() * 2 * blocks > 30000000)
        throw std::invalid_argument("Reference masks too large");
      v.resize(2 * blocks);
    }
    v[j / 64] |= U(1) << (j % 64);
    const int reverse = 64 * blocks - 1 - j;
    v[blocks + reverse / 64] |= U(1) << (reverse % 64);
  }
  std::vector<const U *> use(words.size());
  for (int i = 0; i < words.size(); ++i) {
    auto hit = masks.find(words.data()[i]);
    if (hit != masks.end())
      use[i] = hit->second.data();
  }
  std::vector<U> front((n + 1) * blocks), back(blocks), scratch(blocks);
  I gain({draws, n}), base(draws);
  for (int s = 0; s < draws; ++s) {
    const bool *on = visible.data(s);
    for (int i = 0; i < n; ++i) {
      U *prev = front.data() + i * blocks;
      U *next = prev + blocks;
      std::copy_n(prev, blocks, next);
      if (on[i])
        for (int k = p[i]; k < p[i + 1]; ++k)
          advance(next, use[k], blocks);
    }
    const int whole = amount(front.data() + n * blocks, blocks);
    base.mutable_data()[s] = whole;
    std::fill(back.begin(), back.end(), 0);
    int right = 0;
    for (int i = n - 1; i >= 0; --i) {
      const U *prefix = front.data() + i * blocks;
      if (!on[i]) {
        std::copy_n(prefix, blocks, scratch.data());
        for (int k = p[i]; k < p[i + 1]; ++k)
          advance(scratch.data(), use[k], blocks);
        prefix = scratch.data();
      }
      const int other = splice(prefix, back.data(), blocks, right);
      const int cost = on[i] ? whole - other : other - whole;
      if (cost < 0 || cost > p[i + 1] - p[i])
        throw std::runtime_error("Invalid gain in subsequence length");
      gain.mutable_data(s)[i] = cost;
      if (on[i]) {
        for (int k = p[i + 1] - 1; k >= p[i]; --k)
          if (use[k])
            advance(back.data(), use[k] + blocks, blocks);
        right = amount(back.data(), blocks);
      }
    }
    if (right != whole)
      throw std::runtime_error("Suffix row disagreement");
  }
  return py::make_tuple(gain, base);
}
} // namespace
PYBIND11_MODULE(_ordered_margins, m) { m.def("all", &all); }
