// Bit-parallel LCS over all whitespace windows, updating once per normalized
// token.
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using Vec = py::array_t<double>;
using Words = std::vector<int>;

static Vec scores(const std::vector<Words> &words, const Words &ref, int cap) {
  if (words.size() > 5000000 || ref.size() > 500000 || cap < 0 ||
      (words.size() + 1) * uint64_t(cap + 1LL) > 50000000)
    throw std::invalid_argument("Check interval limits");
  const int n = words.size(), length = ref.size(), blocks = (length + 63) / 64;
  std::unordered_map<int, std::vector<uint64_t>> masks;
  for (int j = 0; j < length; ++j) {
    auto &v = masks[ref[j]];
    if (v.empty()) {
      if (masks.size() * blocks > 50000000)
        throw std::invalid_argument("Too many masks");
      v.resize(blocks, 0);
    }
    v[j / 64] |= uint64_t(1) << (j % 64);
  }
  Vec result({cap + 1, n + 1});
  auto a = result.mutable_unchecked<2>();
  std::fill_n(result.mutable_data(), result.size(), 0.);
  std::vector<uint64_t> row(blocks);
  for (int start = 0; start < n; ++start) {
    std::fill(row.begin(), row.end(), 0);
    int64_t total = length;
    for (int k = 1; k <= cap && start + k <= n; ++k) {
      const auto &group = words[start + k - 1];
      total += group.size();
      for (int word : group) {
        auto it = masks.find(word);
        if (it == masks.end())
          continue;
        uint64_t carry = 1, borrow = 0;
        for (int b = 0; b < blocks; ++b) {
          uint64_t old = row[b], input = (old << 1) | carry;
          carry = old >> 63;
          uint64_t all = old | it->second[b];
          uint64_t l = all - input, diff = l - borrow;
          borrow = (all < input) || (l < borrow);
          row[b] = all & ~diff;
        }
      }
      int count = 0;
      for (auto word : row)
        count += __builtin_popcountll(word);
      a(k, start) = total > 0 ? 2. * count / total : 0.;
    }
  }
  return result;
}
PYBIND11_MODULE(_window_lcs, m) { m.def("scores", &scores); }
