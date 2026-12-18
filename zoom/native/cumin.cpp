// An exact fixed-length substring membership check over normalized UTF-8 bytes.
// A rolling value only proposes a match. Full byte comparison decides.
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
namespace {
class Prefixes {
public:
  static constexpr std::size_t n = 80;
  static constexpr std::uint64_t base = 257;
  using Indices = std::vector<int>;
  std::unordered_map<std::uint64_t, Indices> pool;
  std::vector<std::string> strings;
  std::vector<bool> absent;
  std::uint64_t stride = 1;
  std::uint64_t value(const std::string &v) {
    std::uint64_t z = 0;
    for (std::size_t i = 0; i < n; ++i)
      z = z * base + static_cast<unsigned char>(v[i]);
    return z;
  }
  Prefixes(const std::vector<std::string> &set)
      : strings(set), absent(set.size(), true) {
    for (std::size_t i = 0; i < n; ++i)
      stride *= base;
    for (std::size_t i = 0; i < set.size(); ++i) {
      if (set[i].size() != n)
        throw std::invalid_argument("Prefix must contain 80 bytes");
      pool[value(set[i])].push_back(int(i));
    }
  }
  void compare(const std::string &v) {
    if (v.size() < n)
      return;
    std::uint64_t h = value(v);
    for (std::size_t j = 0;; ++j) {
      auto hit = pool.find(h);
      if (hit != pool.end())
        for (int i : hit->second)
          if (absent[i] && v.compare(j, n, strings[i]) == 0)
            absent[i] = false;
      if (j + n == v.size())
        break;
      h = h * base + static_cast<unsigned char>(v[j + n]) -
          stride * static_cast<unsigned char>(v[j]);
    }
  }
  std::vector<bool> keep() const { return absent; }
};
} // namespace
PYBIND11_MODULE(_cumin, m) {
  py::class_<Prefixes>(m, "Prefixes")
      .def(py::init<const std::vector<std::string> &>())
      .def("compare", &Prefixes::compare)
      .def("keep", &Prefixes::keep);
}
