// Compare exhaustive, sorted whole-term and optimally bounded partial-list
// searches. All products and strict stopping comparisons are integer-exact. No
// queries are cached.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using S = int64_t;

static void require(bool test) {
  if (!test)
    throw std::invalid_argument("Check sizes, order and integer bounds");
}

struct Item {
  int chapter, value;
};
struct Block {
  int drop, count;
};
struct Col {
  int start, end, block, last;
};

struct Event {
  S gain;
  int width, pos, factor, part, last;
  bool operator<(const Event &b) const {
    // Use exact slope order, with shortest list first for equal slopes.
    __int128 x = (__int128)gain * b.width, y = (__int128)b.gain * width;
    return x == y ? (width == b.width ? pos > b.pos : width > b.width) : x < y;
  }
};

enum Mode { FULL, RAW, SORTED, HEAP, BUCKET };

class Index {
  int n;
  std::vector<Item> x;
  std::vector<Col> d;
  std::vector<Block> steps;

  void add(S *score, int start, int count, int q) const {
    for (auto a = x.data() + start, end = a + count; a < end; ++a)
      score[a->chapter] += S(q) * a->value;
  }

  bool decided(const S *score, S remaining) const {
    S first = -1, second = -1;
    for (int i = 0; i < n; ++i) {
      S y = score[i];
      second = std::max(second, std::min(first, y));
      first = std::max(first, y);
    }
    return first - second > remaining;
  }

public:
  Index(int size, Vec ptr, Vec doc, Vec value) : n(size) {
    require(n >= 2 && n <= 1000000 && ptr.ndim() == 1 && doc.ndim() == 1 &&
            value.ndim() == 1);
    require(ptr.size() >= 2 && doc.size() == value.size() &&
            doc.size() <= std::numeric_limits<int>::max() &&
            ptr.size() <= std::numeric_limits<int>::max());
    auto r = ptr.unchecked<1>(), id = doc.unchecked<1>(),
         v = value.unchecked<1>();
    require(r(0) == 0 && r(ptr.size() - 1) == doc.size());
    std::vector<int> seen(n, -1);
    for (int t = 0; t < ptr.size() - 1; ++t) {
      int a = r(t), b = r(t + 1), begin = int(steps.size());
      require(0 <= a && a <= b && b <= doc.size());
      for (int j = a; j < b; ++j) {
        require(0 <= id(j) && id(j) < n && seen[id(j)] != t);
        seen[id(j)] = t;
        require(0 < v(j) && v(j) < (1 << 24));
        if (j + 1 < b)
          require(0 < v(j + 1) && v(j + 1) <= v(j));
        x.push_back({id(j), v(j)});
        int g = v(j) - (j + 1 < b ? v(j + 1) : 0), c = 1;
        while (int(steps.size()) > begin &&
               S(steps.back().drop) * c <= S(g) * steps.back().count) {
          g += steps.back().drop;
          c += steps.back().count;
          steps.pop_back();
        }
        steps.push_back({g, c});
      }
      d.push_back({a, b, begin, int(steps.size())});
    }
  }

  py::tuple run(Vec ptr, Vec key, Vec weight, const std::string &method,
                int interval = 16, int repeats = 1) const {
    const Mode mode = method == "full"     ? FULL
                      : method == "raw"    ? RAW
                      : method == "sorted" ? SORTED
                      : method == "heap"   ? HEAP
                                           : BUCKET;
    if (mode == BUCKET && method != "bucket")
      throw std::invalid_argument("Unknown mode");
    require(interval >= 1 && repeats >= 1 && ptr.ndim() == 1 &&
            key.ndim() == 1 && weight.ndim() == 1);
    auto p = ptr.unchecked<1>(), k = key.unchecked<1>(),
         h = weight.unchecked<1>();
    require(ptr.size() >= 1 && ptr.size() <= std::numeric_limits<int>::max() &&
            p(0) == 0 && p(ptr.size() - 1) == key.size() &&
            key.size() == weight.size());
    const int rows = int(ptr.size() - 1);
    for (int i = 0; i < rows; ++i) {
      require(0 <= p(i) && p(i) <= p(i + 1) && p(i + 1) <= key.size() &&
              p(i + 1) - p(i) <= (1 << 18));
    }
    for (int i = 0; i < key.size(); ++i)
      require(0 <= k(i) && size_t(k(i)) < d.size() && h(i) > 0 &&
              h(i) <= (1 << 20));
    // At most 2^18 distinct contributions per chapter, each below 2^44.
    py::array_t<uint8_t> result({rows, n});
    py::array_t<S> visits({rows, 3});
    auto w = result.mutable_unchecked<2>();
    auto counts = visits.mutable_unchecked<2>();
    std::vector<S> score(n);
    std::vector<Event> events;
    std::array<std::vector<Event>, 64> bucket;
    for (int pass = 0; pass < repeats; ++pass)
      for (int i = 0; i < rows; ++i) {
        std::fill(score.begin(), score.end(), 0);
        S total = 0, seen = 0, attempts = 0, remaining = 0, last_check = 0;
        events.clear();
        uint64_t nonempty = 0;
        for (int j = p(i); j < p(i + 1); ++j) {
          const auto &col = d[k(j)];
          int a = col.start, len = col.end - a, q = h(j);
          if (!len)
            continue;
          total += len;
          if (mode == FULL) {
            add(score.data(), a, len, q);
            continue;
          }
          S gain = S(q) * x[a].value;
          remaining += gain;
          if (mode == HEAP) {
            const auto &b = steps[col.block];
            events.push_back(
                {S(q) * b.drop, b.count, a, q, col.block, col.last});
          } else if (mode == BUCKET) {
            // Coarsen the ordering statistic only. The stopping bound remains
            // exact.
            int u = std::clamp(std::ilogb(double(gain) / len) + 20, 0, 63);
            if (!(nonempty & (uint64_t(1) << u)))
              bucket[u].clear();
            nonempty |= uint64_t(1) << u;
            bucket[u].push_back({gain, len, a, q, 0, 0});
          } else {
            events.push_back({gain, len, a, q, 0, 0});
          }
        }
        auto advance = [&](const Event &e) {
          add(score.data(), e.pos, e.width, e.factor);
          seen += e.width;
          remaining -= e.gain;
          if (seen - last_check >= interval && remaining > 0) {
            ++attempts;
            last_check = seen;
            return decided(score.data(), remaining);
          }
          return false;
        };
        if (mode == FULL) {
          seen = total;
        } else if (mode == HEAP) {
          std::make_heap(events.begin(), events.end());
          while (!events.empty()) {
            std::pop_heap(events.begin(), events.end());
            Event e = events.back();
            events.pop_back();
            if (advance(e))
              break;
            if (++e.part < e.last) {
              e.pos += e.width;
              const auto &b = steps[e.part];
              e.gain = S(e.factor) * b.drop;
              e.width = b.count;
              events.push_back(e);
              std::push_heap(events.begin(), events.end());
            }
          }
        } else if (mode == BUCKET) {
          bool done = false;
          while (nonempty && !done) {
            int u = 63 - __builtin_clzll(nonempty);
            nonempty ^= uint64_t(1) << u;
            for (const auto &e : bucket[u])
              if (advance(e)) {
                done = true;
                break;
              }
          }
        } else {
          if (mode == SORTED)
            std::sort(events.rbegin(), events.rend());
          for (const auto &e : events)
            if (advance(e))
              break;
        }
        auto best = *std::max_element(score.begin(), score.end());
        for (int j = 0; j < n; ++j)
          w(i, j) = score[j] == best;
        counts(i, 0) = total;
        counts(i, 1) = seen;
        counts(i, 2) = attempts;
      }
    return py::make_tuple(result, visits);
  }
  py::tuple sizes() const {
    return py::make_tuple(d.size() * sizeof(Col), x.size() * sizeof(Item),
                          steps.size() * sizeof(Block));
  }
};

PYBIND11_MODULE(_recognition, m) {
  py::class_<Index>(m, "Index")
      .def(py::init<int, Vec, Vec, Vec>())
      .def("run", &Index::run, py::arg("ptr"), py::arg("keys"),
           py::arg("weights"), py::arg("method"), py::arg("interval") = 16,
           py::arg("repeats") = 1)
      .def("sizes", &Index::sizes);
}
