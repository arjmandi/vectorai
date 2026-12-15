// Independent fixed-point audit. The weights and thresholds entering this file
// are integers. No floating-point instructions or Fourier tables are required.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using U = uint64_t;
using Wide = __uint128_t;
using Values = py::array_t<U, py::array::c_style>;
using Signs = py::array_t<int64_t>;
constexpr int BITS = 55;
constexpr U ONE = U(1) << BITS;
constexpr int MAX = 32;
using Cells = std::array<U, MAX + 1>;

struct Step {
  U y;
  int id, bin;
};
inline U truncate(Wide x) { return U(x >> BITS); }

struct Rewards {
  int m;
  std::vector<U> table;
  U &at(int h, int up, int down) { return table[(h * m + up) * m + down]; }
  Rewards(int n, const Values &disc) : m(n), table(size_t(m) * m * m, 0) {
    int k = disc.size();
    for (int j = 0; j < k; ++j) {
      if (disc.data()[j] > ONE || (j && disc.data()[j] > disc.data()[j - 1]))
        throw std::invalid_argument("Check discount sequence");
    }
    // Every entry is a lower approximation in units 1/ONE.
    for (int s = 0; s < m; ++s)
      for (int down = 0; down <= s; ++down) {
        int up = s - down;
        for (int h = down; h < m - up; ++h) {
          U x = h < k ? disc.data()[h] : 0;
          if (up)
            x += up * at(h + 1, up - 1, down);
          if (down)
            x += down * at(h - 1, up, down - 1);
          at(h, up, down) = x / (1 + s);
        }
      }
  }
};

struct Movers {
  int n = 0;
  std::array<int, MAX> ids;
  Cells q, remaining;
  std::array<Cells, MAX + 1> forward;
  Movers() { forward[0][0] = ONE; }
  void add(int i, U p) {
    if (!p)
      return;
    ids[n] = i;
    q[n] = p;
    U *row = forward[n].data();
    U *dest = forward[n + 1].data();
    dest[0] = truncate(Wide(row[0]) * (ONE - p));
    for (int j = 1; j <= n; ++j)
      dest[j] = truncate(Wide(row[j]) * (ONE - p) + Wide(row[j - 1]) * p);
    dest[n + 1] = truncate(Wide(row[n]) * p);
    ++n;
  }
  void assign(U width, Cells &out) {
    for (int i = n - 1; i >= 0; --i) {
      Wide expected = 0;
      for (int j = 0; j <= i; ++j)
        expected += Wide(remaining[j]) * forward[i][j];
      U height = truncate(Wide(q[i]) * width);
      out[ids[i]] += truncate(Wide(height) * truncate(expected));
      for (int j = 0; j < i; ++j)
        remaining[j] = truncate(Wide(ONE - q[i]) * remaining[j] +
                                Wide(q[i]) * remaining[j + 1]);
    }
  }
};

struct Audit {
  int m, bins;
  Rewards rewards;
  Movers up, down;
  Cells a, b;
  std::vector<Step> order;
  Audit(int n, const Values &off, const Values &on, const Values &disc)
      : m(n), bins(off.size()), rewards(n, disc) {
    U x = 0, y = 0;
    for (int i = 0; i < bins; ++i) {
      a[i] = off.data()[i];
      b[i] = on.data()[i];
      if (!a[i] || a[i] > ONE || b[i] > ONE)
        throw std::invalid_argument(
            "Require positive reference masses and valid weights");
      x += a[i];
      y += b[i];
    }
    if (x != ONE || y != ONE)
      throw std::invalid_argument("Invalid probability sums");
    order.reserve(m * (bins + 1));
  }
  void run(const U *prior, int64_t *result) {
    order.clear();
    U sum = 0;
    for (int i = 0; i < m; ++i) {
      if (prior[i] > ONE)
        throw std::invalid_argument("Invalid prior");
      sum += prior[i];
      order.push_back({prior[i], i, -1});
      for (int h = 0; h < bins; ++h) {
        Wide raw = Wide(prior[i]) * b[h] / a[h];
        if (raw > std::numeric_limits<U>::max())
          throw std::overflow_error("Score height does not fit");
        order.push_back({U(raw), i, h});
      }
    }
    if (sum > ONE)
      throw std::invalid_argument("Input probabilities exceed one");
    std::sort(order.begin(), order.end(),
              [](const Step &x, const Step &y) { return x.y > y.y; });
    std::array<bool, MAX> high{};
    Cells seen{}, positive{}, negative{};
    int ahead = 0;
    for (size_t j = 0; j < order.size(); ++j) {
      const auto v = order[j];
      if (v.bin < 0) {
        high[v.id] = true;
        ++ahead;
      } else
        seen[v.id] += a[v.bin];
      U width = v.y - (j + 1 == order.size() ? 0 : order[j + 1].y);
      if (!width)
        continue;
      up.n = down.n = 0;
      for (int i = 0; i < m; ++i) {
        if (high[i])
          down.add(i, ONE - seen[i]);
        else
          up.add(i, seen[i]);
      }
      // Contract out the side with no excluded item.
      for (int r = 0; r < up.n; ++r) {
        Wide total = 0;
        for (int s = 0; s <= down.n; ++s)
          total += Wide(down.forward[down.n][s]) * rewards.at(ahead, r, s);
        up.remaining[r] = truncate(total);
      }
      for (int s = 0; s < down.n; ++s) {
        Wide total = 0;
        for (int r = 0; r <= up.n; ++r)
          total += Wide(up.forward[up.n][r]) * rewards.at(ahead - 1, r, s);
        down.remaining[s] = truncate(total);
      }
      up.assign(width, positive);
      down.assign(width, negative);
    }
    for (int i = 0; i < m; ++i) {
      if (positive[i] > ONE || negative[i] > ONE)
        throw std::runtime_error("Invalid total mass");
      result[i] = int64_t(positive[i]) - int64_t(negative[i]);
    }
  }
};

Signs evaluate(Values p, Values a, Values b, Values d) {
  if (p.ndim() != 2 || p.shape(0) < 1 || p.shape(0) > 1000000 ||
      p.shape(1) < 1 || p.shape(1) > MAX || a.ndim() != 1 || b.ndim() != 1 ||
      a.size() != b.size() || a.size() < 1 || a.size() > MAX || d.ndim() != 1 ||
      d.size() < 1 || d.size() > MAX)
    throw std::invalid_argument("Check integer audit shape");
  int n = p.shape(0), m = p.shape(1);
  Audit check(m, a, b, d);
  Signs out({n, m});
  {
    py::gil_scoped_release release;
    for (int i = 0; i < n; ++i)
      check.run(p.data() + i * m, out.mutable_data() + i * m);
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_harmonic_integer, m) {
  m.def("prices", &evaluate);
  m.attr("bits") = BITS;
}
