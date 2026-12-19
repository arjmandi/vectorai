// Exact positive interval rewards at a given width, conditional on earlier
// exposure.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
namespace {
using Seq = std::vector<int>;
using Piece = std::pair<int, int>;
using Pieces = std::vector<Piece>;
using Scores = std::vector<double>;
struct Event {
  int a, b;
  double score;
};
struct Edge {
  int i, prev, cost;
  double score;
};
void need(bool x) {
  if (!x)
    throw std::invalid_argument("Invalid interval menu");
}
void unique(Seq &s) {
  std::sort(s.begin(), s.end());
  s.erase(std::unique(s.begin(), s.end()), s.end());
}
int index(const Seq &s, int value) {
  return int(std::lower_bound(s.begin(), s.end(), value) - s.begin());
}
using Decisions = std::vector<Pieces>;
Decisions best(const Pieces &bounds, const Scores &reward, const Pieces &fixed,
               const Seq &budgets, int limit) {
  need(bounds.size() == reward.size() && bounds.size() < 1024 &&
       fixed.size() <= 12 && limit > 0 && limit <= 6 && budgets.size() > 0);
  int W = *std::max_element(budgets.begin(), budgets.end());
  need(W <= 256 && *std::min_element(budgets.begin(), budgets.end()) > 0);
  Seq starts, ends;
  std::vector<Event> events;
  double penalty = 1;
  auto add = [&](Piece p, double w) {
    need(0 <= p.first && p.first < p.second && p.second <= 100000000 &&
         std::isfinite(w) && w >= 0 && w < 1.e9);
    if (p.second - p.first > W || w == 0)
      return;
    events.push_back({p.first, p.second, w});
    starts.push_back(p.first);
    ends.push_back(p.second);
  };
  for (std::size_t i = 0; i < bounds.size(); ++i) {
    add(bounds[i], reward[i]);
    penalty += reward[i];
  }
  for (auto p : fixed)
    add(p, penalty);
  unique(starts);
  unique(ends);
  int n = starts.size(), m = ends.size(), stride = W + 1;
  // Nonnegative prefix sums in the two containment directions.
  std::vector<Scores> field(n, Scores(m, 0.));
  for (auto v : events)
    field[index(starts, v.a)][index(ends, v.b)] += v.score;
  for (int i = n - 1; i >= 0; --i) {
    if (i + 1 < n)
      for (int j = 0; j < m; ++j)
        field[i][j] += field[i + 1][j];
  }
  for (int i = 0; i < n; ++i)
    for (int j = 1; j < m; ++j)
      field[i][j] += field[i][j - 1];
  std::vector<std::vector<Edge>> offers(m);
  Seq previous(n);
  for (int i = 0; i < n; ++i)
    previous[i] = index(ends, starts[i]);
  // Adjacent runs can always be merged. Use a strict gap between successive
  // offers.
  for (int j = 0; j < m; ++j) {
    double largest = 0;
    for (int i = index(starts, ends[j]) - 1; i >= 0 && ends[j] - starts[i] <= W;
         --i) {
      double val = field[i][j];
      // A shorter offer of identical value at this right end dominates a longer
      // one.
      if (val > largest) {
        offers[j].push_back({i, previous[i], ends[j] - starts[i], val});
        largest = val;
      }
    }
  }
  int plane = (m + 1) * stride;
  Scores before(plane, 0.), current(plane, 0.);
  Seq selected((limit + 1) * plane, -1);
  for (int k = 1; k <= limit; ++k) {
    for (int j = 0; j < m; ++j) {
      auto *now = current.data() + (j + 1) * stride;
      auto *p = selected.data() + k * plane + (j + 1) * stride;
      std::copy_n(current.data() + j * stride, stride, now);
      for (auto e : offers[j]) {
        auto *old = before.data() + e.prev * stride;
        for (int u = e.cost; u <= W; ++u) {
          double z = e.score + old[u - e.cost];
          if (z > now[u]) {
            now[u] = z;
            p[u] = e.i;
          }
        }
      }
    }
    std::swap(before, current);
  }
  Decisions result;
  for (int w : budgets) {
    int k = limit, j = m, b = w;
    Pieces answer;
    while (k > 0 && j > 0 && b > 0) {
      int i = selected[k * plane + j * stride + b];
      if (i < 0) {
        --j;
        continue;
      }
      answer.push_back({starts[i], ends[j - 1]});
      b -= ends[j - 1] - starts[i];
      j = previous[i];
      --k;
    }
    need(b >= 0);
    std::reverse(answer.begin(), answer.end());
    for (auto p : fixed) {
      bool kept = false;
      for (auto u : answer)
        kept |= (u.first <= p.first && p.second <= u.second);
      if (!kept)
        throw std::invalid_argument("Earlier exposure is infeasible");
    }
    result.push_back(answer);
  }
  return result;
}

struct Page {
  Seq valid;
  explicit Page(Seq boundaries) : valid(std::move(boundaries)) {
    need(!valid.empty() && valid.front() == 0 && valid.back() <= 100000000);
    need(std::is_sorted(valid.begin(), valid.end()) &&
         std::adjacent_find(valid.begin(), valid.end()) == valid.end());
  }
  Pieces fill(Pieces core, const Pieces &room, int budget) const {
    // Round-robin neighboring atomic additions. Never consume a partial
    // protected unit.
    int used = 0;
    need(budget >= 0 && budget <= 256 && core.size() <= 6);
    int last = -1;
    for (auto p : core) {
      need(last <= p.first && p.first >= 0 && p.first < p.second &&
           p.second <= valid.back());
      used += p.second - p.first;
      last = p.second;
    }
    need(used <= budget);
    auto ok = [&](int a, int b) {
      return std::any_of(room.begin(), room.end(), [&](Piece p) {
        return p.first <= a && b <= p.second;
      });
    };
    for (auto p : core)
      need(p.first >= 0 && p.second > p.first && ok(p.first, p.second) &&
           std::binary_search(valid.begin(), valid.end(), p.first) &&
           std::binary_search(valid.begin(), valid.end(), p.second));
    bool changed = true;
    while (used < budget && changed) {
      changed = false;
      for (int j = 0; j < (int)core.size(); ++j) {
        auto &p = core[j];
        int i = index(valid, p.first);
        if (i > 0) {
          int a = valid[i - 1];
          if ((j == 0 || core[j - 1].second <= a) &&
              p.first - a <= budget - used && ok(a, p.second)) {
            used += p.first - a;
            p.first = a;
            changed = true;
          }
        }
        i = index(valid, p.second);
        if (i + 1 < (int)valid.size()) {
          int b = valid[i + 1];
          if ((j + 1 == (int)core.size() || b <= core[j + 1].first) &&
              b - p.second <= budget - used && ok(p.first, b)) {
            used += b - p.second;
            p.second = b;
            changed = true;
          }
        }
      }
    }
    Pieces out;
    for (auto p : core) {
      if (!out.empty() && out.back().second == p.first)
        out.back().second = p.second;
      else
        out.push_back(p);
      need(out.size() < 2 || out[out.size() - 2].second < out.back().first);
    }
    return out;
  }
};
} // namespace
PYBIND11_MODULE(_fennel, m) {
  m.def("best", &best);
  py::class_<Page>(m, "Page").def(py::init<Seq>()).def("fill", &Page::fill);
}
