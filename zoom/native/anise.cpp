// Use the very same one-width solver, including tie order, as the frozen
// forward run.
#include "fennel.cpp"
#include <array>
#include <map>
#include <numeric>
namespace {
int owner(const Pieces &room, Piece t) {
  for (int j = 0; j < (int)room.size(); ++j)
    if (room[j].first <= t.first && t.second <= room[j].second)
      return j;
  return -1;
}
bool inside(const Pieces &room, const Pieces &wanted) {
  for (auto p : wanted)
    if (owner(room, p) < 0)
      return false;
  return true;
}

Pieces restricted(const Pieces &bounds, const Scores &reward,
                  const Pieces &fixed, const Pieces &room, int width,
                  int slots) {
  need(bounds.size() == reward.size() && width > 0 && width <= 256 &&
       slots > 0 && slots <= 6 && room.size() <= 6);
  int previous = -1;
  for (auto p : room) {
    need(p.first >= 0 && p.first > previous && p.first < p.second &&
         p.second <= 99000000);
    previous = p.second;
  }
  need(inside(room, fixed));
  // Disallow a run crossing a gap, even if the suppressed part was very short.
  int pad = width + 1;
  auto lift = [&](Piece p, int j) {
    return Piece{p.first + pad * j, p.second + pad * j};
  };
  Pieces available, must, stretched;
  Scores weights;
  for (int j = 0; j < (int)room.size(); j++)
    stretched.push_back(lift(room[j], j));
  for (size_t j = 0; j < bounds.size(); ++j) {
    auto p = bounds[j];
    need(p.first >= 0 && p.first < p.second && p.second <= 99000000);
    int h = owner(room, p);
    if (h >= 0 && p.second - p.first <= width) {
      available.push_back(lift(p, h));
      weights.push_back(reward[j]);
    }
  }
  for (auto p : fixed)
    must.push_back(lift(p, owner(room, p)));
  Pieces answer = best(available, weights, must, {width}, slots)[0];
  for (auto &p : answer) {
    int h = owner(stretched, p);
    need(h >= 0);
    p = lift(p, -h);
  }
  need(inside(room, answer) && inside(answer, fixed));
  return answer;
}

struct Navigator {
  Page page;
  Pieces full;
  explicit Navigator(Seq valid)
      : page(std::move(valid)), full{{0, page.valid.back()}} {
    need(page.valid.back() > 0 && page.valid.back() <= 99000000);
  }
  Pieces nearest(const Pieces &room, int center, int w) const {
    const Seq &cuts = page.valid;
    int high = 1000000000;
    Pieces atom;
    for (auto p : room) {
      int a = index(cuts, p.first);
      int b = index(cuts, p.second);
      int j = std::min(b - 1, std::max(a, index(cuts, center + 1) - 1));
      for (int sign : {-1, 1}) {
        for (int i = j + (sign > 0); i >= a && i < b; i += sign) {
          if (cuts[i + 1] - cuts[i] > w)
            continue;
          int gap = std::max({0, cuts[i] - center, center + 1 - cuts[i + 1]});
          if (gap < high) {
            atom = {{cuts[i], cuts[i + 1]}};
            high = gap;
          }
          break;
        }
      }
    }
    return atom;
  }

  auto solve(const Pieces &bounds, const Scores &reward, const Pieces &pin,
             const Seq &budget, const Seq &slots, int center) const {
    need(budget.size() == 3 && slots.size() == 3 && budget[0] > 0 &&
         budget[2] <= 256 && slots[0] > 0 && slots[2] <= 6 &&
         std::is_sorted(budget.begin(), budget.end()) &&
         std::is_sorted(slots.begin(), slots.end()) && center >= 0 &&
         center < page.valid.back());
    need(inside(full, pin) && inside(full, bounds));
    Decisions core;
    int calls = 0;
    if (slots[0] == slots[2]) {
      core = best(bounds, reward, pin, budget, slots[2]);
      calls++;
    } else {
      for (int j = 0; j < 3; j++) {
        core.push_back(best(bounds, reward, pin, {budget[j]}, slots[j])[0]);
        calls++;
      }
    }
    auto utility = [&](const Decisions &exposure) {
      Scores v(3, 0.);
      for (int j = 0; j < 3; j++) {
        for (size_t i = 0; i < bounds.size(); i++)
          if (owner(exposure[j], bounds[i]) >= 0)
            v[j] += reward[i];
      }
      return v;
    };
    Decisions independent;
    for (int j = 0; j < 3; ++j) {
      if (core[j].empty())
        core[j] = nearest(full, center, budget[j]);
      independent.push_back(page.fill(core[j], full, budget[j]));
    }
    auto upper = utility(independent);
    using Key = std::tuple<int, Pieces, Pieces>;
    std::map<Key, Pieces> saved;
    auto conditional = [&](int j, const Pieces &lo, const Pieces &hi) {
      if (inside(core[j], lo) && inside(hi, core[j]))
        return core[j];
      Key key{j, lo, hi};
      if (auto it = saved.find(key); it != saved.end())
        return it->second;
      // Keep exactly the original summation order for every unrestricted
      // forward update.
      auto v = hi == full
                   ? best(bounds, reward, lo, {budget[j]}, slots[j])[0]
                   : restricted(bounds, reward, lo, hi, budget[j], slots[j]);
      calls++;
      if (v.empty())
        v = nearest(hi, center, budget[j]);
      saved.emplace(key, v);
      return v;
    };
    auto plan = [&](const Seq &order, bool padded) {
      Decisions picked(3);
      std::array<bool, 3> set{};
      for (int j : order) {
        int a = j - 1, b = j + 1;
        while (a >= 0 && !set[a])
          --a;
        while (b <= 2 && !set[b])
          ++b;
        auto &lower = a < 0 ? pin : picked[a];
        auto &upper_room = b == 3 ? full : picked[b];
        need(inside(upper_room, lower));
        picked[j] = conditional(j, lower, upper_room);
        if (padded &&
            std::find(set.begin(), set.begin() + j, false) != set.begin() + j)
          picked[j] = page.fill(picked[j], upper_room, budget[j]);
        set[j] = true;
      }
      for (int j = 2; j >= 0; j--) {
        picked[j] =
            page.fill(picked[j], j == 2 ? full : picked[j + 1], budget[j]);
        need(inside(picked[j], pin));
      }
      return picked;
    };
    double score = -1;
    int chosen = -1, iteration = 0;
    Decisions forward, back, joint;
    for (bool padding : {false, true}) {
      Seq order{0, 1, 2};
      do {
        auto trial = plan(order, padding);
        if (!iteration)
          forward = trial;
        if (padding && order[0] == 2 && order[1] == 1)
          back = trial;
        auto gain = utility(trial);
        for (int j = 0; j < 3; j++)
          need(gain[j] <= upper[j] + 1.e-9);
        double total = std::accumulate(gain.begin(), gain.end(), 0.);
        if (total > score + 1.e-13) {
          score = total;
          chosen = iteration;
          joint = trial;
        }
        iteration++;
      } while (std::next_permutation(order.begin(), order.end()));
    }
    need(iteration == 12 && chosen >= 0 && back.size() == 3);
    std::vector<Decisions> solutions{forward, independent, back, joint};
    std::vector<Scores> utility_rows;
    for (auto &s : solutions)
      utility_rows.push_back(utility(s));
    return std::make_tuple(solutions, utility_rows, chosen, calls);
  }
};
} // namespace
PYBIND11_MODULE(_anise, m) {
  m.def("restricted", &restricted);
  py::class_<Navigator>(m, "Navigator")
      .def(py::init<Seq>())
      .def("solve", &Navigator::solve);
}
