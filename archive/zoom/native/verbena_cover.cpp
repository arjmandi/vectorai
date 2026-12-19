// Necessary layer cuts and a bounded exact-integer branch search.
// Include the original uncertainty oracle without duplicating its arithmetic.
#include "verbena.cpp"
#include <set>
namespace {
constexpr int BIG = 1000000000;
using Branch = std::vector<std::int8_t>;
struct Cut {
  Tick need;
  Scores gain;
  Items order;
  void prepare(const Items &cost) {
    order.clear();
    for (int i = 0; i < int(gain.size()); ++i)
      if (gain[i])
        order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
      Wide a = Wide(gain[i]) * cost[j], b = Wide(gain[j]) * cost[i];
      return a == b ? i < j : a > b;
    });
  }
  std::pair<int, int> bound(const Branch &x, const Items &cost) const {
    Tick r = need;
    for (int i : order)
      if (x[i] > 0)
        r -= gain[i];
    if (r <= 0)
      return {0, -1};
    int paid = 0, op = -1;
    for (int i : order)
      if (!x[i]) {
        if (op < 0)
          op = i;
        if (gain[i] >= r)
          return {paid + int((Wide(r) * cost[i] + gain[i] - 1) / gain[i]), op};
        r -= gain[i];
        paid += cost[i];
      }
    return {BIG, -1};
  }
};
struct Solve {
  int n, m, q, b, total, cap, next, potential;
  Items weights, owner, price, Q;
  Scores threshold;
  std::vector<Items> set;
  std::vector<bool> fixed;
  Gains gain;
  std::vector<Cut> cuts;
  Items cost;
  int visits = 0, checks = 0, budget = 0, best = BIG;

  Solve(Items w, Items ids, Items p, std::vector<Items> all,
        std::vector<bool> paid, int winner, Scores t, int limit)
      : n(int(w.size())), m(int(p.size())), q(winner), total(0), cap(limit),
        next(0), potential(0), weights(w), owner(ids), price(p), threshold(t),
        set(all), fixed(paid), gain(limit) {
    need(n > 0 && n <= SOURCES && int(ids.size()) == n && int(t.size()) == n &&
         int(all.size()) == n);
    need(m > 0 && m <= n && int(paid.size()) == m && q >= 0 && q < n);
    for (int r : p)
      need(1 <= r && r <= 1000000);
    for (int j = 0; j < n; ++j) {
      need(0 <= ids[j] && ids[j] < m && 0 < w[j] && w[j] <= SOURCES);
      total += w[j];
      need(t[j] >= -SOURCES * UNIT && t[j] <= SOURCES * UNIT + 1);
      auto &z = set[j];
      need(int(z.size()) <= cap);
      std::sort(z.begin(), z.end());
      need(z.empty() || (z.front() >= 0 && z.back() <= 10000000 &&
                         std::adjacent_find(z.begin(), z.end()) == z.end()));
      if (!z.empty())
        next = std::max(next, z.back() + 1);
    }
    need(total <= SOURCES && fixed[owner[q]]);
    Q = set[q];
    b = int(Q.size());
    for (int i = 0; i < m; ++i)
      if (!fixed[i])
        ++potential;
    for (int j = 0; j < n; ++j) {
      if (j == q || t[j] >= total * UNIT)
        continue;
      add(j, set[j], true);
      if (!fixed[owner[j]]) {
        add(j, Items{next}, false);
        if (b < cap) {
          Items z = Q;
          z.push_back(next);
          add(j, z, false);
        }
        if (b > 1)
          for (int r = 0; r < b; ++r) {
            Items z = Q;
            z.erase(z.begin() + r);
            add(j, z, false);
          }
      }
    }
  }

  // With k unpaid X is a possible challenger. Granting k its actual answer
  // makes the restriction valid for either value of its binary purchase
  // variable.
  bool add(int k, const Items &X, bool grant) {
    int a = int(X.size()), c = common(X, Q);
    Tick d = gain.value[a][b][c];
    Tick r = total * d - threshold[k];
    if (r <= 0)
      return false;
    Scores column(m, 0);
    for (int j = 0; j < n; ++j) {
      Tick actual;
      if (j == k)
        actual = (a ? UNIT : 0) - overlap(a, b, c);
      else {
        int l = int(set[j].size());
        actual =
            overlap(a, l, common(X, set[j])) - overlap(b, l, common(Q, set[j]));
      }
      Tick v = weights[j] * (d - actual);
      need(v >= 0);
      if (fixed[owner[j]] || j == k)
        r -= v;
      else
        column[owner[j]] += v;
    }
    if (r <= 0)
      return false;
    if (!grant) {
      need(!fixed[owner[k]]);
      column[owner[k]] = r;
    }
    for (Tick &v : column)
      v = std::min(v, r);
    need(std::accumulate(column.begin(), column.end(), Tick(0)) >= r);
    cuts.push_back(Cut{r, column, {}});
    if (!cost.empty())
      cuts.back().prepare(cost);
    return true;
  }

  // A concrete maximizing unread set, rebuilt by sorting individual atom gains.
  Items witness(const Level &row, int k, Tick expected) const {
    Tick top = -total * UNIT;
    Items take;
    for (int a = 1; a <= cap; ++a) {
      std::map<int, Tick> data;
      for (int j = 0; j < n; ++j)
        if (row.known[j])
          for (int word : set[j])
            data[word] += weights[j] * one(a + int(set[j].size()));
      using Atom = std::pair<Tick, int>;
      std::vector<Atom> inside, outside;
      for (auto pair : data) {
        auto &dst = std::binary_search(Q.begin(), Q.end(), pair.first)
                        ? inside
                        : outside;
        dst.emplace_back(pair.second, pair.first);
      }
      for (int j = 0; j < a; ++j)
        outside.emplace_back(0, next + j);
      need(int(inside.size()) == b);
      std::sort(inside.rbegin(), inside.rend());
      std::sort(outside.rbegin(), outside.rend());
      for (int c = 0; c <= std::min(a, b); ++c) {
        Tick v = weights[k] * (UNIT - overlap(a, b, c)) +
                 (row.left - weights[k]) * gain.value[a][b][c] - row.score[q];
        for (int i = 0; i < c; ++i)
          v += inside[i].first;
        for (int i = 0; i < a - c; ++i)
          v += outside[i].first;
        if (v > top || take.empty()) {
          take.clear();
          top = v;
          for (int i = 0; i < c; ++i)
            take.push_back(inside[i].second);
          for (int i = 0; i < a - c; ++i)
            take.push_back(outside[i].second);
        }
      }
    }
    need(top == expected);
    std::sort(take.begin(), take.end());
    return take;
  }

  int search(Branch &x, int paid) {
    if (paid >= best)
      return best;
    if (visits >= budget)
      return paid;
    ++visits;
    for (;;) {
      int bound = 0, branch = -1;
      for (const Cut &c : cuts) {
        auto [bnd, j] = c.bound(x, cost);
        if (bnd >= best - paid)
          return best;
        if (bnd > bound) {
          bound = bnd;
          branch = j;
        }
      }
      if (bound) {
        need(branch >= 0 && x[branch] == 0);
        x[branch] = 1;
        int take = search(x, paid + cost[branch]);
        x[branch] = -1;
        int skip = search(x, paid);
        x[branch] = 0;
        return std::max(paid + bound, std::min(take, skip));
      }
      ++checks;
      Level row(weights);
      for (int j = 0; j < n; ++j)
        if (fixed[owner[j]] || x[owner[j]] > 0)
          row.observe(j, set[j], cap);
      Scores u = row.worst(q, true, gain, cap);
      int k = -1;
      for (int j = 0; j < n; ++j)
        if (u[j] > threshold[j] &&
            (k < 0 || u[j] - threshold[j] > u[k] - threshold[k]))
          k = j;
      if (k < 0) {
        best = paid;
        return paid;
      }
      need(!row.known[k]);
      Items z = witness(row, k, u[k]);
      // The new row is global. It remains valid in the other branch as well.
      for (int j = 0; j < n; ++j)
        if (!row.known[j]) {
          bool ok = add(j, z, false);
          if (j == k) {
            need(ok);
            need(cuts.back().bound(x, cost).first > 0);
          }
        }
    }
  }

  Items run(bool words, int bound) {
    need(0 < bound && bound <= 100000);
    cost = words ? price : Items(m, 1);
    for (auto &c : cuts)
      c.prepare(cost);
    best = 0;
    for (int i = 0; i < m; ++i)
      if (!fixed[i])
        best += cost[i];
    visits = checks = 0;
    budget = bound;
    Branch x(m);
    int floor = search(x, 0);
    need(0 <= floor && floor <= best);
    return Items{floor, best, visits, checks, int(cuts.size())};
  }
};
} // namespace
PYBIND11_MODULE(_verbena_cover, m) {
  m.def("cover",
        [](Items w, Items ids, Items price, std::vector<Items> z,
           std::vector<bool> paid, int home, Scores t, int limit, int budget) {
          Solve s(w, ids, price, z, paid, home, t, limit);
          Items a = s.run(false, budget), b = s.run(true, budget);
          return std::make_pair(a, b);
        });
}
