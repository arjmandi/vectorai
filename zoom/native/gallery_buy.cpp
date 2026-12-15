// Pay only for newly visible words. Opening a second range may cost
// more than all the intervening text.
#include <cstdint>
#include <map>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace gallery_buy {
namespace py = pybind11;
using std::invalid_argument;
using I = std::int64_t;
using Wide = __int128;
using A = py::array_t<I, py::array::c_style>;
using Bits = py::array_t<std::uint8_t, py::array::c_style>;
using std::vector;
using Runs = std::map<int, int>;
constexpr I limit = (I)1 << 60;

struct Deal {
  int a = 0, b = 0;
  I added = 0, credit = 0;
  bool left = false, right = false;
  Runs::iterator it;
};

py::tuple buy(const A &boundary, const A &ids, const A &gain, I fee, const A &cap,
              const A &order, int policy) {
  if (boundary.ndim() != 1 || ids.ndim() != 1 || gain.ndim() != 1 ||
      cap.ndim() != 1 || order.ndim() != 1 || order.size() != ids.size() ||
      gain.size() != ids.size() || fee < 0 || policy < 0 || policy > 2 ||
      boundary.size() < 2 || boundary.size() > 20000001 ||
      ids.size() >= boundary.size() || cap.size() > 512 ||
      cap.size() * ids.size() > 32000000 || boundary.data()[0])
    throw invalid_argument("Source price or dimensions");
  int n = (int)boundary.size() - 1, m = (int)ids.size(), k = (int)cap.size();
  auto p = boundary.data();
  for (int i = 0; i < n; ++i)
    if (p[i + 1] <= p[i])
      throw invalid_argument("Check word offsets");
  if ((Wide)p[n] + (Wide)n * fee > limit)
    throw invalid_argument("Unrepresentable expense");
  vector<bool> seen(m);
  Wide value = 0;
  vector<I> mass(policy == 2 ? n + 1 : 0);
  for (int i = 0; i < m; ++i) {
    auto u = ids.data()[i], j = order.data()[i];
    if (u < 0 || u >= n || gain.data()[i] <= 0 || j < 0 || j >= m || seen[j] ||
        (i && u <= ids.data()[i - 1]))
      throw invalid_argument("Source indices, gains or order");
    seen[j] = true;
    value += gain.data()[i];
    if (value > limit)
      throw invalid_argument("Unrepresentable credit");
    if (policy == 2)
      mass[u + 1] = gain.data()[i];
  }
  std::partial_sum(mass.begin(), mass.end(), mass.begin());

  Runs used;
  I spent = 0;
  auto proposal = [&](int pos) {
    int j = (int)ids.data()[pos];
    Deal d;
    auto it = used.upper_bound(j);
    d.it = it;
    d.a = j;
    d.b = j + 1;
    I extra = 0;
    I diff = p[j + 1] - p[j] + (used.empty() ? 0 : fee);
    if (it != used.begin()) {
      auto u = std::prev(it);
      if (u->second > j)
        return d;
      I gap = p[j] - p[u->second];
      if (gap <= fee) {
        d.left = true;
        d.a = u->first;
        diff += gap - fee;
        if (policy == 2)
          extra += mass[j] - mass[u->second];
      }
    }
    if (it != used.end()) {
      I gap = p[it->first] - p[j + 1];
      if (gap <= fee) {
        d.right = true;
        d.b = it->second;
        diff += gap - fee;
        if (policy == 2)
          extra += mass[it->first] - mass[j + 1];
      }
    }
    d.added = diff;
    d.credit = gain.data()[pos] + extra;
    if (diff <= 0)
      throw std::logic_error("An existing cheap gap was left open");
    return d;
  };
  auto pay = [&](const Deal &d) {
    spent += d.added;
    if (d.left)
      used.erase(std::prev(d.it));
    auto next = d.right ? used.erase(d.it) : d.it;
    used.emplace_hint(next, d.a, d.b);
  };
  Bits keep({k, m});
  A paid(k);
  auto mask = keep.mutable_unchecked<2>();
  for (int i = 0; i < k; ++i) {
    auto c = cap.data()[i];
    if (c < 0 || (i && c <= cap.data()[i - 1]))
      throw invalid_argument("Check allowances");
    if (!policy) {
      for (int j = 0; j < m && spent < c; ++j) {
        auto d = proposal((int)order.data()[j]);
        if (d.credit && d.added + spent <= c)
          pay(d);
      }
    } else {
      while (spent < c) {
        Deal best;
        for (int j = 0; j < m; ++j) {
          auto d = proposal(j);
          if (!d.credit || d.added + spent > c)
            continue;
          if (!best.credit ||
              (Wide)d.credit * best.added > (Wide)best.credit * d.added)
            best = d;
        }
        if (!best.credit)
          break;
        pay(best);
      }
    }
    paid.mutable_data()[i] = spent;
    auto it = used.begin();
    for (int j = 0; j < m; ++j) {
      int v = (int)ids.data()[j];
      while (it != used.end() && it->second <= v)
        ++it;
      mask(i, j) = (std::uint8_t)(it != used.end() && it->first <= v);
    }
  }
  return py::make_tuple(keep, paid);
}
} // namespace gallery_buy

PYBIND11_MODULE(_gallery_buy, m) { m.def("buy", &gallery_buy::buy); }
