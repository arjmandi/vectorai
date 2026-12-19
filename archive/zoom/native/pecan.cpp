// Independent check. The heap sees only the currently exposed raw bid.
// Compare every served (request, copy, step) to a proposed list of bursts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
template <class T>
using In = py::array_t<T, py::array::c_style | py::array::forcecast>;
using I = std::int64_t;
void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid or divergent replicated path");
}

struct Event {
  double bid;
  int row, copy, step;
  bool operator<(const Event& e) const {
    if (bid != e.bid) return bid < e.bid;
    return row == e.row ? copy > e.copy : row > e.row;
  }
};

py::array_t<I> compare(In<double> bid, In<I> cluster, In<I> weight, In<I> budget,
                       In<I> order, In<I> step, In<I> start) {
  need(bid.ndim() == 2 && weight.ndim() == 2);
  need(bid.shape(0) > 0 && bid.shape(0) <= 100000 && bid.shape(1) >= 1 && bid.shape(1) <= 32);
  need(weight.shape(1) > 0 && weight.shape(0) > 0 && weight.shape(0) <= 1000000);
  const int n = int(bid.shape(0)), k = int(bid.shape(1)), r = int(weight.shape(0));
  for (auto v : {&cluster, &budget, &order, &step, &start}) need(v->ndim() == 1);
  need(cluster.size() == n && budget.size() == r && order.size() == step.size());
  need(order.size() <= n*k && start.size() >= 1 && start.size() <= order.size()+1);
  auto b = bid.unchecked<2>();
  auto w = weight.unchecked<2>();
  const I *g = cluster.data(), *z = budget.data(), *a = order.data(), *u = step.data();
  const I *s = start.data();
  int blocks = int(start.size())-1;
  need(s[0] == 0 && s[blocks] == order.size());
  for (int i = 0; i < n; ++i) {
    need(g[i] >= 0 && g[i] < weight.shape(1));
    for (int j = 0; j < k; ++j) need(std::isfinite(b(i,j)) && b(i,j) >= 0.);
  }
  for (int h = 0; h < blocks; ++h) {
    need(s[h] < s[h+1] && s[h+1] <= order.size());
    for (I j = s[h]; j < s[h+1]; ++j)
      need(a[j] == a[s[h]] && a[j] >= 0 && a[j] < n && u[j] >= 0 && u[j] < k);
  }

  py::array_t<I> result(n+r);
  I *top = result.mutable_data();
  std::fill(top,top+n+r,0);
  py::gil_scoped_release release;
  std::vector<Event> heap;
  for (int t = 0; t < r; ++t) {
    heap.clear();
    need(z[t] >= 0);
    for (int i = 0; i < n; ++i) {
      auto copies = w(t,g[i]);
      need(copies >= 0 && copies <= 100000 && heap.size()+copies <= 2000000);
      if (b(i,0)>0.) for (int c = 0; c < copies; ++c) heap.push_back({b(i,0),i,c,0});
    }
    std::make_heap(heap.begin(),heap.end());
    int h=0, copy=0;
    I pos=0, count=0;
    while (count < z[t] && !heap.empty()) {
      while (h<blocks && copy == w(t,g[a[s[h]]])) { ++h; copy=0; pos=s[h]; }
      need(h<blocks);
      std::pop_heap(heap.begin(),heap.end());
      Event e = heap.back();
      heap.pop_back();
      need(e.row==a[pos] && e.copy==copy && e.step==u[pos]);
      if (++pos==s[h+1]) { ++copy; pos=s[h]; }
      ++count;
      ++e.step;
      top[e.row]=std::max(top[e.row],I(e.step));
      if (e.step<k && (e.bid=b(e.row,e.step))>0.) {
        heap.push_back(e);
        std::push_heap(heap.begin(),heap.end());
      }
    }
    if (count < z[t]) {
      while (h<blocks && copy == w(t,g[a[s[h]]])) { ++h; copy=0; }
      need(h==blocks);
    }
    top[n+t]=count;
  }
  return result;
}
}  // namespace

PYBIND11_MODULE(_pecan,m) {
  m.def("compare",&compare);
}
