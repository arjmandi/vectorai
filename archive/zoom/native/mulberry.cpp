// Coefficients by component count, both per witness and per physical answer.
// The caller supplies word costs and original token boundaries, never an answer key.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
constexpr int K = 6;
using Count = unsigned __int128;
using Run = std::pair<int,int>;
template <class T> using Column = std::array<T,K+1>;
template <class T>
using In = py::array_t<T,py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid physical answer inventory");
}

std::string decimal(Count x) {
  std::string s;
  do {
    s.push_back(char('0' + x%10));
    x /= 10;
  } while (x);
  std::reverse(s.begin(),s.end());
  return s;
}

template <class T>
struct Recent {
  struct Node { int when; Column<T> x; };
  std::vector<Node> older, newer;
  Column<T> tail{};
  void clear() {
    older.clear();
    newer.clear();
    tail.fill(0);
  }
  void put(int when, const Column<T>& prefix, T start) {
    newer.push_back({when,{}});
    auto &v = newer.back().x;
    for (int k = 1; k <= K; ++k) {
      v[k] = prefix[k-1] * start;
      tail[k] += v[k];
    }
  }
  // Transfer by reversing a full stack. Neither integer nor floating mode
  // subtracts two nearly equal masses when invalidating the oldest starts.
  void expire(int earliest) {
    for (;;) {
      if (older.empty()) {
        if (newer.empty() || newer.front().when >= earliest) break;
        while (!newer.empty()) {
          Node v = newer.back();
          newer.pop_back();
          if (!older.empty())
            for (int k = 1; k <= K; ++k) v.x[k] += older.back().x[k];
          older.push_back(v);
        }
        tail.fill(0);
      }
      if (older.back().when >= earliest) break;
      older.pop_back();
    }
  }
  T total(int k) const {
    return tail[k] + (older.empty() ? T(0) : older.back().x[k]);
  }
};

struct Page {
  In<int> sizes;
  In<bool> boundary;
  std::vector<Run> windows;
  std::vector<int> cut;
  int maximal = 0;
  Page(In<int> costs, In<bool> legal, std::vector<Run> crops)
      : sizes(costs), boundary(legal), windows(crops) {
    need(sizes.ndim()==1 && sizes.size()<100000000 && boundary.ndim()==1 &&
         boundary.size()==sizes.size()+1 && windows.size()<=16);
    auto n = sizes.unchecked<1>();
    for (auto [a,b] : windows) {
      need(0<=a && a<b && b<=sizes.size());
      int count=0;
      for (int i=a;i<b;++i) {
        need(n(i)>=0 && n(i)<=256);
        count += n(i);
        need(count<=256);
      }
    }
    std::sort(windows.begin(), windows.end(), [](Run a, Run b) {
      return a.first==b.first ? a.second>b.second : a.first<b.first;
    });
    int high=0;
    for (auto [a,b] : windows) {
      cut.push_back(high);
      if (b>high) ++maximal;
      high = std::max(high,b);
    }
  }

  template <class T>
  std::array<Column<T>,2> sum(int limit, const double* u,
                             const double* v, const bool* visible) const {
    need(limit>=1 && limit<=256);
    auto length=sizes.unchecked<1>();
    auto legal=boundary.unchecked<1>();
    std::array<Column<T>,2> out{};
    // Empty is one physical set. Its witness count has one copy per nonempty input window.
    out[0][0]=T(1);
    out[1][0]=T(windows.size());
    Recent<T> queue;
    for (size_t j=0;j<windows.size();++j) {
      auto [a,b]=windows[j];
      Column<T> prefix{};
      prefix[0]=T(1);
      int pos=0;
      queue.clear();
      for (int r=a;r<b;++r) {
        const int before=pos;
        pos+=length(r);
        if (visible && !visible[r]) {
          queue.clear();
          continue;
        }
        if (!length(r)) continue;
        if (legal(r)) queue.put(before,prefix,u ? T(u[r]) : T(1));
        queue.expire(pos-limit);
        if (!legal(r+1)) continue;
        const T end = v ? T(v[r]) : T(1);
        for (int k=1;k<=K;++k) {
          const T mass=queue.total(k)*end;
          prefix[k]+=mass;
          out[1][k]+=mass;
          if (r+1>cut[j]) out[0][k]+=mass;
        }
      }
    }
    return out;
  }

  py::tuple count(int limit) const {
    const auto all=sum<Count>(limit,nullptr,nullptr,nullptr);
    std::vector<std::string> a,b;
    for (int k=0;k<=K;++k) {
      a.emplace_back(decimal(all[0][k]));
      b.emplace_back(decimal(all[1][k]));
      if (k) need(all[0][k]<=all[1][k]);
    }
    return py::make_tuple(maximal,a,b);
  }

  py::array_t<double> mass(int limit,In<double> u, In<double> v, In<bool> mask) const {
    for (auto* x: {&u,&v}) {
      need(x->ndim()==1 && x->size()==sizes.size());
      for (int i=0;i<x->size();++i)
        need(x->data()[i]>=0 && std::isfinite(x->data()[i]));
    }
    need(mask.ndim()==1 && mask.size()==sizes.size());
    const auto all=sum<double>(limit,u.data(),v.data(),mask.data());
    auto z=py::array_t<double>({2,K+1});
    auto out=z.mutable_unchecked<2>();
    for (int i=0;i<2;++i) for (int k=0;k<=K;++k) {
      need(std::isfinite(all[i][k]));
      out(i,k)=all[i][k];
    }
    return z;
  }
};
}
PYBIND11_MODULE(_mulberry,m) {
  // FENNEL also binds its own Page in the same interpreter.
  py::class_<Page>(m,"Page",py::module_local())
    .def(py::init<In<int>,In<bool>,std::vector<Run>>())
    .def("count",&Page::count)
    .def("mass",&Page::mass);
}
