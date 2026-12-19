// Knapsack on protected source intervals. The state records whether the last
// atom is shown. Starting a new excerpt requires a hidden atom immediately before it.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py=pybind11;
namespace {
constexpr int W=224;
constexpr double missing=-std::numeric_limits<double>::infinity();
using Pair=std::pair<int,int>;
using Runs=std::vector<Pair>;
using Seq=std::vector<int>;
using Weights=py::array_t<double,py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid or infeasible protected screen");
}

struct Atom {
  int a,b;
  double value;
  bool allowed,required;
};

struct Planner {
  Seq valid;
  std::vector<Atom> atoms;
  std::vector<unsigned char> trace;
  std::vector<double> state,next;
  explicit Planner(const Seq& x):valid(x) {
    need(!valid.empty() && valid.front()==0 && valid.back()<=100000000);
    for (size_t j=1;j<valid.size();++j) need(valid[j-1]<valid[j]);
  }
  void verify(const Runs& r) const {
    int b=-1;
    need(r.size()<=6);
    for (auto v:r) {
      need(v.first>b && v.first<v.second &&
           std::binary_search(valid.begin(),valid.end(),v.first) &&
           std::binary_search(valid.begin(),valid.end(),v.second));
      b=v.second;
    }
  }

  void make(Weights reward,const Runs& fixed,const Runs& room,int budget) {
    verify(fixed);
    verify(room);
    need(reward.ndim()==1 && reward.size()+1==(long)valid.size());
    atoms.clear();
    auto w=reward.data();
    size_t r=0,f=0;
    for (size_t j=0;j+1<valid.size();++j) {
      int a=valid[j],b=valid[j+1];
      while (r<room.size() && room[r].second<=a) ++r;
      while (f<fixed.size() && fixed[f].second<=a) ++f;
      bool allowed=(r<room.size() && a>=room[r].first && b-a<=budget);
      bool required=(f<fixed.size() && a>=fixed[f].first);
      need((!required || allowed) && w[j]>=0. && w[j]<=1.e8);
      double value=allowed ? w[j] : 0.;
      // An optional run can be shortened across any zero-value prefix
      // or suffix. Inside an excerpt the whole gap is paid. Mandatory and
      // forbidden runs can likewise be collapsed without changing the optimum.
      if (!atoms.empty()) {
        auto &u=atoms.back();
        if (allowed==u.allowed && required==u.required &&
               (required || (u.value==0. && value==0.))) {
          u.b=b;
          u.value+=value;
          continue;
        }
      }
      atoms.push_back({a,b,value,allowed,required});
    }
    need(atoms.size()<=262144);
  }
  py::tuple solve(Weights reward,const Runs& fixed,const Runs& room,
                  const Seq& widths,int kmax) {
    need(kmax>=1 && kmax<=3 && !widths.empty() &&
         *std::min_element(widths.begin(),widths.end())>=1);
    int top=*std::max_element(widths.begin(),widths.end());
    need(top<=W);
    make(reward,fixed,room,top);
    int stride=top+1,n=(kmax+1)*stride;
    state.assign(2*n,missing);
    state[0]=0.;
    next.resize(2*n);
    trace.resize(atoms.size()*n);
    for (size_t i=0;i<atoms.size();++i) {
      const auto &v=atoms[i];
      unsigned char* take=trace.data()+i*n;
      const double* hide=state.data(),*show=hide+n;
      double* off=next.data(),*on=off+n;
      if (v.required) {
        std::fill_n(off,n,missing);
        std::fill_n(take,n,0);
      } else {
        for (int j=0;j<n;++j) {
          take[j]=(show[j]>hide[j]);
          off[j]=std::max(hide[j],show[j]);
        }
      }
      int cost=v.b-v.a;
      if (!v.allowed || cost>top) {
        std::fill_n(on,n,missing);
      } else {
        std::fill_n(on,stride,missing);
        for (int k=1;k<=kmax;++k) {
          int u=k*stride;
          std::fill_n(on+u,cost,missing);
          for (int b=cost;b<=top;++b) {
            int j=u+b;
            double cont=show[j-cost],begin=hide[j-cost-stride];
            take[j]|=(begin>cont ? 2 : 0);
            on[j]=std::max(cont,begin)+v.value;
          }
        }
      }
      std::swap(state,next);
    }
    std::vector<Runs> paths;
    std::vector<double> values;
    for (int width:widths) {
      int k=-1,b=-1;
      bool visible=false;
      double best=missing;
      for (int j=0;j<=width;++j) for (int t=0;t<=kmax;++t) {
        int index=t*stride+j;
        for (int f=0;f<=1;++f) {
          double v=state[index+n*f];
          if (v>best) best=v,k=t,b=j,visible=f;
        }
      }
      need(k>=0 && b>=0 && std::isfinite(best));
      Runs answer;
      for (int i=(int)atoms.size()-1;i>=0;--i) {
        auto flag=trace[(size_t)i*n+k*stride+b];
        if (visible) {
          const auto &v=atoms[i];
          if (!answer.empty() && answer.back().first==v.b)
            answer.back().first=v.a;
          else answer.emplace_back(v.a,v.b);
          visible=!(flag&2);
          k-=!visible;
          b-=v.b-v.a;
        } else visible=(flag&1);
        need(k>=0 && b>=0);
      }
      need(k==0 && b==0 && !visible);
      std::reverse(answer.begin(),answer.end());
      verify(answer);
      paths.push_back(answer);
      values.push_back(best);
    }
    return py::make_tuple(paths,values);
  }
};
}
PYBIND11_MODULE(_oregano_place,m) {
  py::class_<Planner>(m,"Planner").def(py::init<const Seq&>()).def("solve",&Planner::solve);
}
