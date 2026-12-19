// An exact product A' A x by additive events at legal placement boundaries.
// Each passage is independent. Starts are integer positions and can be negative.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
template <class T>
using In=py::array_t<T,py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid proposal data or numerical result");
}

constexpr int widths[3]={48,112,224};
constexpr int limit=352;

int ceiling(int v, int h) {
  // C++ integer division truncates toward zero.
  return v/h + (v%h>0);
}

struct Event {
  int x, code;
  bool operator<(const Event& e) const {
    return x!=e.x? x<e.x : code<e.code;
  }
};

struct Page {
  int start, end;
  std::array<std::vector<Event>,3> events;
};

struct Solver {
  int step;
  std::vector<Page> pages;
  std::vector<int> support;
  std::vector<double> size;

  Solver(In<int> ptr, In<int> masks, In<int> hull, int h):step(h) {
    need(ptr.ndim()==1 && ptr.size()>1 && ptr.size()<10000000 && ptr.at(0)==0);
    need(h==1 || h==16);
    need(masks.ndim()==1 && masks.size()<100000000 && ptr.at(ptr.size()-1)==masks.size());
    need(hull.ndim()==2 && hull.shape(0)==masks.size() && hull.shape(1)==2);
    support.assign(masks.data(),masks.data()+masks.size());
    size.assign(masks.size(),0.);
    pages.reserve(ptr.size()-1);
    for (int j=0;j+1<ptr.size();++j) {
      int a=ptr.at(j), b=ptr.at(j+1);
      need(a>=0 && a<=b && b<=masks.size() && b-a<=limit);
      pages.push_back({a,b,{}});
      auto& p=pages.back();
      for (int i=a;i<b;++i) {
        need(support[i]>0 && support[i]<65536);
        int u=hull.at(i,0), v=hull.at(i,1);
        need(u>=0 && u<v && v<=100000000);
      }
      for (int z=0;z<3;++z) {
        auto& e=p.events[z];
        int w=widths[z];
        e.reserve(2*(b-a));
        for (int i=a;i<b;++i) {
          int l=ceiling(hull.at(i,1)-w,h), r=ceiling(hull.at(i,0)+1,h);
          if (l>=r) continue;
          e.push_back({l,i-a});
          e.push_back({r,~(i-a)});
          size[i]+=(r-l)*(double(h)/(3*w));
        }
        std::sort(e.begin(),e.end());
      }
    }
  }

  // Compute one of the Gram products and the gradient and curvature.
  // Mode flags: 1 physical windows, 2 legal placements, 4 distinct proposals.
  py::tuple apply(In<double> logits, In<double> label, int mode) const {
    int n=int(support.size());
    need(mode>=0 && mode<=4 && logits.ndim()==1 && logits.size()==n);
    need(label.ndim()==1 && label.size()==n);
    py::array_t<double> prob(n),gradient(n),curve(n),stats({int(pages.size()),3});
    auto results=stats.mutable_unchecked<2>();
    const double* scores=logits.data();
    const double* truth=label.data();
    double* probs=prob.mutable_data(), *d=gradient.mutable_data(), *h=curve.mutable_data();
    int j=0;
    for (const Page& p:pages) {
      const int a=p.start,t=p.end-a;
      const double* x=scores+a,*y=truth+a;
      double* q=probs+a;
      double top=0., z=0.;
      int chosen=-1;
      for (int k=0;k<t;++k) {
        need(std::isfinite(x[k]) && std::abs(x[k])<=1.e6 && (y[k]==0. || y[k]==1.));
        if (y[k]==1.) {
          need(chosen<0);
          chosen=k;
        }
        top=std::max(top,x[k]);
      }
      z=std::exp(-top);
      for (int k=0;k<t;++k) z+=(q[k]=std::exp(x[k]-top));
      for (int k=0;k<t;++k) q[k]/=z;
      results(j,0)=top-(chosen<0?0.:x[chosen])+std::log(z);
      results(j,2)=std::exp(-top)/z;
      double gram[limit]={},g[limit]={},diag[limit]={};
      if (mode&4) {
        for (int k=0;k<t;++k) {
          gram[k]=q[k]; g[k]=q[k]-y[k]; diag[k]=1.;
        }
      }
      if (mode&1) {
        double mass[16]={};
        int hit=chosen<0?0:support[a+chosen];
        for (int k=0;k<t;++k) {
          for (int r=support[a+k];r;r&=r-1) mass[__builtin_ctz(unsigned(r))]+=q[k];
        }
        for (int k=0;k<t;++k) {
          int r=support[a+k];
          while (r) {
            double b=mass[__builtin_ctz(unsigned(r))];
            gram[k]+=b;
            g[k]+=b-((hit & (r&-r))!=0);
            diag[k]+=1.;
            r&=r-1;
          }
        }
      }
      if (mode&2) {
        for (int k=0;k<t;++k) diag[k]+=size[a+k];
        for (int z=0;z<3;++z) {
          double alpha=double(step)/(3*widths[z]);
          const auto& e=p.events[z];
          double acc=0., observed=0., left[limit];
          int old=0, low=-1, high=-1;
          // Reset the running integral between disjoint groups of placements.
          int active=0, yleft=0, yright=0;
          if (chosen>=0) {
            for (const auto& it:e) {
              if (it.code==chosen) yleft=it.x;
              if (it.code==~chosen) yright=it.x;
            }
          }
          for (const auto& it:e) {
            if (active) acc+=observed*double(it.x-old);
            else { acc=0.; observed=0.; }
            old=it.x;
            if (it.code>=0) {
              int k=it.code;
              observed+=q[k];
              left[k]=acc;
              ++active;
            } else {
              int k=~it.code;
              observed-=q[k];
              --active;
              gram[k]+=alpha*(acc-left[k]);
              g[k]+=alpha*(acc-left[k]);
            }
          }
          need(active==0);
          if (yleft<yright) {
            int from[limit];
            for (const auto& it:e) {
              if (it.code>=0) from[it.code]=it.x;
              else {
                int k=~it.code;
                low=std::max(from[k],yleft);
                high=std::min(it.x,yright);
                if (low<high) g[k]-=alpha*(high-low);
              }
            }
          }
        }
      }
      double mu2=0.,avg=0.;
      for (int k=0;k<t;++k) {
        avg+=q[k]*g[k];
        mu2+=q[k]*gram[k];
      }
      results(j,1)=0.5*(avg-(chosen>=0?g[chosen]:0.));
      need(results(j,1)>=-1.e-10);
      for (int k=0;k<t;++k) {
        double vel=diag[k]-2*gram[k]+mu2;
        need(vel>=-1.e-9);
        d[a+k]=(q[k]-y[k])+q[k]*(g[k]-avg);
        h[a+k]=q[k]*(1.-q[k])+q[k]*q[k]*std::max(0.,vel);
      }
      ++j;
    }
    return py::make_tuple(gradient,curve,prob,stats);
  }
};
}
PYBIND11_MODULE(_kapok,m) {
  // harmonic registers a different Solver in the same interpreter.
  py::class_<Solver>(m,"Solver",py::module_local())
      .def(py::init<In<int>,In<int>,In<int>,int>())
      .def("apply",&Solver::apply);
}
