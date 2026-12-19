// Expected sum of discounted order statistics under an independent product law.
// The last count state represents all counts at least K. No polynomial division.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style | py::array::forcecast>;
using I=py::array_t<int,py::array::c_style | py::array::forcecast>;
constexpr int KMAX=32;
using Prob=std::array<double,KMAX+1>;

struct Event{
  int id;
  double value,mass,rest;
};

struct Root{
  int size=1,k;
  std::vector<Prob> p;
  std::vector<int> cap;
  Prob sum{};
  std::vector<Event> events;
  Root(int n, int b, const D& d) : k(int(d.size())){
    while(size<n)size*=2;
    p.resize(2*size);
    cap.resize(2*size);
    for(int i=1;i<=k;++i)sum[i]=sum[i-1]+d.data()[i-1];
    events.reserve(n*b);
  }
  void clear(){
    events.clear();
    for(int j=1;j<2*size;++j){p[j][0]=1.;cap[j]=0;}
  }
  void replace(int j,double on,double off){
    int i=size+j;
    p[i][0]=off;p[i][1]=on;cap[i]=1;
    while((i/=2)>0){
      int a=2*i,b=a+1,ca=cap[a],cb=cap[b];
      cap[i]=std::min(k,ca+cb);
      std::fill_n(p[i].data(),cap[i]+1,0.);
      for(int l=0;l<=ca;++l){
        double x=p[a][l];
        for(int r=0;r<=cb;++r)p[i][std::min(k,l+r)]+=x*p[b][r];
      }
    }
  }
  double solve(){
    auto cmp=[](const Event&a,const Event&b){
      return a.value>b.value || (a.value==b.value && a.id<b.id);
    };
    std::sort(events.begin(),events.end(),cmp);
    double v=0.;
    std::vector<double> active(size,0.);
    for(size_t t=0;t<events.size();++t){
      Event e=events[t];
      double h=e.value;
      if(h<=0.)break;
      active[e.id]+=e.mass;
      replace(e.id,active[e.id],e.rest);
      double lo=t+1==events.size()?0.:events[t+1].value;
      if(h>lo){
        double w=0.;
        for(int j=1;j<=cap[1];++j)w+=p[1][j]*sum[j];
        v+=(h-lo)*w;
      }
    }
    return v;
  }
  void add(int j,double w, const double* a,const double *b,int n){
    std::vector<Event> local;
    for(int t=0;t<n;++t)if(a[t]>0.)
      local.push_back({j,w*b[t]/a[t],a[t],0.});
    std::sort(local.begin(),local.end(),[](auto u,auto v){return u.value>v.value;});
    // Consolidate coincident alternatives before computing both tails.
    size_t i=events.size();
    for(auto e:local){
      if(events.size()>i && events.back().value==e.value)events.back().mass+=e.mass;
      else events.push_back(e);
    }
    double v=0.;
    for(size_t h=events.size();h>i;--h){
      auto &e=events[h-1];
      e.rest=v;v+=e.mass;
    }
  }
};

D expected(const D& w,const D& a,const D& b,const I& widths,int start,const D& discount){
  if(w.ndim()!=2||w.size()==0||a.ndim()!=3||b.ndim()!=3||
    a.shape(0)!=w.shape(0)||a.shape(1)!=w.shape(1)||a.shape(2)<1||
    a.shape(0)!=b.shape(0)||a.shape(1)!=b.shape(1)||a.shape(2)!=b.shape(2)||
    widths.ndim()!=1||!widths.size()||start<0||start>w.shape(1)||
    discount.ndim()!=1||discount.size()<1||discount.size()>KMAX||
    w.shape(1)>65536||a.shape(2)>4096)throw std::invalid_argument("Check layout");
  int n=int(w.shape(1)),bins=int(a.shape(2));
  for(long i=0;i<widths.size();++i)
    if(widths.data()[i]<start||widths.data()[i]>n)throw std::invalid_argument("Check widths");
  for(long i=0;i<discount.size();++i)
    if(!(discount.data()[i]>=0.)||!std::isfinite(discount.data()[i]))
      throw std::invalid_argument("Check discounts");
  for(long i=0;i<w.size();++i){
    if(!(w.data()[i]>=0.)||!std::isfinite(w.data()[i]))
      throw std::invalid_argument("Check weights");
    double total=0.,alt=0.;
    for(int j=0;j<bins;++j){
      double p=a.data()[i*bins+j],q=b.data()[i*bins+j];
      if(!(p>=0.)||!(q>=0.)||
         (p>0. && !std::isfinite(w.data()[i]*q/p)))throw std::invalid_argument("Check mark law");
      total+=p;alt+=q;
    }
    if(std::abs(total-1.)>1e-11||std::abs(alt-1.)>1e-11)
      throw std::invalid_argument("Check normalization");
  }
  Root tree(n,bins,discount);
  D out({w.shape(0),widths.size()});
  double *v=out.mutable_data();
  for(long j=0;j<w.shape(0);++j){
    for(long k=0;k<widths.size();++k){
      tree.clear();
      double certain=0.;
      for(int i=0;i<n;++i){
        long u=j*n+i;
        double z=w.data()[u];
        if(i>=start&&i<widths.data()[k]){
          tree.add(i,z,a.data()+u*bins,b.data()+u*bins,bins);
          // Only the marked document can generate an outcome off reference support.
          for(int h=0;h<bins;++h)
            if(a.data()[u*bins+h]==0.)certain+=z*b.data()[u*bins+h];
        }
        else tree.events.push_back({i,z,1.,0.});
      }
      *v++=tree.solve()+discount.data()[0]*certain;
    }
  }
  return out;
}

PYBIND11_MODULE(_discount_curve,m){m.def("expected",&expected);}
