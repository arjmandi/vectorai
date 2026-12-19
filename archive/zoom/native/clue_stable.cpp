// Numerically stable difference between separate and same-atom witnesses.
// Mask 3 means both witnesses are available. 4 means a common witness exists.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
template<class T> using A=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=A<double>;
using F=A<float>;
using I=A<int>;

struct Node {
  double left[4]{},right[4]{},middle=0.,whole=0.;
  int kind=-1;
  double value()const{
    return middle+left[3]+right[3]+(kind==3 ? whole:0.);
  }
};

inline Node combine(const Node &a,const Node &b,double link,double cut){
  if(a.kind<0) return b;
  if(b.kind<0) return a;
  Node z;
  z.whole=a.whole*link*b.whole;
  z.kind=std::min(4,a.kind|b.kind);
  for(int j=0;j<4;++j){
    z.left[j]=a.left[j];
    z.right[j]=b.right[j];
  }
  if(a.kind<4){
    z.left[a.kind]+=cut*a.whole;
    for(int j=0;j<4;++j) z.left[j|a.kind]+=link*a.whole*b.left[j];
  }
  if(b.kind<4){
    z.right[b.kind]+=cut*b.whole;
    for(int j=0;j<4;++j) z.right[j|b.kind]+=link*b.whole*a.right[j];
  }
  double inside=a.right[0]*b.left[3]+a.right[1]*(b.left[2]+b.left[3])
    +a.right[2]*(b.left[1]+b.left[3])
    +a.right[3]*(b.left[0]+b.left[1]+b.left[2]+b.left[3]);
  z.middle=a.middle+b.middle+cut*(a.right[3]+b.left[3])+link*inside;
  return z;
}

struct Event{double h;int i,bit;};

static D sweep(const D &x,const D &rates){
  if(x.ndim()!=2 || !x.shape(0) || x.shape(1)!=2 || rates.ndim()!=1 ||
     !rates.size() || x.shape(0)>(1<<25)) throw std::invalid_argument("Check thresholds");
  int n=int(x.shape(0));
  int size=1;
  while(size<n)size*=2;
  std::vector<Event> events;
  events.reserve(2*n);
  for(int i=0;i<n;++i)for(int t=0;t<2;++t){
    double h=x.data()[2*i+t];
    if(!std::isfinite(h))throw std::invalid_argument("Nonfinite salience");
    if(h>0.)events.push_back({h,i,1<<t});
  }
  std::sort(events.begin(),events.end(),[](auto a,auto b){return a.h>b.h;});
  std::vector<Node> tree(2*size);
  D result(rates.size());
  for(long z=0;z<rates.size();++z){
    double rate=rates.data()[z];
    if(!(rate>=0.) || !std::isfinite(rate))throw std::invalid_argument("Invalid rate");
    double r=std::exp(-rate),p=-std::expm1(-rate);
    for(int j=0;j<n;++j){tree[size+j].whole=1.;tree[size+j].kind=0;}
    for(int j=size-1;j>=1;--j)tree[j]=combine(tree[2*j],tree[2*j+1],r,p);
    long double integral=0.;
    for(size_t zt=0;zt<events.size();++zt){
      Event e=events[zt];
      int t=size+e.i;
      tree[t].kind|=e.bit;
      if(tree[t].kind==3)tree[t].kind=4;
      for(t/=2;t>=1;t/=2)tree[t]=combine(tree[2*t],tree[2*t+1],r,p);
      double next=(zt+1<events.size())?events[zt+1].h:0.;
      integral+=static_cast<long double>(e.h-next)*tree[1].value();
    }
    result.mutable_data()[z]=double(integral/(1.+(n-1)*p));
  }
  return result;
}

using Pair=std::array<double,2>;
using Triple=std::array<double,3>;
struct Poly{
  int limit;
  std::vector<Triple> terms;
  Poly(int n):limit(n),terms(n){}
  void build(const std::vector<Pair> &x,int n){
    std::fill_n(terms.begin(),n,Triple{});
    for(int i=0;i<n;++i){
      double a=x[i][0],b=x[i][1],m=std::min(a,b);
      for(int j=i+1;j<n;++j){
        a=std::max(a,x[j][0]); b=std::max(b,x[j][1]);
        m=std::max(m,std::min(x[j][0],x[j][1]));
        double gap=std::min(a,b)-m;
        terms[j-i][(i>0)+(j<n-1)]+=gap;
      }
    }
  }
};
struct Grid{
  int limit;
  std::vector<double> p;
  std::vector<Triple> passage;
  Grid(int n,const D &rates):limit(n),p(rates.size()),passage(n*rates.size()){
    if(rates.ndim()!=1||!rates.size())throw std::invalid_argument("Check rates");
    for(long k=0;k<rates.size();++k){
      double h=rates.data()[k];
      if(!(h>=0.)||!std::isfinite(h))throw std::invalid_argument("Invalid rate");
      p[k]=-std::expm1(-h);
      for(int j=0;j<n;++j){
        double r=std::exp(-j*h);
        passage[k*n+j]={r,r*p[k],r*p[k]*p[k]};
      }
    }
  }
  double value(const Poly &x,int n,int k)const{
    double s=0.;
    auto coeff=passage.data()+k*limit;
    for(int j=1;j<n;++j){
      const auto &u=x.terms[j];
      s+=u[0]*coeff[j][0]+u[1]*coeff[j][1]+u[2]*coeff[j][2];
    }
    return s/(1.+(n-1)*p[k]);
  }
};

static D direct(const D &x,const D &rates){
  if(x.ndim()!=2 || !x.shape(0) || x.shape(1)!=2 || x.shape(0)>32768)
    throw std::invalid_argument("Check quadratic reference length");
  int n=int(x.shape(0));
  std::vector<Pair> values(n);
  for(int i=0;i<n;++i)for(int j=0;j<2;++j){
    double v=x.data()[i*2+j];
    if(!std::isfinite(v))throw std::invalid_argument("Nonfinite salience");
    values[i][j]=std::max(0.,v);
  }
  Grid g(n,rates);
  Poly a(n);
  a.build(values,n);
  D y(rates.size());
  for(long j=0;j<rates.size();++j)y.mutable_data()[j]=g.value(a,n,j);
  return y;
}

inline double cosine(const float *a,const float *b){
  double accum[8]{};
  for(int j=0;j<128;j+=8)
    for(int k=0;k<8;++k) accum[k]+=double(a[j+k])*b[j+k];
  double score=0.;
  for(auto v:accum)score+=v;
  return std::max(0.,score);
}

struct Positive {
  I ptr;
  F x;
  int maxn=1;
  Positive(I p,F v):ptr(p),x(v){
    if(p.ndim()!=1||p.size()<2||x.ndim()!=2||x.shape(1)!=128||
       p.data()[0]!=0||p.data()[p.size()-1]!=x.shape(0))
      throw std::invalid_argument("Check atom offsets");
    for(long j=1;j<p.size();++j){
      if(p.data()[j]<=p.data()[j-1])throw std::invalid_argument("Empty source");
      maxn=std::max(maxn,p.data()[j]-p.data()[j-1]);
    }
    if(maxn>2048)throw std::invalid_argument("Use tree for long passages");
    for(long i=0;i<x.size();++i)
      if(!std::isfinite(x.data()[i]))throw std::invalid_argument("Nonfinite atom");
  }
  D values(const F &q,const I &ids,const D &rates)const{
    if(ids.ndim()!=2||!ids.size()||q.ndim()!=3||q.shape(0)!=ids.shape(0)||q.shape(1)!=3||
       q.shape(2)!=128||rates.size()>256)throw std::invalid_argument("Check probes and rates");
    for(long i=0;i<q.size();++i)
      if(!std::isfinite(q.data()[i]))throw std::invalid_argument("Nonfinite probe");
    Grid g(maxn,rates);
    Poly a(maxn);
    std::vector<Pair> scores(maxn);
    D out({rates.size(),ids.size()});
    for(long j=0;j<ids.size();++j){
      int d=ids.data()[j];
      if(d<0||d>=ptr.size()-1)throw std::invalid_argument("Invalid candidate");
      int begin=ptr.data()[d],n=ptr.data()[d+1]-begin;
      const float *u=q.data()+384*(j/ids.shape(1))+128;
      for(int i=0;i<n;++i)for(int t=0;t<2;++t)
        scores[i][t]=cosine(x.data()+128L*(begin+i),u+128*t);
      a.build(scores,n);
      for(long k=0;k<rates.size();++k)out.mutable_data()[k*ids.size()+j]=g.value(a,n,k);
    }
    return out;
  }
};

PYBIND11_MODULE(_clue_stable,m){
  m.def("sweep",&sweep);
  m.def("direct",&direct);
  py::class_<Positive>(m,"Positive").def(py::init<I,F>()).def("values",&Positive::values);
}
