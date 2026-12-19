// Expected best local match, and joint or simultaneous coverage by two clues.
// Each atom's maximal interval of dominance is found once per signal.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
template<class T> using A = py::array_t<T,py::array::c_style | py::array::forcecast>;
using F=A<float>;
using I=A<int>;
using D=A<double>;
using Keys=std::array<double,3>;
static constexpr int offset=7, fixed=24, dynamic=18, width=offset+fixed+dynamic;

// Eight partial sums. Fixed order, identical in scalar and vectorized builds.
inline double dot(const float *a, const float *b){
  double accum[8]{};
  for(int j=0;j<128;j+=8)
    for(int k=0;k<8;++k) accum[k]+=double(a[j+k])*b[j+k];
  double score=0.;
  for (auto v:accum) score+=v;
  return std::max(0.,score);
}

struct Signals {
  // 0 whole, 1 first clue, 2 second clue, 3 union, 4 intersection
  std::array<std::vector<double>,5> value;
  std::vector<int> stack,previous;
  std::vector<Keys> cut;

  Signals(int maxn,const D &rates){
    if(maxn<1 || rates.ndim()!=1 || rates.size()!=3)
      throw std::invalid_argument("Check atom length and hazard rates");
    for(auto &v:value) v.resize(maxn);
    stack.resize(maxn);
    previous.resize(maxn);
    cut.resize(maxn+1);
    for(int k=0;k<3;++k) {
      double r=rates.data()[k];
      if(r<0. || !std::isfinite(r)) throw std::invalid_argument("Invalid hazard");
      cut[0][k]=1.; // sentinel for a missing stronger competitor
      for(int i=1;i<=maxn;++i) cut[i][k]=-std::expm1(-r*i);
    }
  }

  Keys expected(const std::vector<double> &x,int n){
    int depth=0;
    for(int i=0;i<n;++i){
      while(depth && x[stack[depth-1]]<x[i]) --depth;
      previous[i]=depth ? i-stack[depth-1] : 0;
      stack[depth++]=i;
    }
    depth=0;
    Keys total{};
    for(int i=n-1;i>=0;--i){
      while(depth && x[stack[depth-1]]<=x[i]) --depth;
      int back=depth ? stack[depth-1]-i : 0;
      stack[depth++]=i;
      for(int k=0;k<3;++k)
        total[k]+=x[i]*cut[previous[i]][k]*cut[back][k];
    }
    for(int k=0;k<3;++k) total[k]/=1+(n-1)*cut[1][k];
    return total;
  }

  void compute(int n,float *out,long step,bool fixed_used,int channels){
    int p=0;
    auto save=[&](double v){out[step*p++]=float(v);};
    for(int i=0;i<n;++i){
      value[3][i]=std::max(value[1][i],value[2][i]);
      value[4][i]=std::min(value[1][i],value[2][i]);
    }
    int high[5]{};
    for(int j=0;j<5;++j) high[j]=int(std::max_element(value[j].begin(),value[j].begin()+n)-value[j].begin());
    save(n);
    for(int j=0;j<3;++j) save(value[j][high[j]]);
    save(std::min(value[1][high[1]],value[2][high[2]]));
    save(value[4][high[4]]);
    save(std::abs(high[1]-high[2])/double(std::max(n-1,1)));
    if(fixed_used){
      for(int size:{1,2,4,8}){
        double agg[6]{};
        int count=0;
        for(int i=0;i<n;i+=size){
          int end=std::min(i+size,n);
          double peaks[5]{};
          for(int k:{0,1,2,4})
            peaks[k]=*std::max_element(value[k].begin()+i,value[k].begin()+end);
          double joint=std::min(peaks[1],peaks[2]);
          for(int k=0;k<3;++k) agg[k]+=peaks[k];
          agg[3]+=joint;agg[4]+=peaks[4];agg[5]+=joint-peaks[4];
          ++count;
        }
        for(double v:agg) save(v/count);
      }
    } else p+=fixed;
    if(channels){
      Keys u[5]{};
      for(int j=0;j<channels;++j) u[j]=expected(value[j],n);
      for(int k=0;k<3;++k){
        for(int j=0;j<3;++j) save(u[j][k]);
        if(channels==5){
          double joint=u[1][k]+u[2][k]-u[3][k];
          save(joint); save(u[4][k]); save(joint-u[4][k]);
        } else p+=3;
      }
    }
  }
};

static F simple(const D &x,const D &rates){
  if (x.ndim()!=2 || x.shape(1)!=3 || !x.shape(0))
    throw std::invalid_argument("Check score rows");
  int n=int(x.shape(0));
  Signals s(n,rates);
  for(int i=0;i<n;i++) for(int j=0;j<3;j++){
    double v=x.data()[3*i+j];
    if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite score");
    s.value[j][i]=std::max(0.,v);
  }
  F out(width);
  s.compute(n,out.mutable_data(),1,true,5);
  return out;
}

struct Bank {
  I ptr;
  F x;
  int maxn=1;
  Bank(I p,F v):ptr(p),x(v){
    if(p.ndim()!=1 || p.size()<=1 || x.ndim()!=2 || x.shape(1)!=128
       || p.data()[0]!=0 || p.data()[p.size()-1]!=x.shape(0))
      throw std::invalid_argument("Check local shape");
    for(int i=1;i<p.size();++i){
      if(p.data()[i]<=p.data()[i-1]) throw std::invalid_argument("Missing atoms");
      maxn=std::max(maxn,p.data()[i]-p.data()[i-1]);
    }
    for(long i=0;i<x.size();++i)
      if(!std::isfinite(x.data()[i]))throw std::invalid_argument("Nonfinite atom");
  }
  F panel(const F &q,const I &ids,const D &rates,bool fixed_used,int channels) const {
    if(ids.ndim()!=2 || !ids.size() || q.ndim()!=3 || q.shape(0)!=ids.shape(0) ||
       q.shape(1)!=3 || q.shape(2)!=128 || (channels!=0 && channels!=3 && channels!=5))
      throw std::invalid_argument("Check questions, projections and candidates");
    for(long i=0;i<q.size();++i)
      if(!std::isfinite(q.data()[i]))throw std::invalid_argument("Invalid probe");
    Signals s(maxn,rates);
    long m=ids.size();
    F out({width,int(m)});
    std::fill_n(out.mutable_data(),out.size(),0.f);
    for(long i=0;i<m;i++){
      int j=ids.data()[i];
      if(j<0 || j>=ptr.size()-1) throw std::invalid_argument("Bad proposal");
      int a=ptr.data()[j], n=ptr.data()[j+1]-a;
      const float *y=q.data()+384*(i/ids.shape(1));
      for(int r=0;r<n;r++){
        const float *p=x.data()+128L*(a+r);
        for(int k=0;k<3;++k) s.value[k][r]=dot(p,y+128*k);
      }
      s.compute(n,out.mutable_data()+i,m,fixed_used,channels);
    }
    return out;
  }
};

PYBIND11_MODULE(_clue_peaks,m) {
  m.def("simple",&simple);
  py::class_<Bank>(m,"Bank").def(py::init<I,F>()).def("panel",&Bank::panel);
}
