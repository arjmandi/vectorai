// Forward and adjoint fields for distinct physical configurations.
// Compressed positive words only. End coordinates here are inclusive final word indices.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
constexpr int N=256, M=6;
constexpr double absent = -std::numeric_limits<double>::infinity();
template <class T>
using In=py::array_t<T,py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid field, witness or numerical range");
}
void valid(double x) { need((x>=-44 && x<=44) || x==absent); }

// A fixed-size queue. Each value participates at most once in a reversal.
// [first,split) holds suffix sums, [split,next) holds original entries.
template<int K> using Vec=std::array<double,K>;
template<int K> struct Queue {
  int first,split,next;
  int when[N];
  Vec<K> value[N],recent;
  void clear() {
    first=split=next=0;
    recent.fill(0.);
  }
  void put(int x,const Vec<K>& a) {
    when[next]=x;
    value[next++]=a;
    for (int k=0;k<K;++k) recent[k]+=a[k];
  }
  Vec<K> get(int floor) {
    while (first<next && when[first]<floor) ++first;
    if (first>split) {
      for (int i=next-2;i>=first;--i)
        for (int k=0;k<K;++k) value[i][k]+=value[i+1][k];
      split=next;
      recent.fill(0.);
    }
    auto r=recent;
    if (first<split) for (int k=0;k<K;++k) r[k]+=value[first][k];
    return r;
  }
};

template<int K>
struct Pass {
  Queue<K> queue;
  Vec<K> forward[N],open[N];
  double u[N],v[N];
  int prefix[N+1];
  void run(int a,int b,int seam,int limit,const int* words,
           const bool* mask,const double* score,const double* lambda,
           double* parts,double* grad) {
    int m=b-a;
    prefix[0]=0;
    for (int i=0;i<m;++i) {
      int j=2*(a+i);
      u[i]=mask[j] ? std::exp(score[j]) : 0.;
      v[i]=mask[j+1] ? std::exp(score[j+1]) : 0.;
      prefix[i+1]=prefix[i]+words[a+i];
    }
    Vec<K> last{};
    queue.clear();
    for (int i=0;i<m;++i) {
      auto &f=forward[i];
      f[0]=u[i];
      for (int k=1;k<K;++k) f[k]=u[i]*last[k-1];
      queue.put(prefix[i],f);
      open[i]=queue.get(prefix[i+1]-limit);
      for (int k=0;k<K;++k) {
        double g=v[i]*open[i][k];
        last[k]+=g;
        if (a+i>=seam) parts[k+1]+=g;
      }
    }
    Vec<K> later{};
    queue.clear();
    for (int i=m-1;i>=0;--i) {
      Vec<K> end;
      int j=2*(a+i);
      double ge=0.;
      for (int k=0;k<K;++k) {
        end[k]=v[i]*(later[k]+(a+i>=seam?lambda[k+1]:0.));
        ge+=end[k]*open[i][k];
      }
      grad[j+1]+=ge;
      queue.put(-prefix[i+1],end);
      auto tail=queue.get(-prefix[i]-limit);
      double gs=0.;
      for (int k=0;k<K;++k) {
        gs+=forward[i][k]*tail[k];
        if (k) later[k-1]+=u[i]*tail[k];
      }
      grad[j]+=gs;
    }
  }
};

struct Top {
  double val[M][N];
  int where[M][N], low[M],high[M];
  int trace[M][N+1][2];
  void run(int K,int a,int b,int seam,int limit,const int* prefix,
           const bool* mask,const double* score,const double* bias,
           double* top,int* path) {
    // At a tie keep the earliest last end, then earliest last start, recursively.
    int n=b-a;
    double last[M];
    for (int k=0;k<K;++k) low[k]=high[k]=0,last[k]=absent;
    for (int i=0;i<n;++i) {
      int j=2*(a+i);
      for (int k=K-1;k>=0;--k) {
        double z=score[j]+(k?last[k-1]:0.);
        int &lo=low[k],&hi=high[k];
        if (mask[j] && z!=absent) {
          while (hi>lo && val[k][hi-1]<z) --hi;
          where[k][hi]=i;
          val[k][hi++]=z;
        }
        while (lo<hi && prefix[i+1]-prefix[where[k][lo]]>limit) ++lo;
        if (last[k]!=absent) {
          trace[k][i+1][0]=trace[k][i][0];
          trace[k][i+1][1]=trace[k][i][1];
        }
        if (hi==lo || !mask[j+1]) continue;
        double q=val[k][lo]+score[j+1];
        if (q>last[k]) {
          last[k]=q;
          trace[k][i+1][0]=where[k][lo];
          trace[k][i+1][1]=i;
        }
        // A retained prefix ending before the seam cannot stand in for this closure.
        if (a+i>=seam && q+bias[k+1]>top[k+1]) {
          top[k+1]=q+bias[k+1];
          int *out=path+k*M*2;
          int s=where[k][lo];
          out[2*k]=a+s;
          out[2*k+1]=a+i;
          for (int t=k-1;t>=0;--t) {
            need(s>0);
            out[2*t+1]=a+trace[t][s][1];
            s=trace[t][s][0];
            out[2*t]=a+s;
          }
        }
      }
    }
  }
};

template<int K>
py::tuple apply(In<int> costs,In<bool> legal,In<int> ptr,In<int> wp,In<int> bounds,
                In<double> score,In<double> bias,int limit,bool decode) {
  need(limit>=1 && limit<=256 && costs.ndim()==1 && costs.size()<100000000);
  int n=costs.size();
  need(ptr.ndim()==1 && ptr.size()>0 && ptr.size()<=1000000 && wp.ndim()==1 &&
       ptr.size()==wp.size() && bounds.ndim()==2 && bounds.shape(1)==3 &&
       bounds.shape(0)<=ptr.size()*16);
  int pages=ptr.size()-1;
  need(score.ndim()==2 && score.shape(0)==n && score.shape(1)==2 &&
       legal.ndim()==2 && legal.shape(0)==n && legal.shape(1)==2 &&
       bias.ndim()==2 && bias.shape(0)==pages && bias.shape(1)==M+1);
  const int *c=costs.data(),*p=ptr.data(),*q=wp.data(),*w=bounds.data();
  need(p[0]==0 && q[0]==0 && p[pages]==n && q[pages]==bounds.shape(0));
  const auto *x=score.data();
  const auto *mask=legal.data();
  auto logz=py::array_t<double>(pages);
  auto grad=py::array_t<double>({n,2});
  auto card=py::array_t<double>({pages,M+1});
  auto maxv=py::array_t<double>({decode?pages:0,M+1});
  auto pred=py::array_t<int>({decode?pages:0,M,M,2});
  auto *g=grad.mutable_data();
  auto *d=card.mutable_data();
  auto *z=logz.mutable_data();
  auto *best=maxv.mutable_data();
  auto *paths=pred.mutable_data();
  {
    py::gil_scoped_release release;
    std::fill_n(g,2*n,0.);
    std::fill_n(d,(M+1)*pages,0.);
    if (decode) {
      std::fill_n(best,(M+1)*pages,absent);
      std::fill_n(paths,2*M*M*pages,-1);
    }
    for (int i=0;i<n;++i) {
      need(c[i]>=1 && c[i]<=256);
      valid(x[2*i]);
      valid(x[2*i+1]);
    }
    Pass<K> pass;
    Top top;
    for (int i=0;i<pages;++i) {
      need(0<=p[i] && p[i]<=p[i+1] && p[i+1]<=n &&
           0<=q[i] && q[i]<=q[i+1] && q[i+1]<=q[pages] && q[i+1]-q[i]<=16);
      auto beta=bias.data()+(M+1)*i;
      auto parts=d+(M+1)*i;
      double lambda[K+1];
      need(beta[0]==0.);
      if (decode) best[(M+1)*i]=0.;
      parts[0]=1.;
      for (int k=0;k<=K;++k) {
        valid(beta[k]);
        lambda[k]=std::exp(beta[k]);
      }
      int prev_left=p[i]-1,prev_right=p[i];
      for (int j=q[i];j<q[i+1];++j) {
        int a=w[3*j],b=w[3*j+1],h=w[3*j+2];
        need(prev_left<a && a<b && prev_right<b && b<=p[i+1] && b-a<=N &&
             h==std::max(a,prev_right));
        prev_left=a; prev_right=b;
        pass.run(a,b,h,limit,c,mask,x,lambda,parts,g);
        if (decode) top.run(K,a,b,h,limit,pass.prefix,mask,x,beta,
                            best+i*(M+1),paths+i*M*M*2);
      }
      double total=1.;
      for (int k=1;k<=K;++k) {
        parts[k]*=lambda[k];
        total+=parts[k];
      }
      need(std::isfinite(total));
      z[i]=std::log(total);
      double inverse=1./total;
      for (int k=0;k<=K;++k) parts[k]*=inverse;
      for (int j=2*p[i];j<2*p[i+1];++j) g[j]*=inverse;
    }
  }
  return py::make_tuple(logz,grad,card,maxv,pred);
}
}

PYBIND11_MODULE(_lupine,m) {
  m.def("six",&apply<6>);
  m.def("one",&apply<1>);
}
