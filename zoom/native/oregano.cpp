// Four boundary roles and a six-part answer field per crop. All geometry is private.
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

struct Pass {
  int n;
  int prefix[N+1];
  double factor[N][4];
  Vec<M> open[N],start[N];
  Queue<M> queue;

  void prepare(int m,const int* words,const bool* mask,const double* score) {
    n=m;
    need(n>=0 && n<=N);
    prefix[0]=0;
    for (int i=0;i<n;++i) {
      need(words[i]>0 && words[i]<=N);
      prefix[i+1]=prefix[i]+words[i];
      for (int j=0;j<4;++j) {
        double s=score[4*i+j];
        need(j<2 ? (s>=-12. && s<=4.) : (s>=-6. && s<=2.));
        factor[i][j]=mask[2*i+(j&1)] ? std::exp(s) : 0.;
      }
    }
    need(prefix[n]<=N);
  }

  // Gaps in the screen reset pending components, but preserve all closed prefixes.
  void forward(int limit, double* parts, const int* run=nullptr) {
    Vec<M> earlier{};
    queue.clear();
    for (int i=0;i<n;++i) {
      if (run) {
        if (run[i]<0) continue;
        if (i==0 || run[i]!=run[i-1]) queue.clear();
      }
      const double* z=factor[i];
      auto &d=start[i];
      d[0]=z[0];
      for (int k=1;k<M;++k) d[k]=z[2]*earlier[k-1];
      queue.put(prefix[i],d);
      open[i]=queue.get(prefix[i+1]-limit);
      for (int k=0;k<M;++k) {
        earlier[k]+=z[3]*open[i][k];
        parts[k+1]+=z[1]*open[i][k];
      }
    }
  }

  // Reverse of the full unmasked forward calculation, one weight per terminal count.
  void reverse(int limit,const double* weight,double* out) {
    Vec<M> later{};
    queue.clear();
    for (int i=n-1;i>=0;--i) {
      const double* z=factor[i];
      Vec<M> end;
      for (int k=0;k<M;++k) {
        double a=z[1]*weight[k+1], b=z[3]*later[k];
        out[4*i+1]+=open[i][k]*a;
        out[4*i+3]+=open[i][k]*b;
        end[k]=a+b;
      }
      queue.put(-prefix[i+1],end);
      auto suffix=queue.get(-prefix[i]-limit);
      out[4*i]+=start[i][0]*suffix[0];
      for (int k=1;k<M;++k) {
        out[4*i+2]+=start[i][k]*suffix[k];
        later[k-1]+=z[2]*suffix[k];
      }
    }
  }
};
struct Top {
  double val[M][N];
  int where[M][N], low[M],high[M];
  int trace[M][N+1][2];
  void run(int K,int a,int b,int divisor,int limit,const int* prefix,
           const bool* mask,const double* score,const double* bias,
           double* top,int* path) {
    // At a tie keep the earliest last end, then earliest last start, recursively.
    int n=b-a;
    double last[M];
    for (int k=0;k<K;++k) low[k]=high[k]=0,last[k]=absent;
    for (int i=0;i<n;++i) {
      int j=2*(a+i);
      for (int k=K-1;k>=0;--k) {
        double z=k ? score[2*j+2]+last[k-1] : divisor*score[2*j];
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
        double q=val[k][lo]+score[2*j+3];
        if (q>last[k]) {
          last[k]=q;
          trace[k][i+1][0]=where[k][lo];
          trace[k][i+1][1]=i;
        }
        if (divisor>1 && k!=K-1) continue;
        double f=val[k][lo]+divisor*score[2*j+1];
        // For the independent decision this is the numerator of the *mean*
        // internal-role score plus the full exterior score times divisor.
        double v=f/divisor+bias[k+1];
        if (v>top[k+1]) {
          top[k+1]=v;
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

int validate(In<int> costs,In<bool> mask,In<int> ptr,In<double> score,In<double> bias,int limit) {
  need(limit>0 && limit<=N && costs.ndim()==1 && costs.size()<=5000000);
  need(ptr.ndim()==1 && ptr.size()>0 && ptr.size()<=50001);
  int n=costs.size(), q=ptr.size()-1;
  need(score.ndim()==2 && score.shape(0)==n && score.shape(1)==4 &&
       mask.ndim()==2 && mask.shape(0)==n && mask.shape(1)==2 &&
       bias.ndim()==2 && bias.shape(0)==q && bias.shape(1)==M+1);
  need(ptr.at(0)==0 && ptr.at(q)==n);
  for (int i=0;i<q;++i) {
    need(ptr.at(i)>=0 && ptr.at(i)<=ptr.at(i+1) && ptr.at(i+1)<=n &&
         ptr.at(i+1)-ptr.at(i)<=N && bias.at(i,0)==0.);
    for (int k=1;k<=M;++k) need(bias.at(i,k)>=-5. && bias.at(i,k)<=5.);
  }
  return q;
}

py::tuple apply(In<int> costs,In<bool> mask,In<int> ptr,In<double> score,In<double> bias,int limit) {
  int q=validate(costs,mask,ptr,score,bias,limit), n=costs.size();
  py::array_t<double> z(q),prob({q,M+1}),maxv({q,M+1}),ind({q,M+1}),grad({n,4}),mean({n,4});
  py::array_t<int> pred({q,M,M,2}),alt({q,M,M,2});
  std::fill_n(pred.mutable_data(),pred.size(),-1);
  std::fill_n(alt.mutable_data(),alt.size(),-1);
  std::fill_n(maxv.mutable_data(),maxv.size(),absent);
  std::fill_n(ind.mutable_data(),ind.size(),absent);
  std::fill_n(grad.mutable_data(),grad.size(),0.);
  std::fill_n(mean.mutable_data(),mean.size(),0.);
  Pass p;
  Top t;
  double zero[M+1]={};
  for (int i=0;i<q;++i) {
    int a=ptr.at(i),b=ptr.at(i+1);
    p.prepare(b-a,costs.data()+a,mask.data()+2*a,score.data()+4*a);
    double parts[M+1]={1.},den=1.;
    p.forward(limit,parts);
    double w[M+1]={};
    for (int k=1;k<=M;++k) {
      w[k]=std::exp(bias.at(i,k));
      parts[k]*=w[k];
      den+=parts[k];
    }
    need(den>=1. && std::isfinite(den));
    z.mutable_at(i)=std::log(den);
    for (int k=0;k<=M;++k) {
      prob.mutable_at(i,k)=parts[k]/den;
      w[k]/=den;
    }
    p.reverse(limit,w,grad.mutable_data()+4*a);
    for (int k=1;k<=M;++k) w[k]/=k;
    p.reverse(limit,w,mean.mutable_data()+4*a);
    double* v=maxv.mutable_data()+i*(M+1);
    double* u=ind.mutable_data()+i*(M+1);
    u[0]=v[0]=0.;
    t.run(M,a,b,1,limit,p.prefix,mask.data(),score.data(),bias.data()+i*(M+1),v,
          pred.mutable_data()+i*M*M*2);
    for (int k=2;k<=M;++k)
      t.run(k,a,b,k-1,limit,p.prefix,mask.data(),score.data(),zero,u,
            alt.mutable_data()+i*M*M*2);
  }
  return py::make_tuple(z,prob,maxv,pred,ind,alt,grad,mean);
}

// Visible-answer mass by cardinality for a menu of disjoint original word runs.
// No answer labels or token identities enter this function.
py::array_t<double> screens(In<int> costs,In<bool> mask,In<int> ptr,In<double> score,
                            In<double> bias,int limit,In<int> position,In<int> runs) {
  int q=validate(costs,mask,ptr,score,bias,limit);
  need(position.ndim()==1 && position.size()==costs.size() && runs.ndim()==3 &&
       runs.shape(1)==3 && runs.shape(2)==2 && runs.shape(0)<=500000 &&
       runs.shape(0)*q<=5000000);
  int m=runs.shape(0);
  py::array_t<double> out({m,q,M+1});
  std::fill_n(out.mutable_data(),out.size(),0.);
  const int* w=runs.data();
  for (int h=0;h<m;++h) {
    int b=0;
    for (int j=0;j<3;++j) {
      int a=w[h*6+j*2],t=w[h*6+j*2+1];
      if (a==-1) {need(t==-1); b=-1; continue;}
      need(b>=0 && a>=b && a<t);
      if (j>0) need(a>b); // Touching runs must first be combined.
      b=t;
    }
  }
  Pass p;
  int run[N];
  for (int i=0;i<q;++i) {
    int a=ptr.at(i),b=ptr.at(i+1);
    p.prepare(b-a,costs.data()+a,mask.data()+2*a,score.data()+4*a);
    auto pos=position.data()+a;
    for (int l=0;l<b-a;++l) need(pos[l]>=0 && (!l || pos[l-1]<pos[l]));
    double weight[M+1]={1.};
    for (int k=1;k<=M;++k) weight[k]=std::exp(bias.at(i,k));
    for (int h=0;h<m;++h) {
      double* parts=out.mutable_data()+(h*q+i)*(M+1);
      parts[0]=1.;
      if (a==b) continue;
      bool visible=false;
      for (int j=0;j<3;++j) {
        int u=w[h*6+j*2],v=w[h*6+j*2+1];
        if (u<0 || u>pos[b-a-1]) break;
        if (v<=pos[0]) continue;
        int left=std::lower_bound(pos,pos+b-a,u)-pos;
        int right=std::lower_bound(pos+left,pos+b-a,v)-pos;
        if (left==right) continue;
        if (!visible) std::fill_n(run,b-a,-1);
        visible=true;
        std::fill(run+left,run+right,j);
      }
      if (!visible) continue;
      p.forward(limit,parts,run);
      for (int k=1;k<=M;++k) parts[k]*=weight[k];
    }
  }
  return out;
}
}

PYBIND11_MODULE(_oregano,m) {
  m.def("apply",&apply);
  m.def("screens",&screens);
}
