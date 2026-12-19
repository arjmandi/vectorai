// Linear programs with four quality constraints and many policies.
// Every result is checked against every policy. A failed basis returns a
// sentinel to the Python driver, which uses the general solver for that row.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
namespace {
using In = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Vec = std::array<double,6>;
using Base = std::array<int,6>;
constexpr int WIDTH=24;
constexpr double EPS = 2.e-11;
struct Trial {
  const double *delta;
  const double *price;
  int n;
  bool reverse;
  int rows;
  std::vector<int> active;
  Vec col(int k) const {
    if(k<n)
      return {1,delta[k*4],delta[k*4+1],delta[k*4+2],delta[k*4+3],price[k]};
    Vec z{};
    if(k<n+4) z[1+k-n]=-1;
    else if(k==n+4) z[5]=1;
    else for(int i=1;i<=4;++i) z[i]=1;
    return z;
  }
  double cost(int k) const {
    return reverse ? double(k==n+5) : (k<n ? price[k] : 0.);
  }
  double residual(int k,const Vec &v) const {
    if(k<n) {
      const auto p=delta+k*4;
      double f=((p[0]*v[1]+p[1]*v[2])+(p[2]*v[3]+p[3]*v[4]))+v[0];
      return reverse ? -f-price[k]*v[5] : price[k]-f;
    }
    if(k<n+4) return v[1+k-n];
    if(k==n+4) return -v[5];
    return 1-((v[1]+v[2])+(v[3]+v[4]));
  }
  // Normalize prices to dual feasibility, then scan the whole collection.
  double lower(Vec &v, double cap) const {
    for(int k=1;k<=4;++k) v[k]=std::max(0.,v[k]);
    double total=v[1]+v[2]+v[3]+v[4];
    if(reverse) {
      v[5]=std::min(v[5],0.);
      if(total>1) for(int k=1;k<=4;++k) v[k]/=total;
    } else v[5]=0;
    v[0]=0;
    double a=1e100;
    for(int k=0;k<n;++k) a=std::min(a,residual(k,v));
    v[0]=a;
    return reverse ? a+cap*v[5] : a-cap*(v[1]+v[2]+v[3]+v[4]);
  }
  bool solve(int ref,int free_id,double cap,bool rev,double *out) {
    reverse=rev;
    rows=rev ? 6 : 5;
    Base basis{rev?free_id:ref,n,n+1,n+2,n+3,n+4};
    Vec rhs{1,-cap,-cap,-cap,-cap,0};
    if(rev) {
      rhs={1,0,0,0,0,cap};
      const double *f=delta+4*free_id;
      int low=int(std::min_element(f,f+4)-f);
      if(f[low]<0) basis[1+low]=n+5;
    }
    for(int turn=0;turn<128;++turn) {
      double b[6][12]={};
      for(int i=0;i<rows;++i) {
        Vec a=col(basis[i]);
        for(int j=0;j<rows;++j) b[j][i]=a[j];
        b[i][rows+i]=1;
      }
      for(int j=0;j<rows;++j) {
        int p=j;
        for(int i=j+1;i<rows;++i)
          if(std::abs(b[i][j])>std::abs(b[p][j])) p=i;
        if(std::abs(b[p][j])<1e-12) return false;
        if(p!=j) std::swap(b[p],b[j]);
        const double diag=b[j][j];
        for(int k=0;k<rows*2;++k) b[j][k]/=diag;
        for(int i=0;i<rows;++i) if(i!=j) {
          const double g=b[i][j];
          for(int k=0;k<rows*2;++k) b[i][k]-=g*b[j][k];
        }
      }
      Vec x{},v{};
      for(int i=0;i<rows;++i) {
        for(int j=0;j<rows;++j) {
          x[i]+=b[i][rows+j]*rhs[j];
          v[j]+=cost(basis[i])*b[i][rows+j];
        }
        if(!std::isfinite(x[i]) || x[i]<-1e-9) return false;
        x[i]=std::max(0.,x[i]);
      }
      for(double f:v) if(!std::isfinite(f)) return false;
      int enter=-1;
      double best=-EPS;
      for(int k=n;k<n+(rev?6:4);++k) {
        double g=residual(k,v);
        if(g<best) {best=g;enter=k;}
      }
      for(int k:active) {
        double g=residual(k,v);
        if(g<best) {best=g;enter=k;}
      }
      if(enter<0) {
        for(int k=0;k<n;++k) {
          double g=residual(k,v);
          if(g<best) {best=g;enter=k;}
        }
        if(enter>=0) active.push_back(enter);
      }
      if(enter<0) {
        double sum=0;
        for(int i=0;i<rows;++i)
          if(basis[i]<n) sum+=x[i];
        if(!(sum>0)) return false;
        Vec value{};
        for(int i=0;i<6;++i) {
          const bool used=i<rows && basis[i]<n;
          out[i]=used?basis[i]:-1;
          out[6+i]=used?x[i]/sum:0.;
          if(used) {
            Vec a=col(basis[i]);
            for(int j=0;j<6;++j) value[j]+=a[j]*out[6+i];
          }
        }
        double miss=std::max(0.,-*std::min_element(value.begin()+1,value.begin()+5));
        double err=std::max(0.,(reverse ? value[5] : miss)-cap);
        const double lo=lower(v,cap);
        const double hi=reverse ? miss : value[5];
        for(int j=0;j<6;++j) out[12+j]=v[j];
        out[18]=lo;out[19]=hi;out[20]=err;out[21]=turn+1;out[22]=double(active.size());
        out[23]=1;
        return std::isfinite(lo) && std::isfinite(hi) && err<1e-9 && std::abs(hi-lo)<1e-8;
      }
      const Vec a=col(enter);
      int leave=-1;
      double step=std::numeric_limits<double>::infinity();
      for(int i=0;i<rows;++i) {
        double dy=0;
        for(int j=0;j<rows;++j) dy+=b[i][rows+j]*a[j];
        if(dy<=1e-12) continue;
        double ratio=x[i]/dy;
        if(ratio<step-1e-13 || (leave>=0 && std::abs(step-ratio)<=1e-13 && basis[i]<basis[leave])) {
          leave=i;
          step=ratio;
        }
      }
      if(leave<0 || std::find(basis.begin(),basis.begin()+rows,enter)!=basis.begin()+rows)
        return false;
      basis[leave]=enter;
    }
    return false;
  }
};

py::array_t<double> price(In gaps, In cost, int anchor, In limits, int forward) {
  if(gaps.ndim()!=3 || gaps.shape(2)!=4 || gaps.shape(1)<2 || gaps.shape(1)>1000000 ||
      cost.ndim()!=1 || cost.size()!=gaps.shape(1) || anchor<0 || anchor>=cost.size() ||
      limits.ndim()!=2 || limits.shape(0)!=gaps.shape(0) || forward<0 || forward>limits.shape(1))
    throw std::invalid_argument("Check gap, control and budget dimensions");
  const int m=int(gaps.shape(0)), n=int(gaps.shape(1)), s=int(limits.shape(1));
  const int free_id=int(std::min_element(cost.data(),cost.data()+n)-cost.data());
  if(cost.data()[free_id]!=0) throw std::invalid_argument("Missing zero-read policy");
  auto ans=py::array_t<double>({m,s,WIDTH});
  for(int j=0;j<m;++j) {
    Trial t{gaps.data()+size_t(j)*4*n,cost.data(),n,false,0,{}};
    t.active={free_id,anchor};
    for(int k=0;k<s;++k) {
      double *out=ans.mutable_data()+(j*s+k)*WIDTH;
      const double cap=limits.data()[j*s+k];
      if(!t.solve(anchor,free_id,cap,k>=forward,out)) std::fill(out,out+WIDTH,0.);
    }
  }
  return ans;
}
}  // namespace
PYBIND11_MODULE(_sundew,m) { m.def("price",&price); }
