// Bellman continuation value once the first candidate has been read.
// Inputs pass shape and probability checks in the Python binding.
#include <cstdint>
#include <algorithm>
#include <cmath>

struct Tree {
  int n, bins;
  const double *p, *other, *ratio, *gain;
  double cost;
  int64_t nodes=0;
  bool myopic;

  double one(int i,double a) {
    double sum=0.;
    for(int t=0;t<bins;t++) sum+=other[t]*std::max(0.,p[i]*gain[t]-a);
    return sum;
  }
  bool stop(int i, double a, double mass) {
    for(int j=i;j<n;j++){
      if(one(j,a)>cost*mass) return false;
      mass-=p[j];
    }
    return true;
  }
  double profit(int i,double a,double mass) {
    if(i==n) return 0.;
    ++nodes;
    if(stop(i,a,mass)) return 0.;
    double out=-cost*mass;
    for(int t=0;t<bins;t++){
      double b=std::max(a,p[i]*gain[t]);
      out+=other[t]*((b-a)+profit(i+1,b,mass+p[i]*(ratio[t]-1.)));
    }
    return std::max(out,0.);
  }
  bool buy(int i,double a,double mass) {
    if(i==0) return true;
    if(one(i,a)>cost*mass) return true;
    return !myopic && profit(i,a,mass)>0.;
  }
};

extern "C" void inspect(int m,int n,int bins,const double *p,const int *obs,
    const double *other, const double *ratio,const double *gain,double cost,
    int myopic,int64_t *result) {
  for(int row=0; row<m; ++row,p+=n,obs+=n,result+=3) {
    Tree t{n,bins,p,other,ratio,gain,cost,0,bool(myopic)};
    double z=1.,a=-1.;
    int win=-1, i=0;
    for(;i<n && t.buy(i,a,z);i++){
      int bin=obs[i];
      z+=p[i]*(ratio[bin]-1.);
      if(p[i]*gain[bin]>a) { a=p[i]*gain[bin]; win=i; }
    }
    result[0]=win;
    result[1]=i;
    result[2]=t.nodes;
  }
}
