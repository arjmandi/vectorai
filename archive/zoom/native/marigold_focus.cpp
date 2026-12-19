// Sweep the union of physical positions once per fitted word law. Each display
// may consume only an interval that lies inside a single one of its pieces.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
#include <utility>
namespace py = pybind11;
namespace {
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
constexpr int M = 9;
constexpr double tol=1.e-11;
struct Best {
  double z=-1.;
  int i=0, j=0;
  inline void add(double score,int a,int b) {
    if(score>z+tol || (std::abs(score-z)<=tol &&
       (b-a>j-i || (b-a==j-i && a<i)))) {
      z=score;i=a;j=b;
    }
  }
};
struct Vote {
  Best best[M];
  inline void raise(const Vote& u){
    for(int k=0;k<M;k++) if(u.best[k].j) best[k].add(u.best[k].z,u.best[k].i,u.best[k].j);
  }
  inline void select(const double *x,const double *y, int a,int b,bool whole) {
    // columns fixed, conditional mean, seven observations and full law.
    best[0].add(x[2],a,b);
    best[1].add((x[2]+y[2])*.5,a,b);
    best[2].add(y[2],a,b);
    best[3].add(x[3],a,b);
    best[4].add((x[3]+y[3])*.5,a,b);
    best[5].add(y[3],a,b);
    best[6].add((x[0]+y[0])*.5,a,b);
    best[7].add((x[1]+y[1])*.5,a,b);
    if(whole)best[8].add((x[2]+y[2])*.5,a,b);
  }
};
void need(bool x) {
  if(!x)throw std::invalid_argument("Illegal focus geometry");
}
py::tuple search(int n, Matrix<int> pieces, Matrix<int> positions, Matrix<int> ptr,
                 Matrix<int> items, Matrix<int> ranks, Matrix<double> utility) {
  auto s=pieces.unchecked<2>();
  auto p=positions.unchecked<2>();
  auto c=ptr.unchecked<1>();
  auto y=items.unchecked<2>();
  auto r=ranks.unchecked<1>();
  auto w=utility.unchecked<4>();
  int m=p.shape(0), h=r.shape(0), stride=w.shape(2);
  need(n>0 && n<=10000 && w.shape(0)==h && w.shape(1)==2 && stride>=1 && w.shape(3)==4);
  need(s.shape(1)==3 && p.shape(1)==3 && y.shape(1)==2 && c.shape(0)==m+1 && c(0)==0 && c(m)==y.shape(0));
  for(int j=0;j<m;j++) need(c(j)<=c(j+1) && p(j,0)>=0 && p(j,0)<1000000000 &&
      (j==0 || p(j,0)>p(j-1,0)));
  for(int j=0;j<y.shape(0);j++) need((y(j,0)==-1 || (y(j,0)>=0 && y(j,0)<h && r(y(j,0))==1)) &&
                                  (y(j,1)==0 || y(j,1)==1));
  std::vector<std::vector<std::pair<int,int>>> list(m);
  for(int j=0;j<s.shape(0);j++){
    int id=s(j,0),a=s(j,1),b=s(j,2);
    need(id>=0 && id<n && a>=0 && a<b && b<=m && p(b-1,0)-p(a,0)==b-a-1 && b-a<=224);
    for(int k=a;k<b;k++) if(p(k,1))list[k].emplace_back(std::min(k+48,b),id);
  }
  std::vector<Vote> out(n);
  std::vector<int> seen(h),used,active,extra;
  const double *weights=utility.data();
  long long tried=0;
  for(int i=0;i<m;i++) {
    auto& o=list[i];
    if(o.empty())continue;
    std::sort(o.begin(),o.end());
    int last=o.back().first;
    size_t cursor=0;
    used.clear();active.clear();extra.clear();
    int fresh=0, length=0;
    Vote prefix;
    for(int j=i;j<last;j++){
      for(int q=c(j);q<c(j+1);q++){
        int id=y(q,0),novel=y(q,1);
        length++; fresh+=novel;
        if(id>=0){
          int previous=seen[id]++;
          if(!previous)used.push_back(id);
          if(previous<3 && id+previous<h && r(id+previous)==previous+1) {
            active.push_back(id+previous);
            if(novel)extra.push_back(id+previous);
          }
        }
      }
      need(length<stride && fresh<stride);
      if(p(j,2)){
        double raw[4]={},new_words[4]={};
        for(int x:active){
          auto address=weights+((size_t)x*2*stride+length)*4;
          for(int k=0;k<4;k++)raw[k]+=address[k];
        }
        for(int x:extra){
          auto address=weights+(((size_t)x*2+1)*stride+fresh)*4;
          for(int k=0;k<4;k++)new_words[k]+=address[k];
        }
        prefix.select(raw,new_words,p(i,0),p(j,0)+1,p(i,1)==2 && p(j,2)==2);
        ++tried;
      }
      while(cursor<o.size() && o[cursor].first==j+1) {
        out[o[cursor].second].raise(prefix);
        ++cursor;
      }
    }
    need(cursor==o.size());
    for(int t:used)seen[t]=0;
  }
  Matrix<int> limits({n,M,2});
  Matrix<double> scores({n,M});
  auto v=limits.mutable_unchecked<3>();
  auto a=scores.mutable_unchecked<2>();
  for(int j=0;j<n;j++)for(int k=0;k<M;k++){
    const auto& t=out[j].best[k];
    v(j,k,0)=t.i;v(j,k,1)=t.j;
    a(j,k)=t.j?t.z:0.;
  }
  return py::make_tuple(limits,scores,tried);
}
} // namespace
PYBIND11_MODULE(_marigold_focus,m) { m.def("search",&search); }
