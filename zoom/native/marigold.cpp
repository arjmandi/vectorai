// Read data-only trees with no recursive calls or serialized executable object.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
namespace {
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid conditional length distribution");
}
Matrix<double> law(Matrix<float> xdata, Matrix<int> roots,
                   Matrix<int> nodes, Matrix<double> thresholds,
                   Matrix<int> counts) {
  const auto x=xdata.unchecked<2>();
  const auto root=roots.unchecked<1>();
  const auto row=nodes.unchecked<2>();
  const auto t=thresholds.unchecked<1>();
  const auto h=counts.unchecked<3>();
  int n=x.shape(0), k=root.shape(0), a=row.shape(0), b=h.shape(0), m=h.shape(2);
  need(k>0 && a>0 && b>0 && m>0 && h.shape(1)==2 && t.shape(0)==a && row.shape(1)==4);
  for(int j=0;j<k;j++) need(root(j)>=0 && root(j)<a);
  for(int j=0;j<a;j++) {
    int leaf=row(j,3);
    if(leaf>=0) need(leaf<b);
    else need(row(j,0)>j && row(j,1)>j && row(j,0)<a && row(j,1)<a &&
              row(j,2)>=0 && row(j,2)<x.shape(1) && std::isfinite(t(j)));
  }
  std::vector<double> p((size_t)b*2*m);
  for(int j=0;j<b;j++) for(int g=0;g<2;g++) {
    double sum=0;
    for(int u=0;u<m;u++) {need(h(j,g,u)>=0); sum+=h(j,g,u);}
    need(sum>0);
    for(int u=0;u<m;u++) p[((size_t)j*2+g)*m+u]=h(j,g,u)/(sum*k);
  }
  Matrix<double> ans({n,2,m});
  double *out=ans.mutable_data();
  std::fill(out,out+(size_t)n*2*m,0.);
  for(int i=0;i<n;i++) {
    for(int j=0;j<k;j++) {
      int id=root(j);
      while(row(id,3)<0) id=row(id, int(x(i,row(id,2))>t(id)));
      const double *source=p.data()+(size_t)row(id,3)*2*m;
      for(int z=0;z<2*m;z++) out[z]+=source[z];
    }
    out+=2*m;
  }
  return ans;
}
} // namespace
PYBIND11_MODULE(_marigold,m) { m.def("law",&law); }
