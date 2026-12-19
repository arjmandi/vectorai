// Linear features. Fixed-order double accumulation over decoded signed fixed point values.
// Keep all alternatives in one pass without materializing dense double design matrices.
#include <cstdint>
#include <array>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py=pybind11;

namespace {
constexpr int N=20;
template <class T>
using In=py::array_t<T,py::array::c_style | py::array::forcecast>;

void need(bool x) {
  if (!x) throw std::invalid_argument("Invalid linear design matrix");
}
py::array_t<double> score(In<std::int8_t> x, In<double> prior,In<double> beta) {
  need(x.ndim()==3 && x.shape(1)==2 && x.shape(2)==N && x.shape(0)<100000000);
  int n=x.shape(0);
  need(prior.ndim()==2 && prior.shape(0)==n && prior.shape(1)==2 &&
       beta.ndim()==1 && beta.shape(0)==N);
  auto y=py::array_t<double>({n,2});
  const double *b=beta.data(),*a=prior.data();
  const auto *t=x.data();
  auto *out=y.mutable_data();
  {
    py::gil_scoped_release release;
    for (int i=0;i<2*n;++i) {
      double z=0.;
      for (int j=0;j<N;++j) z+=t[N*i+j]*b[j];
      out[i]=a[i]+z/127.;
    }
  }
  return y;
}

py::array_t<double> backward(In<std::int8_t> x,In<double> w) {
  need(x.ndim()==3 && x.shape(1)==2 && x.shape(2)==N && x.shape(0)<100000000);
  int n=x.shape(0);
  need(w.ndim()==2 && w.shape(0)==n && w.shape(1)==2);
  const auto *t=x.data();
  const double *p=w.data();
  auto y=py::array_t<double>(N);
  auto *out=y.mutable_data();
  {
    py::gil_scoped_release release;
    std::array<double,N> sums{};
    for (int i=0;i<2*n;++i)
      for (int j=0;j<N;++j) sums[j]+=t[N*i+j]*p[i];
    for (int j=0;j<N;++j) out[j]=sums[j]/127.;
  }
  return y;
}
}
PYBIND11_MODULE(_lupine_model,m) {
  m.def("score",&score);
  m.def("backward",&backward);
}
