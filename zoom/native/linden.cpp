// Static passage codes. Empty sites never receive a feature or a gradient.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T>
using Input = py::array_t<T, py::array::c_style>;
using Index = py::array_t<int, py::array::c_style | py::array::forcecast>;

void need(bool valid) {
  if (!valid)
    throw std::invalid_argument("Check original and retained passage coordinates");
}

// At each receiving site keep self, arrivals from left and right, then two masses.
// ids are local to the original document, -1 for a question, marker or padding.
py::array_t<float> messages(Input<float> codes, Index start, Index lengths,
                            Index ids, int policy) {
  need(policy>=0 && policy<=3 && codes.ndim()==2 && ids.ndim()==2);
  const int n=int(ids.shape(0)), m=int(ids.shape(1)), d=int(codes.shape(1));
  need(n>0 && m>0 && m<=512 && d>0 && d<=1024 &&
       start.ndim()==1 && start.size()==n && lengths.ndim()==1 && lengths.size()==n);
  const int width=3*d+2;
  auto y=py::array_t<float>({n,m,width});
  auto *out=y.mutable_data();
  auto a=ids.unchecked<2>();
  auto h=start.unchecked<1>();
  auto count=lengths.unchecked<1>();
  const float *z=codes.data();
  std::fill(out,out+y.size(),0.0f);
  for (int i=0;i<n;++i) {
    const int size=count(i);
    need(size>0 && size<=512 && h(i)>=0 && ssize_t(h(i))+size<=codes.shape(0));
    const float *book=z+ssize_t(h(i))*d;
    auto row=[&](int j){return out+(ssize_t(i)*m+j)*width;};
    int before=-1;
    auto add=[&](int j,int side,int t,float u) {
      if (!u) return;
      float *p=row(j);
      p[3*d+side]+=u;
      float *target=p+(1+side)*d;
      const float *src=book+t*d;
      for (int k=0;k<d;++k) target[k]+=u*src[k];
    };
    for(int j=0;j<m;++j) {
      const int b=a(i,j);
      if (b==-1) continue;
      need(b>=0 && b<size && (before==-1 || a(i,before)<b));
      std::copy_n(book+b*d,d,row(j));
      if (policy!=3) {
        if (before<0) {
          for (int t=0;t<b;++t) add(j,0,t,1);
        } else {
          const int l=a(i,before);
          for(int t=l+1;t<b;++t) {
            float right;
            if (policy==0) right=float(t-l)/(b-l);
            else if (policy==1) right=0.5f;
            else right=float(t-l>b-t);
            add(before,1,t,1.0f-right);
            add(j,0,t,right);
          }
        }
      }
      before=j;
    }
    need(before>=0);
    if (policy!=3) {
      for (int t=a(i,before)+1;t<size;++t) add(before,1,t,1);
      int held=0;
      float total=0;
      for(int j=0;j<m;++j) if(a(i,j)>=0) {
        ++held;
        float *p=row(j);
        for (int side=0;side<2;++side) {
          const float w=p[3*d+side];
          if (w>0) {
            float *target=p+(side+1)*d;
            for(int k=0;k<d;++k) target[k]/=w;
          }
          total+=w;
        }
      }
      need(std::abs(total+held-size)<0.002f);
    }
  }
  return y;
}
}
PYBIND11_MODULE(_linden,m) {
  m.def("messages",&messages,py::arg("codes").noconvert(),py::arg("start"),
        py::arg("lengths"),py::arg("ids"),py::arg("policy"));
}
