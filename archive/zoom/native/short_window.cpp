// Endpoint sums for the best 64/96/128 token crop, including ten-token shoulders.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace py = pybind11;
namespace {
using Scores = py::array_t<double, py::array::c_style | py::array::forcecast>;

int start(const Scores& scores, int width) {
    if (scores.ndim()!=2 || scores.shape(1)<2 || scores.shape(0)<1 ||
        scores.shape(0)>16384 || width<std::min<int>(30,scores.shape(0)))
        throw std::invalid_argument("Check responses or crop width");
    auto z=scores.unchecked<2>();
    int n=scores.shape(0);
    if(width>=n) return 0;
    double m1=z(0,0),m2=z(0,1);
    for(int i=0;i<n;++i) {
        if(!std::isfinite(z(i,0)) || !std::isfinite(z(i,1)))
            throw std::invalid_argument("Nonfinite response");
        m1=std::max(m1,z(i,0)); m2=std::max(m2,z(i,1));
    }
    std::vector<double> a(n),b(n),A(n+1),B(n+1);
    for(int i=0;i<n;++i) {
        a[i]=std::exp((z(i,0)-m1)/1.7);
        b[i]=std::exp((z(i,1)-m2)/1.7);
    }
    for(int i=0;i<n;++i) {
        double left=0, right=0;
        for(int j=std::max(0,i-29);j<=i;++j) left+=a[j];
        for(int j=i;j<std::min(n,i+30);++j) right+=b[j];
        A[i+1]=A[i]+a[i]*right;
        B[i+1]=B[i]+b[i]*left;
    }
    if(A[n]<1e-160 || B[n]<1e-160) return -1;
    auto mass=[&](int first,int last){
        return std::clamp(B[last]/B[n]-A[first]/A[n],0.0,1.0);
    };
    double best=-1, next=-1;
    int pos=0;
    for(int i=0;i<=n-width;++i) {
        double value=mass(i,i+width);
        if(width>=50) value+=mass(i+10,i+width-10);
        if(value>best) {next=best;best=value;pos=i;}
        else next=std::max(next,value);
    }
    // Return to reference arithmetic around numerically indistinguishable maxima.
    return best-next>1e-11 ? pos : -1;
}
}
PYBIND11_MODULE(_short_window,m) {m.def("start",&start);}
