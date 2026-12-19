// Forward and adjoint of two diagonal relaxations along the sentence stream.
// Lag zero is the exact flow. Positive lag interpolates two raw inputs.
#include <pybind11/numpy.h>
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace py=pybind11;
namespace {
using Tensor=py::array_t<float,py::array::c_style>;
struct Shape {
    int b,n,h;
    Shape(const Tensor& x,const Tensor& g,int lag){
        if(lag<0 || lag>1000000 || x.ndim()!=3 || g.ndim()!=3 ||
           x.shape(2)%2 || x.size()>1000000000)
            throw std::invalid_argument("Check field shape or lag");
        for(int i=0;i<3;i++)
            if(x.shape(i)<=0 || x.shape(i)!=g.shape(i))
                throw std::invalid_argument("Inconsistent axes");
        b=(int)x.shape(0);
        n=(int)x.shape(1);
        h=(int)x.shape(2)/2;
    }
    Tensor like() const { return Tensor({b,n,2*h}); }
};

Tensor solve(const Tensor& x,const Tensor& g,int lag) {
    Shape a(x,g,lag);
    Tensor y=a.like();
    const float* X=x.data(), *G=g.data();
    float* Y=y.mutable_data();
    const int d=2*a.h, stride=std::max(lag,1);
    const float* source=lag?X:Y;
    std::vector<float> zero(a.h,0);
    py::gil_scoped_release release;
    for(int s=0;s<a.b;s++)
        for(int k=0;k<2;k++){
            const int dir=k?-1:1;
            for(int step=0;step<a.n;step++){
                int pos=k?a.n-1-step:step;
                int off=(s*a.n+pos)*d+k*a.h;
                const float* prev=step>=stride ? source+off-dir*d*stride : zero.data();
                for(int j=0;j<a.h;j++){
                    int i=off+j;
                    Y[i]=G[i]*prev[j]+(1-G[i])*X[i];
                }
            }
        }
    return y;
}

py::tuple adjoint(const Tensor& x,const Tensor& g,const Tensor& y,
                  const Tensor& dy,int lag) {
    Shape a(x,g,lag);
    Shape b(y,dy,lag);
    if(a.b!=b.b || a.h!=b.h || a.n!=b.n)
        throw std::invalid_argument("Inconsistent backward axes");
    Tensor dx=a.like(), dg=a.like();
    const float *X=x.data(), *G=g.data(), *Y=y.data(), *V=dy.data();
    float *U=dx.mutable_data(), *T=dg.mutable_data();
    const int d=2*a.h, stride=std::max(lag,1);
    const float* source=lag?X:Y;
    std::vector<float> zero(a.h,0),tmp(a.h,0);
    {
        py::gil_scoped_release release;
        if(lag) std::fill(U,U+dx.size(),0);
        for(int s=0;s<a.b;s++)
            for(int k=0;k<2;k++){
                const int dir=k?-1:1;
                std::fill(tmp.begin(),tmp.end(),0);
                for(int step=a.n-1;step>=0;step--){
                    int pos=k?a.n-1-step:step;
                    int off=(s*a.n+pos)*d+k*a.h;
                    int shift=step>=stride?off-dir*d*stride:0;
                    const float* prev=step>=stride ? source+shift : zero.data();
                    if(!lag){
                        for(int j=0;j<a.h;j++){
                            int i=off+j;
                            float delta=tmp[j]+V[i];
                            T[i]=(prev[j]-X[i])*delta;
                            U[i]=(1-G[i])*delta;
                            tmp[j]=G[i]*delta;
                        }
                    } else {
                        for(int j=0;j<a.h;j++){
                            int i=off+j;
                            T[i]=(prev[j]-X[i])*V[i];
                            U[i]+=(1-G[i])*V[i];
                        }
                        if(step>=stride)
                            for(int j=0;j<a.h;j++) U[shift+j]+=G[off+j]*V[off+j];
                    }
                }
            }
    }
    return py::make_tuple(dx,dg);
}
}

PYBIND11_MODULE(_flow_scan,m) {
    m.def("solve",&solve);
    m.def("adjoint",&adjoint);
}
