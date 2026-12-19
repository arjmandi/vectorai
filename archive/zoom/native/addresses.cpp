// Streaming exact span search and reusable pointer confidence.
// The cache never stores any reference answers.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using F=py::array_t<float,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
constexpr float neg=-std::numeric_limits<float>::infinity();

struct Best{
    float first=neg,second=neg;
    int a=0,b=0,j=0;
    template<int K>
    inline void improve(const float* x,int n,int upto,int rank,int offset){
        for(int p=0;p<n;++p){
            float start=x[K*p];
            int hi=std::min(n,p+upto);
            for(int q=p;q<hi;++q){
                float value=start+x[K*q+1];
                if(value>first){
                    second=first;first=value;
                    a=offset+p;b=offset+q+1;j=rank;
                }else if(value>second)second=value;
            }
        }
    }
};

inline double soft(double x){return std::max(x,0.)+std::log1p(std::exp(-std::abs(x)));}
D anchors(const F& logit,const I& widths,int span){
    if(logit.ndim()!=3 || logit.shape(1)<1 || logit.shape(2)!=3 || widths.ndim()!=1 ||
       widths.size()!=logit.shape(0) || span<1 || span>4096)
        throw std::invalid_argument("Check token logits");
    int n=int(widths.size()),m=int(logit.shape(1));
    D result({n,6});
    auto z=result.mutable_unchecked<2>();
    auto lengths=widths.unchecked<1>();
    for(int k=0;k<n;++k){
        int size=lengths(k);
        if(size<1 || size>m)throw std::invalid_argument("Invalid pointer width");
        const float* p=logit.data()+size_t(k)*m*3;
        std::array<double,3> top{neg,neg,neg},tot{};
        for(int i=0;i<3*size;i+=3){
            for(int d=0;d<3;++d){
                if(!std::isfinite(p[i+d]))throw std::invalid_argument("Invalid logit");
                top[d]=std::max(top[d],double(p[i+d]));
            }
        }
        for(int i=0;i<3*size;i+=3){
            for(int d=0;d<3;++d)tot[d]+=std::exp(double(p[i+d])-top[d]);
        }
        for(int d=0;d<3;++d)top[d]+=std::log(tot[d]);
        Best b; b.improve<3>(p,size,span,0,0);
        z(k,0)=b.a;z(k,1)=b.b;z(k,2)=(top[0]+top[1]+top[2])/3.;
        z(k,3)=double(b.first)-(soft(top[0])+soft(top[1]));
        z(k,4)=b.first-std::max(b.second,-100.f);
        z(k,5)=double(p[3*((b.a+b.b-1)/2)+2])-soft(top[2]);
    }
    return result;
}

F decode(const F& values,const I& regions,int span){
    // Each row is a segment (sequence, begin, end, rank, source_offset).
    if(values.ndim()!=3 || values.shape(1)<1 || values.shape(2)!=2 ||
       regions.ndim()!=2 || regions.shape(1)!=5 || span<1 || span>4096)
        throw std::invalid_argument("Invalid reader regions");
    const int n=int(values.shape(0)),m=int(values.shape(1));
    F result({n,6});
    auto z=result.mutable_unchecked<2>();
    auto r=regions.unchecked<2>();
    int pos=0;
    for(int k=0;k<n;++k){
        const float *x=values.data()+size_t(k)*m*2;
        int previous=0;
        Best best;
        while(pos<regions.shape(0) && r(pos,0)==k){
            int a=r(pos,1),b=r(pos,2),j=r(pos,3),off=r(pos,4);
            if(a<=previous || a>=b || b>m || j<0 || off<0 || off>1000000000)
                throw std::invalid_argument("Invalid or overlapping segments");
            for(int i=a*2;i<b*2;++i){
                if(!std::isfinite(x[i]))throw std::invalid_argument("Invalid reader score");
            }
            best.improve<2>(x+size_t(a)*2,b-a,span,j,off);
            previous=b;++pos;
        }
        if(!previous || !std::isfinite(x[0]+x[1]))throw std::invalid_argument("Missing reader scores");
        z(k,0)=float(best.j);z(k,1)=float(best.a);z(k,2)=float(best.b);
        z(k,3)=best.first;z(k,4)=x[0]+x[1];
        z(k,5)=best.first-std::max(best.second,-1000.f);
    }
    if(pos!=regions.shape(0))throw std::invalid_argument("Extra segments");
    return result;
}
} // namespace
PYBIND11_MODULE(_addresses,m){
    m.def("anchors",&anchors);
    m.def("decode",&decode);
}
