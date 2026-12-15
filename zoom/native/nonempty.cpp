// Forward and tangent passes for binary chain potentials given at least one mark.
// Store log first-hit weights. No subtraction of nearly equal partition functions.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace py=pybind11;
namespace {
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;
using A=Buf<double>; using I=Buf<int64_t>;
inline double sp(double x) {return std::max(x,0.)+std::log1p(std::exp(-std::abs(x)));}
inline double sigma(double x) {
    if(x>=0.)return 1./(1.+std::exp(-x));
    double u=std::exp(x);
    return u/(1.+u);
}
template<bool tangent>
py::tuple sweep(A u,A j,I cuts,A du,A dj) {
    auto x=u.unchecked<1>(),k=j.unchecked<1>();
    auto v=du.unchecked<1>(),l=dj.unchecked<1>();
    auto ix=cuts.unchecked<1>();
    if(x.shape(0)<1||x.shape(0)>8000000 || x.shape(0)!=k.shape(0) ||
        (tangent&&(v.shape(0)!=x.shape(0)||l.shape(0)!=x.shape(0))) ||
        ix.shape(0)<2||ix.shape(0)>x.shape(0)+1||ix(0)!=0||
        ix(ix.shape(0)-1)!=x.shape(0))
        throw std::invalid_argument("Check unary scores, incoming edges and chain boundaries");
    int n=int(x.shape(0)),m=int(ix.shape(0)-1);
    for(int r=0;r<m;++r) if(ix(r)>=ix(r+1)) throw std::invalid_argument("Empty chain");
    // Rows: conditioned singleton and pair, ordinary singleton and pair, p,q,
    // first-hit distribution, local logit. Tangent follows in the second block.
    int rows=tangent?16:8, cols=tangent?6:3;
    A out({rows,n}),weights({cols,m});
    auto a=out.mutable_unchecked<2>(),z=weights.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        for(int r=0;r<m;++r){
            const int start=int(ix(r)),stop=int(ix(r+1));
            double R=0.,dR=0.;
            for(int i=stop-1;i>=start;--i){
                if(!(std::abs(x(i))<=1.e6&&std::abs(k(i))<=1.e6)||
                   (tangent&&!(std::abs(v(i))<=1.e6&&std::abs(l(i))<=1.e6)))
                    throw std::invalid_argument("Nonfinite or unsafe potential");
                double t=x(i)+R;
                double b=i==start?0.:k(i);
                double p=sigma(t),q=sigma(t+b);
                a(4,i)=p;a(5,i)=q;a(7,i)=t;
                if constexpr(tangent){
                    double dt=v(i)+dR,db=i==start?0.:l(i);
                    a(12,i)=p*(1.-p)*dt;
                    a(13,i)=q*(1.-q)*(dt+db);
                    a(15,i)=dt;
                    dR=(q-p)*dt+q*db;
                }
                R=sp(t+b)-sp(t);
            }
            double log_all=0.,d_all=0.,peak=-std::numeric_limits<double>::infinity();
            for(int i=start;i<stop;++i){
                double t=a(7,i);
                a(6,i)=-sp(-t)-log_all;
                peak=std::max(peak,a(6,i));
                if constexpr(tangent) {
                    a(14,i)=(1.-a(4,i))*a(15,i)-d_all;
                    d_all+=a(4,i)*a(15,i);
                }
                log_all+=sp(t);
            }
            double mass=0.,slope=0.;
            for(int i=start;i<stop;++i){
                double f=std::exp(a(6,i)-peak);
                a(6,i)=f;
                mass+=f;
                if constexpr(tangent)slope+=f*a(14,i);
            }
            double log_hit=std::min(0.,peak+std::log(mass));
            double hit=std::exp(log_hit),d_hit=slope/mass;
            z(0,r)=log_all+log_hit; z(1,r)=log_all; z(2,r)=log_hit;
            if constexpr(tangent){
                z(3,r)=d_all+d_hit;z(4,r)=d_all;z(5,r)=d_hit;
            }
            double before=0.,occ=0.,d_before=0.,d_occ=0.;
            for(int i=start;i<stop;++i){
                double w=a(6,i)/mass;
                a(6,i)=w;
                double p=a(4,i),q=a(5,i);
                double next=w+p*before+(q-p)*occ;
                a(0,i)=next; a(1,i)=q*occ;
                a(2,i)=hit*next; a(3,i)=hit*a(1,i);
                if constexpr(tangent){
                    double dw=w*(a(14,i)-d_hit);
                    double dp=a(12,i),dq=a(13,i);
                    a(8,i)=dw+dp*before+p*d_before+(dq-dp)*occ+(q-p)*d_occ;
                    a(9,i)=dq*occ+q*d_occ;
                    a(10,i)=hit*(a(8,i)+a(0,i)*d_hit);
                    a(11,i)=hit*(a(9,i)+a(1,i)*d_hit);
                    a(14,i)=dw;
                    d_before+=dw;
                    d_occ=a(8,i);
                }
                before+=w;
                occ=next;
            }
        }
    }
    return py::make_tuple(out,weights);
}
}
PYBIND11_MODULE(_nonempty,m) {
    m.def("law",[](A a,A b,I c){return sweep<false>(a,b,c,a,b);});
    m.def("flow",&sweep<true>);
}
