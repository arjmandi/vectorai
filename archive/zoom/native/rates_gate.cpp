// Cheap direct competitors. Store just the price of first admission, or
// also the first span and the next price. Only re-solve uncertain rows.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using A = py::array_t<T, py::array::c_style>;
using I=int32_t;
constexpr double INF=std::numeric_limits<double>::infinity();

int rows(const A<float>& data,const A<I>& ptr) {
    if(data.ndim()!=2||data.shape(1)!=2||ptr.ndim()!=1||
       ptr.size()<1||ptr.size()>250000000||data.shape(0)>250000000||
       ptr.data()[0]!=0||ptr.data()[ptr.size()-1]!=data.shape(0))
        throw std::invalid_argument("Check inputs");
    for(int r=1;r<ptr.size();++r) if(ptr.data()[r]<ptr.data()[r-1])
        throw std::invalid_argument("Offsets must increase");
    return static_cast<int>(ptr.size()-1);
}

inline double upward(double a,double b) {
    if(std::abs(a)<std::abs(b)) std::swap(a,b);
    double s=a+b;
    return (b-(s-a)>0.) ? std::nextafter(s, INF) : s;
}

// Best new pair in one gap. With inside=true the first event is a closing.
double gap(const float* x,I low,I high) {
    double start=-INF,best=-INF;
    for(I i=low;i<high;i+=2) {
        start=std::max(start,double(x[i]));
        best=std::max(best,upward(start,double(x[i+1])));
    }
    return best;
}

A<double> prepare(const A<float>& data,const A<I>& ptr,bool two) {
    int m=rows(data,ptr);
    auto* p=ptr.data();
    auto* v=data.data();
    int width=two?4:1;
    A<double> out({m,width});
    auto* f=out.mutable_data();
    {
        py::gil_scoped_release release;
        for(int r=0;r<m;++r) {
            I lo=p[r],hi=p[r+1],at=-1,x=-1,y=-1;
            double start=-INF,best=-INF,tail=0.;
            for(I i=lo;i<hi;++i) {
                double a=v[2*i],b=v[2*i+1];
                if(!std::isfinite(a)||!std::isfinite(b))
                    throw std::invalid_argument("Non-finite score");
                if(a>start) {start=a;at=i;}
                double front=start,back=b;
                if(std::abs(front)<std::abs(back)) std::swap(front,back);
                double prize=front+back,error=back-(prize-front);
                if(prize>best || (prize==best && error>tail)) {
                    best=prize;tail=error;x=at;y=i;
                }
            }
            f[0]=tail>0. ? std::nextafter(best,INF) : best;
            if(two) {
                f[1]=-INF; f[2]=x; f[3]=y;
                if(x>=0) f[1]=std::max({gap(v,2*lo,2*x),
                    gap(v,2*x+1,2*y+1),gap(v,2*y+2,2*hi)});
            }
            f+=width;
        }
    }
    return out;
}

py::tuple read_rates(const A<float>& data,const A<I>& ptr,const A<double>& limits,double price) {
    int m=rows(data,ptr);
    if(limits.ndim()!=2||limits.shape(0)!=m||
       (limits.shape(1)!=1&&limits.shape(1)!=4)||!std::isfinite(price))
        throw std::invalid_argument("Bad gate or price");
    auto* p=ptr.data();
    auto* v=data.data();
    auto* h=limits.data();
    auto stride=limits.shape(1);
    A<I> counts(m+1);
    auto* d=counts.mutable_data();
    d[0]=0;
    std::vector<I> active,prev;
    active.reserve(m);
    int reconsidered=0;
    {
        py::gil_scoped_release release;
        for(int r=0;r<m;++r,h+=stride) {
            I lo=p[r],hi=p[r+1],at=-1;
            if (h[0]<=price) {d[r+1]=d[r];continue;}
            if(stride==4 && h[1]<=price) {
                if(!(lo<=h[2] && h[2]<=h[3] && h[3]<hi &&
                     h[2]==std::floor(h[2]) && h[3]==std::floor(h[3])))
                    throw std::invalid_argument("Wrong direct coordinates");
                active.push_back(2*static_cast<int>(h[2]));
                active.push_back(2*static_cast<int>(h[3])+1);
            } else {
                ++reconsidered;
                double best=0.,open=-INF;
                prev.resize(hi-lo);
                for(I i=lo;i<hi;++i) {
                    double w=best+v[2*i]-price;
                    if(w>open) {open=w;at=i;}
                    prev[i-lo]=-1;
                    if(open+v[2*i+1]>best) {best=open+v[2*i+1];prev[i-lo]=at;}
                }
                if(!std::isfinite(best)) throw std::overflow_error("Objective overflow");
                for(I i=hi-1;i>=lo;) {
                    I a=prev[i-lo];
                    if(a<0) {--i; continue;}
                    active.push_back(2*i+1);
                    active.push_back(2*a);
                    i=a-1;
                }
                std::reverse(active.begin()+d[r],active.end());
            }
            d[r+1]=static_cast<I>(active.size());
        }
    }
    A<I> result(active.size());
    std::copy(active.begin(),active.end(),result.mutable_data());
    return py::make_tuple(counts,result,reconsidered);
}
} // namespace

PYBIND11_MODULE(_rates_gate,m) {
    auto x=py::arg("data").noconvert(),p=py::arg("ptr").noconvert();
    m.def("prepare",&prepare,x,p,py::arg("two"));
    m.def("read",&read_rates,x,p,py::arg("limits").noconvert(),py::arg("price"));
}
