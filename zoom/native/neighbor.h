// Finite query prices and immutable, checked inputs to two independent readers.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace nn {
namespace py = pybind11;
template<class T> using Array = py::array_t<T,py::array::c_style>;
using F = Array<float>;
using B = Array<uint8_t>;
using D = Array<double>;
using I = Array<int32_t>;
constexpr int R=32, MaxWidth=300, MaxMenu=234;
constexpr int Infinity=1000000000;
constexpr int M[3]={22,58,234}, K[3]={3,8,32};
constexpr int Live=0, Band=1, Rank=2;

inline void check(bool valid) {
    if(!valid) throw std::invalid_argument("Check neighbor record, finite values or addresses");
}
inline bool ahead(double x,int i,double y,int j) {
    return x>y || (x==y && i<j);
}
inline int price(float x, float center) {
    double y=(double(x)-double(center))*65536;
    check(std::isfinite(y) && y<Infinity);
    return y<=0 ? 0 : int(std::ceil(y));
}
inline int count(int k,int twice) {
    return (twice*k+1)/2;
}

struct Plan {
    int mode,u,r,t,first;
    Plan(const int *x):mode(x[0]),u(x[1]),r(x[2]),t(x[3]) {
        check(mode>=0 && mode<=2 && t>=0 && t<Infinity);
        check((u==0 && r==8) || ((u==3 || u==4 || u==6) && r>=2 && r<=5));
        first=int(int64_t(t)*r/8);
    }
};

struct Record {
    int groups,types,width;
    std::vector<int> end,slot;
    std::vector<uint8_t> code;
    std::vector<float> amplitude,shift;

    Record(I p,I ids,int vocab,B bits,F scale,F offset) {
        check(p.ndim()==1 && p.size()>=2 && p.size()<=65536 &&
              ids.ndim()==1 && ids.size()>0 && ids.size()<=8388608 &&
              vocab>=1 && vocab<=65535 && bits.ndim()==2 && bits.shape(0)==ids.size() &&
              bits.shape(1)>=1 && bits.shape(1)<=12 &&
              scale.ndim()==1 && scale.size()==ids.size() &&
              offset.ndim()==1 && offset.size()==ids.size());
        groups=p.size()-1;
        types=vocab;
        width=bits.shape(1);
        end.assign(p.data(),p.data()+p.size());
        slot.assign(ids.data(),ids.data()+ids.size());
        check(end.front()==0 && end.back()==ids.size());
        for(int i=0;i<groups;++i) {
            check(end[i+1]>=end[i] && end[i+1]<=ids.size() && end[i+1]-end[i]<=MaxWidth);
        }
        for(int v:slot) check(v>=0 && v<types);
        code.assign(bits.data(),bits.data()+bits.size());
        amplitude.assign(scale.data(),scale.data()+scale.size());
        shift.assign(offset.data(),offset.data()+offset.size());
        for(float x:amplitude) check(std::isfinite(x) && x>=0 && x<=256);
        for(float x:shift) check(std::isfinite(x) && std::abs(x)<=128);
    }
    size_t size() const {
        return sizeof(int)*(end.size()+slot.size())+code.size()+
               sizeof(float)*(amplitude.size()+shift.size());
    }
};

struct Inputs {
    // All buffers below must remain live for the duration of a call.
    const Record& data;
    const float *center,*slope,*marker,*table;
    const double *bias;
    Inputs(const Record& d,const F& c,const F& a,const F& z,const D& b,const F& t): data(d) {
        check(c.ndim()==2 && c.shape(0)==d.types && c.shape(1)==R &&
              a.ndim()==1 && a.size()==R &&
              (z.size()==0 || (z.ndim()==2 && z.shape(0)==d.groups && z.shape(1)==R)) &&
              b.ndim()==1 && b.size()==d.groups &&
              t.ndim()==3 && t.shape(0)==d.width && t.shape(1)==256 && t.shape(2)==R);
        center=c.data();
        slope=a.data();
        marker=z.size() ? z.data() : nullptr;
        bias=b.data();
        table=t.data();
    }
    float start(int g,int j) const {
        if(!marker) return 0.f;
        float z=marker[g*R+j];
        check(std::isfinite(z));
        return std::max(0.f,z);
    }
    float cheap(int e,int j) const {
        float c=center[data.slot[e]*R+j];
        check(std::isfinite(c));
        return c;
    }
    float detail(int e,int j,float c) const {
        float sum=0;
        const uint8_t* v=data.code.data()+e*data.width;
        for(int i=0;i<data.width;++i) sum+=table[(256*i+v[i])*R+j];
        float z=c+(data.amplitude[e]*sum+data.shift[e]*slope[j]);
        check(std::isfinite(z));
        return z;
    }
};
}
