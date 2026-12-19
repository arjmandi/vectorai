// Geometric response in 256-position blocks. Table layout is checked by Python.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace py=pybind11;
namespace {
using U=uint64_t;
using I=int64_t;
using W=__uint128_t;
using Table=py::array_t<U,py::array::c_style>;
constexpr W one=W(1)<<96;
constexpr int block=256;
void check(bool good){if(!good) throw std::invalid_argument("Check block geometry or power table");}
inline W mul(W x,W y){
    const W a=x>>64, b=U(x), c=y>>64, d=U(y);
    return ((a*c)<<32)+((a*d+b*c+((b*d)>>64))>>32);
}
inline U term(I j){
    U z=U(j)+UINT64_C(0x9e3779b97f4a7c15);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    z^=z>>31;
    return (z>>24)&65535;
}
struct Weights {
    U w[block];
    W power[block+1];
    explicit Weights(Table a){
        check(a.ndim()==2 && a.shape(0)==block+1 && a.shape(1)==2);
        const U* p=a.data();
        for(int i=0;i<=block;++i){
            power[i]=(W(p[2*i])<<64)+p[2*i+1];
            if(i<block) w[i]=U(power[i]>>33);
            check(i?power[i]<power[i-1]:power[i]==one);
        }
        check(power[block]<=one-(W(1)<<82));
    }
};
struct Moments {
    W direct=0,reverse=0,coeff=one;
    I visited=0;
    template<bool reflected> void arm(const Weights &t,I start,I stride,I count) {
        for(I b=(count+block-1)/block;b-->0;){
            const I first=b*block;
            const int size=int(std::min(I(block),count-first));
            W x=0,y=0;
            for(int k=0;k<size;k++){
                const U v=term(start+stride*(first+k));
                x+=W(v)*t.w[k];
                if constexpr(reflected) y+=W(v)*t.w[size-1-k];
            }
            direct=(x<<18)+mul(direct,t.power[block]);
            if constexpr(reflected) {
                reverse+=mul(y<<18,coeff);
                coeff=mul(coeff,t.power[size]);
            }
            visited+=size;
        }
    }
    void arm(const Weights &t,I start,I stride,I count,bool reflect) {
        if(reflect) arm<true>(t,start,stride,count);
        else arm<false>(t,start,stride,count);
    }
    void both(const Weights &t,I j,I left,I right) {
        const I count=std::min(left,right);
        for(I b=(count+block-1)/block;b-->0;){
            const I first=b*block+1;
            const int size=int(std::min(I(block),count+1-first));
            W x=0;
            for(int k=0;k<size;k++){
                const I d=first+k;
                x+=W(term(j-d)+term(j+d))*t.w[k];
            }
            direct=(x<<18)+mul(direct,t.power[block]);
            visited+=2*size;
        }
        direct=(W(term(j))<<81)+mul(direct,t.power[1]);
        visited++;
        // This special case pairs matching distances. The extra endpoint, if
        // present, receives a supplied downward power from the caller.
    }
    py::tuple values() const {
        return py::make_tuple(U(direct>>64),U(direct),U(reverse>>64),U(reverse));
    }
};
py::tuple window(I n,I j,I a,I b,Table factors,bool left,bool right,bool pair,U high,U low){
    check(n>=1 && n<=(I(1)<<60) && 0<=a && a<=j && j<=b && b<n &&
        b-a<(I(1)<<29));
    W edge=(W(high)<<64)+low;
    check(edge<=one);
    const Weights t(factors);
    Moments l,r;
    {
        py::gil_scoped_release release;
        if(pair){
            check(!left && !right && std::abs((j-a)-(b-j))<=1);
            l.both(t,j,j-a,b-j);
            if(j-a!=b-j){
                l.direct+=(edge*term(j-a>b-j?a:b))>>15;
                l.visited++;
            }
        } else {
            l.arm(t,j,-1,j+1-a,left);
            r.arm(t,j+1,1,b-j,right);
        }
        check(l.visited+r.visited==b-a+1 && l.direct<(W(1)<<120) && r.direct<(W(1)<<120));
    }
    return py::make_tuple(l.values(),r.values(),l.visited+r.visited);
}
}
PYBIND11_MODULE(_strata_block,m){
    m.def("window",&window);
}
