// Geometric sums at scale 2^96. Visit each address once in the chosen interval.
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>

namespace py=pybind11;
namespace {
using U=uint64_t;
using I=int64_t;
using W=__uint128_t;
constexpr W one=W(1)<<96;
void check(bool good){if(!good) throw std::invalid_argument("Check selected window and decay");}
inline W mul(W x,W y){
    // x < 2^119 and y <= 2^96. No 128-bit intermediate overflows.
    const W a=x>>64, b=U(x), c=y>>64, d=U(y);
    const W middle=a*d+b*c+((b*d)>>64);
    return ((a*c)<<32)+(middle>>32);
}
inline W term(I j){
    U z=U(j)+UINT64_C(0x9e3779b97f4a7c15);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    z^=z>>31;
    return (z>>24)&65535;
}
struct Moments {
    W direct=0,reverse=0,w=one;
    template<bool reflected> inline void push(W x,W r){
        direct=(x<<81)+mul(direct,r);
        if constexpr(reflected){
            reverse+=(w*x)>>15;
            w=mul(w,r);
        }
    }
    void range(I start,I count,I step,W r,bool mirror){
        if(mirror){
            for(I i=0;i<count;++i) push<true>(term(start+i*step),r);
        } else {
            for(I i=0;i<count;++i) push<false>(term(start+i*step),r);
        }
        check(direct<(W(1)<<119) && reverse<(W(1)<<119));
    }
    py::tuple values() const {
        return py::make_tuple(U(direct>>64),U(direct),U(reverse>>64),U(reverse));
    }
};
W decay(U hi,U lo){
    W r=(W(hi)<<64)+lo;
    check(r>0 && r<=one-(W(1)<<75));
    return r;
}
py::tuple window(I n,I j,I first,I last,U hi,U lo,bool left,bool right){
    check(n>=1 && n<=(I(1)<<60) && 0<=first && first<=j && j<=last && last<n &&
        last-first<(I(1)<<29));
    W r=decay(hi,lo);
    Moments a,b;
    {
        py::gil_scoped_release release;
        a.range(first,j+1-first,1,r,left);
        b.range(last,last-j,-1,r,right);
    }
    return py::make_tuple(a.values(),b.values());
}
py::tuple multiply(U a,U b,U c,U d){
    W x=(W(a)<<64)+b, y=(W(c)<<64)+d;
    check(x<(W(1)<<119) && y<=one);
    W z=mul(x,y);
    return py::make_tuple(U(z>>64),U(z));
}
}
PYBIND11_MODULE(_strata,m){
    m.def("window",&window);
    m.def("multiply",&multiply);
}
