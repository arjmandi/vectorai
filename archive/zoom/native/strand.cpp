// Reflected homogeneous path. Enclose two-sided geometric sums by unsigned integer operations.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
using U=uint64_t;
using I=int64_t;
using Wide=__uint128_t;
template<typename T> using A=py::array_t<T,py::array::c_style>;
void require(bool ok){if(!ok) throw std::invalid_argument("Check homogeneous path input");}

struct Base {
    U floor,ceil,tail;
    explicit Base(int mode){
        require(mode==2 || mode==3);
        floor=mode==2?UINT64_C(18437739073209630723):UINT64_C(18446726481531895806);
        ceil=floor+1;
        const Wide gap=(Wide(1)<<64)-ceil;
        tail=U(((Wide(1)<<107)+gap-1)/gap);
    }
};
inline U shifted(I j){
    U z=U(j)+UINT64_C(0x9e3779b97f4a7c15);
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    z^=z>>31;
    return ((z>>24)&65535)<<26;
}
inline I reflect(I j,I n){
    if(j<0 || j>=n){
        j%=2*n;
        if(j<0) j+=2*n;
        if(j>=n) j=2*n-1-j;
    }
    return j;
}
struct Bracket {
    U a,b;
    explicit Bracket(const Base &x):a(0),b(x.tail){}
    inline void push(U node,const Base &x){
        const Wide lo=Wide(a)*x.floor, hi=Wide(b)*x.ceil;
        a=node+U(lo>>64);
        b=node+U(hi>>64)+U(U(hi)!=0);
    }
};
A<U> evaluate(I n,int mode,A<I> ids,I radius){
    const Base x(mode);
    require(n>0 && n<=I(1)<<60 && radius>=0 && radius<=(I(1)<<29) && ids.ndim()==1 && ids.size()>0);
    A<U> out(std::vector<py::ssize_t>{ids.size(),2});
    const I *idx=ids.data();
    U *val=out.mutable_data();
    const I count=ids.size();
    {
        py::gil_scoped_release release;
        for(I k=0;k<count;k++){
            const I j=idx[k];
            require(j>=0 && j<n);
            Bracket y(x);
            if(j>=radius && j+radius<n){
                for(I i=radius;i>0;--i) y.push(shifted(j-i)+shifted(j+i),x);
            } else if(n>=radius){
                for(I i=radius;i>0;--i){
                    const I a=j-i,b=j+i;
                    y.push(shifted(a<0?-1-a:a)+shifted(b>=n?2*n-1-b:b),x);
                }
            } else {
                for(I i=radius;i>0;--i)
                    y.push(shifted(reflect(j-i,n))+shifted(reflect(j+i,n)),x);
            }
            y.push(shifted(j),x);
            require(y.a<=y.b && y.b<=x.tail);
            *val++=y.a; *val++=y.b;
        }
    }
    return out;
}
py::tuple base(int mode){
    Base x(mode);
    return py::make_tuple(x.floor,x.ceil,x.tail);
}
}
PYBIND11_MODULE(_strand,m) {
    m.def("base",&base);
    m.def("evaluate",&evaluate);
}
