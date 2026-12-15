// Compile peak-only article answers into exact (sentence, start, end) addresses.
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Code = std::uint64_t;
using Index = Array<int>;

Array<Code> peaks(const Array<float>& scores, const Index& line, const Index& left,
                  const Index& right, const Index& requested, int width) {
    if(scores.ndim()!=4 || scores.shape(3)!=2 || scores.shape(2)<=0 ||
       scores.shape(2)>65535 || scores.shape(1)>1000000 ||
       line.ndim()!=2 || left.ndim()!=2 || right.ndim()!=2 ||
       requested.ndim()!=2 || width<1 || width>1000000)
        throw std::invalid_argument("Check writer axes");
    for(int i=0;i<2;++i){
        if(scores.shape(i)!=line.shape(i) || left.shape(i)!=line.shape(i) ||
           right.shape(i)!=line.shape(i))
            throw std::invalid_argument("Inconsistent sequence lengths");
    }
    const auto n=scores.shape(0);
    const int steps=static_cast<int>(scores.shape(1));
    const auto roles=scores.shape(2);
    if(requested.shape(0)!=n || requested.shape(1)>roles)
        throw std::invalid_argument("Inconsistent role list");
    const auto q=requested.shape(1) ? requested.shape(1) : roles;
    Array<Code> result({n,q});
    auto data=scores.unchecked<4>();
    auto s=line.unchecked<2>(), start=left.unchecked<2>(), end=right.unchecked<2>();
    auto which=requested.unchecked<2>();
    auto out=result.mutable_unchecked<2>();
    std::vector<int> pending(steps);
    for(py::ssize_t a=0;a<n;++a) {
        int prev=-1;
        bool active=false;
        for(int i=0;i<steps;++i) {
            const int j=s(a,i);
            if(j==-1) { active=false; continue; }
            if(j<0 || j>=65535 || j<prev || (!active && j==prev) ||
               start(a,i)<0 || end(a,i)<=start(a,i) || end(a,i)>=(1<<24) ||
               (active && j==prev && start(a,i)<start(a,i-1)))
                throw std::invalid_argument("Check source coordinates");
            active=true;
            prev=j;
        }
        for(py::ssize_t h=0;h<q;++h) {
            const auto r=requested.shape(1) ? which(a,h) : h;
            if(r<0 || r>=roles) throw std::invalid_argument("Check role id");
            int first=-1,last=-1,lo=0,hi=0;
            double best=-std::numeric_limits<double>::infinity();
            for(int i=0;i<steps;++i) {
                if(s(a,i)==-1) continue;
                if(i==0 || s(a,i-1)!=s(a,i)) lo=hi=0;
                const auto x=data(a,i,r,0), y=data(a,i,r,1);
                if(!std::isfinite(x) || !std::isfinite(y))
                    throw std::invalid_argument("Nonfinite phrase score");
                while(lo<hi && pending[lo]<=i-width) ++lo;
                while(lo<hi && data(a,pending[hi-1],r,0)<x) --hi;
                pending[hi++]=i;
                const int p=pending[lo];
                const double value=static_cast<double>(data(a,p,r,0))+static_cast<double>(y);
                if(value>best || (value==best && p<first)) {
                    first=p;
                    last=i;
                    best=value;
                }
            }
            out(a,h)= first<0 ? 0 :
                (Code(s(a,first)+1)<<48) | (Code(start(a,first))<<24) | Code(end(a,last));
        }
    }
    return result;
}
}
PYBIND11_MODULE(_fact_write,m){m.def("peaks",&peaks);}
