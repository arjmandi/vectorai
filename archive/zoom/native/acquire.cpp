// Joint endpoint evaluation for a fixed adoption mask. A missing disclosure
// can either retain its lexical score or be excluded. Pad short lists by -1.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <queue>
#include <vector>
#include <cstdint>
#include <stdexcept>
namespace py = pybind11;
using Vec = py::array_t<int64_t, py::array::c_style>;
using Mask = py::array_t<bool,py::array::c_style>;
using Key = std::pair<int64_t,int64_t>;
using Heap = std::priority_queue<Key,std::vector<Key>,std::greater<Key>>;
static inline void add(Heap& heap, Key value) {
    if (heap.size()<32) heap.push(value);
    else if (heap.top()<value) {
        heap.pop();
        heap.push(value);
    }
}
static Vec order(Vec base, Vec hidden, Vec cost, Mask allow) {
    if(base.ndim()!=2 || hidden.ndim()!=2 || cost.ndim()!=1 || allow.ndim()!=2 ||
       base.shape(0)!=hidden.shape(0) || base.shape(1)!=hidden.shape(1) ||
       base.shape(0)!=allow.shape(0) || base.shape(1)!=allow.shape(1) ||
       base.shape(1)!=cost.shape(0)) throw std::invalid_argument("Check inputs");
    int64_t n=base.shape(0),m=base.shape(1);
    auto a=base.data(), b=hidden.data(), w=cost.data();
    auto r=allow.data();
    Vec out({int64_t(4),n,int64_t(32)});
    auto z=out.mutable_data();
    std::fill(z,z+out.size(),-1);
    for(int64_t i=0;i<n;++i){
        Heap boards[4];
        for(int64_t j=0;j<m;++j) {
            int64_t pos=i*m+j;
            bool paid=r[pos];
            int64_t s=paid ? b[pos]:a[pos];
            if (s<-2147483647LL || s>2147483647LL || w[j]<0 || w[j]>2147483647LL)
                throw std::invalid_argument("Intercept or price outside domain");
            add(boards[0],{s,-j});
            add(boards[1],{s-w[j],-j});
            if(paid){
                add(boards[2],{s,-j});
                add(boards[3],{s-w[j],-j});
            }
        }
        for(int t=0;t<4;++t){
            auto& h=boards[t];
            while(!h.empty()){
                z[(t*n+i)*32+h.size()-1]=-h.top().second;
                h.pop();
            }
        }
    }
    return out;
}
PYBIND11_MODULE(_acquire,m){m.def("order",&order);}
