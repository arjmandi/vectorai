// Counts of surface words and shapes under two conditional populations.
// Inputs are the unannotated question role, line text, and (during fitting only) a mask.
// The role dictionary is stable in src/two_roles.py.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using U = std::uint32_t;
using Count = py::array_t<U, py::array::c_style>;
using F = py::array_t<float>;
using Lines = std::vector<std::string>;

constexpr int K = 5, M = 1 << 16, P = 10;
constexpr int WIDTH = K * M + 1;
inline U mix(U x){
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
inline bool word(unsigned char b){
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
           (b >= '0' && b <= '9') || b >= 128;
}
inline void tags(const std::string& line, std::vector<U>& out){
    out.clear();
    U last=1, prev=1, firstshape=1, lastshape=1;
    const auto *p=reinterpret_cast<const unsigned char*>(line.data());
    const auto *end=p+line.size();
    while(p<end){
        if(!word(*p)){ ++p;continue; }
        bool upper=*p>='A'&&*p<='Z';
        int capitals=0, digits=0, len=0;
        U h = 2166136261u;
        while(p<end && word(*p)){
            unsigned char c=*p++;
            if(c>='A'&&c<='Z'){ c+=32;++capitals; }
            digits+=c>='0' && c<='9';
            h=(h^c)*16777619u;
            ++len;
        }
        h=mix(h);
        const U shape = digits==len ? (len==4?8:len<=2?7:6) :
            capitals==len ? 5 : upper ? 4 : digits ? 3 : 2;
        const U shortword = digits||upper ? shape : h;
        auto put = [&](U i,U word){out.push_back(1+i*M+(mix(word)&(M-1)));};
        put(0,h);
        put(1,last*17u+h);
        put(2,(prev*17u+last)*17u+h);
        put(3,(firstshape*17u+lastshape)*17u+shortword);
        put(4,shape*193u+last);
        prev=last;last=h;firstshape=lastshape;lastshape=shortword;
    }
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
}
static void check(const Count& table,const std::vector<int>& role,size_t n){
    if(table.ndim()!=3 || table.shape(2)!=2 || table.shape(1)!=WIDTH ||
       table.shape(0)<1 || role.size()!=n) throw std::invalid_argument("Check role tensor");
    for(int r:role) if(r<0 || r>=table.shape(0)) throw std::invalid_argument("Unknown role");
}
static Count empty(int roles){
    if(roles<1 || roles>64) throw std::invalid_argument("Check number of roles");
    Count a({roles,WIDTH,2});
    std::fill_n(a.mutable_data(),a.size(),U(0));
    return a;
}
static void add(Count a, const Lines& lines, const std::vector<int>& role, const std::vector<int>& support){
    check(a,role,lines.size());
    if(support.size()!=lines.size()) throw std::invalid_argument("Check label count");
    for(int v:support) if(v!=0 && v!=1) throw std::invalid_argument("Invalid label");
    auto w=a.mutable_unchecked<3>();
    std::vector<U> ids;
    for(size_t i=0;i<lines.size();++i){
        tags(lines[i],ids);
        const int r=role[i], t=support[i];
        ++w(r,0,t);
        for(U j:ids) ++w(r,j,t);
    }
}
static F score(Count a, const Lines& lines, const std::vector<int>& role){
    check(a,role,lines.size());
    auto w=a.unchecked<3>();
    F out({int(lines.size()),K*P});
    std::fill_n(out.mutable_data(),out.size(),0.f);
    auto v=out.mutable_unchecked<2>();
    std::vector<U> ids;
    for(size_t i=0;i<lines.size();++i){
        tags(lines[i],ids);
        int r=role[i];
        const double pos=w(r,0,1)+1., neg=w(r,0,0)+1.;
        for(U j:ids){
            int k=P*((j-1)/M);
            const double n=w(r,j,0), y=w(r,j,1);
            ++v(i,k);
            if(y+n==0.)continue;
            ++v(i,k+1);
            const double norm=(y+n)/(pos+neg);
            const float odds=float(std::log((y+1.+norm*pos*.05)/(n+1.+norm*neg*.05)*neg/pos));
            const float lift=float(odds*(y+n)/(20.+y+n));
            v(i,k+2)+=lift;
            v(i,k+3)+=std::abs(lift);
            if(lift>v(i,k+4)){
                v(i,k+4)=lift;
                v(i,k+5)=float(y);
            }
            if(lift<v(i,k+6)){
                v(i,k+6)=lift;
                v(i,k+7)=float(n);
            }
            if(y+n>=5.)v(i,k+8)=std::max(v(i,k+8),odds);
            if(y+n>=200.)v(i,k+9)=std::max(v(i,k+9),odds);
        }
    }
    return out;
}
}
PYBIND11_MODULE(_two_vocabulary,m){
    m.def("empty",&empty);
    m.def("add",&add,py::arg("table").noconvert(),py::arg("lines"),py::arg("role"),py::arg("support"));
    m.def("score",&score,py::arg("table").noconvert(),py::arg("lines"),py::arg("role"));
}
