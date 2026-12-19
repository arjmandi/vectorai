// A single current quote decision for an alternating stream.
// The preferred open and closed prefixes agree except at one pending event.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using A = py::array_t<T,py::array::c_style>;
using I = int32_t;
using F = A<float>;
using D = A<double>;
using P = A<I>;
constexpr double inf = std::numeric_limits<double>::infinity();

void require(bool b) {
    if(!b) throw std::invalid_argument("Check quotation inputs");
}

int check(const F& x, const P& p) {
    require(x.ndim()==2 && x.shape(1)==2 && x.shape(0)<=250000000);
    require(p.ndim()==1 && p.size()>=1 && p.size()<=250000000);
    int m=p.size()-1;
    auto q=p.data();
    require(q[0]==0 && q[m]==x.shape(0));
    for(I i=0;i<m;++i) require(q[i]<=q[i+1]);
    // Test the exponent bits so comparison timing need not depend on NaNs.
    uint32_t bad=0;
    for(py::ssize_t i=0;i<x.size();++i) {
        uint32_t bits;
        std::memcpy(&bits,x.data()+i,sizeof bits);
        bad|=uint32_t((bits & 0x7f800000u)==0x7f800000u);
    }
    require(!bad);
    return m;
}

double residual(double a,double b,double s) {
    if(std::abs(a)<std::abs(b)) std::swap(a,b);
    return b-(s-a);
}

double ceiling(double a,double b) {
    double s=a+b;
    return residual(a,b,s)>0. ? std::nextafter(s,inf) : s;
}

inline bool accept(double a,double b,double p) {
    double s=a+b;
    return s==p ? residual(a,b,s)>0. : s>p;
}

// A pending final opening is never returned. Every other emitted address
// became permanent before its successor was processed.
template<bool shortened>
int fill_row(const float* x,I n,double p,const I* labels,I* out) {
    if(!n) return 0;
    int a=0, count=0;
    float w=x[0];
    for(int j=1;j<n;++j) {
        float z=x[j];
        if((a^j)&1) {
            if(accept(w,z,p)) {
                out[count++]=shortened ? labels[a] : a;
                a=j; w=z;
            }
        } else if(z>w) {a=j;w=z;}
    }
    if(a&1) out[count++]=shortened ? labels[a] : a;
    return count;
}

struct Reply {
    int used=0, cap;
    P count;
    std::unique_ptr<I[]> idx;
    explicit Reply(int m,int n):cap(std::min(m*2+2,n+2)),count(m+1),idx(new I[cap]) {
        count.mutable_data()[0]=0;
    }
    void ensure(int k) {
        if(used+k<=cap) return;
        cap=std::max(used+k,cap+(cap>>1));
        std::unique_ptr<I[]> next(new I[cap]);
        std::copy_n(idx.get(),used,next.get());
        idx.swap(next);
    }
    py::tuple finish(int slow) {
        P exact(used);
        if(used) std::copy_n(idx.get(),used,exact.mutable_data());
        return py::make_tuple(count,exact,slow);
    }
};

struct Fees {
    const double* v;
    int step;
    Fees(const D& a,int m,double floor=-inf):v(a.data()) {
        require(a.ndim()==1 && (a.size()==1 || a.size()==m));
        step=a.size()!=1;
        for(int i=0;i<a.size();++i)
            require(std::isfinite(v[i]) && v[i]>=floor);
    }
    double get(int r) const {return v[step*r];}
};

py::tuple online(const F& x,const P& p,const D& a) {
    int rows=check(x,p);
    Fees fees(a,rows);
    Reply y(rows,x.size());
    auto q=p.data();
    auto c=y.count.mutable_data();
    for(int r=0;r<rows;++r) {
        const int base=2*q[r], n=2*q[r+1]-base;
        y.ensure(n);
        auto d=y.idx.get()+y.used;
        int k=fill_row<false>(x.data()+base,n,fees.get(r),nullptr,d);
        for(int j=0;j<k;++j) d[j]+=base;
        y.used+=k;
        c[r+1]=y.used;
    }
    return y.finish(rows);
}

struct Head {
    double first=-inf,second=-inf;
    int u=-1,v=-1;
    int lo=0,hi=0;
    void enter(double value,int i,int j) {
        if(value>first) {
            second=first; first=value;
            u=i; v=j;
        } else second=std::max(value,second);
    }
};

// The gap beginning at an odd event permits a closing and then an opening.
double gap(const float* x,int lo,int hi) {
    double start=-inf,best=-inf;
    for(int j=lo;j<hi;j+=2) {
        start=std::max(start,double(x[j]));
        best=std::max(best,ceiling(start,x[j+1]));
    }
    return best;
}

Head first_two(const float* x,int n) {
    Head h;
    int idx=-1;
    double best=-inf,rem=0.,start=-inf;
    for(int j=0;j<n;j+=2) {
        if(x[j]>start) {start=x[j];idx=j;}
        double b=x[j+1],s=start+b,e=residual(start,b,s);
        if(s>best || (s==best && e>rem)) {
            best=s;rem=e;h.u=idx;h.v=j+1;
        }
    }
    h.first=rem>0. ? std::nextafter(best,inf) : best;
    if(n>2)
        h.second=std::max({gap(x,0,h.u),gap(x,h.u+1,h.v),gap(x,h.v+1,n)});
    return h;
}

Head compile(const float* x,int n,int* work,double* t) {
    Head h;
    int depth=0;
    auto settle=[&]() {
        depth-=2;
        int u=work[depth], v=work[depth+1];
        t[u]=t[v]=ceiling(x[u],x[v]);
        h.enter(t[u],u,v);
    };
    for(int j=0;j<n;++j) {
        while(depth>=2 && x[work[depth-2]]<x[j]) settle();
        work[depth++]=j;
    }
    while(depth) settle();
    return h;
}

struct Index {
    double floor;
    bool short_list;
    bool field;
    int max_events=0;
    std::vector<Head> head;
    std::vector<I> label;
    std::vector<float> original;
    std::vector<double> levels;

    Index(const F& x,const P& p,bool use_field,double min_price):
        floor(min_price),short_list(floor!=-inf),field(use_field) {
        require(std::isfinite(floor) || floor==-inf);
        int m=check(x,p);
        head.resize(m);
        const auto q=p.data();
        int cap=0;
        for(int r=0;r<m;++r) cap=std::max(cap,2*(q[r+1]-q[r]));
        std::vector<int> active(short_list?cap:0), work(use_field?cap:0);
        std::vector<float> kept(short_list?cap:0);
        if(!short_list) {
            if(field) levels.reserve(x.size());
            else original.reserve(x.size());
        }
        for(int r=0;r<m;++r) {
            const int base=2*q[r];
            int n=2*q[r+1]-base;
            const float* v=x.data()+base;
            if(short_list) {
                n=fill_row<false>(v,n,floor,nullptr,active.data());
                for(int j=0;j<n;++j) kept[j]=v[active[j]];
                v=kept.data();
            }
            max_events+=n;
            auto& h=head[r];
            if(!n) continue;
            if(n==2) h.enter(ceiling(v[0],v[1]),0,1);
            else {
                int lo=field ? int(levels.size()) : int(original.size());
                if(field) {
                    levels.resize(lo+n);
                    h=compile(v,n,work.data(),levels.data()+lo);
                } else {
                    h=first_two(v,n);
                    original.insert(original.end(),v,v+n);
                }
                h.lo=lo; h.hi=lo+n;
                if(short_list)
                    for(int j=0;j<n;++j) label.push_back(base+active[j]);
                else {
                    // Dense rows are contiguous but omitted singleton rows
                    // can change the origin. Store one additive offset per row.
                    label.push_back(base);
                }
            }
            h.u=base+(short_list?active[h.u]:h.u);
            h.v=base+(short_list?active[h.v]:h.v);
        }
        if(!short_list) {
            // Convert the compact list of origins to one per row.
            std::vector<I> offset(m);
            int i=0;
            for(int r=0;r<m;++r) if(head[r].hi) offset[r]=label[i++];
            require(i==int(label.size()));
            label.swap(offset);
        }
    }
    int64_t bytes(bool allocated) const {
        return (allocated?head.capacity():head.size())*sizeof(Head)
             + (allocated?label.capacity():label.size())*sizeof(I)
             + (allocated?levels.capacity():levels.size())*sizeof(double)
             + (allocated?original.capacity():original.size())*sizeof(float);
    }

    template<bool cut,bool rates>
    int answer(int r,double price,I* out) const {
        const Head& h=head[r];
        int n=h.hi-h.lo,k=0;
        if(rates) {
            auto a=levels.data()+h.lo;
            for(int j=0;j<n;++j) {
                out[k]=cut ? label[h.lo+j] : label[r]+j;
                k+=a[j]>price;
            }
        } else {
            k=fill_row<cut>(original.data()+h.lo,n,price,
                            cut?label.data()+h.lo:nullptr,out);
            if(!cut) for(int j=0;j<k;++j) out[j]+=label[r];
        }
        return k;
    }

    template<bool cut,bool rates>
    py::tuple run(const Fees& fees) const {
        int m=head.size(), slow=0;
        Reply y(m,max_events);
        auto c=y.count.mutable_data();
        for(int r=0;r<m;++r) {
            const Head& h=head[r];
            double p=fees.get(r);
            if(p<h.second) {
                ++slow;
                y.ensure(h.hi-h.lo);
                y.used+=answer<cut,rates>(r,p,y.idx.get()+y.used);
            } else {
                y.ensure(2);
                y.idx[y.used]=h.u;
                y.idx[y.used+1]=h.v;
                y.used+=2*int(p<h.first);
            }
            c[r+1]=y.used;
        }
        return y.finish(slow);
    }
    py::tuple read(const D& a) const {
        Fees fees(a,head.size(),floor);
        if(short_list) return field ? run<true,true>(fees) : run<true,false>(fees);
        return field ? run<false,true>(fees) : run<false,false>(fees);
    }
};
}

PYBIND11_MODULE(_latch,m) {
    auto x=py::arg("x").noconvert(), p=py::arg("ptr").noconvert(), a=py::arg("fees").noconvert();
    m.def("online",&online,x,p,a);
    py::class_<Index>(m,"Index",py::module_local())
        .def(py::init<const F&,const P&,bool,double>(),x,p,py::arg("field"),py::arg("floor"))
        .def("bytes",&Index::bytes)
        .def("read",&Index::read,a);
}
