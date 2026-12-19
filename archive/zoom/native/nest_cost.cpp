// Forward and backward dynamic programming for one common arrival time.
// The three prices are the words above already mandatory source spans.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
namespace {
template<class T> using Vec=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=double;
using Counts=std::array<int,3>;
struct Option{
    Counts c;
    int start;
    int displacement;
    D value;
};

struct Lattice{
    Counts b;
    int u,v,n;
    explicit Lattice(Counts x):b(x){
        if(x[0]<0 || x[1]<0 || x[2]<0 || x[0]>1000000||x[1]>1000000||x[2]>1000000 ||
           (int64_t(x[0])+1)*(x[1]+1)*(x[2]+1)>1000000)
            throw std::invalid_argument("Check capacity product");
        v=x[2]+1;
        u=(x[1]+1)*v;
        n=(x[0]+1)*u;
    }
    int offset(Counts c) const {return c[0]*u+c[1]*v+c[2];}
    template<bool credit>
    D advance(const Option& o, const D* old, D* next, const D* prefix) const{
        const int right=n-1-o.displacement;
        const int count=b[2]-o.c[2]+1;
        D best=-std::numeric_limits<D>::infinity();
        for(int i=0;i<=b[0]-o.c[0];++i){
            for(int j=0;j<=b[1]-o.c[1];++j){
                const int start=i*u+j*v, end=start+count;
                for(int pos=start;pos<end;++pos){
                    const D gain=old[pos]+o.value;
                    D& dst=next[pos+o.displacement];
                    dst=std::max(dst,gain);
                    if constexpr (credit) best=std::max(best,gain+prefix[right-pos]);
                }
            }
        }
        return best;
    }
};

py::tuple run(Vec<D> values,Vec<int> costs,Vec<bool> ok,Counts budget) {
    auto x=values.unchecked<2>();
    auto c=costs.unchecked<3>();
    auto a=ok.unchecked<2>();
    Lattice box(budget);
    const int size=box.n;
    if(x.shape(0)!=4 || x.shape(1)<1 || x.shape(1)>100000 || c.shape(0)!=4 ||
       c.shape(1)!=x.shape(1) || c.shape(2)!=3 || a.shape(0)!=4 || a.shape(1)!=x.shape(1) ||
       (x.shape(1)+1)*int64_t(size)>36000000)
        throw std::invalid_argument("Check arrival table size");
    const int n=x.shape(1);
    Vec<D> out({4,n});
    Vec<int> winner(n);
    auto marginal=out.mutable_unchecked<2>();
    auto choose=winner.mutable_unchecked<1>();
    D optimum;
    constexpr D never=-std::numeric_limits<D>::infinity();
    {
        py::gil_scoped_release release;
        std::vector<std::vector<Option>> arrivals(n);
        for(int i=0;i<n;++i){
            bool empty=false;
            for(int r=3;r>=0;--r){
                marginal(r,i)=never;
                if(!a(r,i)) continue;
                Counts y={c(r,i,0),c(r,i,1),c(r,i,2)};
                if(y[0]<0||y[1]<0||y[2]<0 || !std::isfinite(x(r,i)) || std::abs(x(r,i))>1.e100)
                    throw std::invalid_argument("Check fee or value");
                if(y[0]>budget[0]||y[1]>budget[1]||y[2]>budget[2]) continue;
                int fee=box.offset(y);
                empty=empty||fee==0;
                arrivals[i].push_back({y,r,fee,x(r,i)});
            }
            if(!empty) throw std::invalid_argument("A zero residual cost option is required");
        }
        std::vector<D> table((n+1)*size,never);
        std::fill_n(table.data(),size,0.);
        for(int i=0;i<n;++i){
            D* here=table.data()+i*size;
            for(const auto& option:arrivals[i])
                box.advance<false>(option,here,here+size,nullptr);
        }
        Counts left=budget;
        optimum=table.back();
        std::vector<D> suffix(size,0.),step(size);
        for(int i=n-1;i>=0;--i){
            const D* prev=table.data()+i*size;
            D best=never;
            Option selected{};
            std::fill(step.begin(),step.end(),never);
            for(const auto& o:arrivals[i]){
                marginal(o.start,i)=box.advance<true>(o,suffix.data(),step.data(),prev);
                if(o.c[0]<=left[0] && o.c[1]<=left[1] && o.c[2]<=left[2]){
                    D z=prev[box.offset(left)-o.displacement]+o.value;
                    if(z>best){best=z;selected=o;}
                }
            }
            if(!std::isfinite(best)) throw std::runtime_error("Invalid traceback");
            choose(i)=selected.start;
            for(int k=0;k<3;++k) left[k]-=selected.c[k];
            suffix.swap(step);
        }
    }
    return py::make_tuple(optimum,winner,out);
}
}
PYBIND11_MODULE(_nest_cost,m){m.def("run",&run);}
