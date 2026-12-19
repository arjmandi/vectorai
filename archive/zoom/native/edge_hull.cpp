// An exact rational field for the small implication components in EDGES-PLAN.
// Inputs are probabilities times 2^20. Returned rates use 2520 times that scale.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
constexpr int N=10, Q=1<<20;
constexpr int64_t D=2520;
using Vec=py::array_t<int32_t, py::array::c_style>;
using Tick=py::array_t<int64_t, py::array::c_style>;

struct Set { int m,k; };
struct System {
    int n;
    std::vector<Set> masks;
    explicit System(const Vec& links) {
        if(links.ndim()!=2 || links.shape(0)!=links.shape(1) ||
           links.shape(0)<1 || links.shape(0)>N)
            throw std::invalid_argument("Expected square implication matrix through ten nodes");
        n=int(links.shape(0));
        const int* a=links.data();
        for(int j=0;j<n*n;j++) if(a[j]<0 || a[j]>1)
            throw std::invalid_argument("Expected zero or one");
        for(int m=0;m<(1<<n);m++){
            bool ok=true;
            int k=0;
            for(int i=0;i<n;i++) if(m&(1<<i)){
                k++;
                for(int j=0;j<n;j++)
                    if(a[n*i+j] && !(m&(1<<j))) ok=false;
            }
            if(ok) masks.push_back({m,k});
        }
    }

    void check(const Vec& weights) const {
        if(weights.ndim()!=2 || weights.shape(1)!=n)
            throw std::invalid_argument("Incorrect component width");
        auto a=weights.data();
        for(py::ssize_t i=0;i<weights.size();i++) if(a[i]<0 || a[i]>Q)
            throw std::invalid_argument("Quantized weights out of range");
    }

    Tick project(const Vec& weights) const {
        check(weights);
        Tick out({weights.shape(0),weights.shape(1)});
        int64_t* z=out.mutable_data();
        const int* a=weights.data();
        auto rows=weights.shape(0);
        py::gil_scoped_release release;
        for(py::ssize_t r=0;r<rows;r++,z+=n,a+=n){
            std::array<int,N+1> val,mask,stack;
            val.fill(-1);
            // The score of a subset is at most 10*2^20 in input units.
            int sum[1<<N];
            sum[0]=0;
            for(unsigned m=1;m<(1u<<n);m++)
                sum[m]=sum[m&(m-1)]+a[__builtin_ctz(m)];
            for(auto s:masks)
                if(sum[s.m]>val[s.k]) {val[s.k]=sum[s.m];mask[s.k]=s.m;}
            int d=0;
            for(int k=0;k<=n;k++) if(val[k]>=0){
                while(d>=2){
                    int i=stack[d-2],j=stack[d-1];
                    if((val[j]-val[i])*(k-j)>(val[k]-val[j])*(j-i)) break;
                    d--;
                }
                stack[d++]=k;
            }
            for(int h=1;h<d;h++){
                int i=stack[h-1],j=stack[h];
                if((mask[i]&mask[j])!=mask[i])
                    throw std::logic_error("Exposed sets must be nested");
                int64_t slope=(D/(j-i))*(val[j]-val[i]);
                for(unsigned bits=mask[j]^mask[i];bits;bits&=bits-1)
                    z[__builtin_ctz(bits)]=slope;
            }
        }
        return out;
    }

    // One exhaustive optimizer which has no knowledge of the global hull.
    Vec one(const Vec& weights, int64_t price) const {
        check(weights);
        if(price<0 || price>D*Q) throw std::invalid_argument("Expected a price in [0,1]");
        Vec states({weights.shape(0),weights.shape(1)});
        int* y=states.mutable_data();
        const int* a=weights.data();
        auto rows=weights.shape(0);
        py::gil_scoped_release release;
        for(py::ssize_t r=0;r<rows;r++,y+=n,a+=n){
            int64_t value=0;
            int best=0;
            for(auto s:masks){
                int64_t u=0;
                for(int i=0;i<n;i++) if(s.m&(1<<i)) u+=a[i]*D-price;
                if(u>value) {value=u;best=s.m;}
                else if(u==value) best&=s.m;
            }
            for(int i=0;i<n;i++) y[i]=(best>>i)&1;
        }
        return states;
    }
};
}
PYBIND11_MODULE(_edge_hull,m){
    py::class_<System>(m,"System")
        .def(py::init<const Vec&>(),py::arg("matrix").noconvert())
        .def("project",&System::project,py::arg("weights").noconvert())
        .def("direct",&System::one,py::arg("weights").noconvert(),py::arg("price"));
}
