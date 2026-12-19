// Sparse interpolation and uniform resolution limits for the original
// nonlinear book reader. See BOOK-ROOTS-GRIDS.md for the rounding contract.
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

namespace py = pybind11;
template<class T>
using buf = py::array_t<T, py::array::c_style | py::array::forcecast>;
static constexpr double inf = std::numeric_limits<double>::infinity();
static constexpr double guard = 1e-10;
static inline double up(double x) { return std::nextafter(x, inf); }
static inline double down(double x) { return std::nextafter(x, -inf); }

static void valid(buf<float>& a, int cols, int r) {
    if (a.ndim()!=2 || a.shape(0)<1 || a.shape(1)!=cols ||
        r<0 || r==1 || r>65537)
        throw std::invalid_argument("Check field size and resolution");
    for (auto k=0; k<a.size(); k++)
        if (!(std::abs(a.data()[k])<=4.0))
            throw std::invalid_argument("Outside coefficient bound");
}

// Return the unclipped Euler map, i.e. x plus velocity. Interpolation
// preserves x, so this also interpolates the underlying velocity.
static inline double poly(const float* c,double x) {
    double acc=x+double(c[0])+double(c[1])*x;
    double prev=1,cur=x;
    for (int j=2;j<=8;j++) {
        const double t=2*x*cur-prev;
        prev=cur;
        cur=t;
        acc+=t*double(c[j]);
    }
    return acc;
}

static inline double equation(const float* b,double x) {
    double v=0;
    for (int j=0;j<4;j++)
        v+=double(j==0 ? 0.70f : 0.10f)*std::tanh(double(b[j])+.45*x);
    return v;
}

template<double (*f)(const float*,double)>
static inline double solve(const float* c,int r) {
    double z=0;
    for (int step=0;step<16;step++) {
        if (r==0) z=f(c,z);
        else {
            const double last=r-1;
            const double pos=std::clamp((z+1)*last*.5,0.,last);
            const int j=std::min(int(pos),r-2);
            const double part=pos-j;
            const double left=2.*j/last-1.;
            const double right=2.*(j+1)/last-1.;
            z=(1-part)*f(c,left)+part*f(c,right);
        }
        z=std::clamp(z,-1.,1.);
    }
    return z;
}

py::array_t<double> sample(buf<float> a, int r, bool known) {
    valid(a,known?4:9,r);
    py::array_t<double> out(a.shape(0));
    auto p=out.mutable_data();
    for (auto i=0;i<a.shape(0);i++)
        p[i]=known ? solve<equation>(a.data()+4*i,r) : solve<poly>(a.data()+9*i,r);
    return out;
}

struct Limit {
    double z,L,M,S;
    explicit Limit(const float* a) {
        z=solve<poly>(a,0);
        L=up(std::abs(1.+double(a[1])));
        M=0;
        for (int j=2;j<=8;j++) {
            double v=std::abs(double(a[j]));
            L=up(L+up(v*(j*j)));
            M=up(M+up(v*(j*j*(j*j-1)/3)));
        }
        S=1;
        for(int i=1;i<16;i++) S=up(1.+up(S*L));
    }
    double radius(int r,double allowance) const {
        const double step=r-1;
        const double mesh=(r==0 ? 0. : up(M/(2.*step*step)));
        return up(S*up(mesh+up(allowance+guard)));
    }
};

py::array_t<double> limits(buf<float> a) {
    valid(a,9,0);
    py::array_t<double> out({a.shape(0),py::ssize_t(4)});
    auto q=out.mutable_unchecked<2>();
    for(auto i=0;i<a.shape(0);i++) {
        const Limit e(a.data()+9*i);
        q(i,0)=e.z;
        q(i,1)=e.L;
        q(i,2)=e.M;
        q(i,3)=e.S;
    }
    return out;
}

struct Top {
    std::array<double,4> values{-inf,-inf,-inf,-inf};
    void add(double s) {
        if(s<=values[3])return;
        int j=3;
        while(j>0 && s>values[j-1]) {values[j]=values[j-1];j--;}
        values[j]=s;
    }
};

struct Box {
    double low,high;
    Box(): low(-inf),high(inf) {}
    Box(double z,double e) : low(std::max(-1.,down(z-e))),high(std::min(1.,up(z+e))) {}
};

// Flags name passages that might appear for at least one width and a
// witness resolution for each item guaranteed to appear at a given width.
py::tuple sweep(buf<float> a, int m, double allowance, int last) {
    valid(a,9,0);
    if (m<3 || a.shape(0)%m || !(allowance>=guard && allowance<=1e-4) ||
        last<2 || last>65536 || (last & (last-1)))
        throw std::invalid_argument("Check row count, guard and dyadic ceiling");
    const auto n=a.shape(0)/m;
    py::array_t<uint8_t> possible({n,py::ssize_t(m)});
    py::array_t<int32_t> witness({n,py::ssize_t(m)});
    py::array_t<int64_t> effort({n,py::ssize_t(6)});
    std::fill_n(possible.mutable_data(),a.shape(0),0);
    std::fill_n(witness.mutable_data(),a.shape(0),0);
    std::fill_n(effort.mutable_data(),n*6,0);
    auto maybe=possible.mutable_unchecked<2>();
    auto sure=witness.mutable_unchecked<2>();
    auto count=effort.mutable_unchecked<2>();
    std::vector<Box> bands(m);
    std::vector<Limit> bound;
    bound.reserve(m);
    std::vector<int> active;
    active.reserve(m);
    for(auto t=0;t<n;t++) {
        const auto data=a.data()+9*t*m;
        bound.clear();
        for(int j=0;j<m;j++) bound.emplace_back(data+9*j);
        active.resize(m);
        std::iota(active.begin(),active.end(),0);
        auto evaluate=[&](int size) {
            Top lo,hi;
            for(int j:active) {
                double x=solve<poly>(data+9*j,size);
                bands[j]=Box(x,bound[j].radius(0,allowance));
                lo.add(bands[j].low);
                hi.add(bands[j].high);
            }
            count(t,0)+=active.size();
            count(t,1)++;
            count(t,2)+=int64_t(active.size())*size;
            for(int j:active) {
                if(bands[j].high>=lo.values[2])maybe(t,j)=1;
                if(!sure(t,j) && bands[j].low>hi.values[3])sure(t,j)=size;
            }
        };
        for(int scale=1;scale<=last;scale*=2) {
            // First eliminate cells that cannot win on any remaining grid.
            Top lo;
            for(int j:active) {
                auto& b=bound[j];
                bands[j]=Box(b.z,b.radius(scale+1,allowance));
                lo.add(bands[j].low);
            }
            active.erase(std::remove_if(active.begin(),active.end(),
                [&](int j) {return bands[j].high<lo.values[2];}),active.end());
            if(active.size()<3) throw std::runtime_error("Missing top ranks");
            count(t,3)=scale+1;
            count(t,4)=active.size();
            if(active.size()==3) {
                for(int j:active) {
                    maybe(t,j)=1;
                    if(!sure(t,j))sure(t,j)=scale+1;
                }
                break;
            }
            if(std::all_of(active.begin(),active.end(),[&](int j){return sure(t,j)>0;}))
                break;
            if(scale==last) {
                for (int j:active)maybe(t,j)=1;
                if(last<65536)evaluate(65537);
                break;
            }
            for(int size=scale+1;size<=2*scale;size++)evaluate(size);
        }
        for(int j=0;j<m;j++) {
            if(sure(t,j) && !maybe(t,j))throw std::runtime_error("Missing witness");
            if(maybe(t,j) && !sure(t,j))count(t,5)++;
        }
    }
    return py::make_tuple(witness,possible,effort);
}

PYBIND11_MODULE(_book_roots,m) {
    m.def("sample",&sample);
    m.def("limits",&limits);
    m.def("sweep",&sweep);
}
