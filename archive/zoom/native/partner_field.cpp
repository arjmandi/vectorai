// Finite state evidence laws. No labels enter these operators.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using Buf = py::array_t<T, py::array::c_style | py::array::forcecast>;
using D = Buf<double>;
using Index = Buf<int>;
using Z = std::int64_t;

// For fixed cardinality r the odds at coordinate i are w_i e_{r-1}(-i)/e_r(-i).
// Hold the other arguments fixed. One exact coordinate update sets this marginal.
static std::array<double,5> symmetric(const std::vector<double>& w,int r,int except){
    std::array<double,5> a{};
    a[0]=1.;
    for(int i=0;i<int(w.size());++i) if(i!=except)
        for(int j=r;j>0;--j) a[j]+=w[i]*a[j-1];
    return a;
}

static py::tuple match(D probabilities,int r,double tol,int steps){
    auto a=probabilities.unchecked<1>();
    const int n=a.shape(0);
    if(n<2 || n>256 || r<1 || r>4 || r>n || !(tol>0. && tol<=1e-4) ||
       steps<=0 || steps>10000) throw std::invalid_argument("Check marginal settings");
    std::vector<double> w(n);
    double total=0.;
    for(int i=0;i<n;++i){
        if(!std::isfinite(a(i)) || a(i)<=0. || a(i)>1.+1e-10)
            throw std::invalid_argument("Probability outside the feasible interval");
        total+=a(i);
        w[i]=r==n ? 1. : a(i)/std::max(1.-a(i),1.e-14);
    }
    if(std::abs(total-r)>std::max(tol,1.e-10))
        throw std::invalid_argument("Inclusion probabilities do not sum to count");
    double error=0.;
    int used=0;
    for(int step=0;step<steps && r<n; ++step){
        double scale=*std::max_element(w.begin(),w.end());
        for(double& x:w) x/=scale;
        error=0.;
        for(int i=0;i<n;++i){
            auto e=symmetric(w,r,i);
            const double b=w[i]*e[r-1],m=b/(b+e[r]);
            if(!(e[r-1]>0. && e[r]>0. && std::isfinite(m)))
                throw std::runtime_error("Degenerate elementary sum");
            error=std::max(error,std::abs(m-a(i)));
        }
        if(error<tol || step+1==steps) break;
        for(int i=0;i<n;++i){
            auto e=symmetric(w,r,i);
            w[i]=a(i)/std::max(1.-a(i),1.e-14)*e[r]/e[r-1];
        }
        ++used;
    }
    if(error>tol) throw std::runtime_error("Marginal calibration did not converge");
    D out(n);
    std::copy(w.begin(),w.end(),out.mutable_data());
    return py::make_tuple(out,error,used);
}

// Row 0 has masses of requirements entirely on the selectable alphabet.
// Row 1 includes all requirements projected to the alphabet.
static D transform(D masses) {
    auto x=masses.unchecked<2>();
    const int n=x.shape(1);
    if(x.shape(0)!=2 || n<=0 || n>(1<<21) || (n&(n-1)))
        throw std::invalid_argument("Expected two subset tables");
    D result({2,n});
    auto y=result.mutable_unchecked<2>();
    for(int q=0;q<2;++q){
        for(int j=0;j<n;++j){
            if(!std::isfinite(x(q,j)) || x(q,j)<0.)
                throw std::invalid_argument("Invalid probability");
            y(q,j)=x(q,j);
        }
        for(int length=1;length<n;length*=2)
            for(int start=0;start<n;start+=2*length)
                for(int pos=start;pos<start+length;++pos)
                    y(q,pos+length)+=y(q,pos);
    }
    if(std::abs(y(1,n-1)-1.)>1.e-8 || y(0,n-1)>1.+1.e-8)
        throw std::invalid_argument("Unexpected mass");
    for(int j=0;j<n/2;++j){
        double a=y(1,j),b=y(1,n-1-j);
        y(1,j)=std::max(0.,1.-b);
        y(1,n-1-j)=std::max(0.,1.-a);
    }
    y(1,0)=0.;
    return result;
}

// A saturated absolute word budget fixes the state. Restrict containment and the hit promise
// before deciding whether a state improves on a cheaper state for the same question.
static py::tuple local(D values, Index fees, Index required, Index initial, int limit,
                       int floor,int bonus){
    auto g=values.unchecked<2>();
    auto fee=fees.unchecked<2>();
    auto locked=required.unchecked<1>();
    auto base=initial.unchecked<1>();
    const int d=g.shape(0),n=g.shape(1)/2;
    if(d<1 || d>256 || g.shape(1)!=2*n || n<1 || n>(1<<20) || (n&(n-1)) ||
       fee.shape(0)!=d || fee.shape(1)!=n || locked.shape(0)!=d || base.shape(0)!=d ||
       limit<0 || limit>8192 || floor<0 || floor>100 || bonus<0 || bonus>10000)
        throw std::invalid_argument("Invalid subset values or parameters");
    for(int i=0;i<fees.size();++i) if(fees.data()[i]<0) throw std::invalid_argument("Negative charge");
    Buf<Z> menu({d,limit+1});
    Index pos({d,limit+1});
    Index low(d);
    auto m=menu.mutable_unchecked<2>();
    auto where=pos.mutable_unchecked<2>();
    auto mincap=low.mutable_unchecked<1>();
    std::fill_n(menu.mutable_data(),menu.size(),0);
    std::fill_n(pos.mutable_data(),pos.size(),-1);
    constexpr double scale=double(1u<<24);
    for(int j=0;j<d;++j){
        if(base(j)<0 || base(j)>=n || locked(j)<0 || locked(j)>=n)
            throw std::invalid_argument("Invalid subset reference");
        double target=g(j,n+base(j))*floor/100.-1.e-12;
        mincap(j)=limit+1;
        for(int s=0;s<n;++s){
            const int c=fee(j,s);
            if(c>limit || (s&locked(j))!=locked(j) || (!s&&floor&&base(j))) continue;
            const double hit=g(j,n+s);
            if(hit<target) continue;
            const double v=g(j,s)+hit*(bonus/100.);
            if(!(std::isfinite(v) && v>=0. && v<=101.00001))
                throw std::invalid_argument("Nonfinite or invalid utility");
            const Z gain=std::llround(v*scale);
            if(where(j,c)<0 || gain>m(j,c)){ m(j,c)=gain; where(j,c)=s; }
            mincap(j)=std::min(mincap(j),c);
        }
        if(mincap(j)>limit) throw std::invalid_argument("Empty usable menu");
    }
    return py::make_tuple(menu,pos,low);
}
}
PYBIND11_MODULE(_partner_field,m){
    m.def("match",&match);
    m.def("transform",&transform);
    m.def("local",&local);
}
