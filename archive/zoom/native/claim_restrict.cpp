// Condition on absent marks at hidden sites, then eliminate mandatory sites.
// The resulting ordered chain has one row for each remaining free choice.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
namespace {
template<class T> using Vec=py::array_t<T,py::array::c_style | py::array::forcecast>;

py::tuple apply(Vec<double> a,Vec<double> b,Vec<int> locks) {
    auto p=a.unchecked<2>(),q=b.unchecked<2>();
    auto l=locks.unchecked<1>();
    if(p.shape(0)<1 || p.shape(0)>4000000 || p.shape(1)<1 || p.shape(1)>256 ||
       p.shape(0)!=l.shape(0)||p.shape(0)!=q.shape(0)||p.shape(1)!=q.shape(1) ||
       a.size()>20000000) throw std::invalid_argument("Check layout");
    const int n=p.shape(0),d=p.shape(1);
    int h=0;
    for(int i=0;i<n;++i) {
        if(l(i)<-1||l(i)>1) throw std::invalid_argument("Need ternary locks");
        h+=l(i)==0;
    }
    Vec<double> lower({h,d}),upper({h,d}),mass(d);
    auto out=lower.mutable_unchecked<2>();
    auto high=upper.mutable_unchecked<2>();
    auto logmass=mass.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        std::vector<double> ratio(n);
        for(int j=0;j<d;++j){
            double r=1.,g=0.;
            for(int i=n-1;i>=0;--i){
                const double x=p(i,j), y=q(i,j);
                if(!(0.<=x&&x<=y&&y<1.)) throw std::invalid_argument("Invalid transition");
                ratio[i]=l(i)<0?0.:r;
                const double s=ratio[i];
                g+=std::log1p(-x*(1.-s));
                // (1-y+y*s)/(1-x+x*s), using positive terms near one.
                r=std::min(1.,((1.-y)+y*s)/((1.-x)+x*s));
            }
            logmass(j)=g;
            double u=0.,v=1.;
            int k=0;
            for(int i=0;i<n;++i){
                const double x=p(i,j), y=q(i,j), s=ratio[i];
                const double l0=s==1.?x:x*s/((1.-x)+x*s);
                const double l1=s==1.?y:y*s/((1.-y)+y*s);
                const double jump=std::max(0.,l1-l0);
                u=l0+jump*u;
                v=l0+jump*v;
                if(l(i)==0){
                    out(k,j)=u;high(k,j)=v;
                    if(!(u<=v && v<1.)) throw std::runtime_error("Transition rounded to deterministic one");
                    ++k;
                    u=0.;v=1.;
                }
            }
        }
    }
    return py::make_tuple(lower,upper,mass);
}
}
PYBIND11_MODULE(_claim_restrict,m){m.def("apply",&apply);}
