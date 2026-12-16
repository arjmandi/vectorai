// Derivatives for variable-cost exponential reading. Every changed site
// touches its own pending integral. One sort serves all evaluation points.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Row = py::array_t<T, py::array::c_style>;
using D = Row<double>;
using B = Row<bool>;

struct Event {
    double x;
    double paid, skip; // endpoint changes of this factor
    int j;
};
struct Work {
    double f, delta, last;
};
static void check(bool yes) {
    if (!yes) throw std::invalid_argument("Check independent inspection inputs");
}
static bool sane(double x) {
    return std::isfinite(x) && x >= 0.0 && x <= 1e15;
}

static py::tuple settle(D keep, D skip, D values, D mass, B frozen, D times) {
    check(keep.ndim()==2 && keep.shape(0)>0 && keep.shape(1)>0);
    check(skip.ndim()==2 && frozen.ndim()==2);
    check(values.ndim()==3 && mass.ndim()==3 && values.shape(2)==mass.shape(2));
    for (int j=0; j<2; ++j)
        check(keep.shape(j)==skip.shape(j) && keep.shape(j)==frozen.shape(j) &&
              keep.shape(j)==values.shape(j) && keep.shape(j)==mass.shape(j));
    check(times.ndim()==1 && times.size()>0 && times.size()<=32768);
    check(values.shape(2)>0 && values.shape(2)<=32768 &&
          values.shape(1)<=16777216 && values.shape(0)<=16777216 &&
          values.shape(1)*values.shape(2)<=33554432);
    const int n=keep.shape(0), m=keep.shape(1), k=values.shape(2), nt=times.size();
    D score({n,nt}), answer({n,nt,m});
    const double *q=keep.data(),*a=skip.data(),*v=values.data(),*p=mass.data(),*t=times.data();
    const bool *fixed=frozen.data();
    auto result=answer.mutable_data();
    auto total=score.mutable_data();
    std::vector<Event> ev;
    ev.reserve(static_cast<size_t>(m)*(k+1));
    std::vector<Work> site(m);
    for (int r=0; r<nt; ++r) check(t[r]>=0. && t[r]<=1.);
    for (int i=0; i<n; ++i) {
        double base=0.0;
        ev.clear();
        for (int j=0; j<m; ++j) {
            check(q[j]>=0. && q[j]<=0.999999 && sane(a[j]));
            base+=std::log1p(-q[j]);
            double prob=0.0;
            for (int b=0;b<k;++b) {
                size_t id=static_cast<size_t>(j)*k+b;
                check(p[id]>=0 && p[id]<=1 && sane(v[id]));
                prob+=p[id];
                if (!fixed[j] && q[j]>0. && p[id]!=0.)
                    ev.push_back({v[id],q[j]*p[id],0.,j});
            }
            check(std::abs(prob-1.0)<=1e-10);
            if (q[j]>0.) ev.push_back({a[j],fixed[j]?q[j]:0.,q[j],j});
        }
        std::sort(ev.begin(),ev.end(),[](const Event& x, const Event& y){
            return x.x<y.x;
        });
        // Product starts at product(1-q) and increases to one. Large panels
        // can start near zero. In that case carry a log until it is safe.
        for (int r=0;r<nt;++r) {
            const double time=t[r];
            for (int j=0; j<m; ++j) site[j]={1.-q[j],0.,0.};
            double h=0., integral=0., value=0., prod=std::exp(base), logprod=base;
            std::fill(result,result+m,0.);
            bool tiny=base < -400.;
            for (const Event& e:ev) {
                const double width=e.x-h;
                integral+=width*prod;
                value+=width*(1.-prod);
                Work& y=site[e.j];
                result[e.j]+=(integral-y.last)*(y.delta/y.f);
                y.last=integral;
                const double inc=e.paid*time+e.skip*(1.-time);
                if (tiny) {
                    logprod+=std::log1p(inc/y.f);
                    prod=std::exp(logprod);
                    tiny=logprod < -400.;
                } else {
                    prod*=1.+inc/y.f;
                }
                y.f+=inc;
                y.delta+=e.skip-e.paid;
                h=e.x;
            }
            if (!std::isfinite(prod) || std::abs(prod-1.)>2e-6)
                throw std::runtime_error("Terminal distribution is not normalized");
            *total++=value;
            result+=m;
        }
        q+=m; a+=m; fixed+=m;
        v+=static_cast<size_t>(m)*k; p+=static_cast<size_t>(m)*k;
    }
    return py::make_tuple(score, answer);
}

PYBIND11_MODULE(_scatter, m) {
    m.def("settle",&settle,"Value and all derivatives at requested concentrations");
}
