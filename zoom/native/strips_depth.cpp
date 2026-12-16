// Descend through the response heights. Sites not yet encountered have
// multiplier zero. Optionally shrink the input before sorting by using
// the two endpoint masses that guarantee a rival above the truncation.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style>;
using B=py::array_t<bool,py::array::c_style>;

static void check(bool ok) {
    if (!ok) throw std::invalid_argument("Check inputs to the height sweep");
}
struct Event {
    double x, prior, reply;
    int j;
};
struct Item {
    double f, delta, last;
    int stamp=-1;
};
static bool descending(const Event& a,const Event& b) {
    if (a.x!=b.x) return a.x>b.x;
    return a.j<b.j;
}

// Return a common height with mass >= need in both endpoint measures,
// or zero if none exists. The input need not be fully sorted.
// Every partition shrinks the remaining list at least by half.
static double cut(std::vector<Event>& events, double need) {
    int l=0,r=static_cast<int>(events.size());
    long double zero=0.,one=0.;
    while (l<r) {
        const int k=l+(r-l)/2;
        std::nth_element(events.begin()+l, events.begin()+k, events.begin()+r,descending);
        auto u=zero,v=one;
        for (int j=l;j<=k;++j) {
            u+=events[j].prior;
            v+=events[j].reply;
        }
        if (u>=need && v>=need) r=k;
        else {
            l=k+1;
            zero=u;
            one=v;
        }
    }
    return l==static_cast<int>(events.size())?0.:events[l].x;
}

static py::tuple integrate(D keep,D skip,D values,D mass,B fixed,D nodes,D weights,double tail) {
    check(keep.ndim()==1 && keep.size()>0 && keep.size()<=4194304);
    check(skip.ndim()==1 && fixed.ndim()==1 && skip.size()==keep.size() && fixed.size()==keep.size());
    check(values.ndim()==2 && mass.ndim()==2 && values.shape(0)==keep.size());
    check(mass.shape(0)==keep.size() && values.shape(1)==mass.shape(1) &&
          values.shape(1)>0 && values.shape(1)<=16384 && values.size()<=16777216);
    check(nodes.ndim()==1 && weights.ndim()==1 && nodes.size()==weights.size() &&
          nodes.size()>0 && nodes.size()<=65536 && tail>=0. && tail<1.);
    const int n=keep.size(), k=values.shape(1);
    auto q=keep.data(), prior=skip.data(), v=values.data(), p=mass.data();
    auto known=fixed.data();
    std::vector<Event> ev;
    ev.reserve(static_cast<size_t>(n)*(k+1));
    double largest=0.;
    for (int i=0;i<n;++i) {
        check(q[i]>=0. && q[i]<=.999999 && prior[i]>=0. && prior[i]<=1e15);
        largest=std::max(largest,q[i]);
        double sum=0.;
        for (int j=0;j<k;++j) {
            auto r=static_cast<size_t>(i)*k+j;
            check(v[r]>=0. && v[r]<=1e15 && p[r]>=0. && p[r]<=1.);
            sum+=p[r];
        }
        check(std::abs(sum-1.)<1e-10);
        if (q[i]==0.) continue;
        if (prior[i]>0.) ev.push_back({prior[i],q[i],known[i]?q[i]:0.,i});
        if (known[i]) continue;
        for (int j=0;j<k;++j) {
            auto r=static_cast<size_t>(i)*k+j;
            if (p[r]!=0. && v[r]>0.) ev.push_back({v[r],0.,q[i]*(p[r]/sum),i});
        }
    }
    const size_t total=ev.size();
    double cutoff=0.;
    if (tail>0.) {
        cutoff=cut(ev, -std::log(tail)+largest+1e-8);
        ev.erase(std::remove_if(ev.begin(),ev.end(),[&](const Event& e) {
            return e.x<=cutoff;
        }),ev.end());
    }
    std::sort(ev.begin(),ev.end(),descending);
    D result(n);
    auto price=result.mutable_data();
    std::fill(price,price+n,0.);
    std::vector<Item> items(n);
    std::vector<int> active;
    active.reserve(std::min<size_t>(ev.size(),n));
    std::uint64_t visits=0;
    for (int r=0;r<nodes.size();++r) {
        const double t=nodes.data()[r], w=weights.data()[r];
        check(t>=0. && t<=1. && w>0. && std::isfinite(w));
        active.clear();
        double h=ev.empty()?cutoff:ev.front().x;
        double prod=1.,integral=0.;
        for (const Event& e:ev) {
            integral+=(h-e.x)*prod;
            Item& y=items[e.j];
            if (y.stamp!=r) {
                y={1.,0.,integral,r};
                active.push_back(e.j);
            } else {
                price[e.j]+=w*(integral-y.last)*(y.delta/y.f);
                y.last=integral;
            }
            const double before=y.f;
            y.f-=e.prior*(1.-t)+e.reply*t;
            y.delta+=e.reply-e.prior;
            prod*=y.f/before;
            h=e.x;
            ++visits;
            // Underflow means all remaining strips are below the
            // representable range. A positive threshold gives a second,
            // node-specific stopping rule using the largest retention.
            if (prod==0. || (tail>0. && prod<tail*(1.-largest))) break;
        }
        if (prod!=0. && !(tail>0. && prod<tail*(1.-largest)))
            integral+=(h-cutoff)*prod;
        for (int j:active) {
            const Item& y=items[j];
            price[j]+=w*(integral-y.last)*(y.delta/y.f);
        }
    }
    py::dict info;
    info["events"]=total;
    info["sorted"]=ev.size();
    info["visits"]=visits;
    info["cutoff"]=cutoff;
    info["nodes"]=nodes.size();
    return py::make_tuple(result,info);
}
PYBIND11_MODULE(_strips_depth,m) {
    m.def("integrate",&integrate,"Integrate every review price, with optional height truncation");
}
