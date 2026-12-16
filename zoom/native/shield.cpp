// Forward mass on the two discovery counts and the number of completed group members.
// This evaluator works on fixed trajectories. It never supplies information to the reader.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<int, py::array::c_style>;
using Mass = py::array_t<double>;

py::tuple run(Vec proposals, Vec group, Vec overall, Vec members, int k, int d) {
    auto x = proposals.unchecked<2>();
    auto h = group.unchecked<1>();
    auto rates = overall.unchecked<1>();
    auto table = members.unchecked<1>();
    const int n = (int)x.shape(0);
    const int a = (int)x.shape(1);
    if (n <= 0 || a <= 0 || a > 32 || k <= 0 || k > 32 || d < 1 || d > (1 << 29)
        || h.shape(0) != n || rates.shape(0) != a || table.shape(0) < 1)
        throw std::invalid_argument("Check stage layout");
    int total = 0;
    for (int i=0; i<n; ++i) {
        if (h(i)<0 || h(i)>1) throw std::invalid_argument("Bad group indicator");
        total += h(i);
        for (int j=0; j<a; ++j)
            if (x(i,j)<-1 || x(i,j)>1)
                throw std::invalid_argument("Use -1 for no proposal, 0 for a match, 1 for an error");
    }
    if (table.shape(0) != total+1 || 1LL*a*k*(total+1) > 4000000)
        throw std::invalid_argument("Check number of possible verified supports");
    for (int j=0; j<a; ++j)
        if (rates(j)<0 || rates(j)>d) throw std::invalid_argument("Invalid main rate");
    for (int c=0; c<=total; ++c)
        if (table(c)<0 || table(c)>d+1) throw std::invalid_argument("Invalid group rate");

    Mass release({n,a}), logs({n,6});
    auto ans = release.mutable_unchecked<2>();
    auto log = logs.mutable_unchecked<2>();
    const int width = a*k;
    const int end = width*(total+1);
    std::vector<double> state(end+1), next(end+1);
    state[0]=1;
    std::vector<int> active{0}, pending;
    auto add = [&](int j, int g, int c, double w) {
        if (!w) return;
        const int index = (j==a || g==k) ? end : c*width+g*a+j;
        if (index<0 || index>end || w<0 || !std::isfinite(w))
            throw std::runtime_error("Invalid state update");
        if (!next[index]) pending.push_back(index);
        next[index]+=w;
    };
    const double scale = 1./d;
    for (int i=0; i<n; ++i) {
        std::fill_n(&ans(i,0),a,0.);
        std::fill_n(&log(i,0),6,0.);
        double sum=0;
        for (int index:active) {
            double w=state[index];
            state[index]=0;
            sum+=w;
            if (index==end) {
                log(i,0)+=w; // already exhausted
                add(a,0,0,w);
                continue;
            }
            int j=index%a, g=(index%width)/a, c=index/width;
            int y=x(i,j), late=h(i);
            int r=rates(j), s=table(c);
            if (y<0 || s>d) {
                if (y>=0) log(i,1)+=w; // unready group
                add(j,g,c+late,w);
                continue;
            }
            int hi=std::max(r,s);
            double accepted=w*(d-hi)*scale;
            log(i,2)+=w; // all proposals
            log(i,3)+=w*hi*scale; // all checks
            ans(i,j)+=accepted;
            add(j,g,c,accepted);
            if (!y) {
                add(j,g,c+late,w*hi*scale);
                continue;
            }
            log(i,4)+=w*r*scale; // detections by overall counter
            log(i,5)+=w*late*s*scale; // detections by group counter
            add(j+1,g+late,c+late,w*std::min(r,s)*scale);
            if (r>s) add(j+1,g,c+late,w*(r-s)*scale);
            if (s>r) add(j,g+late,c+late,w*(s-r)*scale);
        }
        if (std::abs(sum-1)>2.e-10) throw std::runtime_error("Lost probability");
        state.swap(next);
        active.swap(pending);
        pending.clear();
    }
    double sum=0;
    for (int index:active) sum+=state[index];
    if (std::abs(sum-1)>2.e-10) throw std::runtime_error("Lost final probability");
    return py::make_tuple(release, logs, state[end]);
}

PYBIND11_MODULE(_shield,m) {
    m.def("run",&run);
}
