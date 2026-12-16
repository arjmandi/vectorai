// Forward evaluator for a renewable group rule. Only exhaustion of the overall rule is absorbing.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<int, py::array::c_style>;
using Mass = py::array_t<double>;

py::tuple run(Vec proposals, Vec group, Vec overall, Vec members, int den) {
    auto x = proposals.unchecked<2>();
    auto h = group.unchecked<1>();
    auto rates = overall.unchecked<1>();
    auto table = members.unchecked<2>();
    const int n = (int)x.shape(0);
    const int a = (int)x.shape(1);
    if (n <= 0 || a <= 0 || a > 32 || den < 1 || den > (1 << 29)
        || h.shape(0) != n || rates.shape(0) != a || table.shape(0) < 1 || table.shape(1)!=2)
        throw std::invalid_argument("Check layout");
    int total=0;
    for (int i=0; i<n; ++i) {
        if (h(i)<0 || h(i)>1) throw std::invalid_argument("Bad group indicator");
        total+=h(i);
        for (int j=0; j<a; ++j) if (x(i,j)<-1 || x(i,j)>1)
            throw std::invalid_argument("Expected absent, correct or incorrect");
    }
    if (table.shape(0) != total+1) throw std::invalid_argument("Wrong group table");
    for (int c=0; c<=total; ++c)
        if (table(c,1)<0 || table(c,1)>den || table(c,0)<-1 || table(c,0)>100000
            || (c && table(c,0)<table(c-1,0)))
            throw std::invalid_argument("Invalid group rate or counter");
    for (int j=0; j<a; ++j)
        if (rates(j)<0 || rates(j)>den) throw std::invalid_argument("Invalid overall rate");
    const int k=table(total,0)+2;
    if (1LL*a*k*(total+1)>4000000) throw std::invalid_argument("Too many states");
    const int width=a*k;
    const int end=width*(total+1);
    std::vector<double> state(end+1), next(end+1);
    std::vector<int> active{0}, pending;
    state[0]=1.;
    Mass release({n,a}), logs({n,9});
    auto ans = release.mutable_unchecked<2>();
    auto log = logs.mutable_unchecked<2>();
    auto add = [&](int j, int g, int c, double w) {
        if (!w) return;
        const int index = (j==a) ? end : c*width+g*a+j;
        if (index<0 || index>end || g>=k || c>total || w<0 || !std::isfinite(w))
            throw std::runtime_error("Invalid state update");
        if (!next[index]) pending.push_back(index);
        next[index]+=w;
    };
    const double scale = 1./den;
    for (int i=0; i<n; ++i) {
        std::fill_n(&ans(i,0),a,0.);
        std::fill_n(&log(i,0),9,0.);
        double sum=0;
        for (int index:active) {
            double w=state[index];
            state[index]=0;
            sum+=w;
            if (index==end) {
                log(i,0)+=w;
                add(a,0,0,w);
                continue;
            }
            int j=index%a, g=(index%width)/a, c=index/width;
            int y=x(i,j), late=h(i);
            if (g>table(c,0)) {
                log(i,1)+=w;
                if (y>=0) log(i,2)+=w;
                if (g<=table(c+late,0)) log(i,3)+=w;
                add(j,g,c+late,w);
                continue;
            }
            if (y<0) {
                add(j,g,c+late,w);
                continue;
            }
            const int r=rates(j), s=table(c,1);
            const int hi=std::max(r,s);
            double accepted=w*(den-hi)*scale;
            log(i,4)+=w;
            log(i,5)+=w*hi*scale;
            ans(i,j)+=accepted;
            add(j,g,c,accepted);
            if (!y) {
                add(j,g,c+late,w*hi*scale);
                continue;
            }
            log(i,6)+=w*r*scale;
            log(i,7)+=w*late*s*scale;
            if (late && g+1>table(c+1,0)) {
                // Starts a pause. A transition into permanent overall exhaustion is excluded.
                int live = j+1==a ? std::max(s-r,0) : s;
                log(i,8)+=w*live*scale;
            }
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

PYBIND11_MODULE(_resume,m) {
    m.def("run",&run);
}
