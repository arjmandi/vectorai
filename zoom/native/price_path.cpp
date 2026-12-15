// Exact union of all top-k lines. The interval is [0,1] and the score is a_i-p*c_i.
// Points and open intervals are distinct states. A triple tie can expose a winner
// at one price only. Prices are compared by cross multiplication.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<int64_t, py::array::c_style>;
using Wide = __int128;
using I = int64_t;
struct Point {
    I num, den;
};
static bool before(Point a, Point b) {
    return Wide(a.num) * b.den < Wide(a.den) * b.num;
}
static bool equal(Point a, Point b) {
    return Wide(a.num) * b.den == Wide(a.den) * b.num;
}
struct Event {
    Point price;
    int was_better;
    int lower_index;
};

// When grid>0, only include grid+1 prices, both endpoints included.
// grid=0 covers the entire continuum.
static bool between(Point a, Point b, int grid) {
    if (!grid) return before(a, b);
    I q = I(Wide(grid) * a.num / a.den) + 1;
    return Wide(q) * b.den < Wide(grid) * b.num;
}
static bool on(Point a, int grid) {
    return !grid || (Wide(a.num) * grid) % a.den == 0;
}

static py::tuple union_of_winners(Vec intercept, Vec slope, int k, int grid) {
    if (intercept.ndim()!=1 || slope.ndim()!=1 ||
        intercept.size()!=slope.size() || k<1 || k>intercept.size() ||
        intercept.size()>INT32_MAX || grid<0) throw std::invalid_argument("Invalid price path");
    int n = (int)intercept.size();
    auto a = intercept.data(), c = slope.data();
    std::vector<I> end(n), lower(n);
    I center = 0;
    for (int i=0; i<n; ++i) {
        if (a[i] < -INT32_MAX || a[i] > INT32_MAX ||
            c[i] < 0 || c[i] > INT32_MAX) throw std::invalid_argument("Coefficient outside range");
        center += c[i];
    }
    center /= n;
    // Translating every slope by the same quantity leaves every order unchanged.
    for (int i=0; i<n; ++i) {
        end[i] = a[i] - c[i] + center;
        lower[i] = std::min(a[i],end[i]);
    }
    std::nth_element(lower.begin(),lower.begin()+k-1,lower.end(),std::greater<I>());
    I bound = lower[k-1];
    std::vector<int> work, sky;
    work.reserve(n);
    for (int i=0; i<n; ++i) if (std::max(a[i],end[i])>=bound) work.push_back(i);
    auto first = [&](int i,int j){return a[i]!=a[j] ? a[i]>a[j] : i<j;};
    auto last = [&](int i,int j){return end[i]!=end[j] ? end[i]>end[j] : i<j;};
    std::sort(work.begin(),work.end(),first);
    std::priority_queue<int,std::vector<int>,decltype(last)> kept(last);
    std::vector<int> chosen(n,0);
    for (int i: work) {
        if ((int)kept.size()<k) chosen[i]=1;
        else {
            // k earlier lines beat i at both endpoints, hence throughout.
            if (last(kept.top(),i)) continue;
            kept.pop();
        }
        kept.push(i);
        sky.push_back(i);
    }
    while (!kept.empty()) {
        chosen[kept.top()]=1;
        kept.pop();
    }
    std::vector<Event> ev;
    ev.reserve(sky.size());
    size_t tested=0;
    for (int i: sky) {
        if (chosen[i] || grid==1) continue;
        int ahead=0;
        ev.clear();
        for (int j: sky) if (i!=j) {
            I x=a[i]-a[j], y=end[i]-end[j];
            if (x<0 || (x==0 && (y<0 || (y==0 && j<i)))) ++ahead;
            if ((x<0 && y>0) || (x>0 && y<0)) {
                ev.push_back({{std::abs(x),std::abs(x-y)},x<0,j<i});
            }
        }
        tested+=ev.size();
        std::sort(ev.begin(),ev.end(),[](const Event &x,const Event &y) {
            return before(x.price,y.price);
        });
        Point p{0,1};
        size_t l=0;
        while (l<ev.size()) {
            Point r=ev[l].price;
            if (ahead<k && between(p,r,grid)) {
                chosen[i]=1;
                break;
            }
            int was=0,tie=0,after=0;
            do {
                was+=ev[l].was_better;
                tie+=ev[l].lower_index;
                after+=1-ev[l].was_better;
                ++l;
            } while(l<ev.size() && equal(ev[l].price,r));
            if (ahead-was+tie<k && on(r,grid)) {
                chosen[i]=1;
                break;
            }
            ahead+=after-was;
            p=r;
        }
        if (!chosen[i] && ahead<k && between(p,{1,1},grid)) chosen[i]=1;
    }
    py::array_t<I> out(std::count(chosen.begin(),chosen.end(),1));
    int pos=0;
    for (int i=0;i<n;++i) if (chosen[i]) out.mutable_data()[pos++]=i;
    return py::make_tuple(out,work.size(),sky.size(),tested);
}

PYBIND11_MODULE(_price_path,m) {
    m.def("winners",&union_of_winners,py::arg("intercept"),py::arg("slope"),py::arg("k"),py::arg("grid")=0);
}
