// An independent fast implementation of one-view greedy whole-passage selection.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Mat = py::array_t<T,py::array::c_style | py::array::forcecast>;

static py::array_t<bool> run(const Mat<double>& priority, const Mat<int>& costs, int cap) {
    if(priority.ndim()!=2 || costs.ndim()!=2 || !priority.size() ||
       costs.shape(0)!=priority.shape(0) || costs.shape(1)!=priority.shape(1) ||
       priority.shape(1)>100000 || cap<=0 || cap>100000000)
        throw std::invalid_argument("Check inputs to display");
    int n = int(priority.shape(1));
    std::vector<int> active(n);
    py::array_t<bool> result({priority.shape(0),priority.shape(1)});
    std::fill_n(result.mutable_data(),result.size(),false);
    for(py::ssize_t t=0;t<priority.shape(0);++t) {
        const auto* s = priority.data()+t*n;
        const auto* w = costs.data()+t*n;
        auto* take = result.mutable_data()+t*n;
        auto below = [&](int i,int j){return s[i]<s[j] || (s[i]==s[j] && i>j);};
        int left=cap, m=0;
        for(int i=0;i<n;++i) {
            if(w[i]<1 || !std::isfinite(s[i])) throw std::invalid_argument("Invalid candidates");
            if(w[i]<=cap) active[m++]=i;
        }
        // While most items still fit, a heap is preferable to a full sort.
        // On small remaining allowances most positions can be skipped entirely.
        std::make_heap(active.begin(),active.begin()+m,below);
        for(int step=0;step<40 && left>48 && m>0;++step) {
            std::pop_heap(active.begin(),active.begin()+m,below);
            int i = active[--m];
            if(w[i]<=left) {
                take[i]=true;
                left-=w[i];
            }
        }
        if(!left || !m) continue;
        int k=0;
        for(int j=0;j<m;++j) {
            int i=active[j];
            if(w[i]<=left) active[k++]=i;
        }
        std::sort(active.begin(),active.begin()+k,[&](int i,int j){return below(j,i);});
        for(int j=0;j<k && left>0;++j) {
            int i=active[j];
            if(w[i]<=left) {
                take[i]=true;
                left-=w[i];
            }
        }
    }
    return result;
}
PYBIND11_MODULE(_subjects_screen,m) {
    m.def("run",&run);
}
