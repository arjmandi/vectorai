// An exact descending iterator on a triangular band of valid phrases.
// One candidate per end initially. Splits exclude the delivered start.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Scores = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Lines = py::array_t<int, py::array::c_style | py::array::forcecast>;

struct Offer {
    double sum, component;
    int index, end, lo, hi;
    bool operator<(const Offer& other) const {
        if (sum!=other.sum) return sum<other.sum;
        if (component!=other.component) return component<other.component;
        if (index!=other.index) return index>other.index;
        return end>other.end;
    }
};

class Phrases {
    int leaves=1;
    std::vector<double> left,right;
    std::vector<int> tree;
    std::priority_queue<Offer> heap;
    long long remain=0;
    int maximum(int a,int b) const {
        if (a<0) return b;
        if (b<0) return a;
        if (left[a]!=left[b]) return left[a]>left[b] ? a : b;
        return std::min(a,b);
    }

    int top(int a,int b) const {
        int answer=-1;
        a+=leaves;
        b+=leaves;
        while(a<b) {
            if (a&1) answer=maximum(answer,tree[a++]);
            if (b&1) answer=maximum(answer,tree[--b]);
            a/=2;
            b/=2;
        }
        return answer;
    }

    Offer propose(int start,int j,int lo,int hi) const {
        return Offer{left[start]+right[j],left[start],start,j,lo,hi};
    }

 public:
    Phrases(const Scores& scores,const Lines& lines,int width,double temperature) {
        if (scores.ndim()!=2 || scores.shape(1)!=2 || lines.ndim()!=1 ||
            lines.size()!=scores.shape(0) || lines.size()>10000000 ||
            width<1 || !std::isfinite(temperature) || temperature<=0)
            throw std::invalid_argument("Check field size, width, temperature");
        auto x=scores.unchecked<2>();
        auto label=lines.unchecked<1>();
        const int n=static_cast<int>(lines.size());
        while (leaves<n) leaves*=2;
        tree.resize(2*leaves,-1);
        left.resize(n);
        right.resize(n);
        std::vector<Offer> initial;
        initial.reserve(n);
        int prev=-1;
        for(int i=0;i<n;){
            int s=label(i);
            if(s==-1){ ++i; continue; }
            if(s<=prev || s<0) throw std::invalid_argument("Non-contiguous labels");
            prev=s;
            int j=i;
            std::deque<int> window;
            while(j<n && label(j)==s){
                double a=x(j,0)/temperature, b=x(j,1)/temperature;
                if(!std::isfinite(a) || !std::isfinite(b) ||
                    std::abs(a)>1e100 || std::abs(b)>1e100)
                    throw std::invalid_argument("Invalid scaled score");
                left[j]=a;
                right[j]=b;
                tree[leaves+j]=j;
                int lo=std::max(i,j-width+1);
                while (!window.empty() && window.front()<lo) window.pop_front();
                while (!window.empty() && left[window.back()]<a) window.pop_back();
                window.push_back(j);
                initial.push_back(propose(window.front(),j,lo,j+1));
                remain+=j+1-lo;
                ++j;
            }
            i=j;
        }
        for(int i=leaves-1;i>0;--i) tree[i]=maximum(tree[2*i],tree[2*i+1]);
        heap=decltype(heap)(std::less<Offer>(),std::move(initial));
    }

    Scores take(int k) {
        if(k<0) throw std::invalid_argument("Negative count");
        k=static_cast<int>(std::min<long long>(k,remain));
        Scores out({k,3});
        auto y=out.mutable_unchecked<2>();
        for(int s=0;s<k;s++) {
            if(heap.empty()) throw std::logic_error("Check phrase partition");
            Offer v=heap.top();
            heap.pop();
            y(s,0)=v.sum; y(s,1)=v.index; y(s,2)=v.end;
            int i=v.index;
            if(v.lo<i) heap.push(propose(top(v.lo,i),v.end,v.lo,i));
            if(i+1<v.hi) heap.push(propose(top(i+1,v.hi),v.end,i+1,v.hi));
        }
        remain-=k;
        return out;
    }

    long long size() const { return remain; }
};
}

PYBIND11_MODULE(_fact_order,m) {
    py::class_<Phrases>(m,"Phrases")
        .def(py::init<const Scores&,const Lines&,int,double>())
        .def("take",&Phrases::take)
        .def("__len__",&Phrases::size);
}
