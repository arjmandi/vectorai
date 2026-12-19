// Pareto sum of small discrete menus. Large token charges do not require a large dense DP.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using std::vector;
using Int=std::int64_t;
using Bits=std::uint64_t;
using Fees=py::array_t<int,py::array::c_style | py::array::forcecast>;
struct Point {
    int cost;
    Int gain;
    std::array<Bits,2> action;
};

static py::tuple allocate(Fees values,Fees fees,int limit) {
    if(values.ndim()!=2||fees.ndim()!=2||values.shape(0)!=fees.shape(0)||
       values.shape(1)!=fees.shape(1)||values.shape(0)<1||values.shape(0)>32||
       values.shape(1)<1||values.shape(1)>16||limit<0||limit>2000000)
        throw std::invalid_argument("Check purchase grid");
    int n=int(values.shape(0)),m=int(values.shape(1));
    vector<Point> wave{{0,0,{0,0}}},pool,next;
    long long changes=0,probes=0;
    int peak=1;
    auto v=values.unchecked<2>(),w=fees.unchecked<2>();
    for(int row=0;row<n;++row) {
        pool.clear();
        // Merge each shifted copy of the previous price curve in increasing cost.
        for(int z=0;z<m;++z) {
            int amount=w(row,z);
            if(amount<0||amount>2000001)throw std::invalid_argument("Invalid price");
            if(amount>limit)continue;
            int value=v(row,z);
            bool useful=true;
            for(int j=0;j<m;++j) if(w(row,j)<=amount&&v(row,j)>=value&&
                (w(row,j)<amount||v(row,j)>value||j<z)){ useful=false;break; }
            if(!useful)continue;
            next.clear();
            size_t a=0,b=0;
            while(a<pool.size()||(b<wave.size()&&wave[b].cost+amount<=limit)) {
                Point p{};
                // Keep the earlier (smaller current index) action on an exact tie.
                if(b==wave.size()||(a<pool.size()&&pool[a].cost<=wave[b].cost+amount)){
                    p=pool[a++];
                    if(b<wave.size()&&p.cost==wave[b].cost+amount) {
                        if(p.gain>=wave[b].gain+value)++b;
                        else continue;
                    }
                } else {
                    p=wave[b++];
                    p.cost+=amount;p.gain+=value;
                    p.action[row/16]|=Bits(z)<<(4*(row%16));
                    ++changes;
                }
                ++probes;
                if(next.empty()||p.gain>next.back().gain)next.push_back(p);
            }
            pool.swap(next);
        }
        if(pool.empty())throw std::invalid_argument("No feasible choice");
        peak=std::max(peak,int(pool.size()));
        wave.swap(pool);
    }
    const Point &opt=wave.back();
    Fees decision(n),cost(wave.size());
    py::array_t<Int> gain(wave.size());
    for(int i=0;i<n;++i)decision.mutable_data()[i]=int((opt.action[i/16]>>(4*(i%16)))&15);
    for(size_t j=0;j<wave.size();++j) {
        cost.mutable_data()[j]=wave[j].cost;
        gain.mutable_data()[j]=wave[j].gain;
    }
    return py::make_tuple(decision,cost,gain,changes,probes,peak);
}
PYBIND11_MODULE(_review_spend,m) {
    m.def("allocate",&allocate);
}
