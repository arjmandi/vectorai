// Wide portfolios of prequoted contact lists. Each row has an explicit outside option.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace py=pybind11;
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using S=std::int64_t;

static py::tuple trade(I value,I fee,int cap) {
    if(value.ndim()!=2||fee.ndim()!=2||value.shape(0)!=fee.shape(0)||
       value.shape(1)!=fee.shape(1)||value.shape(0)<1||value.shape(0)>32||
       value.shape(1)<1||value.shape(1)>255||cap<0||cap>2000000)
        throw std::invalid_argument("Check inputs");
    const int n=value.shape(0),m=value.shape(1);
    auto v=value.unchecked<2>(),f=fee.unchecked<2>();
    const S none=std::numeric_limits<S>::min();
    std::vector<std::pair<int,S>> wave{{0,0}};
    std::vector<S> best(cap+1,none);
    // Keep only addresses actually touched. No full-residual-cap scan per step.
    std::vector<int> used;
    std::vector<unsigned char> trace(n*(cap+1),255);
    S states=1,updates=0;
    for(int i=0;i<n;++i){
        used.clear();
        unsigned char* take=trace.data()+i*(cap+1);
        for(int j=0;j<m;++j){
            int c=f(i,j);
            if(c<0)throw std::invalid_argument("Negative price");
            if(c>cap)continue;
            int a=v(i,j);
            bool useful=true;
            for(int k=0;k<m;++k)
                if(f(i,k)<=c&&v(i,k)>=a&&(f(i,k)<c||v(i,k)>a||k<j)){
                    useful=false;
                    break;
                }
            if(!useful)continue;
            for(auto prev:wave){
                if(prev.first>cap-c)break;
                int t=prev.first+c;
                S z=prev.second+a;
                if(z>best[t]){
                    if(best[t]==none)used.push_back(t);
                    best[t]=z;take[t]=static_cast<unsigned char>(j);
                }
                ++updates;
            }
        }
        if(used.empty())throw std::invalid_argument("No feasible plan");
        wave.clear();
        // Sparse sort when few candidates are reachable, linear scan after crossover.
        if(used.size()*24<static_cast<std::size_t>(cap+1)){
            std::sort(used.begin(),used.end());
            for(int t:used){
                if(wave.empty()||best[t]>wave.back().second)wave.push_back({t,best[t]});
                best[t]=none;
            }
        }else{
            for(int t=0;t<=cap;++t)if(best[t]!=none){
                if(wave.empty()||best[t]>wave.back().second)wave.push_back({t,best[t]});
                best[t]=none;
            }
        }
        states+=wave.size();
    }
    int t=wave.back().first;
    I actions(n);
    for(int i=n-1;i>=0;--i){
        int j=trace[i*(cap+1)+t];
        if(j>=m)throw std::runtime_error("Internal optimum");
        actions.mutable_data()[i]=j;
        t-=f(i,j);
    }
    if(t)throw std::runtime_error("Internal price");
    return py::make_tuple(actions,wave.back().first,wave.back().second,states,updates);
}
PYBIND11_MODULE(_list_trade,m){m.def("trade",&trade);}
