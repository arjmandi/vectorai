// An integer objective at every local cost. The dual price can be integer too:
// any price gives a valid reduced-cost cut followed by exact optimization.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
using Z=std::int64_t;
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;

static py::tuple choose(Buf<Z> menu, Buf<int> minimum, int budget, bool tight) {
    auto v=menu.unchecked<2>();
    auto low=minimum.unchecked<1>();
    if(v.shape(0)<1 || v.shape(0)>256 || v.shape(1)<1 || v.shape(1)>8193 ||
       low.shape(0)!=v.shape(0) || budget<0)
        throw std::invalid_argument("Check menu size");
    const int d=v.shape(0),limit=v.shape(1)-1;
    budget=std::min(budget,d*limit);
    Z high=1;
    int mandatory=0;
    std::vector<std::vector<int>> items(d);
    for(int j=0;j<d;++j) {
        if(low(j)<0 || low(j)>limit) throw std::invalid_argument("Invalid floor");
        mandatory+=low(j);
        for(int a=low(j);a<=limit;++a) {
            if(v(j,a)<0 || v(j,a)>(Z(1)<<40))
                throw std::invalid_argument("Integer value outside supported range");
            if(items[j].empty() || v(j,a)>v(j,items[j].back())) items[j].push_back(a);
        }
        high=std::max(high,v(j,items[j].back())+1);
    }
    if(mandatory>budget) throw std::invalid_argument("Cannot meet all quotation floors");
    Buf<int> result(d); auto which=result.mutable_unchecked<1>();
    Z price=0,upper=0,lower=0,achieved=0,states=0;
    int size=0,kept=0,spent=0;
    {
        py::gil_scoped_release release;
        std::vector<int> best(d);
        auto demand = [&](Z fee) {
            int required=0;
            for(int j=0;j<d;++j) {
                int choice=items[j].front();
                Z value=v(j,choice)-fee*choice;
                for(int a:items[j]) {
                    const Z candidate=v(j,a)-fee*a;
                    if(candidate>value){value=candidate; choice=a;}
                }
                best[j]=choice; required+=choice;
            }
            return required;
        };
        if(demand(0)>budget) {
            Z lo=0;
            while(high-lo>1) {
                const Z mid=lo+(high-lo)/2;
                if(demand(mid)>budget) lo=mid; else high=mid;
            }
            price=high;
        }
        int spare=budget-demand(price);
        if(spare<0) throw std::logic_error("Expected a feasible dual choice");
        Z step=0;
        for(int j=0;j<d;++j) {
            lower+=v(j,best[j]);
            for(int a:items[j]) {
                if(a>best[j]+spare) break;
                step=std::max(step,v(j,a)-v(j,best[j]));
            }
        }
        upper=lower+price*spare;
        lower+=step;
        if(lower>upper) throw std::logic_error("Invalid bound");
        int room=budget,maxcost=0;
        std::vector<int> flexible;
        for(int j=0;j<d;++j) {
            auto& row=items[j]; size+=int(row.size());
            if(tight) {
                const Z floor=v(j,best[j])-price*best[j]-(upper-lower);
                row.erase(std::remove_if(row.begin(),row.end(),
                    [&](int a){return v(j,a)-price*a<floor;}),row.end());
            }
            if(row.empty()) throw std::logic_error("Inconsistent quote row");
            room-=row.front();maxcost+=row.back()-row.front();
            kept+=int(row.size());
            which(j)=row.front();
            if(row.size()>1) flexible.push_back(j);
        }
        room=std::min(room,maxcost);
        if(room<0 || Z(room+1)*flexible.size()>50000000)
            throw std::invalid_argument("Residual menu too large");
        const int stride=room+1;
        std::vector<Z> old(stride,-1),current(stride);
        std::vector<std::uint16_t> via(flexible.size()*stride,0);
        old[0]=0;
        int available=0;
        for(size_t h=0;h<flexible.size();++h) {
            int j=flexible[h];
            auto& row=items[j];
            const int end=std::min(room,available+row.back()-row.front());
            std::fill(current.begin(),current.begin()+end+1,-1);
            for(int a:row) {
                const int charge=a-row.front();
                if(charge>room) break;
                const int n=std::min(available,room-charge)+1;
                states+=n;
                for(int r=0;r<n;++r) {
                    if(old[r]<0) continue;
                    Z value=old[r]+v(j,a);
                    if(value>current[r+charge]) {
                        current[r+charge]=value;
                        via[h*stride+r+charge]=std::uint16_t(a);
                    }
                }
            }
            available=end; old.swap(current);
        }
        int end=int(std::max_element(old.begin(),old.begin()+available+1)-old.begin());
        for(int h=int(flexible.size())-1;h>=0;--h) {
            int j=flexible[h];
            which(j)=via[Z(h)*stride+end];
            end-=which(j)-items[j].front();
        }
        if(end) throw std::logic_error("Broken menu trace");
        for(int j=0;j<d;++j) {
            spent+=which(j);
            achieved+=v(j,which(j));
        }
        if(spent>budget || achieved<lower || achieved>upper)
            throw std::logic_error("Invalid choice");
    }
    return py::make_tuple(result,achieved,lower,upper,price,size,kept,states);
}
}
PYBIND11_MODULE(_menus,m) {m.def("choose",&choose);}
