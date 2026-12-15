// Charge indivisible paragraphs at their actual lengths. No reference labels.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <cmath>

namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
using B=py::array_t<bool>;
void check(const I& c,int cap){
    if(c.ndim()!=2 || c.size()<1 || cap<0 || cap>100000 || c.shape(1)*(cap+1)>50000000)
        throw std::invalid_argument("Check capacity or dimensions");
    const auto *v=c.data();
    for(py::ssize_t a=0;a<c.size();a++)if(v[a]<=0)throw std::invalid_argument("Need positive lengths");
}

py::tuple optimize(const I& c,const D& u,int cap,bool prune){
    check(c,cap);
    if(u.ndim()!=2 || u.shape(0)!=c.shape(0) || u.shape(1)!=c.shape(1))
        throw std::invalid_argument("Check values");
    int n=c.shape(0),p=c.shape(1);
    B out({n,p});
    D audit({n,7});
    auto pick=out.mutable_unchecked<2>();
    auto log=audit.mutable_unchecked<2>();
    std::vector<unsigned char> trace;
    std::vector<double> state;
    for(int q=0;q<n;q++){
        const int* costs=c.data(q);
        const double* z=u.data(q);
        std::vector<int> valid;
        for(int i=0;i<p;i++){
            pick(q,i)=false;
            if(!std::isfinite(z[i]) || z[i]<0 || z[i]>1e30)
                throw std::invalid_argument("Need finite nonnegative utilities");
            if(costs[i]<=cap && z[i]>0)valid.push_back(i);
        }
        double lower=0., upper=0., price=0.;
        if(prune){
            std::vector<int> ranked=valid;
            std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){
                return z[a]/costs[a]>z[b]/costs[b];
            });
            int left=cap;
            for(int i:ranked){
                if(costs[i]>left){
                    if(price==0.)price=z[i]/costs[i];
                }else{left-=costs[i];lower+=z[i];}
            }
        }
        upper=price*cap;
        for(int i:valid)upper+=std::max(0.,z[i]-price*costs[i]);
        int free=cap,fixed=0;
        const double slack=std::max(0.,upper-lower)+1e-10*std::max(1.,std::abs(upper));
        std::vector<int> active;
        for(int i:valid){
            const double r=z[i]-price*costs[i];
            if(prune && r>slack){
                pick(q,i)=true;
                free-=costs[i];++fixed;
            }else if(!prune || r>=-slack)active.push_back(i);
        }
        if(free<0)throw std::runtime_error("Invalid reduced budget");
        int width=free+1;
        state.assign(width,0.);
        trace.assign(active.size()*width,0);
        int transitions=0;
        for(int j=0;j<int(active.size());j++){
            int i=active[j],cost=costs[i];
            if(cost>free)continue;
            transitions+=width-cost;
            for(int s=free;s>=cost;--s){
                double v=state[s-cost]+z[i];
                if(v>state[s]){
                    state[s]=v;
                    trace[j*width+s]=1;
                }
            }
        }
        int rem=free;
        for(int j=int(active.size())-1;j>=0;--j)if(trace[j*width+rem]){
            int i=active[j];
            pick(q,i)=true;
            rem-=costs[i];
        }
        double achieved=0;
        for(int i=0;i<p;i++)if(pick(q,i))achieved+=z[i];
        log(q,0)=achieved;log(q,1)=upper;log(q,2)=lower;log(q,3)=cap-rem;
        log(q,4)=fixed;log(q,5)=active.size();log(q,6)=transitions;
    }
    return py::make_tuple(out,audit);
}

B take(const I& cost,const I& order,int cap,bool skip){
    check(cost,cap);
    if(order.ndim()!=2 || order.shape(0)!=cost.shape(0) || order.shape(1)!=cost.shape(1))
        throw std::invalid_argument("Check proposal order");
    int n=order.shape(0),p=order.shape(1);
    B out({n,p});
    auto mask=out.mutable_unchecked<2>();
    auto ids=order.unchecked<2>();
    auto c=cost.unchecked<2>();
    std::vector<int> last(p,-1);
    for(int q=0;q<n;q++){
        int rem=cap;
        for(int j=0;j<p;j++){
            int i=ids(q,j);
            if(i<0 || i>=p || last[i]==q)throw std::invalid_argument("Expected a permutation");
            last[i]=q;
            bool ok=c(q,i)<=rem;
            mask(q,i)=ok;
            if(ok)rem-=c(q,i);
            else if(!skip)rem=0;
        }
    }
    return out;
}
}
PYBIND11_MODULE(_reading_pack,m){
    m.def("optimize",&optimize);
    m.def("take",&take);
}
