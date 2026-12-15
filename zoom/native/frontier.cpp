// Static counterfactuals for one book, and an empirical price frontier.
// No review forecasts or decisions are trained here.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T>
using Matrix=py::array_t<T, py::array::c_style | py::array::forcecast>;

static py::tuple schedules(Matrix<int> order, Matrix<int> cost, Matrix<unsigned> hit,
                           Matrix<int> budget, int depth) {
    if(order.ndim()!=2 || order.size()<1 || cost.ndim()!=2 || hit.ndim()!=2 ||
       cost.shape(0)!=order.shape(0) || cost.shape(1)!=order.shape(1) ||
       hit.shape(0)!=order.shape(0) || hit.shape(1)!=order.shape(1) ||
       budget.ndim()!=1 || budget.size()<1 || depth<1 || depth>order.shape(1))
        throw std::invalid_argument("Check static shapes");
    int n=int(order.shape(0)),m=int(order.shape(1)),p=int(budget.size());
    const int *b=budget.data();
    for(int k=0;k<p;++k)
        if(b[k]<1 || b[k]>100000000 || (k>0 && b[k]<=b[k-1]))
            throw std::invalid_argument("Need increasing budgets");
    Matrix<int> spend({n,depth+2*p});
    Matrix<unsigned> exposure({n,depth+2*p});
    std::vector<int> seen(m,-1);
    std::vector<int> fee(m),minimum(m+1,1000000001);
    std::vector<unsigned> bits(m);
    for(int r=0;r<n;++r) {
        const int *o=order.data()+r*m;
        auto *amount=spend.mutable_data()+r*(depth+2*p);
        auto *mask=exposure.mutable_data()+r*(depth+2*p);
        for(int i=m-1;i>=0;--i) {
            int a=o[i];
            if(a<0 || a>=m || seen[a]==r) throw std::invalid_argument("Need a permutation");
            seen[a]=r;
            fee[i]=cost.data()[r*m+a];
            if(fee[i]<1 || fee[i]>100000000) throw std::invalid_argument("Invalid price");
            bits[i]=hit.data()[r*m+a];
            minimum[i]=std::min(fee[i],minimum[i+1]);
        }
        // Prefix fixed depth, with a final hard ceiling per answer.
        int used=0; unsigned found=0;
        bool open=true;
        for(int i=0;i<depth;++i) {
            open=open && fee[i]<=b[p-1]-used;
            if(open) { used+=fee[i];found|=bits[i]; }
            amount[i]=used;mask[i]=found;
        }
        int j=0;
        used=0;found=0;
        for(int k=0;k<p;++k) {
            // Fixed cut on a strict prefix of at most 'depth' paragraphs.
            while(j<depth && fee[j]<=b[k]-used) {used+=fee[j];found|=bits[j];++j;}
            amount[depth+k]=used;mask[depth+k]=found;
            // Each greedy fill starts from an empty answer. No charge for retractions.
            int bought=0;unsigned fresh=0;
            for(int i=0;i<m && minimum[i]<=b[k]-bought;++i) {
                if(fee[i]>b[k]-bought) continue;
                bought+=fee[i];fresh|=bits[i];
            }
            amount[depth+p+k]=bought;mask[depth+p+k]=fresh;
        }
    }
    return py::make_tuple(spend,exposure);
}

static py::tuple frontier(Matrix<double> cost,Matrix<double> score,Matrix<double> quota) {
    if(cost.ndim()!=2 || score.ndim()!=2 || quota.ndim()!=2 ||
       cost.shape(0)!=score.shape(0) || cost.shape(0)!=quota.shape(0) ||
       cost.shape(1)!=score.shape(1) || cost.size()<1 || quota.shape(1)<1)
        throw std::invalid_argument("Check frontier shapes");
    int n=int(cost.shape(0)), m=int(cost.shape(1)), k=int(quota.shape(1));
    std::vector<int> order(m),top;
    Matrix<double> value({n,k}),weight({n,k});
    Matrix<int> left({n,k}),right({n,k});
    for(int r=0;r<n;++r) {
        auto x=cost.data()+r*m,y=score.data()+r*m;
        for(int i=0;i<m;++i) {
            if(!std::isfinite(x[i]) || !std::isfinite(y[i]) || x[i]<0)
                throw std::invalid_argument("Non-finite or negative observation cost");
            order[i]=i;
        }
        std::sort(order.begin(),order.end(),[&](int a,int b) {
            if(x[a]!=x[b]) return x[a]<x[b];
            return y[a]>y[b] || (y[a]==y[b] && a<b);
        });
        top.clear();
        for(int i:order) {
            if(!top.empty() && y[i]<=y[top.back()]) continue;
            while(top.size()>=2) {
                int a=top[top.size()-2],b=top.back();
                long double lhs=(long double)(y[b]-y[a])*(x[i]-x[b]);
                long double rhs=(long double)(y[i]-y[b])*(x[b]-x[a]);
                if(lhs>rhs) break;
                top.pop_back();
            }
            top.push_back(i);
        }
        for(int j=0;j<k;++j) {
            int index=r*k+j;
            double target=quota.data()[index];
            if(!std::isfinite(target) || target<x[top.front()])
                throw std::invalid_argument("Infeasible budget");
            auto it=std::upper_bound(top.begin(),top.end(),target,[&](double v,int t){return v<x[t];});
            int a=*(it-1),b=it==top.end()?a:*it;
            double w=a==b?0.0:(target-x[a])/(x[b]-x[a]);
            left.mutable_data()[index]=a;
            right.mutable_data()[index]=b;
            weight.mutable_data()[index]=w;
            value.mutable_data()[index]=y[a]+w*(y[b]-y[a]);
        }
    }
    return py::make_tuple(value,left,right,weight);
}
PYBIND11_MODULE(_frontier, m) {
    m.def("schedules",&schedules);
    m.def("frontier",&frontier);
}
