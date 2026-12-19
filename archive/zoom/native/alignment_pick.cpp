// Optimize an ordered extract at a fixed budget and grid. The only reachable
// states retained per prefix are word count and last reference cut.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using Bits=std::uint64_t;
template<class T>
using Matrix=py::array_t<T,py::array::c_style | py::array::forcecast>;

static py::tuple pick(Matrix<double> table, Matrix<int> cost, Matrix<int> amount,
                       Matrix<int> status, int cap, double scale, bool additive,
                       bool monotone) {
    if(table.ndim()!=3 || table.shape(0)<1 || table.shape(0)>63 ||
       table.shape(1)!=table.shape(2) || table.shape(1)<2 || table.shape(1)>129 ||
       cap<0 || cap>2048 || !(scale>0.) || !std::isfinite(scale))
        throw std::invalid_argument("Check response dimensions");
    const int n=int(table.shape(0)),m=int(table.shape(1)),k=m-1;
    const int d=additive?1:m;
    const int count=(cap+1)*d;
    for(auto *v:{&cost,&amount,&status})
        if(v->ndim()!=1 || v->size()!=n)throw std::invalid_argument("Invalid costs");
    const int *c=cost.data(),*w=amount.data(),*s=status.data();
    int base=0;
    for(int i=0;i<n;++i) {
        if(c[i]<1 || c[i]>1000000 || w[i]<0 || w[i]>1000000 || s[i]<-1 || s[i]>1)
            throw std::invalid_argument("Invalid consumption");
        if(s[i]==1) base+=c[i];
    }
    if(base>cap)throw std::invalid_argument("Impossible requirements");
    const double neg=-std::numeric_limits<double>::infinity();
    std::vector<double> value(count);
    std::vector<Bits> keys(count);
    long long edges=0;
    int rounds=0,words=0;
    Bits selected=0;
    double lambda=0.,gap=0.,share=0.;
    for(;rounds<72;) {
        ++rounds;
        std::fill(value.begin(),value.end(),neg);
        std::fill(value.begin(),value.begin()+d,0.);
        std::fill(keys.begin(),keys.begin()+d,0);
        int smallest=0,largest=0;
        for(int i=0;i<n;++i) {
            if(s[i]<0 || c[i]>cap)continue;
            const double *u=table.data()+i*m*m;
            const double penalty=w[i]*lambda;
            int next=std::min(largest+c[i],cap);
            // Descending word cost means no later recurrence can reuse a sentence.
            for(int t=next;t>=smallest;--t) {
                double *out=value.data()+t*d;
                Bits *which=keys.data()+t*d;
                if(s[i]==1)std::fill(out,out+d,neg);
                if(t<smallest+c[i])continue;
                int a=(t-c[i])*d;
                if(value[a]==neg)continue; // Any reachable budget has all cuts, including zero.
                if(additive) {
                    double v=value[a]+u[k]-penalty;
                    ++edges;
                    if(v>out[0]){out[0]=v;which[0]=keys[a]|(Bits(1)<<i);}
                    continue;
                }
                auto search=[&](int z,int lo,int hi){
                    double best=neg;int win=lo;
                    for(int j=lo;j<=std::min(hi,z);++j) {
                        ++edges;
                        double v=value[a+j]+u[j*m+z];
                        if(v>best){best=v;win=j;}
                    }
                    best-=penalty;
                    if(best>out[z]){out[z]=best;which[z]=keys[a+win]|(Bits(1)<<i);}
                    return win;
                };
                if(!monotone)for(int z=0;z<m;++z)search(z,0,z);
                else {
                    auto pieces=[&](auto &self,int left,int right,int low,int high)->void {
                        if(left>right)return;
                        int mid=(left+right)/2;
                        int at=search(mid,low,high);
                        self(self,left,mid-1,low,at);
                        self(self,mid+1,right,at,high);
                    };
                    pieces(pieces,0,k,0,k);
                }
            }
            largest=next;
            if(s[i]==1)smallest+=c[i];
        }
        double best=neg;
        for(int j=smallest;j<=largest;++j) {
            int p=(j+1)*d-1;
            if(value[p]>best){best=value[p];selected=keys[p];words=j;}
        }
        if(!std::isfinite(best))throw std::logic_error("No feasible extract");
        double tokens=0.;
        for(int j=0;j<n;++j)if(selected&(Bits(1)<<j))tokens+=w[j];
        gap=best-lambda*scale;
        share=lambda+gap/(scale+tokens);
        if(gap<-1.e-9)throw std::logic_error("Invalid fractional step");
        if(gap<=1.e-11*std::max(1.,std::abs(best)))break;
        lambda=share;
    }
    if(rounds>=72)throw std::logic_error("Unfinished quotient solve");
    Matrix<int> chosen(__builtin_popcountll(selected));
    int a=0;
    for(int j=0;j<n;++j)if(selected&(Bits(1)<<j)) chosen.mutable_data()[a++]=j;
    return py::make_tuple(chosen,words,share,rounds,edges,gap/scale);
}

PYBIND11_MODULE(_alignment_pick, m) {
    m.def("pick",&pick);
}
