// Track log marginal probabilities directly. Very small observations remain comparable.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <numeric>
#include <limits>
#include <vector>
#include <stdexcept>
namespace py=pybind11;
namespace {
template<class T> using Vec=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=double;
constexpr D none=-std::numeric_limits<D>::infinity();

D addlog(D a,D b) {
    if(a<b) std::swap(a,b);
    return b==none?a:a+std::log1p(std::exp(b-a));
}
D softplus(D x){
    return std::max(x,0.)+std::log1p(std::exp(-std::abs(x)));
}
D logplus(D x){
    return x<-37.?x:std::log(softplus(x));
}
struct Edge {D p,v,d;};

py::tuple path(Vec<D> a,Vec<D> b,Vec<D> value,Vec<int> order){
    auto p=a.unchecked<2>(),q=b.unchecked<2>();
    auto w=value.unchecked<1>();
    auto ids=order.unchecked<1>();
    if(p.shape(0)<1||p.shape(0)>4000000||p.shape(1)<1||p.shape(1)>256||
       p.shape(0)!=q.shape(0)||p.shape(1)!=q.shape(1)||
       a.size()>20000000||ids.shape(0)!=p.shape(0)||w.shape(0)!=p.shape(1))
        throw std::invalid_argument("Check layout of Markov observations");
    const int n=p.shape(0),m=p.shape(1);
    Vec<D> out({3,n}), loss(n);
    auto h=out.mutable_unchecked<2>();
    auto single=loss.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        std::vector<Edge> v((n+1)*m);
        std::vector<D> rem(m,0.),total(m,0.),estimate(m,0.),mass(m,0.);
        std::vector<D> standard(m,none),logscale(m,none),partial(m,none);
        std::vector<int> next(n+1),prev(n+1);
        for(int i=0;i<n;++i){
            next[i]=i+1;prev[i]=i-1;
            for(int j=0;j<m;++j){
                D x=p(i,j),y=q(i,j);
                if(!(0.<=x&&x<=y&&y<1.)) throw std::invalid_argument("Check transition");
                estimate[j]=x+(y-x)*estimate[j];
                mass[j]+=estimate[j];
                total[j]-=std::log1p(-x);
            }
        }
        prev[n]=n-1;
        for(int j=0;j<m;++j){
            if(!(w(j)>=0. && w(j)<=1.e8)) throw std::invalid_argument("Check values");
            v[n*m+j]={0.,1.,0.};
            if(w(j)>0 && total[j]>0.){
                standard[j]=std::log(w(j))-std::log(-std::expm1(-total[j]));
                logscale[j]=std::log(w(j))-std::log(total[j]);
                partial[j]=std::log(w(j))-std::log(mass[j]);
            }
        }
        std::fill(estimate.begin(),estimate.end(),0.);
        for(int i=0;i<n;++i){
            D marginal=none,delta=0.;
            for(int j=0;j<m;++j){
                D x=p(i,j),y=q(i,j);
                v[i*m+j]={x,1.-y,y-x};
                estimate[j]=x+(y-x)*estimate[j];
                if(estimate[j]>0. && standard[j]!=none){
                    marginal=addlog(marginal,partial[j]+std::log(estimate[j]));
                    delta+=w(j)*(estimate[j]/(-std::expm1(-total[j])));
                }
            }
            single(i)=delta;
            h(2,i)=marginal;
        }
        for(int t=0;t<n;++t){
            int i=ids(t);
            if(i<0||i>=n||next[i]<0) throw std::invalid_argument("Need a permutation");
            int s=prev[i],r=next[i];
            if(s>=0) next[s]=r;
            prev[r]=s;
            next[i]=-1;
            for(int j=0;j<m;++j){
                Edge& x=v[i*m+j];
                Edge& y=v[r*m+j];
                D z=x.p>0.?std::log(x.p)-std::log(x.v+x.d)+std::log(y.v)-std::log(y.v+y.d):none;
                y={y.p+y.d*x.p, y.v+y.d*x.v, y.d*x.d};
                x.p=z;
            }
        }
        // h(2,.) uses original document order until this copy.
        std::vector<D> utility(n);
        for(int t=0;t<n;++t) utility[t]=h(2,ids(t));
        for(int t=n-1;t>=0;--t){
            D full=none,progress=none;
            for(int j=0;j<m;++j){
                D z=v[ids(t)*m+j].p;
                if(z==none||standard[j]==none) continue;
                // For g=softplus(z), log(1-exp(-g))=-softplus(-z).
                full=addlog(full,standard[j]-rem[j]-softplus(-z));
                progress=addlog(progress,logscale[j]+logplus(z));
                rem[j]+=softplus(z);
            }
            h(0,t)=full;
            h(1,t)=progress;
            h(2,t)=utility[t];
        }
    }
    return py::make_tuple(out,loss);
}

py::tuple knots(Vec<D> logmass,Vec<int64_t> price){
    auto h=logmass.unchecked<1>();
    auto c=price.unchecked<1>();
    const int n=h.shape(0);
    if(n<=0 || c.shape(0)!=n || n>4000000)
        throw std::invalid_argument("One price per step");
    Vec<D> mass(n), slope(n);
    Vec<int> end(n);
    std::vector<int64_t> sum(n);
    auto a=mass.mutable_unchecked<1>();
    auto z=slope.mutable_unchecked<1>();
    auto e=end.mutable_unchecked<1>();
    int k=0;
    for(int i=0;i<n;++i){
        if(c(i)<=0 || c(i)>2147483647LL ||
          (!std::isfinite(h(i)) && h(i)!=none)) throw std::invalid_argument("Invalid increment");
        D v=h(i);
        int64_t charge=c(i);
        D u=v-std::log(D(charge));
        while(k && z(k-1)<=u){
            --k;
            charge+=sum[k];
            v=addlog(v,a(k));
            u=v-std::log(D(charge));
        }
        z(k)=u; a(k)=v; sum[k]=charge; e(k)=i+1;
        ++k;
    }
    Vec<int> stops(k);
    Vec<D> rates(k);
    std::copy_n(end.data(),k,stops.mutable_data());
    std::copy_n(slope.data(),k,rates.mutable_data());
    return py::make_tuple(stops,rates);
}
}
PYBIND11_MODULE(_claim_log,m){
    m.def("all",&path);
    m.def("hull",&knots);
}
