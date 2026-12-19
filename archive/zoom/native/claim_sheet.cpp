// Generic hard-cost solver for one common selection under several attractive chains.
// Arc [s,i) selects exactly one consecutive run ending at the next missing site i.
// Each arc stores a vector of log gains, one per question, relative to the empty display.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
template<class T> using Array=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=double;
using I=int;
constexpr double NEG=-std::numeric_limits<double>::infinity();

struct Board {
    int n,m;
    std::vector<D> gain;
    std::vector<int64_t> cost;

    size_t pos(int s,int i) const {
        return size_t(i*(i+1)/2+s)*m;
    }
    Board(Array<D> zero,Array<D> one,Array<int64_t> words) {
        auto p=zero.unchecked<2>();
        auto q=one.unchecked<2>();
        auto c=words.unchecked<1>();
        if(p.shape(0)<1 || p.shape(0)>4096 || p.shape(1)<1 || p.shape(1)>256 ||
           p.shape(0)!=q.shape(0) || p.shape(1)!=q.shape(1) ||
           p.shape(0)!=c.shape(0) || (p.shape(0)+1)*(p.shape(0)+1)*p.shape(1)>16000000)
            throw std::invalid_argument("Check document shape");
        n=p.shape(0); m=p.shape(1);
        cost.assign(n+1,0);
        gain.assign(pos(n,n)+m,0.);
        for(int i=0;i<n;++i){
            if(c(i)<1 || c(i)>2147483647LL) throw std::invalid_argument("Invalid word cost");
            cost[i+1]=cost[i]+c(i);
            for(int j=0;j<m;++j)
                if(!(0.<=p(i,j) && p(i,j)<=q(i,j) && q(i,j)<1.))
                    throw std::invalid_argument("Attractive chain required");
        }
        py::gil_scoped_release release;
        // Front of a run starts beside a forced zero. Keep both masses so a very
        // small probability of zero is not lost by subtracting a near-unit number.
        for(int s=0;s<n;++s){
            std::vector<D> on(m,0.),off(m,1.);
            for(int i=s;i<n;++i){
                D* v=&gain[pos(s,i+1)];
                const D* last=&gain[pos(s,i)];
                for(int j=0;j<m;++j){
                    D a=off[j]*p(i,j)+on[j]*q(i,j);
                    D b=off[j]*(1.-p(i,j))+on[j]*(1.-q(i,j));
                    D u=i+1==n?0.:p(i+1,j);
                    D h=i+1==n?0.:q(i+1,j);
                    v[j]=last[j]+std::log1p((a/b)*((1.-h)/(1.-u)));
                    on[j]=a;off[j]=b;
                }
            }
        }
    }

    Array<D> evaluate(Array<bool> mask) const {
        auto x=mask.unchecked<2>();
        if(x.shape(1)!=n) throw std::invalid_argument("Check span selection");
        Array<D> values({(int)x.shape(0),m});
        auto a=values.mutable_unchecked<2>();
        py::gil_scoped_release release;
        for(int r=0;r<x.shape(0);++r){
            int s=0;
            D* out=&a(r,0);
            std::fill_n(out,m,0.);
            for(int i=0;i<=n;++i){
                if(i==n || !x(r,i)){
                    const D* v=&gain[pos(s,i)];
                    for(int j=0;j<m;++j) out[j]+=v[j];
                    s=i+1;
                }
            }
        }
        return values;
    }

    // Forced inclusion and exclusion for every site. Every display can be split
    // either at the excluded site, or on its unique purchased run containing the site.
    py::tuple sensitivity(Array<D> weights,Array<int> locks,int cap) const {
        auto z=weights.unchecked<1>();
        auto l=locks.unchecked<1>();
        if(l.shape(0)!=n || z.shape(0)!=m || cap<0)
            throw std::invalid_argument("Check forced alternatives");
        int64_t required=0;
        for(int i=0;i<n;++i){
            if(l(i)<-1 || l(i)>1) throw std::invalid_argument("Bad lock");
            if(l(i)>0) required+=cost[i+1]-cost[i];
        }
        for(int j=0;j<m;++j)
            if(!std::isfinite(z(j)) || z(j)<0. || z(j)>1.e100)
                throw std::invalid_argument("Invalid coefficients");
        const int B=int(std::min<int64_t>(cost[n],cap));
        if((int64_t(B)+1)*(n+2)>10000000 || required>cap)
            throw std::invalid_argument("Check bound and workspace");
        const int H=B+1;
        Array<D> opt({2,n});
        Array<bool> shown(n);
        auto out=opt.mutable_unchecked<2>();
        auto view=shown.mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            std::vector<D> fwd((n+2)*H,NEG),back((n+2)*H,NEG);
            std::vector<I> parent((n+2)*H,-1);
            std::fill_n(fwd.data(),H,0.);
            std::fill_n(back.data()+(n+1)*H,H,0.);
            std::fill_n(&out(0,0),2*n,NEG);
            std::fill_n(&view(0),n,false);
            struct Arc {int s; int cost; D value;};
            std::vector<std::vector<Arc>> arcs(n+1);
            for(int i=0;i<=n;++i){
                if(i<n && l(i)>0) continue;
                D* here=fwd.data()+(i+1)*H;
                I* prev=parent.data()+(i+1)*H;
                for(int s=i;s>=0;--s){
                    if(s<i && l(s)<0) break;
                    if(cost[i]-cost[s]>B) break;
                    if(s && l(s-1)>0) continue;
                    const int charge=int(cost[i]-cost[s]);
                    const D* terms=&gain[pos(s,i)];
                    D g=0.;
                    for(int j=0;j<m;++j) g+=z(j)*terms[j];
                    arcs[i].push_back({s,charge,g});
                    const D* past=fwd.data()+s*H;
                    for(int k=charge;k<=B;++k){
                        const D x=past[k-charge]+g;
                        if(x>here[k]){here[k]=x;prev[k]=s;}
                    }
                }
            }
            for(int i=n,b=B;i>=0;){
                const int s=parent[(i+1)*H+b];
                if(s<0 || s>i) throw std::runtime_error("Invalid traceback");
                std::fill_n(&view(0)+s,i-s,true);
                b-=cost[i]-cost[s];
                i=s-1;
            }
            for(int i=n;i>=0;--i){
                if(i<n && l(i)>0) continue;
                const D* tail=back.data()+(i+1)*H;
                // Forced omission of i. The tables exclude the cost of the missing site.
                if(i<n){
                    const D* prefix=fwd.data()+(i+1)*H;
                    D best=NEG;
                    for(int b=0;b<=B;++b) best=std::max(best,prefix[b]+tail[B-b]);
                    out(0,i)=best;
                }
                for(auto& step:arcs[i]){
                    int s=step.s,a=step.cost;
                    D* front=back.data()+s*H;
                    const D* prefix=fwd.data()+s*H;
                    D v=NEG;
                    for(int b=a;b<=B;++b){
                        D u=tail[b-a]+step.value;
                        front[b]=std::max(front[b],u);
                        v=std::max(v,u+prefix[B-b]);
                    }
                    // Integer costs imply i-s <= B for each feasible arc.
                    for(int j=s;j<i;++j) out(1,j)=std::max(out(1,j),v);
                }
            }
        }
        return py::make_tuple(opt,shown);
    }

    // dp(s,b) has processed the first s positions, the last of which was missing.
    // The fictitious first and last boundaries are always missing. A row is ineligible
    // when its terminal site must appear. No selected run can cross a forbidden site.
    py::tuple solve(Array<D> weights,Array<int> locks,Array<int> limits,D price) const {
        auto z=weights.unchecked<2>();
        auto l=locks.unchecked<1>();
        auto cap=limits.unchecked<1>();
        if(l.shape(0)!=n || z.shape(1)!=m || z.shape(0)<1 || z.shape(0)>8192 ||
           cap.shape(0)<1 || cap.shape(0)>8192 || !std::isfinite(price) || price<0.)
            throw std::invalid_argument("Incompatible schedule");
        int64_t required=0;
        for(int i=0;i<n;++i){
            if(l(i)<-1 || l(i)>1) throw std::invalid_argument("Bad lock");
            if(l(i)>0) required+=cost[i+1]-cost[i];
        }
        int B=0;
        const int R=z.shape(0),K=cap.shape(0);
        for(int k=0;k<K;++k){
            if(cap(k)<required) throw std::invalid_argument("The requested set cannot fit");
            B=std::max(B,int(std::min<int64_t>(cost[n],cap(k))));
        }
        if((int64_t(B)+1)*(n+2)>10000000 || int64_t(R)*K*n>30000000)
            throw std::invalid_argument("Path workspace too large");
        for(int t=0;t<R;++t) for(int j=0;j<m;++j)
            if(!std::isfinite(z(t,j)) || z(t,j)<0. || z(t,j)>1e100)
                throw std::invalid_argument("Use bounded nonnegative coefficients");
        if(price>1e100) throw std::invalid_argument("Price too large");
        Array<D> opt({R,K});
        Array<bool> path({R,K,n});
        auto value=opt.mutable_unchecked<2>();
        auto out=path.mutable_unchecked<3>();
        {
            py::gil_scoped_release release;
            std::vector<int> parent((n+2)*(B+1),-1);
            std::vector<D> dp((n+2)*(B+1),NEG);
            std::vector<int> first(n+1),last(n+1);
            for(int i=0,begin=0,allowed=0;i<=n;++i){
                if(i>0 && l(i-1)<0) begin=i;
                while(begin<i && cost[i]-cost[begin]>B) ++begin;
                first[i]=begin;
                allowed=i;
                while(allowed>begin && l(allowed-1)>0) --allowed;
                last[i]=allowed;
            }
            for(int t=0;t<R;++t){
                std::fill_n(dp.data(),B+1,0.);
                for(int i=0;i<=n;++i){
                    if(i<n && l(i)>0) continue;
                    D* here=dp.data()+(i+1)*(B+1);
                    I* prev=parent.data()+(i+1)*(B+1);
                    std::fill_n(here,B+1,NEG);
                    for(int s=last[i];s>=first[i];--s){
                        if(s>0 && l(s-1)>0) continue;
                        const int charge=cost[i]-cost[s];
                        const D* terms=&gain[pos(s,i)];
                        D g=-price*charge;
                        for(int j=0;j<m;++j) g+=z(t,j)*terms[j];
                        const D* past=dp.data()+s*(B+1);
                        for(int k=charge;k<=B;++k){
                            const D x=past[k-charge]+g;
                            if(x>here[k]){here[k]=x;prev[k]=s;}
                        }
                    }
                }
                for(int r=0;r<K;++r){
                    int b=std::min(B,cap(r));
                    bool* mask=&out(t,r,0);
                    std::fill_n(mask,n,false);
                    const D optimum=dp[(n+1)*(B+1)+b];
                    if(!std::isfinite(optimum)) throw std::runtime_error("No feasible display");
                    value(t,r)=optimum;
                    for(int i=n;i>=0;){
                        int s=parent[(i+1)*(B+1)+b];
                        if(s<0 || s>i) throw std::runtime_error("Invalid traceback");
                        std::fill(mask+s,mask+i,true);
                        b-=cost[i]-cost[s];
                        i=s-1;
                    }
                }
            }
        }
        return py::make_tuple(opt,path);
    }
};
}
PYBIND11_MODULE(_claim_sheet,m){
    py::class_<Board>(m,"Board")
        .def(py::init<Array<D>,Array<D>,Array<int64_t>>())
        .def("evaluate",&Board::evaluate)
        .def("sensitivity",&Board::sensitivity)
        .def("solve",&Board::solve);
}
