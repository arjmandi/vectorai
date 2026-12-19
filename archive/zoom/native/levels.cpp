// Hierarchy of complete intervals. Half-open spans use row-local coordinates.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
struct Mark { int lo, hi; double mass; };
struct Site { int id; double cost, unary; };
struct Part {
    std::vector<Site> s;
    std::vector<Mark> v;
    int depth = 1;
    void put(int a, int b, double value) {
        if (value == 0.) return;
        if (a+1 == b) s[a].unary += value;
        else v.push_back({a,b,value});
    }
};
constexpr double neg = -std::numeric_limits<double>::infinity();

struct Scratch {
    std::vector<int> head, next, parent, chosen;
    std::vector<double> prefix, left, seen, best, difference;

    // dp[r] is the best price-adjusted payoff through r-1.
    // For a last run [l,r), the accumulated reward starting before l is
    // independent of r once r-l >= max_interval_length. Maintain the best
    // compensated prefix for all such starts. Evaluate shorter suffixes directly.
    double separate(const Part& p, double g) {
        const int n = int(p.s.size());
        head.assign(n+1,-1); next.resize(p.v.size());
        parent.assign(n+1,-1); chosen.assign(n+1,0);
        prefix.assign(n+1,0.); left.assign(n+1,0.);
        seen.assign(n,0.); best.assign(n+1,0.);
        int width=1;
        for (int j=0; j<int(p.v.size()); ++j) {
            const auto& e=p.v[j];
            next[j]=head[e.hi]; head[e.hi]=j; left[e.lo+1]+=e.mass;
            width=std::max(width,e.hi-e.lo);
        }
        double full=0., greatest=neg;
        int previous=-1;
        for (int r=1;r<=n;++r) {
            prefix[r]=prefix[r-1]+p.s[r-1].unary-g*p.s[r-1].cost;
            left[r]+=left[r-1];
            for(int j=head[r];j>=0;j=next[j]){
                const auto& e=p.v[j];
                seen[e.lo]+=e.mass;
                full+=e.mass;
            }
            double value=best[r-1];
            int start=-1;
            const int cut=r-width;
            if(cut>=0){
                double a=best[cut]-prefix[cut]-left[cut];
                if(a>greatest){greatest=a;previous=cut;}
                double proposal=greatest+prefix[r]+full;
                if(proposal>value){value=proposal;start=previous;}
            }
            double gain=0.;
            for(int k=r-1;k>cut && k>=0;--k){
                gain+=seen[k];
                double proposal=best[k]+(prefix[r]-prefix[k])+gain;
                if(proposal>value){value=proposal;start=k;}
            }
            parent[r]=start;
            best[r]=value;
        }
        for(int r=n;r>0;){
            int k=parent[r];
            if(k<0){--r;continue;}
            for(int i=k;i<r;++i)chosen[i+1]=1;
            r=k;
        }
        std::partial_sum(chosen.begin(),chosen.end(),chosen.begin());
        return best[n];
    }
};

struct Log { int calls=0, depth=0, decisions=0, blocks=0; double units=0, marks=0; };

Log calculate(Part&& root, double *out, double tol, bool separate) {
    std::vector<Part> jobs;
    Scratch w;
    Log log;
    jobs.emplace_back(std::move(root));
    while(!jobs.empty()){
        Part p=std::move(jobs.back()); jobs.pop_back();
        int n=int(p.s.size());
        log.calls++;log.depth=std::max(log.depth,p.depth);
        log.units+=n;log.marks+=p.v.size();
        if(p.v.empty()){
            for(const auto& site:p.s) out[site.id]=site.unary/site.cost;
            log.blocks+=n;
            continue;
        }
        if(separate){
            w.difference.assign(n+1,0.);
            // Count intervals crossing the gap before each site, including
            // overlapping intervals and single-site intersections.
            for(const auto& e:p.v){
                w.difference[e.lo+1]+=1.;
                w.difference[e.hi]-=1.;
            }
            int labels=0; double open=0;
            w.parent.resize(n);
            for(int i=0;i<n;++i){
                open+=w.difference[i];
                if(open==0)++labels;
                w.parent[i]=labels-1;
            }
            if(labels>1){
                std::vector<Part> groups(labels);
                std::vector<int> offsets(labels,-1);
                for(int i=0;i<n;++i){
                    int j=w.parent[i];
                    if(offsets[j]<0)offsets[j]=i;
                    groups[j].s.push_back(p.s[i]);
                }
                for(const auto& e:p.v){
                    int j=w.parent[e.lo], left=offsets[j];
                    groups[j].v.push_back({e.lo-left,e.hi-left,e.mass});
                }
                for(auto& child:groups){
                    child.depth=p.depth+1;
                    if(child.v.empty()){
                        for(const auto& site:child.s) out[site.id]=site.unary/site.cost;
                        log.blocks+=int(child.s.size());
                    }else jobs.emplace_back(std::move(child));
                }
                continue;
            }
        }
        double cost=0, value=0, size=0;
        for(const auto& site:p.s){
            cost+=site.cost; value+=site.unary; size+=std::abs(site.unary);
        }
        for(const auto& e:p.v){ value+=e.mass;size+=e.mass; }
        double g=value/cost;
        double gap=w.separate(p,g);
        log.decisions++;
        const auto& q=w.chosen;
        if(gap<=tol*size || q[n]==0 || q[n]==n){
            for(const auto& site:p.s) out[site.id]=g;
            log.blocks++;
            continue;
        }
        Part high,low;
        high.depth=low.depth=p.depth+1;
        high.s.reserve(q[n]);low.s.reserve(n-q[n]);
        for(int i=0;i<n;++i) (q[i+1]>q[i]?high:low).s.push_back(p.s[i]);
        for(const auto& e:p.v){
            int a=q[e.lo],b=q[e.hi];
            if(b-a==e.hi-e.lo) high.put(a,b,e.mass);
            else low.put(e.lo-a,e.hi-b,e.mass);
        }
        jobs.emplace_back(std::move(low));
        jobs.emplace_back(std::move(high));
    }
    return log;
}

py::tuple batch(const D& cost,const D& unary,const I& siteptr,
                const I& start,const I& end,const D& mass,const I& edgeptr,
                double tol,bool separate){
    if(cost.ndim()!=1 || unary.ndim()!=1 || siteptr.ndim()!=1 || start.ndim()!=1 ||
       end.ndim()!=1 || mass.ndim()!=1 || edgeptr.ndim()!=1 ||
       cost.size()!=unary.size() || siteptr.size()<2 || edgeptr.size()!=siteptr.size() ||
       start.size()!=end.size() || start.size()!=mass.size() ||
       cost.size()>1000000000 || mass.size()>1000000000 || !(tol>=0 && tol<1))
        throw std::invalid_argument("Check field buffers");
    const int m=int(siteptr.size()-1);
    auto c=cost.unchecked<1>(),v=unary.unchecked<1>(),p=mass.unchecked<1>();
    auto s=siteptr.unchecked<1>(),e=edgeptr.unchecked<1>(),a=start.unchecked<1>(),b=end.unchecked<1>();
    if(s(0)!=0 || s(m)!=cost.size() || e(0)!=0 || e(m)!=start.size())
        throw std::invalid_argument("Mismatched field ranges");
    D level(cost.size()),stats({m,6});
    double* out=level.mutable_data();
    auto info=stats.mutable_unchecked<2>();
    for(int r=0;r<m;++r){
        if(s(r)<0 || s(r+1)<=s(r) || s(r+1)>cost.size() ||
           e(r)<0 || e(r)>e(r+1) || e(r+1)>start.size())
            throw std::invalid_argument("Invalid field row");
        const int n=s(r+1)-s(r);
        Part root;
        root.s.reserve(n);root.v.reserve(e(r+1)-e(r));
        for(int i=s(r);i<s(r+1);++i){
            if(!std::isfinite(c(i)) || c(i)<=0. || !std::isfinite(v(i)))
                throw std::invalid_argument("Invalid field price");
            root.s.push_back({i,c(i),v(i)});
        }
        for(int j=e(r);j<e(r+1);++j){
            if(a(j)<0 || a(j)>=b(j) || b(j)>n || p(j)<0. || !std::isfinite(p(j)))
                throw std::invalid_argument("Invalid interval");
            root.put(a(j),b(j),p(j));
        }
        auto l=calculate(std::move(root),out,tol,separate);
        info(r,0)=l.calls; info(r,1)=l.depth; info(r,2)=l.decisions;
        info(r,3)=l.blocks; info(r,4)=l.units;info(r,5)=l.marks;
    }
    return py::make_tuple(level,stats);
}
} // namespace
PYBIND11_MODULE(_levels,m){ m.def("batch",&batch); }
