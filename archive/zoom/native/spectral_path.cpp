// Track top sets of a family of exponentially attenuated retrieval vectors.
// A row is eliminated only by K fixed witnesses over the entire interval.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <cstring>
#include <vector>

namespace py = pybind11;
namespace {
using Real = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Count = unsigned long long;
// Canonicalize identical vectors after a batched product. GEMM may reduce a boundary
// tile in a different order. A hash collision is always resolved by explicit comparison.
Index copies(const Real& rows) {
    if(rows.ndim()!=2||rows.shape(0)<1||rows.shape(1)<1||rows.shape(0)>10000000)
        throw std::invalid_argument("Check row matrix");
    const auto d=rows.shape(1);
    std::unordered_multimap<Count,int> seen;
    seen.reserve(size_t(rows.shape(0)));
    std::vector<int> partners;
    for(int i=0;i<rows.shape(0);++i) {
        const double* z=rows.data()+i*d;
        // Sample coordinates for a fast fingerprint. Always test every entry on a hit.
        Count code=1469598103934665603ULL;
        const auto step=std::max<py::ssize_t>(1,d/12);
        for(py::ssize_t j=0;j<d;j+=step) {
            Count word=0;
            if(z[j]!=0.) std::memcpy(&word,z+j,sizeof(double));
            code=(code^word)*1099511628211ULL;
        }
        bool hit=false;
        auto bounds=seen.equal_range(code);
        for(auto it=bounds.first;it!=bounds.second;++it) {
            if(std::equal(z,z+d,rows.data()+it->second*d)) {
                partners.push_back(i);partners.push_back(it->second);
                hit=true;break;
            }
        }
        if(!hit) seen.emplace(code,i);
    }
    Index a({int(partners.size()/2),2});
    std::copy(partners.begin(),partners.end(),a.mutable_data());
    return a;
}
struct Pair {
    double value;
    int index;
};
struct Better {
    bool operator()(const Pair& a, const Pair& b) const {
        return a.value>b.value || (a.value==b.value && a.index<b.index);
    }
};
using Queue = std::priority_queue<Pair,std::vector<Pair>,Better>;

void offer(Queue& q,int k,Pair t) {
    if(int(q.size())<k) q.push(t);
    else if(Better{}(t,q.top())) { q.pop();q.push(t); }
}

std::vector<int> ordered(Queue q) {
    std::vector<int> out;
    while(!q.empty()) {out.push_back(q.top().index);q.pop();}
    std::sort(out.begin(),out.end());
    return out;
}

py::tuple sets(const Real& scores,int k) {
    if(scores.ndim()!=2||scores.shape(0)<1||scores.shape(1)<k||k<1||scores.shape(1)>100000000)
        throw std::invalid_argument("Check score table");
    int n=int(scores.shape(0)),m=int(scores.shape(1));
    Index answer({n,k});
    Real gap(n);
    auto a=answer.mutable_unchecked<2>();
    for(int row=0;row<n;++row) {
        Queue q;
        auto y=scores.data()+size_t(row)*m;
        double low=-std::numeric_limits<double>::infinity();
        for(int i=0;i<m;++i) {
            double v=y[i];
            if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite score");
            if(int(q.size())==k) {
                if(!Better{}({v,i},q.top())) { low=std::max(low,v);continue; }
                low=std::max(low,q.top().value);q.pop();
            }
            q.push({v,i});
        }
        *gap.mutable_data(row)=q.top().value-low;
        auto ids=ordered(q);
        for(int i=0;i<k;++i) a(row,i)=ids[i];
    }
    return py::make_tuple(answer,gap);
}

struct Knot {
    double value, velocity;
};
struct Row {
    int id;
    Knot left, right;
};
using Arc = std::vector<Row>;
using Controls = std::array<double,4>;

Controls coeff(const Row& r,double length) {
    return {r.left.value,r.left.value+(length/3.)*r.left.velocity,
        r.right.value-(length/3.)*r.right.velocity,r.right.value};
}

bool below(const Controls& loser,const Controls& winners,double margin) {
    for(int c=0;c<4;++c)
        if(!(loser[c]+margin<winners[c])) return false;
    return true;
}

struct Search {
    const double *x,*rates,*probe;
    int n,d,k,last;
    bool hermite;
    double step,slack,radius;
    std::vector<int> starts,answers;
    Count nodes=0,expanded=0,certified=0,points=0,scanned=0,dots=0,duplicates=0;
    Count peak_rows=0,frontier=0,forced=0;
    int max_depth=0;

    double uncertainty(int lo,int hi) const {
        const double t=lo*step,h=(hi-lo)*step;
        double total=0.;
        for(int j=0;j<d;++j) {
            double u=rates[j]*h;
            double rest=probe[j]*std::exp(-t*rates[j]);
            // Positive fourth derivative controls the two-node Hermite error.
            // Secant error uses the second derivative bound.
            double term=hermite?((u*u)*(u*u)/384.):(u*u/8.);
            total+=rest*rest*term*term;
        }
        return radius*std::sqrt(total)+slack*(1.+(hermite?h/3.:0.));
    }
    void emit(int at,const std::vector<int>& ids) {
        if(int(ids.size())!=k) throw std::logic_error("An answer lost rows");
        if(starts.empty()||!std::equal(ids.begin(),ids.end(),answers.end()-k)) {
            starts.push_back(at);
            answers.insert(answers.end(),ids.begin(),ids.end());
            if(answers.size()>60000000) throw std::runtime_error("Run table exceeds memory guard");
        }
    }
    bool identical(int i,int j) const {
        const double* u=x+size_t(i)*d;
        const double* v=x+size_t(j)*d;
        for(int t=0;t<d;++t) if(probe[t]!=0.&&u[t]!=v[t]) return false;
        return true;
    }
    void visit(Arc a,int lo,int hi,int depth) {
        int count=int(a.size());
        if(count<k||lo>=hi) throw std::logic_error("Invalid subinterval");
        ++nodes;
        scanned+=count;
        max_depth=std::max(max_depth,depth);
        if(nodes>4000000) throw std::runtime_error("Too many active intervals");
        Queue q;
        for(int i=0;i<count;++i) offer(q,k,{a[i].left.value,i});
        auto wins=ordered(q);
        std::vector<int> members;
        for(int u:wins) members.push_back(a[u].id);
        // Input rows remain sorted by ID through both children, including exact ties.
        if(hi-lo==1) {
            emit(lo,members);++points;return;
        }
        double length=(hi-lo)*step;
        const double margin=2*uncertainty(lo,hi);
        Controls floor=coeff(a[wins[0]],length);
        for(int index:wins) {
            auto z=coeff(a[index],length);
            for(int j=0;j<4;++j) floor[j]=std::min(floor[j],z[j]);
        }
        std::vector<int> active;
        int idx=0;
        for(int i=0;i<count;++i) {
            if(idx<k&&wins[idx]==i) {
                active.push_back(i);++idx;continue;
            }
            auto z=coeff(a[i],length);
            if(below(z,floor,margin)) continue;
            bool tied=false;
            // Directly prove equal-row tie breaks only if all other winners are protected.
            if(a[i].left.value+margin>=floor[0] && a[i].left.value==floor[0]) {
                tied=true;
                for(int u:wins) {
                    if(below(z,coeff(a[u],length),margin)) continue;
                    if(a[u].id<a[i].id&&a[u].left.value==a[i].left.value&&
                       a[u].right.value==a[i].right.value&&identical(a[u].id,a[i].id)) continue;
                    tied=false; break;
                }
            }
            if(tied) ++duplicates;
            else active.push_back(i);
        }
        peak_rows=std::max(peak_rows,Count(active.size()));
        if(int(active.size())==k) {
            emit(lo,members);
            certified+=hi-lo;
            return;
        }
        ++expanded;
        const int center=lo+(hi-lo)/2;
        if(depth==0) frontier+=active.size();
        if(hi-lo==2) ++forced;
        std::vector<double> q0(d),q1(d);
        for(int j=0;j<d;++j) {
            q0[j]=probe[j]*std::exp(-(center*step)*rates[j]);
            q1[j]=-rates[j]*q0[j];
        }
        Arc left,right;
        left.reserve(active.size());right.reserve(active.size());
        for(int index:active) {
            const Row& old=a[index];
            const double* z=x+size_t(old.id)*d;
            double value=0.,speed=0.;
            for(int j=0;j<d;++j) value+=q0[j]*z[j];
            if(hermite) for(int j=0;j<d;++j) speed+=q1[j]*z[j];
            left.push_back(Row{old.id,old.left,{value,speed}});
            right.push_back(Row{old.id,{value,speed},old.right});
        }
        dots+=Count(active.size())*(hermite?2:1);
        Arc().swap(a);
        visit(std::move(left),lo,center,depth+1);
        visit(std::move(right),center,hi,depth+1);
    }
    py::tuple run(const Index& grid,const Real& pre) {
        auto g=grid.unchecked<1>();
        const int m=int(grid.shape(0));
        auto get=[&](int t,int i) {
            double y=pre.data()[size_t(t)*n+i];
            double v=hermite?pre.data()[size_t(m+t)*n+i]:0.;
            if(!std::isfinite(y)||!std::isfinite(v)) throw std::invalid_argument("Nonfinite endpoint");
            return Knot{y,v};
        };
        for(int h=0;h<m-1;++h) {
            Arc a;
            a.reserve(n);
            for(int i=0;i<n;++i) a.push_back({i,get(h,i),get(h+1,i)});
            visit(std::move(a),g(h),g(h+1),0);
        }
        Queue q;
        for(int i=0;i<n;++i) offer(q,k,{get(m-1,i).value,i});
        emit(last,ordered(q));
        if(certified+points!=Count(last)) throw std::logic_error("Grid was not covered");
        Index rows({int(starts.size()),k});
        Index bounds(int(starts.size()));
        std::copy(answers.begin(),answers.end(),rows.mutable_data());
        std::copy(starts.begin(),starts.end(),bounds.mutable_data());
        py::dict details;
        details["intervals"]=nodes;details["splits"]=expanded;
        details["certified"]=certified;details["singletons"]=points+1;
        details["depth"]=max_depth;details["scanned"]=scanned;
        details["additional_dots"]=dots;details["duplicates"]=duplicates;
        details["peak_active"]=peak_rows;details["first_split"]=frontier;details["last_split"]=forced;
        return py::make_tuple(bounds,rows,details);
    }
};

py::tuple path(const Real& rows,const Real& rates,const Real& probe,const Index& grid,const Real& pre,
               int k,double horizon,bool hermite,double slack,double radius) {
    if(rows.ndim()!=2||rows.shape(0)>10000000||rows.shape(0)<1||rows.shape(1)<1||rows.shape(1)>4096||
       k<1||k>rows.shape(0)||k>2048||rates.ndim()!=1||probe.ndim()!=1||rates.shape(0)!=rows.shape(1)||
       probe.shape(0)!=rows.shape(1)||grid.ndim()!=1||grid.shape(0)<2||grid.shape(0)>8192||
       pre.ndim()!=2||pre.shape(0)!=grid.shape(0)*(hermite?2:1)||pre.shape(1)!=rows.shape(0)||
       !(horizon>0&&horizon<1e6&&radius>=0&&radius<1e6&&slack>=0&&slack<1e6))
        throw std::invalid_argument("Check path storage and model");
    auto g=grid.unchecked<1>();
    const int m=int(grid.shape(0)),last=g(m-1);
    if(g(0)!=0||last<=0||last>2*1024*1024) throw std::invalid_argument("Check final observation");
    for(int i=1;i<m;++i) if(g(i)<=g(i-1)) throw std::invalid_argument("Unsorted grid");
    for(int i=0;i<rates.shape(0);++i)
        if(!(rates.data()[i]>=0. && rates.data()[i]<=1.+1e-10 && std::abs(probe.data()[i])<1e6))
            throw std::invalid_argument("Check modes");
    Search s{rows.data(),rates.data(),probe.data(),int(rows.shape(0)),int(rows.shape(1)),k,
        last,hermite,horizon/last,slack,radius};
    return s.run(grid,pre);
}
} // namespace
PYBIND11_MODULE(_spectral_path,m) {m.def("sets",&sets);m.def("path",&path);m.def("copies",&copies);}
