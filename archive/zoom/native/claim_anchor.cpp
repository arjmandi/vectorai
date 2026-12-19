// Compile an entire family of price-optimal evidence displays.
// A path of zero observations has a factored probability. A displayed position
// imposes no restriction and is contracted. Only adjacent transitions are stored.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T>
using Array=py::array_t<T,py::array::c_style|py::array::forcecast>;
using D=double;
using I=std::int64_t;
struct Edge {
    D p,v,d;                   // 0->1, 1->0 and difference between rows
    D zero() const { return v+d; }
    D log_zero() const {
        return p<.5 ? std::log1p(-p):std::log(v+d);
    }
};
static Edge join(Edge a,Edge b) {
    return {b.p+b.d*a.p, b.v+b.d*a.v, b.d*a.d};
}
// Log gain when the zero between a and b ceases to be mandatory.
static D gain(Edge a,Edge b) {
    return std::log1p((a.p*b.v)/(a.zero()*b.zero()));
}
struct Item { int id; Edge in; };
struct Work {
    I calls=0,visits=0,traversed=0,removed=0,leaves=0,pending=0,midpoint=0;
    int depth=0,peak=0;
    D bound=0,largest=0;
};
struct Candidate {
    int index;
    Edge back;
    D change,stop;
};
struct Region {
    std::vector<Item> items;
    D lo,hi;
    int depth;
};
struct Anchors {
    int n;
    const int *c;
    std::vector<Item> root;
    std::vector<Candidate> stack;
    std::vector<int> parent;
    std::vector<char> hidden;
    Work w;
    D highest=0;
    Anchors(Array<D> p,Array<D> q,Array<int> costs):
        n(int(p.size())),c(costs.data()) {
        if(p.ndim()!=1||n<1||n>5000000||q.ndim()!=1||q.size()!=n||
            costs.ndim()!=1||costs.size()!=n)
            throw std::invalid_argument("Check the chain and length");
        root.reserve(n+1);
        D zero=1.0;
        for(int i=0;i<n;++i) {
            D a=p.data()[i],b=q.data()[i];
            if(!(a>=0&&b>=a&&b<1)||c[i]<1)
                throw std::invalid_argument("Check probabilities and prices");
            Edge e{a,1-b,b-a};
            zero=e.v+e.d*zero;
            highest=std::max(highest,-std::log(zero)/c[i]);
            root.push_back({i,e});
        }
        root.push_back({-1,{0,1,0}}); // terminal anchor with probability one
    }

    // At price mu the score is log probability plus mu times hidden cost.
    // The top entry wins until T(i,r)/d(i,r) crosses its stop.
    int solve(const std::vector<Item>& path,D mu) {
        const int m=int(path.size())-1;
        w.calls++;
        w.visits+=m;
        parent.resize(m+1);
        stack.clear();
        stack.push_back({-1,{},0,0});
        for(int i=0;i<=m;++i) {
            Edge edge=path[i].in;
            while(stack.size()>1&&edge.zero()>=edge.d*stack.back().stop) {
                edge=join(stack.back().back,edge);
                stack.pop_back();
                w.removed++;
            }
            parent[i]=stack.back().index;
            if(i==m) break;
            D u=edge.log_zero()+mu*c[path[i].id];
            D stop=0;
            while(true) {
                if(u<0) {
                    // A tiny last-bit reversal at a tied anchor should not
                    // produce a negative or infinite crossing.
                    stop=std::clamp(edge.p/(-std::expm1(u)),1.,std::numeric_limits<D>::max());
                    if(stack.size()==1||stop<edge.p+edge.d*stack.back().stop) break;
                }
                if(stack.size()==1) {
                    stack.pop_back();
                    break;
                }
                u+=stack.back().change;
                edge=join(stack.back().back,edge);
                stack.pop_back();
                w.removed++;
            }
            stack.push_back({i,edge,u,stop});
            w.peak=std::max(w.peak,int(stack.size()));
        }
        hidden.assign(m,false);
        int count=0;
        for(int k=parent[m];k>=0;k=parent[k]) {
            hidden[k]=true;
            ++count;
        }
        return count;
    }

    // Split each stretch of unresolved positions between two anchors.
    // A nonnegative limit gives a bounded depth variant. Restricted children
    // use only the contracted adjacent edges. The pending domains are disjoint.
    void compile(D* rate,int limit) {
        if(limit < -1 || limit > 10000) throw std::invalid_argument("Invalid depth");
        std::fill_n(rate,n,-1);
        std::vector<Region> todo;
        todo.push_back({std::move(root),0,highest,0});
        while(!todo.empty()) {
            Region sub=std::move(todo.back());
            todo.pop_back();
            auto& x=sub.items;
            int m=int(x.size())-1;
            w.traversed+=m;
            w.depth=std::max(w.depth,sub.depth);
            D g=0,err=0;
            I size=0;
            Edge folded=x[0].in;
            for(int j=0;j<m;++j) {
                size+=c[x[j].id];
                D y=gain(folded,x[j+1].in)-err;
                D next=g+y;
                err=(next-g)-y;
                g=next;
                folded=join(folded,x[j+1].in);
            }
            D chord=g/size;
            D width=std::max(0.,sub.hi-sub.lo);
            bool cut=limit>=0&&sub.depth>=limit;
            if(m==1||g==0||cut) {
                for(int j=0;j<m;++j) rate[x[j].id]=chord;
                ++w.leaves;
                if(m>1&&g>0&&cut) {
                    w.pending+=m;
                    D uncertainty=std::min(g,.25*width*size);
                    w.bound+=uncertainty;
                    w.largest=std::max(w.largest,uncertainty);
                }
                continue;
            }
            bool midpoint=limit>=0&&(chord<sub.lo+.25*width||chord>sub.hi-.25*width);
            D mu=midpoint ? sub.lo+.5*width:chord;
            w.midpoint+=midpoint;
            int count=solve(x,mu);
            if(!count||count==m) {
                if(midpoint) {
                    if(count==m) sub.hi=mu; else sub.lo=mu;
                    sub.depth++;
                    todo.push_back(std::move(sub));
                } else {
                    for(int j=0;j<m;++j) rate[x[j].id]=chord;
                    ++w.leaves;
                }
                continue;
            }
            // On the cheaper side, contract everything already shown.
            std::vector<Item> later;
            later.reserve(count+1);
            int start=0;
            for(int j=0;j<=m;++j) {
                if(j<m&&!hidden[j]) continue;
                Edge contracted=x[start].in;
                for(int t=start+1;t<=j;++t) contracted=join(contracted,x[t].in);
                later.push_back({x[j].id,contracted});
                // On the dearer side the other hidden anchors are fixed.
                // Solve each remaining stretch, including its right boundary.
                if(j-start==1) {
                    rate[x[start].id]=gain(x[start].in,x[j].in)/c[x[start].id];
                    w.leaves++;
                    w.traversed++;
                    w.depth=std::max(w.depth,sub.depth+1);
                } else if(j>start) {
                    todo.push_back({{x.begin()+start,x.begin()+j+1},mu,sub.hi,sub.depth+1});
                }
                start=j+1;
            }
            todo.push_back({std::move(later),sub.lo,mu,sub.depth+1});
        }
        for(int j=0;j<n;++j)
            if(!(rate[j]>=0&&std::isfinite(rate[j])))
                throw std::runtime_error("Missed a price");
    }
};

static py::tuple single(Array<D> p,Array<D> q,Array<int> c,D price) {
    if(!(price>=0&&price<1e200)) throw std::invalid_argument("Invalid price");
    Anchors a(p,q,c);
    int h=a.solve(a.root,price);
    py::array_t<bool> show(a.n);
    for(int i=0;i<a.n;++i) show.mutable_data()[i]=!a.hidden[i];
    return py::make_tuple(show,h,a.w.removed,a.w.peak);
}

static py::tuple compile(Array<D> p,Array<D> q,Array<int> c,int limit) {
    Anchors a(p,q,c);
    py::array_t<D> release(a.n);
    a.compile(release.mutable_data(),limit);
    const Work& s=a.w;
    return py::make_tuple(release,s.calls,s.visits,s.traversed,s.removed,s.leaves,
                          s.pending,s.midpoint,s.depth,s.peak,s.bound,s.largest,a.highest);
}

// Take the upper hull in probability space using log differences.
// Do not materialize a bit matrix with one row per attainable budget.
struct Knot {int end; I cost; D logmass; D price;};
static D chord(Knot a,Knot b) {
    D d=b.logmass-a.logmass;
    if(d<=0) return -std::numeric_limits<D>::infinity();
    return b.logmass+std::log(-std::expm1(-d))-std::log(double(b.cost-a.cost));
}
static py::tuple hull(Array<D> release,Array<int> cost,bool take_log) {
    const int n=int(release.size());
    if(n<1||n>5000000||release.ndim()!=1||cost.ndim()!=1||cost.size()!=n)
        throw std::invalid_argument("Check the rates and prices");
    const auto *r=release.data();
    const auto *c=cost.data();
    py::array_t<int> permutation(n);
    int *order=permutation.mutable_data();
    for(int i=0;i<n;++i) {
        if(!(r[i]>=0&&std::isfinite(r[i]))||c[i]<1)
            throw std::invalid_argument("Invalid rate or cost");
        order[i]=i;
    }
    std::sort(order,order+n,[&](int a,int b){return r[a]>r[b]||(r[a]==r[b]&&a<b);});
    I sum=0;
    std::vector<Knot> v{{0,0,0,0}};
    for(int i=0;i<n&&r[order[i]]>0;) {
        int j=i;
        D price=r[order[i]];
        while(i<n&&r[order[i]]==price) sum+=c[order[i++]];
        v.push_back({i,sum,0,price});
        if(i==j) throw std::runtime_error("Nonincreasing index");
    }
    D carry=0,err=0;
    for(int j=int(v.size())-1;j>0;--j) {
        D next=(v[j].cost-v[j-1].cost)*v[j].price-err;
        D u=carry+next;
        err=(u-carry)-next;
        carry=u;
        v[j-1].logmass=-carry;
    }
    if(!take_log) {
        int len=1;
        for(int j=1;j<int(v.size());++j) {
            Knot current=v[j];
            if(current.logmass<=v[len-1].logmass) continue;
            while(len>=2&&v[len-1].price<=chord(v[len-1],current)) --len;
            current.price=chord(v[len-1],current);
            v[len++]=current;
        }
        v.resize(len);
    } else {
        for(int j=1;j<int(v.size());++j) v[j].price=std::log(v[j].price);
    }
    int k=int(v.size());
    py::array_t<int> ends(k);
    py::array_t<I> costs(k);
    py::array_t<D> masses(k),switches(k-1);
    for(int j=0;j<k;++j) {
        ends.mutable_data()[j]=v[j].end;
        costs.mutable_data()[j]=v[j].cost;
        masses.mutable_data()[j]=v[j].logmass;
        if(j) switches.mutable_data()[j-1]=v[j].price;
    }
    return py::make_tuple(permutation,ends,costs,masses,switches);
}
PYBIND11_MODULE(_claim_anchor,m) {
    m.def("single",&single);
    m.def("compile",&compile);
    m.def("hull",&hull);
}
