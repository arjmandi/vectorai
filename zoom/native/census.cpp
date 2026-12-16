// Conditional membership given zero, one, two or at least three disjoint intervals.
// Reuse the original atom boundaries, exact equality and canonical source addresses.
#include "membership.cpp"
#include <array>
namespace census {
using Four = std::array<double,4>;
constexpr Four none{NIL,NIL,NIL,NIL};
constexpr Four origin{0,NIL,NIL,NIL};
int category(int a,int b) {return std::min(3,a+1+b);}
void add(Four& a,const Four& b) {
    for(int k=0;k<4;++k) a[k]=plus(a[k],b[k]);
}
Four shifted(Four a,double d) {
    for (double& x:a) x+=d;
    return a;
}
void close(Four& f,const Four& open,double s) {
    for(int k=0;k<4;++k) {
        const int c=std::min(k+1,3);
        f[c]=plus(f[c],open[k]+s);
    }
}
void join(Four& v,const Four& a,const Four& b) {
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) {
        const int k=category(i,j);
        v[k]=plus(v[k],a[i]+b[j]);
    }
}
double logsum(const Four& a) {
    return plus(plus(a[0],a[1]),plus(a[2],a[3]));
}
Four sum(const std::vector<Four>& a,int first,int last) {
    Four out=none;
    for(int i=first;i<=last;++i) add(out,a[i]);
    return out;
}

struct Model {
    const Law& base;
    int n;
    Four z=none, lower=none;
    std::vector<Four> L,R;
    double bound;
    Model(const Law& raw) : base(raw),n(raw.n),L(n),R(n) {
        Four f=origin,open=none;
        for(int i=0;i<n;++i) {
            L[i]=shifted(f,raw.z[2*i]);
            add(open,L[i]);
            close(f,open,raw.z[2*i+1]);
        }
        z=f;
        require(std::isfinite(logsum(z)) &&
            std::abs(logsum(z)-base.logZ)<1e-6*std::max(1.,base.logZ));
        f=origin; open=none;
        for(int i=n-1;i>=0;--i) {
            R[i]=shifted(f,raw.z[2*i+1]);
            add(open,R[i]);
            close(f,open,raw.z[2*i]);
        }
        for(int k=0;k<4;++k) {
            if(k<=n) require(std::isfinite(f[k]) && std::isfinite(z[k])
               && std::abs(f[k]-z[k])<1e-6*std::max(1.,std::abs(z[k])));
            else require(f[k]==NIL && z[k]==NIL);
        }
        Four top=none;
        for(int i=0;i<n;++i) {
            for(int u=0;u<4;++u) {
                top[u]=std::max(top[u],L[i][u]);
                for(int v=0;v<4;++v) {
                    const int c=category(u,v);
                    if(z[c]!=NIL) lower[c]=std::max(lower[c],top[u]+R[i][v]-z[c]);
                }
            }
        }
        double inverse=0.;
        for(int c=1;c<4;++c) if(z[c]!=NIL) {
            require(std::isfinite(lower[c]) && lower[c]<1e-5);
            inverse=plus(inverse,-lower[c]);
        }
        bound=-inverse;
    }

    Four first(const std::vector<Group>& groups,bool blank) const {
        if(groups.empty()) throw std::logic_error("Missing occurrence");
        if(groups.size()==1) {
            const Group& g=groups[0];
            Four hit=none;
            join(hit,sum(L,g.first,g.last),sum(R,g.lo,g.hi));
            return hit;
        }
        // Only openings with no earlier matching closure can supply a first hit.
        Four f=origin,hit=none,excluded=none;
        int stop=groups.back().hi;
        std::vector<Four> saved(stop+1),prefix(stop+2,none);
        std::array<Queue,4> queue;
        size_t group=0;
        for(int j=0;j<=stop;++j) {
            const auto& g=groups[group];
            saved[j]=shifted(f,base.z[2*j]);
            prefix[j+1]=prefix[j];
            add(prefix[j+1],saved[j]);
            if(!blank) for(int k=0;k<4;++k) queue[k].push(saved[j][k]);
            Four allowed=prefix[j+1];
            if(j>=g.lo) {
                if(blank) {
                    if(j==g.first) excluded=none;
                    add(excluded,saved[j]);
                    allowed=prefix[g.first];
                } else {
                    if(j==g.lo) {
                        excluded=sum(saved,g.first,g.last);
                        for(auto& q:queue) q.discard_before(g.last+1);
                    }
                    for(int k=0;k<4;++k)
                        allowed[k]=plus(prefix[g.first][k],queue[k].weight());
                }
                join(hit,excluded,R[j]);
                if(j==g.hi) ++group;
            }
            close(f,allowed,base.z[2*j+1]);
        }
        return hit;
    }
};
struct Candidate {
    int a,b;
    Four conditional;
};
struct Search {
    const Model& model;
    const Vocabulary& v;
    double cutoff;
    std::vector<Four> L,R;
    std::vector<Candidate> keep;
    std::vector<Group> groups;
    std::unordered_set<Key,Hash,Equal> seen;
    size_t inspected=0,passed=0,repeat=0,steps=0;
    Search(const Model& p,const Vocabulary& vocab,double floor):
        model(p),v(vocab),seen(0,Hash{},Equal{vocab.atom}) {
        cutoff=floor>0 ? std::min(std::log(floor),model.bound)-1e-8 : NIL;
        for(const auto& item:v.start) L.push_back(sum(model.L,item.first,item.last));
        for(const auto& item:v.end) R.push_back(sum(model.R,item.first,item.last));
        if(v.empty.groups) save(v.empty,v.blank,true);
    }
    void save(const Row& r,const std::vector<Group>& g,bool blank) {
        if(g.size()>1) {++repeat;steps+=g.back().hi+1;}
        Four output=model.first(g,blank);
        double largest=NIL;
        for(int c=1;c<4;++c) {
            if(model.z[c]!=NIL) output[c]-=model.z[c];
            else require(output[c]==NIL);
            largest=std::max(largest,output[c]);
            output[c]=probability(output[c]);
        }
        output[0]=0.;
        if(largest>=cutoff)keep.push_back({r.a,r.b,output});
    }
    void emit(int i,int j) {
        ++passed;
        auto name=v.name(i,j);
        if(!seen.insert(name).second) return;
        auto row=v.occurrences(name,groups);
        save(row,groups,false);
    }
    void run(bool dense) {
        const int m=int(L.size());
        if(dense) {
            for(int i=0;i<m;++i) for(int j=i;j<m;++j) {++inspected;emit(i,j);}
        } else for(int b=0;b<4;++b) {
            std::vector<int> spine,visit,left(m,-1),right(m,-1);
            for(int i=m-1;i>=0;--i) {
                int popped=-1;
                while(!spine.empty() && R[spine.back()][b]<=R[i][b]) {
                    popped=spine.back();spine.pop_back();
                }
                right[i]=popped;
                if(!spine.empty())left[spine.back()]=i;
                spine.push_back(i);
                double mult=NIL;
                for(int a=0;a<4;++a) {
                    const int c=category(a,b);
                    if(model.z[c]!=NIL)mult=plus(mult,L[i][a]-model.z[c]);
                }
                if(mult==NIL)continue;
                const auto& where=v.where[v.atom[v.ptr[v.start[i].last]]];
                const double need=cutoff-std::log(4.*where.size())-mult-1e-8;
                visit.push_back(spine.front());
                while(!visit.empty()) {
                    int j=visit.back();visit.pop_back();
                    ++inspected;
                    if(R[j][b]==NIL || R[j][b]<need)continue;
                    emit(i,j);
                    if(left[j]>=0)visit.push_back(left[j]);
                    if(right[j]>=0)visit.push_back(right[j]);
                }
            }
        }
        std::sort(keep.begin(),keep.end(),[](const Candidate& a,const Candidate& b){
            return std::pair<int,int>(a.a,a.b)<std::pair<int,int>(b.a,b.b);
        });
    }
};
py::dict table(View<double> scores, View<Id> ptr, View<Id> atoms, double floor, bool dense) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 &&
            scores.shape(1)==2 && ptr.ndim()==1 && ptr.size()==scores.shape(0)+1 &&
            atoms.ndim()==1 && atoms.size()<=10000000 && floor>=0 && floor<=1);
    const int n=int(scores.shape(0));
    require(*ptr.data()==0 && ptr.data()[n]==atoms.size());
    for(int i=0;i<n;++i)require(ptr.data()[i]<=ptr.data()[i+1]);
    Law base(scores.data(),n);
    Vocabulary v(base,ptr.data(),atoms.data(),int(atoms.size()));
    Model law(base);
    Search search(law,v,floor);
    {
        py::gil_scoped_release release;
        search.run(dense);
    }
    if(search.keep.size()>size_t(std::numeric_limits<int>::max()))throw std::length_error("Too many names");
    int count=int(search.keep.size());
    View<Id> spans({count,2});
    View<double> cond({count,4}),z(4);
    for(int i=0;i<count;++i) {
        const Candidate& row=search.keep[i];
        spans.mutable_data()[size_t(i)*2]=row.a;
        spans.mutable_data()[size_t(i)*2+1]=row.b+1;
        std::copy(row.conditional.begin(),row.conditional.end(),cond.mutable_data()+size_t(i)*4);
    }
    std::copy(law.z.begin(),law.z.end(),z.mutable_data());
    const size_t m=v.start.size();
    py::dict out;
    out["spans"]=spans;
    out["conditional"]=cond;
    out["logz"]=z;
    out["bound"]=std::exp(law.bound);
    out["cutoff"]=std::exp(search.cutoff);
    out["possible"]=m*(m+1)/2;
    out["inspected"]=search.inspected;
    out["passed"]=search.passed;
    out["distinct"]=search.seen.size()+(v.empty.groups>0);
    out["repeat"]=search.repeat;
    out["steps"]=search.steps;
    return out;
}
}
PYBIND11_MODULE(_census,m) { m.def("table",&census::table); }
