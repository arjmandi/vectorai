// Position-valued certificates. An answer here is an individual source interval.
#include "census.cpp"
namespace positions {
using census::Four;
using census::Model;
using census::Candidate;
using census::none;

struct Stationary {
    bool exact=false, rising=false;
    Stationary(const Law& base) {
        const double* z=base.z;
        if(base.n==1) {exact=true;return;}
        bool flat=true;
        for(int i=1;i<base.n;++i)
            if(z[2*i]!=z[0] || z[2*i+1]!=z[1]) {flat=false;break;}
        if(flat){exact=true;return;}
        // Fixed-point equality is conservative and does not infer a symmetry from a tolerance.
        int64_t last[2]{},slope=0;
        for(int i=0;i<base.n;++i) for(int j=0;j<2;++j) {
            double u=std::ldexp(z[2*i+j],42);
            if(std::abs(u)>0x1p50 || u!=std::trunc(u))return;
            int64_t y=int64_t(u);
            const int64_t diff=y-last[j];
            if(i==1 && !j)slope=-diff;
            if(i && diff!=(j?slope:-slope))return;
            last[j]=y;
        }
        exact=true;rising=slope>0;
    }
};
struct Suffix {
    std::vector<int> spine,left,right,visit;
    explicit Suffix(int n):left(n,-1),right(n,-1){}
    void add(const std::vector<Four>& ends,int i,int k) {
        int pop=-1;
        while(!spine.empty() && ends[spine.back()][k]<=ends[i][k]) {
            pop=spine.back();
            spine.pop_back();
        }
        right[i]=pop;
        if(!spine.empty())left[spine.back()]=i;
        spine.push_back(i);
    }
};
struct Address {
    const Model& law;
    const Stationary symmetry;
    std::vector<int> stamp;
    std::vector<Candidate> keep;
    size_t probes=0,passed=0,leaders=0,attempted=0,limit;
    double threshold;
    Address(const Model& p,double floor,size_t maximum) :
        law(p),symmetry(p.base),stamp(p.n,-1),limit(maximum),threshold(std::log(floor)-1e-8){}
    void emit(int i,int j,bool first) {
        if(stamp[j]==i)return;
        stamp[j]=i;
        ++attempted;
        Four u=none;
        census::join(u,law.L[i],law.R[j]);
        double best=NIL;
        u[0]=0;
        for(int c=1;c<4;++c) {
            if(law.z[c]!=NIL) u[c]-=law.z[c];
            else require(u[c]==NIL);
            best=std::max(best,u[c]);
            u[c]=probability(u[c]);
        }
        if(first || best>=threshold) {
            if(keep.size()>=limit)throw std::length_error("Address rows exceed configured storage");
            keep.push_back({i,j,u});
        }
    }
    void run(bool dense,bool translate) {
        const int n=law.n;
        if(dense){
            for(int i=n-1;i>=0;--i)for(int j=i;j<n;++j)emit(i,j,true);
            return;
        }
        std::vector<int> opens,closes;
        const double* x=law.base.z;
        std::array<Suffix,4> tree{Suffix(n),Suffix(n),Suffix(n),Suffix(n)};
        for(int i=n-1;i>=0;--i) {
            // Visit leaders first. Otherwise a single unqualified secondary
            // candidate might hide the same interval from the leadership check.
            if(translate && symmetry.exact) {
                if(!i) {
                    const int stop=symmetry.rising?n:1;
                    for(int j=0;j<stop;++j){++leaders;emit(i,j,true);}
                }
            } else {
                while(!opens.empty() && x[2*opens.back()]<x[2*i])opens.pop_back();
                const int next=opens.empty()?n:opens.back();
                opens.push_back(i);
                while(!closes.empty() && x[2*closes.back()+1]<=x[2*i+1])closes.pop_back();
                closes.push_back(i);
                for(auto it=closes.rbegin();it!=closes.rend() && *it<next;++it){
                    ++leaders;emit(i,*it,true);
                }
            }
            for(int b=0;b<4;++b) {
                Suffix& h=tree[b];
                h.add(law.R,i,b);
                double mult=NIL;
                for(int a=0;a<4;++a) {
                    const int c=census::category(a,b);
                    if(law.z[c]!=NIL)mult=plus(mult,law.L[i][a]-law.z[c]);
                }
                if(mult==NIL)continue;
                double need=threshold-std::log(4.)-mult-1e-8;
                h.visit.push_back(h.spine.front());
                while(!h.visit.empty()) {
                    int j=h.visit.back();h.visit.pop_back();
                    ++probes;
                    if(law.R[j][b]==NIL || law.R[j][b]<need)continue;
                    ++passed;emit(i,j,false);
                    if(h.left[j]>=0)h.visit.push_back(h.left[j]);
                    if(h.right[j]>=0)h.visit.push_back(h.right[j]);
                }
            }
        }
    }
};
py::dict table(View<double> scores,double floor,bool dense,bool translate,size_t maximum) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 &&
            scores.shape(1)==2 && floor>0 && floor<=1 && maximum>0 && maximum<=size_t(std::numeric_limits<int>::max()));
    int n=int(scores.shape(0));
    Law base(scores.data(),n);
    Model law(base);
    Address a(law,floor,maximum);
    {
        py::gil_scoped_release release;
        a.run(dense,translate);
    }
    int count=int(a.keep.size());
    View<Id> spans({count,2});
    View<double> cond({count,4}),z(4);
    // Stable counting sort on width. Reversed generation already gives increasing starts.
    std::vector<int> ptr(n+1,0);
    for(const auto& row:a.keep)++ptr[row.b-row.a+1];
    for(int k=1;k<=n;++k)ptr[k]+=ptr[k-1];
    for(auto it=a.keep.rbegin();it!=a.keep.rend();++it) {
        size_t k=size_t(ptr[it->b-it->a]++);
        spans.mutable_data()[2*k]=it->a;
        spans.mutable_data()[2*k+1]=it->b+1;
        std::copy(it->conditional.begin(),it->conditional.end(),cond.mutable_data()+4*k);
    }
    std::copy(law.z.begin(),law.z.end(),z.mutable_data());
    py::dict out;
    out["spans"]=spans;
    out["conditional"]=cond;
    out["logz"]=z;
    out["bound"]=std::exp(law.bound);
    out["cutoff"]=std::exp(a.threshold);
    out["possible"]=size_t(n)*(n+1)/2;
    out["stationary"]=int(a.symmetry.exact);
    out["rising"]=int(a.symmetry.rising);
    out["leaders"]=a.leaders;
    out["inspected"]=a.probes;
    out["passed"]=a.passed;
    out["exact"]=a.attempted;
    return out;
}
}
PYBIND11_MODULE(_census_positions,m) {m.def("table",&positions::table);}
