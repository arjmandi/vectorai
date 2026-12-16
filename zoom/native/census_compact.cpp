// Guard against a quadratic leadership scan after local changes to an affine field.
#include "census_positions.cpp"
namespace compact {
using positions::Address;
using positions::Suffix;
using census::Model;
using census::Candidate;
using I128=__int128;

struct Range {
    int prefix,band;
    bool limited=false;
    bool first_only=false;
    Range(const Model& p, const positions::Stationary& exact,bool defects):
        prefix(1),band(p.n) {
        const int n=p.n;
        if(exact.exact) {prefix=n;band=0;limited=true;first_only=!exact.rising;return;}
        if(n<2) return;
        // Only accept exact dyadic equalities and inequalities. A larger or
        // unsupported number merely delegates to the ordinary record scan.
        const double* z=p.base.z;
        int64_t s=0,e=0,d=0;
        int first=n,last=0;
        bool all=true;
        for(int i=0;i<n;++i) {
            double u=std::ldexp(z[2*i],42),v=std::ldexp(z[2*i+1],42);
            if(std::abs(u)>0x1p50 || std::abs(v)>0x1p50 || u!=std::trunc(u) || v!=std::trunc(v)) {
                first=std::min(first,i);all=false;break;
            }
            if(i==0){s=int64_t(u);e=int64_t(v);continue;}
            if(i==1)d=int64_t(v)-e;
            I128 a=I128(s)-I128(i)*d-int64_t(u);
            I128 b=I128(e)+I128(i)*d-int64_t(v);
            if(a!=0 || b!=0) {
                first=std::min(first,i);
                // A width d prefix closes at d-1. A bad closing at i
                // therefore blocks translation at width i+1 as well.
                last=std::max(last,i+int(b!=0));
            }
            if(a<0 || b<0) {all=false;break;}
        }
        prefix=std::max(1,first);
        if(defects && all) {limited=true;band=last;}
    }
};
struct Scan {
    const Model& law;
    Address state;
    Range range;
    size_t screened=0;
    double floor;
    Scan(const Model& p,double price,bool defects,size_t maximum):
        law(p),state(p,price,maximum),range(p,state.symmetry,defects),floor(price){}
    void primary(int i,int j) {
        ++state.leaders;
        const size_t last=state.keep.size();
        state.emit(i,j,true);
        if(state.keep.size()!=last+1)throw std::logic_error("Duplicate leader");
        const auto& row=state.keep.back().conditional;
        double ratio=0.,best=0.;
        for(int c=1;c<4;++c) if(law.z[c]!=NIL) {
            ratio+=row[c]*std::exp(-law.lower[c]);
            best=std::max(best,row[c]);
        }
        if(best<floor-1e-8 && ratio<1.-1e-8) {
            ++screened;
            state.keep.pop_back();
        }
    }
    void run() {
        int n=law.n;
        const double* x=law.base.z;
        std::vector<int> opens,closes;
        std::array<Suffix,4> tree{Suffix(n),Suffix(n),Suffix(n),Suffix(n)};
        for(int i=n-1;i>=0;--i) {
            // Records beyond the verified affine prefix are kept. Earlier
            // closing scores can still dominate and evict them from the stack.
            while(!opens.empty() && x[2*opens.back()]<x[2*i])opens.pop_back();
            const int next=std::min(opens.empty()?n:opens.back(),i+range.band);
            opens.push_back(i);
            while(!closes.empty() && x[2*closes.back()+1]<=x[2*i+1])closes.pop_back();
            if(i>=range.prefix)closes.push_back(i);
            if(i==0 && (range.prefix>1 || range.limited)) {
                int stop=range.first_only?1:n;
                for(int j=0;j<stop;++j) primary(i,j);
            } else {
                if(i==0)primary(0,0);
                for(auto it=closes.rbegin();it!=closes.rend() && *it<next;++it)primary(i,*it);
            }
            for(int b=0;b<4;++b) {
                Suffix& h=tree[b]; h.add(law.R,i,b);
                double mult=NIL;
                for(int a=0;a<4;++a) {
                    const int c=census::category(a,b);
                    if(law.z[c]!=NIL)mult=plus(mult,law.L[i][a]-law.z[c]);
                }
                if(mult==NIL)continue;
                double need=state.threshold-std::log(4.)-mult-1e-8;
                h.visit.push_back(h.spine.front());
                while(!h.visit.empty()) {
                    int j=h.visit.back();h.visit.pop_back();
                    ++state.probes;
                    if(law.R[j][b]==NIL || law.R[j][b]<need)continue;
                    ++state.passed;state.emit(i,j,false);
                    if(h.left[j]>=0)h.visit.push_back(h.left[j]);
                    if(h.right[j]>=0)h.visit.push_back(h.right[j]);
                }
            }
        }
    }
};

py::dict table(View<double> scores,double floor,bool defects,size_t maximum) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 &&
            scores.shape(1)==2 && floor>0 && floor<=1 && maximum>0 && maximum<=size_t(std::numeric_limits<int>::max()));
    int n=int(scores.shape(0));
    Law base(scores.data(),n);
    Model law(base);
    Scan scan(law,floor,defects,maximum);
    {
        py::gil_scoped_release release;
        scan.run();
    }
    const Address& a=scan.state;
    const int count=int(a.keep.size());
    View<Id> spans({count,2});
    View<double> cond({count,4}),z(4);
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
    out["prefix"]=scan.range.prefix;
    out["band"]=scan.range.band;
    out["certified"]=int(scan.range.limited);
    out["leaders"]=a.leaders;
    out["screened"]=scan.screened;
    out["inspected"]=a.probes;
    out["passed"]=a.passed;
    out["exact"]=a.attempted;
    return out;
}
}
PYBIND11_MODULE(_census_compact,m){m.def("table",&compact::table);}
