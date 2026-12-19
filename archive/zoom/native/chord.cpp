// Suppress an endpoint that loses to a common interpolation of its neighbors.
// Respect the independent price test for an additional answer, including ties.
#include "census_compact.cpp"

namespace chord {
using compact::I128;
using positions::Suffix;
using census::Model;
using Indices=std::vector<uint8_t>;

constexpr double infinity=std::numeric_limits<double>::infinity();
double upper(double x){return std::nextafter(x,infinity);}
double lower(double x){return std::nextafter(x,-infinity);}
bool dyadic(double v,int64_t& integer) {
    double y=std::ldexp(v,42);
    if(std::abs(y)>0x1p50 || y!=std::trunc(y)) return false;
    integer=int64_t(y);
    return true;
}

// 0 keeps the endpoint, 1 uses the immediate slope, 2 uses the accumulated
// openings. Rounding uncertainty only disables the certificate.
int check(double previous,double here,double later,double back,double now,double peak,int i) {
    if(!(previous>here && here>later)) return 0;
    int64_t p,u,v,a,b,h;
    if(dyadic(previous,p) && dyadic(here,u) && dyadic(later,v) &&
       dyadic(back,a) && dyadic(now,b) && dyadic(peak,h)) {
        const int64_t step=u-v;
        if(p-u<step)return 0;
        if(b-a>=step)return 1;
        if(b>=a && h-u<=(int64_t(1)<<41) && I128(step)*(2*i+1)<=(I128(1)<<42))
            return 2;
        return 0;
    }
    const double step=upper(here-later);
    if(!std::isfinite(step) || lower(previous-here)<step)return 0;
    if(lower(now-back)>=step)return 1;
    if(now>=back && upper(peak-here)<=.5 && upper(step*(2*i+1))<=1.)return 2;
    return 0;
}

Indices omit(const Law& base,int reverse) {
    const int n=base.n;
    Indices out(n,0);
    const auto at=[&](int i,int col)->double {
        return base.z[2*(reverse?n-1-i:i)+(col^reverse)];
    };
    double peak=at(0,0);
    for(int i=1;i+1<n;++i) {
        int flag=check(at(i-1,0),at(i,0),at(i+1,0),at(i-1,1),at(i,1),peak,i);
        out[reverse?n-1-i:i]=uint8_t(flag);
        peak=std::max(peak,at(i,0));
    }
    return out;
}

struct Search : public compact::Scan {
    Indices lo,hi;
    size_t singles=0;
    size_t long_pairs=0;
    Search(const Model& p,double price,size_t cap):
        Scan(p,price,true,cap),lo(omit(p.base,0)),hi(omit(p.base,1)){}
    void inspect(int i,int j) {
        if(i==j) ++singles;
        else ++long_pairs;
        primary(i,j);
    }
    void run(bool transfer) {
        const double* z=law.base.z;
        int n=law.n;
        std::vector<int> opens,closes;
        std::array<Suffix,4> tree{Suffix(n),Suffix(n),Suffix(n),Suffix(n)};
        int prefix=transfer?range.prefix:1;
        int band=transfer?range.band:n;
        for(int i=n-1;i>=0;--i) {
            // Ineligible endpoints can still suppress other endpoints by shortening.
            while(!opens.empty() && z[2*opens.back()]<z[2*i])opens.pop_back();
            int next=std::min(opens.empty()?n:opens.back(),i+band);
            opens.push_back(i);
            while(!closes.empty() && z[2*closes.back()+1]<=z[2*i+1])closes.pop_back();
            if(i==0 && transfer && (prefix>1 || range.limited)) {
                inspect(0,0);
                if(!range.first_only) for(int j=1;j<n;++j) if(!hi[j]) inspect(i,j);
            } else {
                if(i==0 || (i>=prefix && i<next)) inspect(i,i);
                if(!lo[i]) for(auto it=closes.rbegin();it!=closes.rend() && *it<next;++it)
                    inspect(i,*it);
            }
            if(i>=prefix && !hi[i])closes.push_back(i);

            // Additional-item search is independent of shortcut assumptions.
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

py::dict table(View<double> scores,double floor,bool transfer,size_t maximum) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 &&
            scores.shape(1)==2 && floor>0 && floor<=1 && maximum>0 && maximum<=size_t(std::numeric_limits<int>::max()));
    Law base(scores.data(),int(scores.shape(0)));
    Model law(base);
    Search scan(law,floor,maximum);
    {
        py::gil_scoped_release release;
        scan.run(transfer);
    }
    const positions::Address& a=scan.state;
    const int count=int(a.keep.size());
    View<Id> spans({count,2});
    View<double> cond({count,4}),z(4);
    std::vector<int> ptr(law.n+1,0);
    for(const auto& row:a.keep)++ptr[row.b-row.a+1];
    for(int k=1;k<=law.n;++k)ptr[k]+=ptr[k-1];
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
    out["possible"]=size_t(law.n)*(law.n+1)/2;
    out["left_direct"]=std::count(scan.lo.begin(),scan.lo.end(),1);
    out["right_direct"]=std::count(scan.hi.begin(),scan.hi.end(),1);
    out["left_prefix"]=std::count(scan.lo.begin(),scan.lo.end(),2);
    out["right_prefix"]=std::count(scan.hi.begin(),scan.hi.end(),2);
    out["singles"]=scan.singles;
    out["long_pairs"]=scan.long_pairs;
    out["leaders"]=a.leaders;
    out["screened"]=scan.screened;
    out["inspected"]=a.probes;
    out["passed"]=a.passed;
    out["exact"]=a.attempted;
    return out;
}

py::array_t<uint8_t> eligibility(View<double> scores) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=1000000 && scores.shape(1)==2);
    Law base(scores.data(),int(scores.shape(0)));
    View<uint8_t> out({2,base.n});
    for(int col=0;col<2;++col) {
        auto mask=omit(base,col);
        std::copy(mask.begin(),mask.end(),out.mutable_data()+col*base.n);
    }
    return out;
}
}
PYBIND11_MODULE(_chord,m){
    m.def("table",&chord::table);
    m.def("omitted",&chord::eligibility);
}
