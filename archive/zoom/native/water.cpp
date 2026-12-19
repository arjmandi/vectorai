// Conservative search for the eight highest finite positive-kernel scores.
// Numerical contract and proof are in WATER-LIVE.md and THEORY.md.
// Compile without reassociation, approximate reciprocals or FMA contraction.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__FAST_MATH__)
#error "The one-sided certificate requires ordinary IEEE operations."
#endif

namespace py = pybind11;
namespace {
template <class T> using A = py::array_t<T, py::array::c_style>;
using I = int32_t;
using U = uint16_t;
using L = int64_t;
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
constexpr L unit = 1LL << 40;
constexpr double tau = 0x1p-28, padding = 0x1p-26;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr int max_rows = 256;
constexpr int max_types = 65536;
constexpr int max_groups = 65535;

static void environment() {
    if (std::fegetround()!=FE_TONEAREST)
        throw std::invalid_argument("Round to nearest required");
}

inline double logarithm(double x) {
    // All allowed arguments are positive and normal.
    uint64_t raw;
    std::memcpy(&raw, &x, sizeof(raw));
    int e = int(raw >> 52) - 1023;
    raw = (raw & ((1ULL<<52)-1)) | (1023ULL<<52);
    double m;
    std::memcpy(&m, &raw, sizeof(m));
    if (m>=1.5) { ++e; m*=.5; }
    double v=(m-1.)/(m+1.), s=v*v;
    double h=1./15.;
    h=1./13.+s*h;
    h=1./11.+s*h;
    h=1./9.+s*h;
    h=1./7.+s*h;
    h=1./5.+s*h;
    h=1./3.+s*h;
    h=1.+s*h;
    return double(e)*0x1.62e42fefa39efp-1 + (2.*v)*h;
}

struct Link { U id, n; };
struct Floor { double mass, weight; };
struct Hit { double score; int g; };
struct Better {
    bool operator()(Hit a,Hit b) const {
        return a.score>b.score || (a.score==b.score && a.g<b.g);
    }
};
struct Worse {
    bool operator()(Hit a,Hit b) const { return Better{}(b,a); }
};

struct Bound {
    double value;
    int forced;
    bool fallback;
};
// Floors are discounted, M is inflated, the remaining weight is exact.
// Any subset with every fixed floor >= the remaining mean gives an upper
// bound by concavity. We can safely discard all floors if that test fails.
inline Bound capped(double total, Floor* f, int count) {
    double M = total*(1.+tau);
    if (!count) return {logarithm(M),0,false};
    std::sort(f,f+count,[](Floor a,Floor b) {return a.mass>b.mass;});
    double paid=0., share=1., last=inf;
    int used=0;
    for (;used<count;++used) {
        double mass=f[used].mass, w=f[used].weight;
        if (share<=w || mass<=M/share) break;
        share-=w;
        M-=w*mass;
        paid+=w*logarithm(mass);
        last=mass;
    }
    double residual=(M/share)*(1.+0x1p-40);
    if (!(M>0. && residual<=last))
        return {logarithm(total*(1.+tau)),0,true};
    return {paid + share*logarithm(residual), used, false};
}

struct Kernel {
    const double *K, *w, *a, *b;
    int rows, types;
};

struct Result {
    std::vector<Hit> winners;
    std::vector<double> bounds;
    std::vector<I> visits;
    L pairs=0, postings=0, forced=0, fallbacks=0;
    double loser=-inf, unseen=-inf;
    bool set=true, order=true;
    int opened=0;
    void add(Hit h,int k) {
        if (int(winners.size())==k) {
            if (!Better{}(h,winners[0])) {
                loser=std::max(loser,h.score);
                return;
            }
            std::pop_heap(winners.begin(),winners.end(),Better{});
            loser=std::max(loser,winners.back().score);
            winners.pop_back();
        }
        winners.push_back(h);
        std::push_heap(winners.begin(),winners.end(),Better{});
    }
    void finish() {
        std::sort(winners.begin(),winners.end(),Better{});
        set = winners.back().score > std::max(loser,unseen) + 2*tau;
        order=set;
        for (size_t j=1;j<winners.size();++j)
            order=order && winners[j-1].score > winners[j].score + 2*tau;
    }
    py::dict output() const {
        A<I> ids(winners.size()), read(visits.size());
        A<double> values(winners.size()), cap(bounds.size());
        for (size_t i=0;i<winners.size();++i) {
            ids.mutable_data()[i]=winners[i].g;
            values.mutable_data()[i]=winners[i].score;
        }
        std::copy(bounds.begin(),bounds.end(),cap.mutable_data());
        std::copy(visits.begin(),visits.end(),read.mutable_data());
        py::dict d;
        d["ids"]=ids; d["values"]=values; d["bounds"]=cap; d["visits"]=read;
        d["pairs"]=pairs; d["postings"]=postings; d["forced"]=forced;
        d["fallbacks"]=fallbacks; d["opened"]=opened; d["loser"]=loser;
        d["unseen"]=unseen; d["set"]=set; d["order"]=order;
        return d;
    }
};

struct Index {
    int groups,types;
    std::vector<I> ptr, start;
    std::vector<Link> words, posting;
    std::vector<U> length;

    Index(const A<I>& p,const A<I>& code,const A<I>& counts,int t)
      : groups(0),types(t) {
        if (t<1 || t>max_types || p.ndim()!=1 || p.size()<2 || p.size()>max_groups+1 ||
            code.ndim()!=1 || counts.ndim()!=1 || code.size()!=counts.size() ||
            code.size()>=std::numeric_limits<I>::max() || p.data()[0]!=0 ||
            p.data()[p.size()-1]!=code.size())
            throw std::invalid_argument("Invalid count arrays");
        groups=int(p.size()-1);
        ptr.assign(p.data(),p.data()+p.size());
        for (int j=1;j<=groups;++j)
            if (ptr[j]<=ptr[j-1])
                throw std::invalid_argument("Empty or reversed passage");
        start.resize(types+1);
        length.resize(groups);
        words.resize(code.size());
        for (int g=0;g<groups;++g) {
            int n=0, prev=-1;
            for (int j=ptr[g];j<ptr[g+1];++j) {
                int x=code.data()[j], y=counts.data()[j];
                if (x<=prev || x>=t || y<1 || y>65535-n)
                    throw std::invalid_argument("Check sorted types, counts and passage lengths");
                n+=y;
                prev=x;
                ++start[x+1];
                words[j]={U(x),U(y)};
            }
            length[g]=U(n);
        }
        std::partial_sum(start.begin(),start.end(),start.begin());
        std::vector<I> next=start;
        posting.resize(words.size());
        for (int g=0;g<groups;++g)
            for (int j=ptr[g];j<ptr[g+1];++j) {
                auto p=words[j];
                posting[next[p.id]++]={U(g),p.n};
            }
    }
    L bytes() const {
        return L(ptr.size()+start.size())*sizeof(I)
             + L(words.size()+posting.size())*sizeof(Link) + L(length.size())*sizeof(U);
    }
    Kernel verify(const A<double>& K,const A<double>& w,const A<double>& a,const A<double>& b) const {
        environment();
        if (K.ndim()!=2 || K.shape(1)!=types || K.shape(0)<1 || K.shape(0)>max_rows ||
            w.ndim()!=1 || w.size()!=K.shape(0) || a.ndim()!=1 || a.size()!=groups ||
            b.ndim()!=1 || b.size()!=groups)
            throw std::invalid_argument("Inconsistent query dimensions");
        L mass=0;
        for (int j=0;j<w.size();++j) {
            double x=w.data()[j]*unit;
            if (!(x>=1. && x<=unit && x==std::floor(x)))
                throw std::invalid_argument("Weight is not a positive multiple of 2^-40");
            mass+=L(x);
        }
        if (mass!=unit) throw std::invalid_argument("Weights must sum exactly to one");
        for (int g=0;g<groups;++g)
            if (!(std::abs(a.data()[g])<=64. && b.data()[g]>=0. && b.data()[g]<=1.))
                throw std::invalid_argument("Coefficients exceed proven range");
        bool valid=true;
        for (L j=0;j<K.size();++j) {
            double x=K.data()[j];
            valid &= (x>=0x1p-48) & (x<=0x1p48);
        }
        if (!valid) throw std::invalid_argument("Invalid positive kernel");
        return {K.data(),w.data(),a.data(),b.data(),int(w.size()),types};
    }

    inline double dot(const double* v,int g) const {
        double z=0.;
        for (int j=ptr[g];j<ptr[g+1];++j)
            z+=v[words[j].id]*words[j].n;
        return z/length[g];
    }
    inline double exact(Kernel r,int g) const {
        double s=0.;
        for (int i=0;i<r.rows;++i)
            s+=r.w[i]*logarithm(dot(r.K+i*r.types,g));
        return r.a[g]+r.b[g]*s;
    }
    A<double> all(const A<double>& K,const A<double>& w,const A<double>& a,const A<double>& b) const {
        auto r=verify(K,w,a,b);
        A<double> result(groups);
        double* dst=result.mutable_data();
        for (int g=0;g<groups;++g) dst[g]=exact(r,g);
        return result;
    }

    // A type can contribute only once per row. Sorted visits break ties
    // by the smallest dictionary code. One scratch vector per passage
    // is reused as successive question rows reveal their sparse floors.
    L build(Kernel r,int top,std::vector<double>& h,std::vector<Floor>& floors,
            std::vector<I>& used) const {
        L work=0;
        std::vector<double> scratch(groups,0.);
        std::vector<I> touched;
        auto put=[&](int i,int type,double x) {
            for (int j=start[type];j<start[type+1];++j) {
                int g=posting[j].id;
                if (scratch[g]==0.) touched.push_back(g);
                scratch[g]+=x*posting[j].n;
            }
            work+=start[type+1]-start[type];
        };
        for (int i=0;i<r.rows;++i) {
            const double* z=r.K+i*types;
            double w=r.w[i];
            for (int v=0;v<types;++v) h[v]+=w*z[v];
            if (!top) continue;
            Hit win[4];
            for (int a=0;a<top;++a) win[a]={-inf,-1};
            for (int v=0;v<types;++v) {
                if (z[v]<=win[top-1].score) continue;
                int a=top-1;
                while (a>0 && z[v]>win[a-1].score) {
                    win[a]=win[a-1];
                    --a;
                }
                win[a]={z[v],v};
            }
            for (int a=0;a<top;++a) put(i,win[a].g,win[a].score);
            for (int g:touched) {
                double val=(scratch[g]/length[g])*(1.-tau);
                floors[g*r.rows+used[g]++]={val,w};
                scratch[g]=0.;
            }
            touched.clear();
        }
        return work;
    }
    Result run(Kernel r,int k,int mode,bool audit) const {
        if (k<1 || k>groups || !(mode==-1 || mode==0 || mode==1 || mode==4))
            throw std::invalid_argument("Check k or number of matched types");
        Result out;
        out.winners.reserve(k);
        auto open=[&](int g) {
            double x=exact(r,g);
            if (audit) out.visits.push_back(g);
            ++out.opened;
            out.pairs+=L(ptr[g+1]-ptr[g])*r.rows;
            out.add({x,g},k);
        };
        if (mode<0) {
            for (int g=0;g<groups;++g) open(g);
            out.finish();
            return out;
        }
        std::vector<double> h(types);
        std::vector<Floor> floors(mode ? groups*r.rows : 0);
        std::vector<I> used(groups);
        out.postings=build(r,std::min(mode,types),h,floors,used);
        std::vector<Hit> pending(groups);
        if (audit) out.bounds.resize(groups);
        for (int g=0;g<groups;++g) {
            auto cap=capped(dot(h.data(),g), mode ? floors.data()+g*r.rows : nullptr,used[g]);
            double limit=(r.a[g]+r.b[g]*cap.value)+padding;
            pending[g]={limit,g};
            if (audit) out.bounds[g]=limit;
            out.forced+=cap.forced;
            out.fallbacks+=int(cap.fallback);
        }
        std::make_heap(pending.begin(),pending.end(),Worse{});
        while (!pending.empty()) {
            auto best=pending.front();
            if (int(out.winners.size())==k && best.score<out.winners[0].score - 2*tau) {
                out.unseen=best.score;
                break;
            }
            std::pop_heap(pending.begin(),pending.end(),Worse{});
            pending.pop_back();
            open(best.g);
        }
        out.finish();
        return out;
    }
    py::dict search(const A<double>& K,const A<double>& w,const A<double>& a,const A<double>& b,
                    int k,int mode,bool audit) const {
        auto r=verify(K,w,a,b);
        return run(r,k,mode,audit).output();
    }
};
}

PYBIND11_MODULE(_water,m) {
    py::class_<Index>(m,"Index")
        .def(py::init<const A<I>&,const A<I>&,const A<I>&,int>())
        .def("bytes",&Index::bytes)
        .def("all",&Index::all)
        .def("search",&Index::search);
    m.def("logarithm",[](double x){
        environment();
        if (!(x>=0x1p-100 && x<=0x1p100)) throw std::invalid_argument("Check log argument");
        return logarithm(x);
    });
}
