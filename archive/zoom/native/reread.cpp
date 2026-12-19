// Expected utility of a set of independently instrumented passages under a
// cardinality-weighted model. Integrate with respect to the all-negative law.
// The production panel has 32 items, four depths and at most four marked sites.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int M = 8; // maximum cardinality
constexpr int K = 32; // maximum depth
constexpr int N = 64; // maximum items
using Poly = std::array<double,M>;
struct Event { double weight, p; int item; };
struct Moments { double up, above, down, below; };

// c[h] sums the coefficients for complete recovery of h local sources.
// f[h] weights a recovered source by its share of total required evidence.
// Inputs use zero-based slots for h = 1,...,m.
struct Request {
    int n, m, bins, width, maxk;
    const int* cuts;
    const double *w, *p, *r, *c, *f;

    // Exact expected improvement of a singleton reveal, before choosing a batch.
    // The kth competing weight and the other items determine the swap gain.
    void one(double* out) const {
        std::array<int,N> idx{};
        std::iota(idx.begin(), idx.begin()+n,0);
        std::stable_sort(idx.begin(), idx.begin()+n, [this](int a, int b) {
            return w[a]>w[b];
        });
        for (int i=0;i<n;++i) {
            for (int z=0;z<width;++z) {
                int k=cuts[z];
                if (k==n) continue;
                int pivot=idx[k-1];
                for(int pos=0;pos<k;++pos) if(idx[pos]==i) {pivot=idx[k];break;}
                const double threshold=w[pivot];
                // Pick the smaller tail formula to avoid cancellation.
                double gap=0;
                for(int t=i*bins;t<(i+1)*bins;++t) {
                    double diff=w[i]*r[t]-threshold*p[t];
                    gap+=std::max(0., w[i]<=threshold ? diff : -diff);
                }
                if (!gap) continue;
                Poly high{}, other{};
                high[0]=other[0]=1;
                bool before=true;
                for(int pos=0;pos<n;++pos) {
                    int j=idx[pos];
                    if(j==i) continue;
                    if(j==pivot) {before=false;continue;}
                    for(int h=m-1;h>=1;--h) {
                        if(before) high[h]+=w[j]*high[h-1];
                        other[h]+=w[j]*other[h-1];
                    }
                }
                double *at=out+2*(i*width+z);
                for(int h=0;h<m;++h) {
                    at[0]+=gap*high[h]*c[h];
                    at[1]+=gap*other[h]*f[h];
                }
            }
        }
    }

    // Treat each potential response as the last (lowest-ranked) marked item
    // of a complete set, or as the distinguished recovered item in a fraction.
    void value(const bool* seen, double* out, std::vector<Event>& order) const {
        order.clear();
        for(int i=0;i<n;++i) {
            if(seen[i]) {
                for(int t=i*bins;t<(i+1)*bins;++t)
                    order.push_back({w[i]*r[t]/p[t],p[t],i});
            } else order.push_back({w[i],1.,i});
        }
        std::sort(order.begin(),order.end(),[](const Event& a,const Event& b){
            return a.weight==b.weight ? a.item<b.item : a.weight>b.weight;
        });
        // Positive suffix sums prevent cancellation when a tiny branch is last.
        std::array<Moments,N> moment{};
        std::vector<std::pair<double,double>> below(order.size());
        for(int u=int(order.size())-1;u>=0;--u) {
            auto a=order[u];
            auto& x=moment[a.item];
            below[u]={x.down,x.below};
            x.down+=a.p;
            x.below+=a.p*a.weight;
        }
        double stop[K][2]{};
        int certain=0;
        for(int u=0;u<int(order.size());++u) {
            const auto& a=order[u];
            if(certain>maxk) break;
            auto& x=moment[a.item];
            x.down=below[u].first;
            x.below=below[u].second;
            if(certain<maxk) {
                // Coefficients by number of competitors ahead and number marked.
                // For complete sets all other marked items must be ahead of a.
                Poly all[K]{}, share[K]{};
                all[0][0]=share[0][0]=1;
                int limit=0;
                for(int j=0;j<n;++j) {
                    if(j==a.item) continue;
                    const auto& b=moment[j];
                    if(b.up==0. && b.below==0. && b.down==1.) continue;
                    limit=std::min(maxk-1,limit+(b.up>0.));
                    for(int d=limit;d>=0;--d) {
                        for(int h=m-1;h>=0;--h) {
                            double v=all[d][h]*b.down;
                            double y=share[d][h]*b.down;
                            if(h) y+=share[d][h-1]*b.below;
                            if(d) {
                                v+=all[d-1][h]*b.up;
                                y+=share[d-1][h]*b.up;
                                if(h) {
                                    v+=all[d-1][h-1]*b.above;
                                    y+=share[d-1][h-1]*b.above;
                                }
                            }
                            all[d][h]=v;
                            share[d][h]=y;
                        }
                    }
                }
                double mass=a.p*a.weight;
                for(int d=0;d<=limit;++d)
                    for(int h=0;h<m;++h) {
                        stop[d][0]+=mass*c[h]*all[d][h];
                        stop[d][1]+=mass*f[h]*share[d][h];
                    }
            }
            x.up+=a.p;
            x.above+=a.p*a.weight;
            if(x.down==0.) ++certain;
        }
        for(int z=0;z<width;++z)
            for(int d=0;d<cuts[z];++d)
                for(int t=0;t<2;++t) out[z*2+t]+=stop[d][t];
    }
};

D expected(const D& w,const D& p,const D& r,const D& c,const D& f,
           const I& k,const I& idx,const I& lengths,bool single) {
    if(w.ndim()!=2 || w.shape(0)<1 || w.shape(1)<1 || w.shape(1)>N ||
       c.ndim()!=2 || c.shape(1)<1 || c.shape(1)>M || c.shape(0)!=w.shape(0) ||
       f.ndim()!=2 || c.shape(0)!=f.shape(0) || c.shape(1)!=f.shape(1) ||
       p.ndim()!=3 || r.ndim()!=3 || p.shape(0)!=w.shape(0) || p.shape(1)!=w.shape(1) ||
       p.shape(2)<1 || p.shape(2)>128 || p.shape(0)!=r.shape(0) ||
       p.shape(1)!=r.shape(1) || p.shape(2)!=r.shape(2) ||
       k.ndim()!=1 || k.size()<1 || k.size()>K || lengths.ndim()!=1 ||
       lengths.size()<1 || lengths.size()>N+1 || idx.ndim()!=2 ||
       idx.shape(0)!=w.shape(0) || idx.shape(1)!=w.shape(1) || w.shape(0)>100000)
        throw std::invalid_argument("Check request shapes");
    int q=w.shape(0),n=w.shape(1),m=c.shape(1),b=p.shape(2),s=k.size();
    int maximum=0;
    for(int j=0;j<s;++j){
        if(k.data()[j]<1 || k.data()[j]>n || k.data()[j]>K)
            throw std::invalid_argument("Unsupported cut");
        maximum=std::max(maximum,k.data()[j]);
    }
    for(int j=0;j<lengths.size();++j)
        if(lengths.data()[j]<0 || lengths.data()[j]>n ||
           (j && lengths.data()[j]<=lengths.data()[j-1]))
            throw std::invalid_argument("Check prefix lengths");
    int size=single?n:int(lengths.size());
    D out({q,size,s,2});
    std::fill_n(out.mutable_data(),out.size(),0.);
    std::vector<Event> ev;
    ev.reserve(n*b);
    for(int i=0;i<q;++i) {
        Request req{n,m,b,s,maximum,k.data(),w.data()+i*n,p.data()+i*n*b,
                    r.data()+i*n*b,c.data()+i*m,f.data()+i*m};
        auto y=out.mutable_data()+i*size*s*2;
        if(single) {req.one(y);continue;}
        bool seen[N]{};
        int count=0;
        for(int j=0;j<size;++j) {
            for(;count<lengths.data()[j];++count) {
                int t=idx.data()[i*n+count];
                if(t<0 || t>=n || seen[t]) throw std::invalid_argument("Invalid review order");
                seen[t]=true;
            }
            req.value(seen,y+j*s*2,ev);
        }
    }
    return out;
}
} // namespace
PYBIND11_MODULE(_reread,m) {
    m.def("expected",&expected);
}
