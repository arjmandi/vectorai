// Coarse-to-fine certification of a discrete reading using several signed field scores.
// Candidate offsets, graph edges, coefficient arrays and orientation are public inputs.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using std::vector;
template<class T> using M = py::array_t<T,py::array::c_style | py::array::forcecast>;
using Path = std::array<int,3>;
static constexpr double INF=std::numeric_limits<double>::infinity();

struct Count {
    long long edges=0, work=0, cache=0, cells=0, solved=0;
};

// On each coarse triangle use the largest positive deviation seen at a
// fine vertex touching it. For each of these fine inputs the whole residual
// is thus covered by the convex combination of the three corrections.
static void sandwich(const double *v,int k,int r,int kind,
                     double *down,double *up,Count &count) {
    const int d=r+1, h=k/r, w=k+1;
    auto val=[&](int a,int b){return v[(a*h)*w+b*h];};
    for(int i=0;i<=r;++i) for(int j=i;j<=r;++j) {
        down[i*d+j]=val(i,j);
        up[i*d+j]=kind==1?val(i,std::min(j+1,r)):0.;
    }
    if(kind==1) return;
    if(kind!=2) throw std::invalid_argument("Unknown enclosure");
    for(int x=0;x<=k;++x) {
        int i=x/h,a=x%h;
        for(int y=x;y<=k;++y) {
            int j=y/h,b=y%h, base=i*d+j;
            int first=h-std::max(a,b), both=std::min(a,b), rest=std::abs(a-b);
            if(first==h)continue;
            int middle=base+(a>b?d:1), last=base+d+1;
            double m=first*down[base];
            if(both)m+=both*down[last];
            if(rest)m+=rest*down[middle];
            double error=v[x*w+y]-m/h;
            if(error>0) {
                up[base]=std::max(up[base],error);
                if(both)up[last]=std::max(up[last],error);
                if(rest)up[middle]=std::max(up[middle],error);
            }
        }
    }
    count.cells+=(k+1LL)*(k+2)/2;
    for(int i=0;i<=r;++i) for(int j=i;j<=r;++j) up[i*d+j]+=down[i*d+j];
}

static M<double> envelope(M<double> v,int r,int kind) {
    if(v.ndim()!=2||v.shape(0)!=v.shape(1)||v.shape(0)<2||
       v.shape(0)>2049||r<1||(v.shape(0)-1)%r)
        throw std::invalid_argument("Invalid table");
    M<double> out({2,r+1,r+1});
    std::fill_n(out.mutable_data(),out.size(),0.);
    Count count;
    sandwich(v.data(),int(v.shape(0)-1),r,kind,out.mutable_data(),
             out.mutable_data()+(r+1)*(r+1),count);
    return out;
}

// Compute all nonterminal prefixes row-wise to exploit row contiguity.
// Entries below the diagonal of an input matrix are never used.
static inline void advance(const double *prior,double *next,const double *u,
                           int d,bool last,int stride,int width,Count &c) {
    if(last) {
        double best=-INF;
        for(int x=0;x<d;++x) best=std::max(best,prior[x]+u[x*stride*width+(d-1)*stride]);
        next[d-1]=best;
        c.edges+=d;
    } else {
        for(int y=0;y<d;++y)next[y]=prior[0]+u[y*stride];
        if(stride==1) {
            for(int x=1;x<d;++x) {
                const double *row=u+x*width;
                double b=prior[x];
                for(int y=x;y<d;++y)next[y]=std::max(next[y],b+row[y]);
            }
        } else {
            for(int x=1;x<d;++x) {
                const double *row=u+x*stride*width;
                double b=prior[x];
                for(int y=x;y<d;++y)next[y]=std::max(next[y],b+row[y*stride]);
            }
        }
        c.edges+=d*(d+1)/2;
    }
}

struct Read {
    const int *ids,*ptr;
    int peak,R,n;
    vector<double> dp,back;
    vector<int> last;
    Count cost;

    Read(const int *x,const int *s,int m,int r,int a):
        ids(x),ptr(s),peak(m),R(r),n(a),dp((m+1)*(r+1)),back((m+1)*(r+1)) {}

    // Solve paths in common-prefix order. Materialize only coarse tables
    // requested by surviving views. The final stride-one pass is direct.
    void compute(const vector<int> &items,const double *input,int r,int kind,
                 bool share,vector<double> &lo,vector<double> &hi) {
        int h=R/r,d=r+1,f=d*d,dim=R+1;
        vector<int> row(n,-1);
        vector<double> matrix;
        int previous=-1;
        bool pack=kind||h!=1;
        if(pack)matrix.reserve(n*f*(kind?2:1));
        for(auto j:items) {
            int start=ptr[j], end=ptr[j+1], length=end-start;
            const int *p=ids+start;
            if(!length){lo[j]=hi[j]=0.;continue;}
            if(length==1) {lo[j]=hi[j]=input[p[0]*dim*dim+R];continue;}
            ++cost.solved;
            if(r==R)++cost.work;
            int z=0;
            if(share&&previous>=0) {
                int a=ptr[previous],mx=std::min(length,ptr[previous+1]-a)-1;
                while(z<mx && p[z]==ids[a+z]) ++z;
                cost.cache+=z;
            }
            previous=j;
            for(;z<length;++z) {
                int i=p[z];
                auto u=input+i*dim*dim;
                if(pack) {
                    if(row[i]<0) {
                        row[i]=int(matrix.size());
                        matrix.resize(matrix.size()+f*(kind?2:1));
                        double *dest=matrix.data()+row[i];
                        if(kind) sandwich(u,R,r,kind,dest,dest+f,cost);
                        else for(int a=0;a<d;++a)for(int b=a;b<d;++b)
                            dest[a*d+b]=u[(a*h)*dim+b*h];
                    }
                    u=matrix.data()+row[i];
                }
                if(!z) {
                    std::copy_n(u,d,dp.data());
                    if(kind)std::copy_n(u+f,d,back.data());
                    cost.edges+=kind?2*d:d;
                } else {
                    advance(dp.data()+(z-1)*d,dp.data()+z*d,u,d,z+1==length,1,d,cost);
                    if(kind)advance(back.data()+(z-1)*d,back.data()+z*d,u+f,d,z+1==length,1,d,cost);
                }
            }
            lo[j]=dp[length*d-1]; hi[j]=kind?std::max(lo[j],back[length*d-1]):lo[j];
        }
    }
};

// Exact three-layer messages and reverse max-marginals. To discard a path,
// subtract the proposed winner from it first, cancelling common states.
struct Lattice {
    Path size,base;
    const bool *before,*after;
    int n;
    vector<double> lower,upper,fix,possible;
    vector<char> live;
    vector<int> left,right;

    Lattice(const M<bool>&a,const M<bool>&b):
        size{int(a.shape(0)),int(a.shape(1)),int(b.shape(1))},
        base{0,size[0],size[0]+size[1]},before(a.data()),after(b.data()),n(base[2]+size[2]),
        lower(n),upper(n),fix(n),possible(n),live(n,true),left(size[1]),right(size[1]) {}

    Path best(const vector<double> &v,bool propagate) {
        double opt=-INF; Path answer{-1,-1,-1};
        if(propagate)std::fill(possible.begin(),possible.end(),-INF);
        for(int m=0;m<size[1];++m) {
            int j=m+base[1];
            if(!live[j])continue;
            int a=-1,c=-1;
            for(int i=0;i<size[0];++i)
                if(live[i]&&before[i*size[1]+m]&&(a<0||v[i]>v[a]))a=i;
            for(int u=0;u<size[2];++u) {
                int t=u+base[2];
                if(live[t]&&after[m*size[2]+u]&&(c<0||v[t]>v[c]))c=t;
            }
            if(a<0||c<0)continue;
            double value=(v[a]+v[j])+v[c];
            if(value>opt) {opt=value;answer={a,j,c};}
            if(propagate) {
                possible[j]=value;
                for(int i=0;i<size[0];++i)
                    if(live[i]&&before[i*size[1]+m])
                        possible[i]=std::max(possible[i],v[i]+v[j]+v[c]);
                for(int u=0;u<size[2];++u) {
                    int t=u+base[2];
                    if(live[t]&&after[m*size[2]+u])
                        possible[t]=std::max(possible[t],v[a]+v[j]+v[t]);
                }
            }
        }
        if(answer[0]<0)throw std::invalid_argument("No compatible reading");
        return answer;
    }

    void eliminate(double padding) {
        Path p=best(lower,false);
        fix=upper;
        for(int i:p)fix[i]=lower[i];
        best(fix,true);
        double value=lower[p[0]]+lower[p[1]]+lower[p[2]];
        for(int i=0;i<n;++i) if(possible[i]<value-padding)live[i]=false;
        for(int i:p)if(!live[i])throw std::runtime_error("Unsafe pruning");
    }
};

static py::dict solve(vector<M<double>> signals,M<double> weights,M<int> names,
                      M<int> ptr,M<double> offsets,M<double> factor,
                      M<bool> left,M<bool> right,int first,int kind,bool jump,
                      bool reuse,double padding) {
    if(!signals.size()||weights.ndim()!=3||weights.shape(0)!=int(signals.size())||
       weights.shape(1)!=3||weights.shape(2)<1||weights.shape(2)>11||
       offsets.ndim()!=1||factor.ndim()!=1||names.ndim()!=1||ptr.ndim()!=1||
       left.ndim()!=2||right.ndim()!=2||left.shape(1)!=right.shape(0)||
       left.size()>10000000||right.size()>10000000||
       left.shape(0)<1||left.shape(1)<1||right.shape(1)<1||
       names.size()>100000000||kind<0||kind>2||padding<0||!std::isfinite(padding))
        throw std::invalid_argument("Invalid score bundle");
    int levels=int(weights.shape(2)),k=1<<(levels-1);
    const auto &s=signals[0];
    if(s.ndim()!=4||s.shape(0)!=3||s.shape(1)<1||s.shape(1)>4096||
       s.shape(2)!=k+1||s.shape(3)!=k+1||s.size()>200000000||
       first<1||first>k||(first&(first-1))||(!kind&&first!=k))
        throw std::invalid_argument("Check orientation and grid");
    for(const auto &b:signals)if(b.ndim()!=4||b.size()!=s.size()||b.shape(0)!=3||
                                b.shape(1)!=s.shape(1)||b.shape(2)!=k+1||b.shape(3)!=k+1)
        throw std::invalid_argument("Different fields");
    Lattice graph(left,right);
    int total=graph.n,n=int(s.shape(1)),peak=1;
    if(ptr.size()!=total+1||offsets.size()!=total||factor.size()!=total||
       ptr.data()[0]!=0||ptr.data()[total]!=names.size())
        throw std::invalid_argument("Check pointers");
    for(int j=0;j<total;++j) {
        int m=ptr.data()[j+1]-ptr.data()[j];
        if(ptr.data()[j+1]<ptr.data()[j]||ptr.data()[j+1]>names.size()||
           m>n||!std::isfinite(offsets.data()[j])||
           factor.data()[j]<0||!std::isfinite(factor.data()[j]))
            throw std::invalid_argument("Bad candidate data");
        peak=std::max(peak,m);
    }
    const int *ids=names.data(),*pos=ptr.data();
    for(int j=0;j<names.size();++j)
        if(ids[j]<0||ids[j]>=n)throw std::invalid_argument("Missing source");
    Read op(ids,pos,peak,k,n);
    vector<int> live(total);
    vector<double> small(total),large(total),fixed(offsets.data(),offsets.data()+total);
    vector<long long> visits;
    int grids=0;
    for(int i=0;i<total;++i)live[i]=i;
    if(reuse)for(int j=0;j<3;++j) {
        auto compare=[&](int x,int y){
            return std::lexicographical_compare(ids+pos[x],ids+pos[x+1],ids+pos[y],ids+pos[y+1]);
        };
        std::sort(live.begin()+graph.base[j],live.begin()+graph.base[j]+graph.size[j],compare);
    }
    for(int u=0;u<levels;++u) {
        int r=1<<u;
        bool stage=(r==k||r==first||(!jump&&r>first));
        if(stage)++grids;
        graph.lower=fixed;graph.upper=fixed;
        for(int level=0;level<3;++level) {
            vector<int> proposals;
            int start=graph.base[level];
            for(int i=start;i<start+graph.size[level];++i)
                if(graph.live[live[i]])proposals.push_back(live[i]);
            if(stage)visits.push_back(proposals.size());
            if(kind&&proposals.size()==1)continue;
            for(int b=0;b<(int)signals.size();++b) {
                auto c=weights.data()+(3*b+level)*levels;
                double tail=0.,min=0.,max=0.;
                for(int j=levels-1;j>u;--j) {
                    tail+=c[j];min=std::min(min,tail);max=std::max(max,tail);
                }
                bool more=stage&&r<k&&(min!=0||max!=0);
                if(!c[u]&&!more)continue;
                op.compute(proposals,signals[b].data()+level*n*(k+1)*(k+1),r,
                           more?kind:0,reuse,small,large);
                for(auto i:proposals) {
                    double y=small[i]*factor.data()[i];
                    double z=c[u]*y;
                    fixed[i]+=z;
                    if(stage) {
                        double gap=(large[i]-small[i])*factor.data()[i];
                        graph.lower[i]+=z+tail*y+min*gap;
                        graph.upper[i]+=z+tail*y+max*gap;
                    }
                }
            }
        }
        if(stage&&r<k)graph.eliminate(padding);
    }
    auto path=graph.best(fixed,false);
    for(int j=0;j<3;++j)path[j]-=graph.base[j];
    auto c=op.cost;
    py::dict result;
    result["path"]=path;
    result["edges"]=c.edges;
    result["work"]=c.work;
    result["cells"]=c.cells;
    result["shared"]=c.cache;
    result["solved"]=c.solved;
    result["stages"]=grids;
    result["visits"]=visits;
    return result;
}

PYBIND11_MODULE(_alignment_screen,m) {
    m.def("solve",&solve);
    m.def("envelope",&envelope);
}
