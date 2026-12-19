// Coarsen the *rival order statistic*. A cell's mass comes from two exact CDFs.
#include "flip_price.cpp"
#include <numeric>

namespace {

struct Atom {
    double y, off, on;
    int index;
    bool initial;
};

struct Height {
    double y, mass, center;
    int end;
};

struct Bracket {
    int m,k;
    Sweep sweep;
    std::vector<double> peak,other,loss,cdf,next,previous,velocity;
    std::vector<Atom> atoms;
    std::vector<Height> heights;

    Bracket(int n,int bins,const Vec& d)
        :m(n),k(d.size()),sweep(n,bins,d,true),peak(n),other(n),loss(n),cdf(n),
        next(n),previous(n),velocity(2*n+2){
        atoms.reserve(size_t(n)*(bins+1));
        heights.reserve(size_t(n)*(bins+1));
        // Used only to place trial split boundaries. No assumption on Poisson counts
        // is used by the bound or the exact computation.
        for(int t=0;t<int(velocity.size());++t){
            double x=t*.5,prob=std::exp(-x),v=0.;
            for(int j=0;j<k;++j){
                v+=prob*(d.data()[j]-(j+1<k?d.data()[j+1]:0.));
                prob*=x/(j+1);
            }
            velocity[t]=v;
        }
    }

    void events(const double* p,const double* off,const double* on,int bins){
        atoms.clear();
        heights.clear();
        for(int i=0;i<m;++i){
            peak[i]=other[i]=loss[i]=0.;
            if(!p[i]) continue;
            atoms.push_back({p[i],0.,0.,i,true});
            for(int j=0;j<bins;++j){
                int z=i*bins+j;
                double u=off[z],v=on[z];
                peak[i]+=p[i]*std::max(0.,v-u);
                if(!u) other[i]+=v;
                else if(v){
                    double x=p[i]*v/u;
                    if(!std::isfinite(x)) throw std::invalid_argument("Paid score overflow");
                    if(x>0) atoms.push_back({x,u,v,i,false});
                }
            }
        }
        // Coalesced heights preserve all score ties across different sites.
        std::sort(atoms.begin(),atoms.end(),[](const auto& a,const auto& b){return a.y>b.y;});
        for(int r=0;r<int(atoms.size());++r){
            const auto& a=atoms[r];
            if(heights.empty() || a.y!=heights.back().y)
                heights.push_back({a.y,0.,0.,r+1});
            auto& t=heights.back();
            t.mass+=.5*(a.initial?1.:a.off);
            t.end=r+1;
        }
    }

    void partition(int count,int rule){
        int n=int(heights.size());
        if(!count || count>=n){
            for(int j=0;j<n;++j) heights[j].center=j;
            return;
        }
        if(!rule){
            for(int j=0;j<n;++j) heights[j].center=int64_t(j)*count/n;
            return;
        }
        double rank=0.,total=0.;
        for(int j=0;j<n;++j){
            auto& h=heights[j];
            double wt=h.mass;
            if(rule>=2){
                double hi=heights[std::max(j-1,0)].y,lo=heights[std::min(j+1,n-1)].y;
                // The relative gap is well-defined even at extreme finite scores.
                double gap=(hi-lo)/hi;
                double v=velocity[std::min(2*m,int((rank+.5*h.mass)*2.))];
                wt=rule==2?std::sqrt(h.mass*std::max(1e-14,gap)):
                    std::sqrt(h.mass*std::max(1e-14,gap)*std::max(1e-6,v));
            }
            h.center=total+.5*wt;
            total+=wt;
            rank+=h.mass;
        }
        for(auto& h:heights) h.center=std::min(count-1,int((h.center/total)*count));
    }

    // Integral of the next discount excluding each site. A representative suffices
    // for stationary sites on the same side of the threshold.
    void update_cdf(int h){
        int fixed[2]={-1,-1};
        sweep.up.n=sweep.down.n=0;
        for(int i=0;i<m;++i){
            bool high=sweep.initial[i];
            double q=high?1.-sweep.top[i]:sweep.top[i];
            if(!q){
                if(fixed[high]>=0) continue;
                fixed[high]=i;
            }
            (high?sweep.down:sweep.up).append(i,1.,q,1.-q);
        }
        std::fill(next.begin(),next.end(),0.);
        sweep.cross(h,1.,next.data());
        for(int i=0;i<m;++i){
            bool high=sweep.initial[i];
            if((high && sweep.top[i]==1.) || (!high && sweep.top[i]==0.))
                next[i]=next[fixed[high]];
            next[i]=std::abs(next[i]);
        }
    }

    double hinge(double y,int i,double p){
        double u=sweep.top[i],v=other[i];
        return std::max(0.,y<p? y*(1.-u)-p*(1.-v):p*v-y*u);
    }

    int run(const double* p,const double* off,const double* on,int bins,int count,int rule,
        double* low,double* high){
        events(p,off,on,bins);
        partition(count,rule);
        std::fill(cdf.begin(),cdf.end(),1.);
        std::fill_n(low,m,0.);
        std::fill_n(high,m,0.);
        std::fill(sweep.initial.begin(),sweep.initial.end(),0);
        std::fill(sweep.top.begin(),sweep.top.end(),0.);
        int h=0,groups=0,step=0;
        for(int i=0;i<int(heights.size());){
            int j=i;
            while(j+1<int(heights.size()) && heights[j+1].center==heights[i].center) ++j;
            double hi=heights[i].y,lo=heights[j].y;
            for(int id=0;id<m;++id) previous[id]=hinge(hi,id,p[id]);
            for(;step<heights[j].end;++step){
                const auto& t=atoms[step];
                int id=t.index;
                if(t.initial){sweep.initial[id]=1;++h;}
                sweep.top[id]=std::min(1.,sweep.top[id]+t.off);
                other[id]=std::min(1.,other[id]+t.on);
            }
            update_cdf(h);
            for(int id=0;id<m;++id){
                double weight=std::max(0.,cdf[id]-next[id]);
                double a=previous[id],b=hinge(lo,id,p[id]);
                low[id]+=weight*std::min(a,b);
                high[id]+=weight*((lo<=p[id] && p[id]<=hi)?peak[id]:std::max(a,b));
            }
            cdf.swap(next);
            ++groups;
            i=j+1;
        }
        return groups;
    }
};

py::tuple bounds(Vec prior,Vec negative,Vec positive,Vec discount,int count,int rule){
    auto p=prior.unchecked<2>();
    auto a=negative.unchecked<3>(),b=positive.unchecked<3>();
    int N=p.shape(0),m=p.shape(1),bins=a.shape(2);
    if(N<1 || m<1 || m>160 || bins<1 || a.shape(0)!=N || a.shape(1)!=m ||
       b.shape(0)!=N || b.shape(1)!=m || b.shape(2)!=bins || discount.ndim()!=1 ||
       discount.size()<1 || discount.size()>32 || rule<0 || rule>3 || count<0 || count>10000000 ||
       int64_t(m)*bins>2000000)
        throw std::invalid_argument("Invalid dimensions or grouping scheme");
    Vec lo({N,m}),hi({N,m});
    py::array_t<int> groups(N);
    auto l=lo.mutable_unchecked<2>(),u=hi.mutable_unchecked<2>();
    auto g=groups.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        Bracket plan(m,bins,discount);
        for(int i=0;i<N;++i)
            g(i)=plan.run(&p(i,0),&a(i,0,0),&b(i,0,0),bins,count,rule,&l(i,0),&u(i,0));
    }
    return py::make_tuple(lo,hi,groups);
}
}
PYBIND11_MODULE(_rank_bracket,m){m.def("all",&bounds);}
