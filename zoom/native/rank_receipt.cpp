// Refine uncertain queries, retaining the exact CDF at every previously asked height.
#include "rank_bracket.cpp"

namespace {
using I64=py::array_t<int64_t,py::array::c_style | py::array::forcecast>;
using Flags=py::array_t<bool>;
constexpr int STATS=8;

struct ItemPath {
    std::vector<Height> level;
    std::vector<Atom> atoms;
    std::vector<double> peak,singular;
    std::vector<unsigned char> available;
    std::vector<double> cdf;
    bool pending;
    int cells=0,visited=0,passes=0,first=0,critical=0;
    bool exact=false;

    void build(Bracket& b,const double* p,const double* a,const double* z,
               int n,int fine,int rule){
        // Recycle the largest arrays across consecutive service blocks.
        b.atoms.swap(atoms);
        b.heights.swap(level);
        b.events(p,a,z,n);
        b.atoms.swap(atoms);
        b.heights.swap(level);
        peak=b.peak;
        singular=b.other;
        available.assign(level.size(),0);
        cdf.resize(level.size()*b.m);
        pending=true;
        cells=visited=passes=first=critical=0;
        exact=false;
        double rank=0.,total=0.;
        int last=int(level.size())-1;
        for(int i=0;i<=last;++i){
            auto& h=level[i];
            double wt=h.mass;
            if(!rule) wt=1.;
            if(rule>=2){
                double hi=level[std::max(i-1,0)].y,lo=level[std::min(i+1,last)].y;
                double gap=(hi-lo)/hi;
                double v=b.velocity[std::min(2*b.m,int((rank+.5*h.mass)*2.))];
                wt=rule==2?std::sqrt(h.mass*std::max(1e-14,gap)):
                    std::sqrt(h.mass*std::max(1e-14,gap)*std::max(1e-6,v));
            }
            h.center=total+(rule?.5*wt:0.);
            total+=wt;
            rank+=h.mass;
        }
        // Floor once at the finest requested level. Coarser cells are exact unions.
        for(auto& h:level) h.center=std::min(fine-1,int((h.center/total)*fine));
    }

    void evaluate(Bracket& b,const double* p,int factor,bool reuse,double* low,double* high){
        int m=b.m;
        b.other=singular;
        std::fill(b.sweep.initial.begin(),b.sweep.initial.end(),0);
        std::fill(b.sweep.top.begin(),b.sweep.top.end(),0.);
        std::fill_n(low,m,0.);
        std::fill_n(high,m,0.);
        const double* before=nullptr;
        int h=0,step=0,right=0;
        for(int i=0;i<int(level.size());i=right+1){
            right=i;
            int edge=(int(level[i].center)/factor+1)*factor;
            while(right+1<int(level.size()) && level[right+1].center<edge) ++right;
            double hi=level[i].y,lo=level[right].y;
            if(i!=right)
                for(int id=0;id<m;++id) b.previous[id]=b.hinge(hi,id,p[id]);
            for(;step<level[right].end;++step){
                const auto& t=atoms[step];
                int id=t.index;
                if(t.initial){b.sweep.initial[id]=1;++h;}
                b.sweep.top[id]=std::min(1.,b.sweep.top[id]+t.off);
                b.other[id]=std::min(1.,b.other[id]+t.on);
            }
            double* after=cdf.data()+size_t(right)*m;
            ++visited;
            if(!reuse || !available[right]){
                b.update_cdf(h);
                std::copy_n(b.next.data(),m,after);
                available[right]=1;
                ++cells;
            }
            if(i==right){
                for(int id=0;id<m;++id){
                    double weight=std::max(0.,(before?before[id]:1.)-after[id]);
                    double s=weight*b.hinge(lo,id,p[id]);
                    low[id]+=s;
                    high[id]+=s;
                }
            }else{
                for(int id=0;id<m;++id){
                    double weight=std::max(0.,(before?before[id]:1.)-after[id]);
                    double x=b.previous[id],y=b.hinge(lo,id,p[id]);
                    low[id]+=weight*std::min(x,y);
                    high[id]+=weight*((lo<=p[id] && p[id]<=hi)?peak[id]:std::max(x,y));
                }
            }
            before=after;
        }
        if(!passes) first=cells;
        ++passes;
    }
};

inline bool ahead(double x,int i,double y,int j){
    return x>y || (x==y && i<j);
}

struct Queue {
    const int m,block;
    Bracket b;
    std::vector<ItemPath> records;
    std::vector<double> lo,hi,candidate,key,exact;
    std::vector<int> order;
    Queue(int n,int width,int bins,const Vec& d):m(n),block(width),b(n,bins,d),
        records(block),lo(m*block),hi(m*block),candidate(m*block),key(m*block),
        exact(m),order(m*block){}

    void arrange(int n,const double* scores){
        std::sort(order.begin(),order.begin()+n,[&](int i,int j){
            return ahead(scores[i],i,scores[j],j);
        });
    }

    bool check(int n,const int64_t* fee,int64_t budget,bool* paid){
        arrange(n,candidate.data());
        int64_t left=budget;
        for(int h=0;h<n;++h){
            int i=order[h];
            paid[i]=fee[i]<=left;
            if(paid[i]) left-=fee[i];
            key[i]=paid[i]?lo[i]:hi[i];
        }
        arrange(n,key.data());
        // Of the earlier threats only the one with the weakest lower endpoint
        // is needed for the overlap test. All are marked for possible refinement.
        int weakest=-1;
        bool refine=false;
        int64_t forced=0;
        auto mark=[&](int i){
            if(lo[i]==hi[i]) return;
            auto& z=records[i/m];
            ++z.critical;
            z.pending=true;
            refine=true;
        };
        for(int h=0;h<n;++h){
            int i=order[h];
            if(paid[i]){
                if(weakest>=0 && ahead(hi[i],i,lo[weakest],weakest)) mark(i);
                forced+=fee[i];
            }else if(fee[i]<=budget-forced){
                mark(i);
                if(weakest<0 || ahead(lo[weakest],weakest,lo[i],i)) weakest=i;
            }
        }
        if(weakest>=0 && !refine) throw std::runtime_error("Unresolved exact priorities");
        return refine;
    }

    void run(int size,const double* p,const double* a,const double* z,int bins,
          const int64_t* fee,const double* price,int64_t budget,int rule,int start,int factor,
          int stop,bool reuse,const double* proposal,double pad,bool* out,bool* previous,int* stats){
        int fine=start;
        if(factor>1) while(fine<stop) fine*=factor;
        for(int i=0;i<size;++i)
            records[i].build(b,p+i*m,a+i*m*bins,z+i*m*bins,bins,fine,rule);
        std::iota(order.begin(),order.begin()+size*m,0);
        int level=start;
        int rounds=0;
        while(true){
            for(int i=0;i<size;++i){
                auto& rec=records[i];
                if(!rec.pending) continue;
                rec.pending=false;
                int q=i*m;
                if(level>fine){
                    b.sweep.run(p+q,a+q*bins,z+q*bins,bins,1.,nullptr,exact.data());
                    rec.exact=true;
                    for(int j=0;j<m;++j)
                        candidate[q+j]=lo[q+j]=hi[q+j]=std::max(0.,exact[j])/price[q+j];
                }else{
                    rec.evaluate(b,p+q,fine/level,reuse,lo.data()+q,hi.data()+q);
                    for(int j=q;j<q+m;++j){
                        double x=std::max(0.,lo[j]-pad)/price[j];
                        double y=std::min(p[j],hi[j]+pad)/price[j];
                        if(!std::isfinite(x+y) || y<x) throw std::runtime_error("Empty interval");
                        double w=proposal?proposal[j]/price[j]:.5*(x+y);
                        lo[j]=x;
                        hi[j]=y;
                        candidate[j]=std::max(x,std::min(w,y));
                    }
                }
            }
            bool refine=check(size*m,fee,budget,out);
            if(!rounds) std::copy_n(out,size*m,previous);
            ++rounds;
            if(!refine) break;
            level=level>=fine?fine+1:level*factor;
            if(rounds>size+36) throw std::runtime_error("Refinement did not terminate");
        }
        for(int i=0;i<size;++i){
            auto& r=records[i];
            auto* s=stats+i*STATS;
            s[0]=r.first; s[1]=r.cells; s[2]=r.visited; s[3]=r.passes;
            s[4]=int(r.exact); s[5]=r.critical; s[6]=rounds; s[7]=int(r.level.size());
        }
    }
};

py::tuple plan(Vec prior,Vec negative,Vec positive,Vec discount,I64 fees,Vec price,
          I64 budget,int block,int rule,int start,int factor,int stop,bool reuse,Vec guess,double pad){
    auto p=prior.unchecked<2>();
    auto a=negative.unchecked<3>(),z=positive.unchecked<3>();
    auto c=fees.unchecked<2>();
    auto h=price.unchecked<2>();
    auto cap=budget.unchecked<1>();
    int N=p.shape(0),m=p.shape(1),bins=a.shape(2);
    if(N<1||m<1||m>96||bins<1||bins>256||a.shape(0)!=N||a.shape(1)!=m||
       z.shape(0)!=N||z.shape(1)!=m||z.shape(2)!=bins||discount.ndim()!=1||
       discount.size()<1||discount.size()>32||block<1||block>512||rule<0||rule>3||
       c.shape(0)!=N||c.shape(1)!=m||h.shape(0)!=N||h.shape(1)!=m||
       cap.shape(0)!=(N+block-1)/block||start<1||start>1000000||factor<1||factor>16||
       stop<1||stop>1000000||int64_t(std::min(block,N))*m*m*(bins+1)>35000000||
       (guess.size() && (guess.ndim()!=2||guess.shape(0)!=N||guess.shape(1)!=m))||
       !std::isfinite(pad)||pad<0.)
        throw std::invalid_argument("Check layout of priority requests");
    Flags paid({N,m}),previous({N,m});
    auto dest=paid.mutable_unchecked<2>(),old=previous.mutable_unchecked<2>();
    py::array_t<int> stats({N,STATS});
    auto counts=stats.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        Queue q(m,std::min(N,block),bins,discount);
        for(int i=0;i<N;i+=block){
            int n=std::min(N-i,block);
            q.run(n,&p(i,0),&a(i,0,0),&z(i,0,0),bins,&c(i,0),&h(i,0),cap(i/block),
                rule,start,factor,stop,reuse,guess.size()?guess.data()+i*m:nullptr,pad,
                &dest(i,0),&old(i,0),&counts(i,0));
        }
    }
    return py::make_tuple(paid,previous,stats);
}
}
PYBIND11_MODULE(_rank_receipt,m){m.def("all",&plan);}
