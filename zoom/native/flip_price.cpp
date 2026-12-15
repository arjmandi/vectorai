// Integrated marginal discount of every site, from rising and falling counts.
// A single threshold sweep covers every probability on the diagonal.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
struct Measure {
    int m, k;
    std::vector<double> table;
    Measure(int n, const Vec& discount, bool integral)
        :m(n),k(int(discount.size())),table(size_t(m)*m*m,0.) {
        auto d=[&](int h){return h<k?discount.data()[h]:0.;};
        // h rivals originally ahead. There are a rises and b falls available.
        for(int s=0;s<m;++s) for(int b=0;b<=s;++b){
            int a=s-b;
            for(int h=b;h<m-a;++h){
                double v=d(h);
                if(integral){
                    if(a) v+=a*get(h+1,a-1,b);
                    if(b) v+=b*get(h-1,a,b-1);
                    get(h,a,b)=v/(1+s);
                } else get(h,a,b)=d(h+a-b);
            }
        }
    }
    double& get(int h,int a,int b){return table[(h*m+a)*m+b];}
};

struct Site {
    int id;
    double raw,flip,keep;
};

// All products and contractions are nonnegative. No polynomial division.
struct Side {
    int width, n;
    std::vector<Site> active;
    std::vector<double> rows,back;
    explicit Side(int m): width(m+1), n(0), active(m),
        rows(size_t(width)*width,0.), back(width) {rows[0]=1.;}

    void append(int id,double raw,double p,double f){
        active[n++]={id,raw,p,f};
    }
    double* prefix(int r){return rows.data()+r*width;}
    void form(){
        for(int i=0;i<n;++i){
            const auto v=active[i];
            const double* u=prefix(i);
            double* y=prefix(i+1);
            y[0]=v.keep*u[0];
            for(int j=1;j<=i;++j) y[j]=v.keep*u[j]+v.flip*u[j-1];
            y[i+1]=v.flip*u[i];
        }
    }
    // back[j] includes all sites after i and the entire opposite side.
    void assign(double scale,double* out){
        for(int i=n-1;i>=0;--i){
            const auto v=active[i];
            const auto* u=prefix(i);
            double s=0.;
            for(int j=0;j<=i;++j) s+=back[j]*u[j];
            out[v.id]+=scale*v.raw*s;
            for(int j=0;j<i;++j) back[j]=back[j]*v.keep+back[j+1]*v.flip;
        }
    }
};

struct Event {double value,weight,below;int site;bool initial;};

struct Sweep {
    int m,k;
    Measure impact;
    Side up,down;
    std::vector<Event> ev;
    std::vector<double> top,bottom;
    std::vector<int> initial;
    Sweep(int n,int bins,const Vec& d,bool integral)
        :m(n),k(int(d.size())),impact(n,d,integral),up(n),down(n),top(n),bottom(n),initial(n) {
        ev.reserve(size_t(n)*(bins+1));
    }
    // h includes all initially above, possibly the site being priced.
    void cross(int h,double w,double* out){
        int na=up.n,nb=down.n;
        if(!w || !(na+nb) || h-nb>=k) return;
        up.form();
        down.form();
        const auto *a=up.prefix(na), *b=down.prefix(nb);
        // Positive contribution. Leave one rise out of a. Contract the falls once.
        if(na){
            int first=std::max(0,h-k+1);
            for(int u=0;u<na;++u){
                auto* d=&impact.get(h,u,0);
                double s=0.;
                for(int v=first;v<=nb;++v) s+=b[v]*d[v];
                up.back[u]=s;
            }
            up.assign(w,out);
        }
        // Negative contribution. Remove a previously high site before counting.
        if(nb){
            std::fill_n(down.back.data(),nb,0.);
            int first=std::max(0,h-k);
            for(int u=0;u<=na;++u){
                auto* d=&impact.get(h-1,u,0);
                for(int v=first;v<nb;++v) down.back[v]+=a[u]*d[v];
            }
            down.assign(-w,out);
        }
    }
    void run(const double* p,const double* off,const double* on,int bins,
             double first,const double* open,double* out) {
        ev.clear();
        std::fill_n(out,m,0.);
        for(int i=0;i<m;++i){
            if(!p[i]) continue;
            ev.push_back({p[i],0.,0.,i,true});
            for(int j=0;j<bins;++j){
                int z=i*bins+j;
                if(!off[z]){ out[i]+=first*p[i]*on[z]; continue; }
                double v=p[i]*on[z]/off[z];
                if(!std::isfinite(v)) throw std::invalid_argument("Paid weight overflow");
                ev.push_back({v,off[z],0.,i,false});
            }
        }
        std::sort(ev.begin(),ev.end(),[](const Event& x,const Event& y){
            return x.value>y.value || (x.value==y.value && x.site<y.site);
        });
        // Use the short side of the event sum directly even when it is tiny.
        std::fill(bottom.begin(),bottom.end(),0.);
        for(int r=int(ev.size())-1;r>=0;--r){
            auto& e=ev[r];
            e.below=bottom[e.site];
            bottom[e.site]+=e.weight;
        }
        std::fill(top.begin(),top.end(),0.);
        std::fill(initial.begin(),initial.end(),0);
        int h=0;
        for(size_t r=0;r<ev.size();++r){
            const auto& e=ev[r];
            int i=e.site;
            if(e.initial){initial[i]=1; ++h;}
            top[i]+=e.weight;
            bottom[i]=e.below;
            double w=e.value-(r+1<ev.size()?ev[r+1].value:0.);
            if(w<=0.) continue;
            up.n=down.n=0;
            for(int l=0;l<m;++l){
                bool high=initial[l];
                double q=high?bottom[l]:top[l];
                if(q<=0.) continue;
                double f=high?top[l]:bottom[l];
                double t=open?open[l]:1.;
                (high?down:up).append(l,q,t*q,(1.-t)+t*f);
            }
            cross(h,w,out);
        }
    }
};

Vec price(Vec prior,Vec negative,Vec positive,Vec discount,Vec rates){
    auto p=prior.unchecked<2>();
    auto a=negative.unchecked<3>(),b=positive.unchecked<3>();
    int N=p.shape(0),m=p.shape(1),bins=a.shape(2);
    if(N<1 || m<1 || m>160 || bins<1 || a.shape(0)!=N || a.shape(1)!=m ||
       b.shape(0)!=N || b.shape(1)!=m || b.shape(2)!=bins || discount.ndim()!=1 ||
       discount.size()<1 || discount.size()>32 || rates.ndim()!=1 ||
       (rates.size()!=0 && rates.size()!=m) || int64_t(m)*bins>2000000)
        throw std::invalid_argument("Check price dimensions");
    Vec result({N,m});
    auto dest=result.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        Sweep sweep(m,bins,discount,rates.size()==0);
        for(int i=0;i<N;++i){
            sweep.run(&p(i,0),&a(i,0,0),&b(i,0,0),bins,discount.data()[0],
                rates.size()?rates.data():nullptr,&dest(i,0));
        }
    }
    return result;
}
}

PYBIND11_MODULE(_flip_price,m){m.def("all",&price);}
