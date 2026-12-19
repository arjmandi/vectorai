// Value and every derivative of randomized access to rank observations.
// The leaf receives the time integral of the next discount due to all other leaves.
// Move that integral down *before* changing the distribution in the subtree.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using Vec=py::array_t<double,py::array::c_style | py::array::forcecast>;
constexpr int LIMIT=32;
using Cells=std::array<double,LIMIT+1>;

struct Level {
    int i;
    double threshold,paid,remaining,free;
};
struct Tree {
    int n,k,size=1,depth=0;
    std::vector<Cells> count,wait;
    std::vector<int> cap;
    Cells d{},sum{};
    std::vector<Level> events;
    std::vector<double> singular,delta;
    Tree(int N,int bins,const Vec &discount):n(N),k(int(discount.size())),singular(n),delta(n){
        while(size<n){size*=2;++depth;}
        count.resize(2*size);
        wait.resize(2*size);
        cap.resize(2*size);
        for(int i=0;i<k;++i){
            d[i]=discount.data()[i];
            sum[i+1]=sum[i]+d[i];
        }
        events.reserve(size_t(n)*(bins+1));
    }
    void prepare(const double *p,const double *a,const double *b,int bins){
        events.clear();
        for(int i=0;i<n;++i){
            singular[i]=0.;
            if(!p[i]) continue;
            events.push_back({i,p[i],0.,0.,1.});
            for(int j=0;j<bins;++j){
                int z=i*bins+j;
                if(a[z]==0.){
                    singular[i]+=d[0]*p[i]*b[z];
                    continue;
                }
                double t=p[i]*b[z]/a[z];
                if(!std::isfinite(t)) throw std::invalid_argument("score overflow");
                events.push_back({i,t,a[z],0.,0.});
            }
        }
        std::sort(events.begin(),events.end(),[](const Level &x,const Level &y){
            return x.threshold>y.threshold || (x.threshold==y.threshold && x.i<y.i);
        });
        // Combine ties within a site, then form both prefix and suffix probabilities.
        int used=0;
        for(auto e:events){
            if(used && events[used-1].threshold==e.threshold && events[used-1].i==e.i){
                events[used-1].paid+=e.paid;
                events[used-1].free+=e.free;
            }else events[used++]=e;
        }
        events.resize(used);
        std::vector<double> tail(n,0.),head(n,0.),known(n,0.);
        for(int j=used-1;j>=0;--j){
            auto &e=events[j];
            e.remaining=tail[e.i];
            tail[e.i]+=e.paid;
        }
        for(auto &e:events){
            e.paid=head[e.i]+=e.paid;
            e.free=known[e.i]+=e.free;
        }
    }

    void push(int v){
        int l=v*2,r=l+1;
        // Outside of one child equals outside of the parent plus the other child.
        int a=std::min(k,cap[l]),b=std::min(k,cap[r]);
        for(int i=0;i<=a && i<k;++i){
            double x=0.;
            for(int j=0;j<=b && i+j<k;++j) x+=count[r][j]*wait[v][i+j];
            wait[l][i]+=x;
        }
        for(int i=0;i<=b && i<k;++i){
            double x=0.;
            for(int j=0;j<=a && i+j<k;++j) x+=count[l][j]*wait[v][i+j];
            wait[r][i]+=x;
        }
        std::fill_n(wait[v].data(),k,0.);
    }
    void merge(int v){
        int l=2*v,r=l+1,cl=cap[l],cr=cap[r];
        int bound=std::min(k,cl+cr);
        cap[v]=bound;
        std::fill_n(count[v].data(),bound+1,0.);
        for(int a=0;a<=cl;++a){
            double x=count[l][a];
            for(int b=0;b<=cr;++b) count[v][std::min(k,a+b)]+=x*count[r][b];
        }
    }
    double process(const double *open,double *gradient){
        for(int j=1;j<2*size;++j){
            cap[j]=0;count[j][0]=1.;
            std::fill_n(wait[j].data(),k,0.);
        }
        double value=0.;
        for(int i=0;i<n;++i){
            delta[i]=0.;gradient[i]=singular[i];
            value+=open[i]*singular[i];
        }
        for(size_t t=0;t<events.size();++t){
            auto e=events[t];
            int i=e.i,v=i+size;
            for(int j=depth;j>0;--j) push(v>>j);
            gradient[i]+=delta[i]*wait[v][0];
            delta[i]=e.paid-e.free;
            wait[v][0]=0.;
            count[v][1]=open[i]*e.paid+(1.-open[i])*e.free;
            count[v][0]=open[i]*e.remaining+(1.-open[i])*(1.-e.free);
            cap[v]=1;
            for(int j=v/2;j;j/=2) merge(j);
            double width=e.threshold-(t+1<events.size()?events[t+1].threshold:0.);
            if(width>0.){
                double expected=0.;
                for(int j=1;j<=cap[1];++j) expected+=count[1][j]*sum[j];
                value+=width*expected;
                for(int j=0;j<k;++j) wait[1][j]+=width*d[j];
            }
        }
        // Every nonzero leaf's last event has paid=free=1, so a final flush would add zero.
        return value;
    }
};

py::tuple all(Vec prior,Vec negative,Vec positive,Vec nodes,Vec d){
    auto p=prior.unchecked<2>();
    auto x=nodes.unchecked<2>();
    auto a=negative.unchecked<3>(),b=positive.unchecked<3>();
    int N=p.shape(0),n=p.shape(1),R=x.shape(0),bins=a.shape(2);
    if(N<1 || n<1 || R<1 || bins<1 || a.shape(0)!=N || a.shape(1)!=n ||
       b.shape(0)!=N || b.shape(1)!=n || b.shape(2)!=bins || x.shape(1)!=n ||
       d.ndim()!=1 || d.size()<1 || d.size()>LIMIT || n>16384 ||
       int64_t(n)*bins>4000000 || int64_t(N)*R*n>100000000)
        throw std::invalid_argument("expected N x candidates x possible scores");
    Vec values({N,R}),grad({N,R,n});
    auto y=values.mutable_unchecked<2>();
    auto g=grad.mutable_unchecked<3>();
    {
        py::gil_scoped_release release;
        Tree tree(n,bins,d);
        for(int i=0;i<N;++i){
            tree.prepare(&p(i,0),&a(i,0,0),&b(i,0,0),bins);
            for(int j=0;j<R;++j) y(i,j)=tree.process(&x(j,0),&g(i,j,0));
        }
    }
    return py::make_tuple(values,grad);
}

PYBIND11_MODULE(_review_gradient,m){m.def("all",&all);}
