// First-rank and top-k probability along continuously moving conditional score atoms.
// Equal scores use the stable original passage order, including at the endpoints.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
using Vec=py::array_t<double,py::array::c_style | py::array::forcecast>;
struct Jump{long double time;int j;double weight;};

static void add(double *out,int n,int skip,const double *higher,double mass){
    if(!(mass>0.)) return;
    double f[8]={1.,0.,0.,0.,0.,0.,0.,0.};
    int u=0;
    for(int j=0;j<n;++j) if(j!=skip){
        double v=std::min(1.,std::max(0.,higher[j]));
        for(int k=++u;k>=1;--k) f[k]=f[k]*(1.-v)+f[k-1]*v;
        f[0]*=1.-v;
    }
    double v=0.;
    for(int j=0;j<n;++j){
        v+=f[j];
        out[j]+=mass*v;
    }
}

static py::tuple calculate(Vec score,Vec prob,Vec slope,bool path){
    if(score.ndim()!=3 || prob.ndim()!=3 || slope.ndim()!=2)
        throw std::invalid_argument("Check rank process dimensions");
    for(int j=0;j<3;++j) if(score.shape(j)!=prob.shape(j) || (j<2 && score.shape(j)!=slope.shape(j)))
        throw std::invalid_argument("Check rank process shapes");
    int n=int(score.shape(0)),m=int(score.shape(1)),h=int(score.shape(2));
    if(n<1 || m<1 || m>8 || h<1 || h>64)
        throw std::invalid_argument("Check rank process limits");
    Vec output({n,m,3,m});
    py::array_t<int> changes({n,3});
    double *out=output.mutable_data();
    std::fill(out,out+output.size(),0.);
    auto stats=changes.mutable_unchecked<2>();
    auto t=score.unchecked<3>(),p=prob.unchecked<3>();
    auto u=slope.unchecked<2>();
    std::vector<Jump> events;
    for(int b=0;b<n;++b){
        int atoms=0,total=0,peak=0;
        for(int i=0;i<m;++i){
            if(!std::isfinite(u(b,i))) throw std::invalid_argument("Invalid slope");
            double mass=0.;
            for(int j=0;j<h;++j){
                if(!std::isfinite(p(b,i,j)) || p(b,i,j)<0. || !std::isfinite(t(b,i,j)))
                    throw std::invalid_argument("Invalid score hypothesis");
                mass+=p(b,i,j);
            }
            if(std::abs(mass-1.)>1.e-10) throw std::invalid_argument("Check possible source mass");
        }
        for(int i=0;i<m;++i) for(int r=0;r<h;++r) if(p(b,i,r)>0.){
            ++atoms;
            double *dest=out+(b*m+i)*3*m;
            double initial[8]={},near[8]={},last[8]={};
            events.clear();
            for(int j=0;j<m;++j) if(j!=i){
                const long double v=static_cast<long double>(u(b,j))-u(b,i);
                for(int s=0;s<h;++s) if(p(b,j,s)>0.){
                    const long double a=static_cast<long double>(t(b,j,s))-t(b,i,r);
                    double w=p(b,j,s);
                    if(a>0. || (a==0. && j<i)) initial[j]+=w;
                    if(!path) continue;
                    if(a>0. || (a==0. && (v>0. || (v==0. && j<i)))) near[j]+=w;
                    long double end=a+v;
                    if(end>0. || (end==0. && j<i)) last[j]+=w;
                    if((a<0. && end>0.) || (a>0. && end<0.))
                        events.push_back({-a/v,j,a<0.?w:-w});
                }
            }
            double w=p(b,i,r);
            add(dest,m,i,initial,w);
            if(!path) continue;
            add(dest+2*m,m,i,last,w);
            total+=int(events.size());
            peak=std::max(peak,int(events.size()));
            std::stable_sort(events.begin(),events.end(),[](auto a,auto b){return a.time<b.time;});
            long double prev=0.;
            for(auto e:events){
                add(dest+m,m,i,near,w*double(e.time-prev));
                near[e.j]+=e.weight;
                prev=e.time;
            }
            add(dest+m,m,i,near,w*double(1.-prev));
        }
        stats(b,0)=atoms;
        stats(b,1)=total;
        stats(b,2)=peak;
    }
    return py::make_tuple(output,changes);
}
PYBIND11_MODULE(_rank_motion,m){m.def("calculate",&calculate);}
