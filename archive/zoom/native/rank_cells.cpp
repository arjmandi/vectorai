// Count uniform midpoint samples by partitioning rank events at integer grid cuts.
// Exact comparison and midpoint tie assignment for binary input within the checked range.
// Integrating the probability law itself still uses double accumulation.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
using Vec=py::array_t<double,py::array::c_style | py::array::forcecast>;
using i128=__int128;
using I=std::int64_t;
struct Jump{I before; int j; double delta;};
static void span(double x,int& left,int& right){
    if (!std::isfinite(x)) throw std::invalid_argument("Check all grid inputs");
    if (x==0.)return;
    int peak=0;
    auto b=std::uint64_t(std::ldexp(std::frexp(std::abs(x),&peak),53));
    left=std::min(left,peak-53+__builtin_ctzll(b));
    right=std::max(right,peak);
}
static void pay(double* out,int n,int skip,const double* prob,double mass){
    if(!(mass>0.))return;
    double f[8]={1.};
    int u=0;
    for(int j=0;j<n;++j) if(j!=skip){
        double v=std::clamp(prob[j],0.,1.);
        for(int k=++u;k>=1;--k) f[k]=f[k]*(1.-v)+f[k-1]*v;
        f[0]*=1.-v;
    }
    double v=0.;
    for(int j=0;j<n;++j){
        v+=f[j];
        out[j]+=mass*v;
    }
}
static py::tuple calculate(Vec score,Vec prob,Vec slope,I samples){
    if(score.ndim()!=3 || prob.ndim()!=3 || slope.ndim()!=2)
        throw std::invalid_argument("Check cell dimensions");
    for(int k=0;k<3;++k) if(score.shape(k)!=prob.shape(k) || (k<2 && score.shape(k)!=slope.shape(k)))
        throw std::invalid_argument("Check cell shapes");
    int n=int(score.shape(0)),m=int(score.shape(1)),h=int(score.shape(2));
    if(n<1||m<1||m>8||h<1||h>64||samples<1||samples>(I(1)<<52))
        throw std::invalid_argument("Check grid limits");
    Vec output({n,m,m});
    py::array_t<int> changes({n,4});
    auto report=changes.mutable_unchecked<2>();
    double* out=output.mutable_data();
    std::fill(out,out+output.size(),0.);
    auto t=score.unchecked<3>(),p=prob.unchecked<3>();
    auto u=slope.unchecked<2>();
    std::vector<Jump> events;
    const int bits=64-__builtin_clzll(std::uint64_t(samples));
    for(int b=0;b<n;++b){
        int lo=4096,hi=-4096;
        int runs=0,count=0,ties=0;
        for(int i=0;i<m;++i){
            span(u(b,i),lo,hi);
            double z=0.;
            for(int j=0;j<h;++j){
                if(!std::isfinite(p(b,i,j)) || p(b,i,j)<0.)
                    throw std::invalid_argument("Check grid probabilities");
                z+=p(b,i,j);
                if(p(b,i,j)>0.)span(t(b,i,j),lo,hi);
            }
            if(std::abs(z-1.)>1.e-10) throw std::invalid_argument("Check mass sum");
        }
        if(lo==4096)lo=hi=0;
        // |difference| < 2^(hi-lo+1); multiply by 2*samples using signed 128-bit.
        if(hi-lo+2+bits>127)throw std::overflow_error("Grid needs a wider integer accumulator");
        auto asint=[lo](double x){return i128(std::ldexp(x,-lo));};
        i128 move[8]={},base[8][64]={};
        for(int i=0;i<m;++i){
            move[i]=asint(u(b,i));
            for(int r=0;r<h;++r)if(p(b,i,r)>0.)base[i][r]=asint(t(b,i,r));
        }
        for(int i=0;i<m;++i)for(int r=0;r<h;++r)if(p(b,i,r)>0.){
            double* dest=out+(b*m+i)*m;
            double near[8]={};
            events.clear();
            for(int j=0;j<m;++j)if(j!=i){
                i128 v=move[j]-move[i];
                for(int s=0;s<h;++s)if(p(b,j,s)>0.){
                    i128 a=base[j][s]-base[i][r];
                    double w=p(b,j,s);
                    if(a>0||(a==0&&(v>0||(v==0&&j<i))))near[j]+=w;
                    i128 end=a+v;
                    if((a<0&&end>0)||(a>0&&end<0)){
                        // Cross at |a| / |v|. When the original order wins at the
                        // tie, include that center before turning the comparison.
                        bool include=(a>0)==(j<i);
                        i128 top=(a>0?a:-a)*2*samples;
                        i128 bot=v>0?v:-v;
                        i128 q=top/bot;
                        bool tie=(top==bot*q)&&(q%2==1);
                        I cut=I((q+1)/2)-I(tie&&!include);
                        if(cut<0||cut>samples)throw std::runtime_error("Bad switch");
                        ties+=int(tie);
                        events.push_back({cut,j,a<0?w:-w});
                    }
                }
            }
            count+=int(events.size());
            std::stable_sort(events.begin(),events.end(),[](auto a,auto b){return a.before<b.before;});
            I prev=0;
            double w=p(b,i,r)/double(samples);
            for(auto e:events){
                if(e.before>prev){
                    pay(dest,m,i,near,w*double(e.before-prev));
                    ++runs;
                }
                near[e.j]+=e.delta;
                prev=e.before;
            }
            if(prev<samples){
                pay(dest,m,i,near,w*double(samples-prev));
                ++runs;
            }
        }
        report(b,0)=runs;
        report(b,1)=count;
        report(b,2)=ties;
        report(b,3)=hi-lo;
    }
    return py::make_tuple(output,changes);
}
PYBIND11_MODULE(_rank_cells,m){m.def("calculate",&calculate);}
