// Value of a noisy prefix before its outcomes have been observed.
// Sweep possible last required items. A short polynomial accounts for the others.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Poly = std::array<double, 4>;
struct Atom {
    double key, absent, present;
    int id;
    bool operator<(const Atom &b) const {
        return key != b.key ? key > b.key : id < b.id;
    }
};

inline void multiply(Poly &a, double x, double y) {
    for (int k=3; k>=1; --k) a[k] = a[k]*x + a[k-1]*y;
    a[0]*=x;
}

struct Sweep {
    const int m, bins, hi, lo;
    const double *logw, *p, *q, *fee;
    std::vector<double> w, discount, shift, mass, mark;
    std::vector<Atom> atoms;
    std::vector<int> order, flat;
    std::vector<Poly> dp;

    Sweep(int m, int bins, int lo, int hi, const double* logw, const double *p,
          const double *q, const double* fee, double scale)
        :m(m),bins(bins),hi(hi),lo(lo),logw(logw),p(p),q(q),fee(fee),
         w(m),discount(m),shift(m),mass(m),mark(m),dp(hi) {
        for(int i=0;i<m;++i){
            if(!std::isfinite(logw[i])||logw[i]<-40||logw[i]>1||!(fee[i]>0)||
               !std::isfinite(fee[i]))throw std::invalid_argument("Check prior and costs");
            w[i]=std::exp(logw[i]);
            double u=fee[i]/scale;
            discount[i]=std::exp(-u);
            shift[i]=-u-std::log(-std::expm1(-u));
            if(!std::isfinite(shift[i]))throw std::invalid_argument("Invalid price range");
            order.push_back(i); flat.push_back(i);
        }
        auto comparator=[&](int a,int b){return logw[a]>logw[b];};
        auto discounted=[&](int a,int b){return logw[a]+shift[a]>logw[b]+shift[b];};
        std::stable_sort(order.begin(),order.end(),comparator);
        std::stable_sort(flat.begin(),flat.end(),discounted);
    }

    void reset(int r, bool priced){
        std::fill(mass.begin(),mass.begin()+r,0.);
        std::fill(mark.begin(),mark.begin()+r,0.);
        atoms.clear();
        // Keep only the first hi fixed columns on the count sweep.
        int fixed=0;
        for(int i:(priced ? flat:order)){
            if(i<r)continue;
            atoms.push_back({logw[i]+(priced ? shift[i]:0.),1.,w[i],i});
            if(!priced&&++fixed>=hi)break;
        }
        for(int i=0;i<r;++i){
            double s0=0.,s1=0.;
            for(int j=0;j<bins;++j){
                auto k=i*bins+j;
                if(!(p[k]>0)||!(q[k]>0))throw std::invalid_argument("Need common support");
                double key=logw[i]+std::log(q[k])-std::log(p[k]);
                atoms.push_back({key+(priced ? shift[i]:0.),p[k],q[k]*w[i],i});
                s0+=p[k];s1+=q[k];
            }
            if(std::abs(s0-1.)>1e-10||std::abs(s1-1.)>1e-10)
                throw std::invalid_argument("Invalid observation probabilities");
        }
        std::sort(atoms.begin(),atoms.end());
    }

    void ranks(int r,double *output){
        reset(r,false);
        int fixed=0;
        Poly f{1.,0.,0.,0.};
        for(auto &a:atoms){
            int limit=hi-fixed;
            if(limit<=0)break;
            // dp[h][l] represents h earlier contacts of which l must be marked.
            dp[0]=f;
            int n=0;
            for(int i=0;i<r;++i){
                if(i==a.id||mass[i]==0.)continue;
                double b=mass[i], u=std::max(0.,1.-b), c=mark[i];
                int stop=std::min(n+1,limit-1);
                for(int h=stop;h>=1;--h){
                    auto &dst=dp[h];
                    const Poly &src=dp[h-1];
                    if(h>n)dst={};
                    dst[0]=dst[0]*u+src[0]*b;
                    for(int j=1;j<=3;++j)dst[j]=dst[j]*u+src[j]*b+src[j-1]*c;
                }
                for(double &v:dp[0])v*=u;
                n=stop;
            }
            for(int h=0;h<=n;++h){
                for(int j=0;j<4;++j){
                    double x=dp[h][j]*a.present;
                    if(h+fixed<lo)output[j]+=x;
                    output[4+j]+=x;
                }
            }
            if(a.id>=r){
                multiply(f,1.,w[a.id]);
                ++fixed;
            }else{
                mass[a.id]+=a.absent;
                mark[a.id]+=a.present;
            }
        }
    }

    void patience(int r,double *output){
        reset(r,true);
        Poly f{1.,0.,0.,0.};
        for(auto &a:atoms){
            Poly v=f;
            for(int i=0;i<r;++i){
                if(i==a.id||mass[i]==0.)continue;
                multiply(v,std::max(0.,1.-mass[i])+discount[i]*mass[i],discount[i]*mark[i]);
            }
            double t=a.present*discount[a.id];
            for(int j=0;j<4;++j) output[8+j]+=v[j]*t;
            if(a.id>=r){
                multiply(f,discount[a.id],discount[a.id]*w[a.id]);
            }else{
                mass[a.id]+=a.absent;
                mark[a.id]+=a.present;
            }
            if(f[0]==0&&f[1]==0&&f[2]==0&&f[3]==0)break;
        }
    }
};

D sweep(D a,D p,D q,D fee,I width,int lo,int hi,double scale,bool price){
    if(a.ndim()!=2||p.ndim()!=3||q.ndim()!=3||fee.ndim()!=2||width.ndim()!=1||
       a.shape(0)==0||a.shape(1)<4||a.shape(1)>1000000||width.size()==0||
       !(scale>0)||!std::isfinite(scale)||lo<1||lo>hi||hi>256||hi>a.shape(1)||
       a.shape(0)!=p.shape(0)||p.shape(2)<1||p.shape(2)>256||p.shape(1)>a.shape(1)||
       p.shape(1)>1024||a.shape(0)>1000000||width.size()>256)
        throw std::invalid_argument("Check dimensions");
    for(int i=0;i<2;++i)if(a.shape(i)!=fee.shape(i))throw std::invalid_argument("Bad prices");
    for(int i=0;i<3;++i)if(q.shape(i)!=p.shape(i))throw std::invalid_argument("Bad observations");
    const int n=a.shape(0),m=a.shape(1),b=p.shape(2),k=width.size();
    D out({n,k,3,4});
    std::fill(out.mutable_data(),out.mutable_data()+out.size(),0.);
    for(int t=0;t<n;++t){
        Sweep v(m,b,lo,hi,a.data(t,0),p.data()+p.strides(0)/sizeof(double)*t,
                q.data()+q.strides(0)/sizeof(double)*t,fee.data(t,0),scale);
        double e[5]={1.,0.,0.,0.,0.};
        for(double w:v.w)for(int j=4;j>0;--j)e[j]+=e[j-1]*w;
        for(int z=0;z<k;++z){
            int r=width.data()[z];
            if(r<0||r>p.shape(1))throw std::invalid_argument("Invalid review width");
            double *dst=out.mutable_data(t,z,0,0);
            v.ranks(r,dst);
            if(price)v.patience(r,dst);
            for(int j=0;j<12;++j)dst[j]/=e[1+j%4];
        }
    }
    return out;
}
PYBIND11_MODULE(_offer_sets,m){m.def("sweep",&sweep);}
