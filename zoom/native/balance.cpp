// Fit common log weights to specified expected shares in a mixture of
// fixed-size product distributions. All polynomial recurrences are positive.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
#include <stdexcept>

namespace py=pybind11;
namespace {
using D = py::array_t<double,py::array::c_style | py::array::forcecast>;
using Array=std::vector<double>;
constexpr int M=4, depth=3;
using Poly=std::array<double,M+1>;

struct Result{
    Array m,g;
    double f=0,dist=0,kl=0,error=0,peak=0;
    explicit Result(int n):m(n),g(n){}
};

struct Problem{
    int n,L;
    const double *weights,*target,*coef;
    std::vector<Poly> prefix;
    Array scratch;
    double occupancy=0.;
    Problem(int count,int groups,const double *w,const double *t,const double *c):
        n(count),L(groups),weights(w),target(t),coef(c),prefix(n+1),scratch(n){
        prefix[0][0]=1.;
        occupancy=std::accumulate(coef,coef+L*M,0.);
    }

    void evaluate(const Array& x,Result& z){
        double shift=*std::max_element(x.begin(),x.end());
        double f=0;
        for(int i=0;i<n;++i){
            scratch[i]=std::exp(x[i]-shift);
            z.m[i]=0.;
            f-=(x[i]-shift)*target[i];
        }
        for(int j=0;j<L;++j){
            const auto *w=weights+j*n;
            const auto *a=coef+j*M;
            for(int i=0;i<n;i++){
                double v=scratch[i]*w[i];
                auto& b=prefix[i+1];
                const auto& t=prefix[i];
                b[0]=1.;
                b[1]=t[1]+v;
                b[2]=t[2]+v*t[1];
                b[3]=t[3]+v*t[2];
                b[4]=t[4]+v*t[3];
            }
            Poly d{};
            for(int h=1;h<=M;h++){
                double val=prefix[n][h];
                if(!(val>0 && std::isfinite(val)))throw std::runtime_error("Invalid scale");
                f+=a[h-1]*std::log(val);
                d[h]=a[h-1]/val;
            }
            for(int i=n-1;i>=0;i--){
                const double v=scratch[i]*w[i];
                const auto& t=prefix[i];
                z.m[i]+=v*(d[1]+d[2]*t[1]+d[3]*t[2]+d[4]*t[3]);
                d[1]+=v*d[2];d[2]+=v*d[3];d[3]+=v*d[4];
            }
        }
        double norm=0.,kl=0.,large=0.;
        for(int i=0;i<n;++i){
            if(!(z.m[i]>0 && std::isfinite(z.m[i])))throw std::runtime_error("Invalid marginal");
            const double b=target[i]-z.m[i];
            z.g[i]=std::log(target[i]/z.m[i]);
            kl+=target[i]*z.g[i]-b;
            norm+=std::abs(b);
            large=std::max(large,std::abs(b));
            scratch[i]=b;
        }
        z.peak=large;z.dist=norm;z.kl=std::max(0.,kl);z.f=f;
        // Bound on regret for a completion display with linear rewards held fixed.
        z.error=double(M)*(n-1)*norm;
    }

    double refined(const Result& z){
        for(int i=0;i<n;i++)scratch[i]=target[i]-z.m[i];
        std::sort(scratch.begin(),scratch.end());
        double v=0;
        for(int i=0;i<n;i++)v+=scratch[i]*(2*i+1-n);
        return std::max(0.,M*v);
    }
};

struct Memory {
    int n, count=0;
    // Differences of log residuals and of full fixed-point steps.
    std::array<Array,depth> dr,dy;
    Array prev_r,prev_y;
    explicit Memory(int p):n(p),prev_r(n),prev_y(n){
        for(int i=0;i<depth;i++){dr[i].resize(n);dy[i].resize(n);}
    }

    bool propose(const Array& x,const Array& g,const double *target,Array& v){
        int next=count%depth;
        for(int j=0;j<n;j++){
            v[j]=x[j]+g[j];
            if(count){dr[next][j]=g[j]-prev_r[j];dy[next][j]=v[j]-prev_y[j];}
            prev_r[j]=g[j];prev_y[j]=v[j];
        }
        int m=std::min(count++,depth);
        if(m==0)return false;
        // With count <= depth we have used slots 1 through count-1.
        auto index=[&](int i){return (i+1)%depth;};
        double b[depth][depth+1]={};
        double trace=0.;
        for(int i=0;i<m;i++){
            int d=index(i);
            for(int j=0;j<n;j++){
                double t=dr[d][j]*target[j];
                for(int l=0;l<=i;l++)b[i][l]+=t*dr[index(l)][j];
                b[i][m]+=t*g[j];
            }
            for(int l=0;l<i;l++)b[l][i]=b[i][l];
            trace+=b[i][i];
        }
        if(!(trace>1e-35))return false;
        for(int i=0;i<m;i++)b[i][i]+=1.e-10*trace;
        for(int j=0;j<m;j++){
            double t=b[j][j];
            if(!(t>0.))return false;
            for(int i=j+1;i<m;i++){
                double s=b[i][j]/t;
                for(int l=j+1;l<=m;l++)b[i][l]-=s*b[j][l];
            }
        }
        double coef[depth]={};
        for(int i=m-1;i>=0;i--){
            double t=b[i][m];
            for(int j=i+1;j<m;j++)t-=b[i][j]*coef[j];
            coef[i]=t/b[i][i];
        }
        double radius=0;
        for(int j=0;j<n;j++){
            double corr=0.;
            for(int i=0;i<m;i++)corr+=dy[index(i)][j]*coef[i];
            radius=std::max(radius,std::abs(corr));
            v[j]-=corr;
        }
        if(radius>4.){
            for(int j=0;j<n;j++)v[j]=prev_y[j]+(v[j]-prev_y[j])*(4./radius);
        }
        return true;
    }
};

py::tuple run(const D& w,const D& a,const D& goal,int speed,int limit,double tol,bool refine){
    if(w.ndim()!=3 || a.ndim()!=3 || goal.ndim()!=2 || w.shape(0)!=a.shape(0) ||
       goal.shape(0)!=w.shape(0) || a.shape(1)!=w.shape(1) || w.shape(2)!=goal.shape(1) ||
       w.shape(2)<M || w.shape(2)>65536 || a.shape(2)!=M || speed<0 || speed>4 ||
       limit<0 || limit>100000 || !(tol>=0))throw std::invalid_argument("Check balance dimensions");
    const int batch=w.shape(0),n=w.shape(2),L=w.shape(1);
    D delta({batch,n}),mass({batch,n}),report({batch,10});
    auto measures=report.mutable_unchecked<2>();
    for(int q=0;q<batch;q++){
        Problem prob(n,L,w.data(q),goal.data(q),a.data(q));
        Memory acc(n);
        Array x(n,0.),v(n);
        Result z(n),b(n);
        prob.evaluate(x,z);
        const double start=z.f;
        int visits=1,failed=0,steps=0;
        double maxstep=0;
        for(int k=0;k<limit;k++){
            if(tol>0 && (z.error<=tol || (refine && z.error<=tol*2 && prob.refined(z)<=tol)))break;
            if(speed>=3){
                // Use both occupied and empty slots. Fall back to the unit map
                // if subtracting either vacancy loses too many digits.
                double loss=0.;
                bool stable=true;
                for(int i=0;i<n;i++){
                    const double a=prob.occupancy-prob.target[i];
                    const double b=prob.occupancy-z.m[i];
                    if(std::min(a,b)<=1.e-12*prob.occupancy){stable=false;break;}
                    const double ratio=std::log(b/a);
                    prob.scratch[i]=.5*(z.g[i]+ratio);
                    loss-=a*ratio+(a-b);
                }
                if(stable){
                    z.g=prob.scratch;
                    z.kl=.5*(z.kl+std::max(0.,loss));
                }
            }
            bool extra=(speed==2 || speed==4) && acc.propose(x,z.g,prob.target,v);
            if(extra){
                prob.evaluate(v,b);++visits;
                if(b.f>z.f-.5*z.kl+1e-12 || !std::isfinite(b.f)){
                    ++failed;extra=false;
                }
            }
            if(!extra){
                const double step=speed==0?.25:1.;
                for(int i=0;i<n;i++)v[i]=x[i]+step*z.g[i];
                prob.evaluate(v,b);++visits;
            }
            maxstep=std::max(maxstep,b.f-z.f);
            std::swap(x,v);std::swap(z,b);++steps;
        }
        std::copy(x.begin(),x.end(),delta.mutable_data(q));
        std::copy(z.m.begin(),z.m.end(),mass.mutable_data(q));
        measures(q,0)=steps; measures(q,1)=visits; measures(q,2)=failed;
        measures(q,3)=z.dist; measures(q,4)=z.peak;measures(q,5)=z.error;
        measures(q,6)=prob.refined(z); measures(q,7)=start-z.f;measures(q,8)=z.kl;
        measures(q,9)=maxstep;
    }
    return py::make_tuple(delta,mass,report);
}
}
PYBIND11_MODULE(_balance,m){
    m.def("run",&run);
}
