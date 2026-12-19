// Value of one membership-sensitive observation at every candidate.
// Earlier positions contribute elementary symmetric coefficients.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Poly=std::array<double,5>;
static void grow(Poly &e,double w){
    for(int k=4;k>0;--k)e[k]+=w*e[k-1];
}

D effect(D logits,D absent,D present,D cost,int low,int high,double tau){
    if(logits.ndim()!=2||cost.ndim()!=2||absent.ndim()!=3||present.ndim()!=3||
       low<1||high<low||high>logits.shape(1)||logits.shape(1)<4||logits.shape(0)<1||
       logits.shape(0)>1000000||logits.shape(1)>1000000||absent.shape(0)!=logits.shape(0)||
       absent.shape(1)>logits.shape(1)||absent.shape(2)>256||absent.shape(2)<1||
       !(tau>0.)||!std::isfinite(tau))throw std::invalid_argument("Check inputs");
    for(int i=0;i<2;++i)if(logits.shape(i)!=cost.shape(i))
        throw std::invalid_argument("Check fees");
    for(int i=0;i<3;++i)if(present.shape(i)!=absent.shape(i))
        throw std::invalid_argument("Check probabilities");
    const int n=logits.shape(0),m=logits.shape(1),r=absent.shape(1),b=absent.shape(2);
    auto a=logits.unchecked<2>(),c=cost.unchecked<2>();
    auto p=absent.unchecked<3>(),q=present.unchecked<3>();
    D view({n,r,3,4});
    auto out=view.mutable_unchecked<4>();
    std::fill(view.mutable_data(),view.mutable_data()+view.size(),0.);
    std::vector<double> w(m),d(m),u(m),score(m);
    std::vector<int> order(m),rank(m);
    for(int t=0;t<n;++t){
        Poly total{1.,0.,0.,0.,0.};
        for(int i=0;i<m;++i){
            if(!std::isfinite(a(t,i))||a(t,i)>1.||a(t,i)<-40.||
               !std::isfinite(c(t,i))||!(c(t,i)>0))throw std::invalid_argument("Invalid field");
            w[i]=std::exp(a(t,i));
            double price=c(t,i)/tau;
            d[i]=std::exp(-price);u[i]=-std::expm1(-price);
            score[i]=w[i]*d[i]/u[i];
            if(!(u[i]>0.)||!std::isfinite(score[i]))throw std::invalid_argument("Cost range");
            grow(total,w[i]);
        }
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return a(t,i)>a(t,j);});
        for(int i=0;i<m;++i)rank[order[i]]=i;
        for(int i=0;i<r;++i){
            double s0=0.,s1=0.;
            for(int j=0;j<b;++j){
                if(!(p(t,i,j)>0.)||!(q(t,i,j)>0.))throw std::invalid_argument("No common support");
                s0+=p(t,i,j); s1+=q(t,i,j);
            }
            if(std::abs(s0-1.)>1e-10||std::abs(s1-1.)>1e-10)
                throw std::invalid_argument("Probabilities must sum to one");
            Poly e{1.,0.,0.,0.,0.};
            int count=0;
            for(int j:order){
                if(j==i)continue;
                ++count;
                if(count==low||count==high){
                    double x=0.;
                    for(int l=0;l<b;++l){
                        double change=q(t,i,l)*w[i]-p(t,i,l)*w[j];
                        x+=std::max(0.,rank[i]<count?-change:change);
                    }
                    for(int k=0;k<4;++k){
                        double y=x*e[k]/total[k+1];
                        if(count==low)out(t,i,0,k)=y;
                        if(count==high)out(t,i,1,k)=y;
                    }
                }
                if(count==high)break;
                grow(e,w[j]);
            }
        }
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return score[i]>score[j];});
        for(int i=0;i<r;++i){
            bool before=true;
            Poly e{1.,0.,0.,0.,0.};
            double survival=1.;
            for(int j:order){
                if(j==i){before=false;continue;}
                double delta=0.;
                double a0=w[i]*d[i]*u[j], b0=w[j]*d[j]*u[i];
                for(int l=0;l<b;++l){
                    double change=q(t,i,l)*a0-p(t,i,l)*b0;
                    delta+=std::max(0.,before?change:-change);
                }
                for(int k=0;k<4;++k)
                    out(t,i,2,k)+=delta*survival*e[k]/total[k+1];
                grow(e,w[j]);
                survival*=d[j];
                if(survival==0.)break;
            }
        }
    }
    return view;
}
PYBIND11_MODULE(_marginal_sets,m){m.def("effect",&effect);}
