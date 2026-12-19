// Optional checks under an explicit one-source experiment. All expectations use the
// product null measure. Charge observed normalization to all later verification.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
template<class T> using Tensor=py::array_t<T,py::array::c_style | py::array::forcecast>;
using Vec=Tensor<double>;
using Index=Tensor<int>;
struct Point { double y,p,d;int i; };

struct Search{
    int m,h;
    const double *base,*prob,*pay,*delta,*price;
    bool screen,flat;
    double neg[8],cheaper[256],fee[256];
    std::vector<Point> line;
    int64_t nodes=0,probes=0,removed=0;
    void prepare(){
        for(int i=0;i<m;++i){
            neg[i]=0.;
            for(int j=0;j<h;++j){
                int k=i*h+j;
                if(delta[k]<0) neg[i]-=prob[k]*delta[k];
            }
        }
        cheaper[0]=fee[0]=0.;
        for(int s=1;s<(1<<m);++s){
            int i=__builtin_ctz(unsigned(s)),u=s&(s-1);
            cheaper[s]=std::max(cheaper[u],base[i]);
            fee[s]=fee[u]+price[i];
        }
    }
    double positive(int i,double threshold)const{
        double y=0.;
        for(int j=i*h;j<(i+1)*h;++j) y+=prob[j]*std::max(0.,pay[j]-threshold);
        return y;
    }
    // A one-step value uses the best alternative, excluding this source.
    double next(int s,int i,double top) const{
        double r=std::max(top,cheaper[s^(1<<i)]);
        return r+positive(i,r);
    }

    double search(int s,double top,double scale,int depth,int &arg){
        ++nodes;
        double best=std::max(top,cheaper[s]);
        arg=0;
        if(!depth || !s) return best;
        for(int remaining=s;remaining;remaining&=remaining-1){
            int i=__builtin_ctz(unsigned(remaining)),other=s^(1<<i);
            ++probes;
            double cost=scale*price[i],v=-cost;
            if(depth==1 || !other){
                v+=next(s,i,top);
            }else{
                // Simulate buying i under the null measure without actually charging it.
                // Future calls could cost more after dropping i, by at most this correction.
                if(screen && positive(i,std::max(top,base[i]))+
                   (flat?0.:neg[i]*fee[other])+1e-13 < cost){
                    ++removed;
                    continue;
                }
                for(int k=i*h;k<(i+1)*h;++k) if(prob[k]){
                    int unused;
                    const double d=flat?scale:scale+delta[k];
                    v+=prob[k]*search(other,std::max(top,pay[k]),d,depth-1,unused);
                }
            }
            if(v>best+1e-13){
                best=v;
                arg=1<<i;
            }
        }
        return best;
    }
    double fixed(int s,double top,double scale,int &arg){
        double best=std::max(top,cheaper[s]);
        arg=0;
        // Conditional expected maximum for each observable subset, with arbitrary ties.
        line.clear();
        for(int i=0;i<m;++i) if((s>>i)&1)
            for(int k=i*h;k<(i+1)*h;++k) if(prob[k]) line.push_back({pay[k],prob[k],0.,i});
        std::stable_sort(line.begin(),line.end(),[](Point a,Point b){return a.y>b.y;});
        for(int take=s;take;take=(take-1)&s){
            ++nodes;
            double floor=std::max(top,cheaper[s^take]);
            double prob_below[8]={1,1,1,1,1,1,1,1};
            double v=floor-scale*fee[take];
            for(auto atom:line){
                if(atom.y<=floor) break;
                if(!((take>>atom.i)&1)) continue;
                double z=atom.p;
                for(int u=take^(1<<atom.i);u;u&=u-1)
                    z*=prob_below[__builtin_ctz(unsigned(u))];
                v+=z*(atom.y-floor);
                prob_below[atom.i]=std::max(0.,prob_below[atom.i]-atom.p);
            }
            if(v>best+1e-13){
                best=v;
                arg=take;
            }
        }
        return best;
    }
};

static py::tuple inspect(Vec base,Vec prob,Vec gain,Vec delta,Vec fee,Index observed,
                          int depth,bool screen,int mode){
    if(base.ndim()!=2 || prob.ndim()!=3 || gain.ndim()!=3 || delta.ndim()!=3 ||
       fee.ndim()!=2 || observed.ndim()!=2 || depth<0 || depth>4 || mode<0 || mode>3)
        throw std::invalid_argument("Check optional inspection tensors and horizon");
    for(int k=0;k<3;++k)
        if(prob.shape(k)!=gain.shape(k) || prob.shape(k)!=delta.shape(k) ||
           (k<2 && (prob.shape(k)!=base.shape(k) || prob.shape(k)!=observed.shape(k) || prob.shape(k)!=fee.shape(k))))
            throw std::invalid_argument("Mismatched inspection arrays");
    int n=int(base.shape(0)),m=int(base.shape(1)),h=int(prob.shape(2));
    if(n<1 || m<1 || m>8 || h<1 || h>32)
        throw std::invalid_argument("Use at most eight sources, 32 response atoms");
    Vec result({n,4});
    auto y=result.mutable_unchecked<2>();
    Index orders({n,m});
    auto buy=orders.mutable_unchecked<2>();
    Tensor<int64_t> logs({n,3});
    auto stats=logs.mutable_unchecked<2>();
    for(int b=0;b<n;++b){
        int pos=m*b;
        Search t{m,h,base.data()+pos,prob.data()+pos*h,gain.data()+pos*h,
                  delta.data()+pos*h,fee.data()+pos,screen,mode==1};
        int mask=0;
        double d=1.,top=0.,least=1.;
        for(int i=0;i<m;++i){
            if(t.base[i]<0. || !std::isfinite(t.base[i]) || !std::isfinite(t.price[i]) || t.price[i]<0.)
                throw std::invalid_argument("Invalid price or base");
            double sum=0.,mean=0.,min_change=0.;
            for(int k=i*h;k<(i+1)*h;++k){
                if(!std::isfinite(t.prob[k]) || t.prob[k]<0. || !std::isfinite(t.pay[k]) ||
                   t.pay[k]<0. || !std::isfinite(t.delta[k]))
                    throw std::invalid_argument("Invalid probability, prize or mass increment");
                sum+=t.prob[k];mean+=t.prob[k]*t.delta[k];
                if(t.prob[k]>0.) min_change=std::min(min_change,t.delta[k]);
            }
            least+=min_change;
            if(std::abs(sum-1.)>1e-10 || std::abs(mean)>1e-10)
                throw std::invalid_argument("Unnormalized null or likelihood ratio");
            int j=observed.data()[pos+i];
            if(j==-1) mask|=1<<i;
            else{
                if(j<0 || j>=h || !t.prob[i*h+j]) throw std::invalid_argument("Bad observed reply");
                top=std::max(top,t.pay[i*h+j]);
                d+=t.delta[i*h+j];
            }
        }
        if(least< -1.e-10 || !(d>0.)) throw std::invalid_argument("Impossible posterior normalization");
        t.prepare();
        double now=std::max(top,t.cheaper[mask]);
        int act=0;
        double v=now;
        if(mode<2) v=t.search(mask,top,d,depth,act);
        else if(mode==2) v=t.fixed(mask,top,d,act);
        else{
            // Score the independent tests as a sum of marginal gains. This is a proxy only.
            for(int i=0;i<m;++i) if((mask>>i)&1){
                double a=t.next(mask,i,top)-t.price[i]*d-now;
                if(a>1.e-13){act|=1<<i;v+=a;}
            }
        }
        for(int i=0;i<m;++i) buy(b,i)=(act>>i)&1;
        y(b,0)=v;y(b,1)=now;y(b,2)=d;y(b,3)=top;
        stats(b,0)=t.nodes;stats(b,1)=t.probes;stats(b,2)=t.removed;
    }
    return py::make_tuple(orders,result,logs);
}
PYBIND11_MODULE(_inspect_offer,m){m.def("inspect",&inspect);}
