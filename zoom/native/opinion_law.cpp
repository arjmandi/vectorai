// Geometric path between two attractive Markov laws. The arrays "d" below
// differentiate conditional logits, not already normalized probabilities.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
namespace {
template<class T> using Vec=py::array_t<T,py::array::c_style | py::array::forcecast>;
using D=double;
inline D softplus(D x){return std::max(x,0.)+std::log1p(std::exp(-std::abs(x)));}
inline D logistic(D x){
    if(x>=0.) return 1./(1.+std::exp(-x));
    D e=std::exp(x);
    return e/(1.+e);
}

template<class T,class U> void shape(T& a,U& b){
    if(a.shape(0)<1||a.shape(0)>2000000||a.shape(1)<1||a.shape(1)>512||
       a.shape(0)!=b.shape(0)||a.shape(1)!=b.shape(1) ||
       a.shape(0)*a.shape(1)>20000000)
        throw std::invalid_argument("Check layout of Markov law");
}

py::tuple blend(Vec<D> pa,Vec<D> qa,Vec<D> pb,Vec<D> qb,D t,bool local){
    auto a=pa.unchecked<2>(),b=qa.unchecked<2>(),c=pb.unchecked<2>(),d=qb.unchecked<2>();
    shape(a,b);shape(a,c);shape(a,d);
    if(!(0.<=t && t<=1.)) throw std::invalid_argument("Blend time outside [0,1]");
    const int n=a.shape(0),m=a.shape(1);
    Vec<D> out({4,n,m}),partition({2,m});
    auto y=out.mutable_unchecked<3>();
    auto s=partition.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        for(int j=0;j<m;++j){
            D ratio=0.,dratio=0.,Z=0.,dZ=0.;
            for(int i=n-1;i>=0;--i){
                D u=a(i,j),v=b(i,j),x=c(i,j),w=d(i,j);
                if(!(0.<u&&u<=v&&v<1.&&0.<x&&x<=w&&w<1.))
                    throw std::invalid_argument("Need strictly positive transition laws");
                D a0=std::log1p(-u),a1=std::log(u),b0=std::log1p(-v),b1=std::log(v);
                D c0=std::log1p(-x),c1=std::log(x),d0=std::log1p(-w),d1=std::log(w);
                D e=a0+t*(c0-a0), f=b0+t*(d0-b0);
                D low=(1.-t)*(a1-a0)+t*(c1-c0)+ratio;
                D high=(1.-t)*(b1-b0)+t*(d1-d0)+ratio;
                D dlo=(c1-a1)-(c0-a0)+dratio;
                D dhi=(d1-b1)-(d0-b0)+dratio;
                y(0,i,j)=low;y(1,i,j)=high;y(2,i,j)=dlo;y(3,i,j)=dhi;
                D u0=e+softplus(low),u1=f+softplus(high);
                D du0=(c0-a0)+logistic(low)*dlo;
                D du1=(d0-b0)+logistic(high)*dhi;
                if(!local){
                    ratio=u1-u0;dratio=du1-du0;
                    Z+=u0;dZ+=du0;
                }
            }
            s(0,j)=Z;s(1,j)=dZ;
        }
    }
    return py::make_tuple(out,partition);
}

py::tuple attainable(Vec<D> pa,Vec<D> qa,Vec<int64_t> price,Vec<int> caps,Vec<bool> marks) {
    auto p=pa.unchecked<2>(),q=qa.unchecked<2>();
    auto c=price.unchecked<1>();
    auto b=caps.unchecked<1>();
    auto visible=marks.unchecked<3>();
    shape(p,q);
    const int n=p.shape(0),d=p.shape(1);
    if(b.shape(0)<1||b.shape(0)>128||c.shape(0)!=n || visible.shape(0)!=b.shape(0) ||
       visible.shape(1)!=n||visible.shape(2)!=d)
        throw std::invalid_argument("Check views and word allowances");
    const int m=b.shape(0);
    int B=0;
    for(int k=0;k<m;++k){
        if(b(k)<0||b(k)>100000) throw std::invalid_argument("Invalid allowance");
        B=std::max(B,b(k));
    }
    for(int i=0;i<n;++i)
        if(c(i)<1||c(i)>2147483647LL) throw std::invalid_argument("Need positive word prices");
    Vec<D> kfit({m,d}),ksuccess({m,d}),presence(d);
    auto fit=kfit.mutable_unchecked<2>(),success=ksuccess.mutable_unchecked<2>();
    auto z=presence.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        std::vector<D> zero(B+1),one(B+1),a(m),h(m);
        std::vector<int64_t> words(m);
        for(int j=0;j<d;++j){
            std::fill(zero.begin(),zero.end(),0.);
            std::fill(one.begin(),one.end(),0.);
            std::fill(a.begin(),a.end(),0.);
            std::fill(h.begin(),h.end(),0.);
            std::fill(words.begin(),words.end(),0);
            zero[0]=1.;
            D blank=0.;
            int last=0;
            for(int i=0;i<n;++i){
                D x=p(i,j),y=q(i,j);
                if(!(0.<=x&&x<=y&&y<1.)) throw std::invalid_argument("Invalid law");
                for(int k=0;k<m;++k){
                    D next0=a[k]*(1.-x)+h[k]*(1.-y);
                    D next1=0.;
                    if(visible(k,i,j)){
                        next1=(zero[0]+a[k])*x+h[k]*y;
                        words[k]+=c(i);
                    }
                    a[k]=next0;h[k]=next1;
                }
                last=int(std::min<int64_t>(B,last+c(i)));
                // Strictly positive prices allow a descending in-place update.
                int w=int(c(i));
                for(int v=last;v>=0;--v){
                    D next0=zero[v]*(1.-x)+one[v]*(1.-y);
                    D next1=v>=w?zero[v-w]*x+one[v-w]*y:0.;
                    zero[v]=next0;one[v]=next1;
                }
                blank+=std::log1p(-x);
            }
            z(j)=-std::expm1(blank);
            if(!(z(j)>0.)) throw std::invalid_argument("Empty topic");
            for(int v=1;v<=B;++v) zero[v]+=one[v]+(v>1?zero[v-1]:0.);
            for(int k=0;k<m;++k){
                if(words[k]>b(k)) throw std::invalid_argument("Display over budget");
                fit(k,j)=b(k)?zero[b(k)]/z(j):0.;
                success(k,j)=(a[k]+h[k])/z(j);
                if(success(k,j)>fit(k,j)+1.e-9||fit(k,j)>1.+1.e-9)
                    throw std::runtime_error("Impossible display probability");
            }
        }
    }
    return py::make_tuple(kfit,ksuccess,presence);
}
}
PYBIND11_MODULE(_opinion_law,m){
    m.def("blend",&blend);
    m.def("attainable",&attainable);
}
