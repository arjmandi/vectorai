// Exponential survival of two independent margins of required source context.
// All end coordinates in requests are exclusive. Internal lags use inclusive endpoints.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Index = long long;
using Vec = std::vector<double>;

void need(bool ok) {
    if (!ok) throw std::invalid_argument("Check margins, logits or crop coordinates");
}
double probability(double x) {
    if (!std::isfinite(x) || x < -1e-7 || x > 1+1e-7)
        throw std::runtime_error("Unstable interval probability");
    return std::clamp(x,0.,1.);
}

Vec head(const Vec& v, double z=1.) {
    Vec p(v.size()+1);
    for (size_t i=0;i<v.size();++i) p[i+1]=z*p[i]+v[i];
    return p;
}
Vec tail(const Vec& v, double z) {
    Vec t(v.size()+1);
    for (size_t i=v.size();i>0;--i) t[i-1]=z*t[i]+v[i-1];
    return t;
}

// For each legal [i,j] generate endpoint masses with factor z^(K-1-(j-i)).
// Products are rescaled before summation. The recurrence contains no inverse powers.
struct Law {
    int n,k;
    Vec a,b,A,B;
    double normal=0;
    bool simple=false;
    Law(const double* x, int length, int cap, double temperature)
        : n(length), k(std::min(length,cap)), a(n),b(n) {
        double left=x[0],right=x[1];
        for(int i=0;i<n;++i){
            need(std::isfinite(x[2*i]) && std::isfinite(x[2*i+1]));
            left=std::max(left,x[2*i]);
            right=std::max(right,x[2*i+1]);
        }
        for(int i=0;i<n;++i){
            a[i]=(x[2*i]-left)/temperature;
            b[i]=(x[2*i+1]-right)/temperature;
            need(std::isfinite(a[i]) && std::isfinite(b[i]));
        }
        // Underflow or excessively small normalizer on legal pairs is handled in log space.
        double top=-std::numeric_limits<double>::infinity();
        std::deque<int> max;
        for(int j=0;j<n;++j) {
            while(!max.empty() && max.front()<=j-k) max.pop_front();
            while(!max.empty() && a[max.back()]<=a[j]) max.pop_back();
            max.push_back(j);
            top=std::max(top,a[max.front()]+b[j]);
        }
        need(std::isfinite(top));
        simple=top>=-10.;
        if(simple) {
            for(int i=0;i<n;++i) {a[i]=std::exp(a[i]); b[i]=std::exp(b[i]);}
        } else {
            // Save the common shift separately to avoid cancelling small differences.
            shift=top;
        }
        Vec p(n), q(n);
        endpoints(1,p,q);
        A=head(p); B=head(q);
        normal=A.back();
        need(normal>0. && std::isfinite(normal));
        for(auto& u: A) u/=normal;
        const double denom=B.back();
        need(denom>0.);
        for(auto& u: B) u/=denom;
    }
    double shift=0;
    double weight(int i,int j) const {
        return simple ? a[i]*b[j] : std::exp(a[i]+b[j]-shift);
    }
    void endpoints(double z,Vec& p,Vec& q) const {
        if(!simple) {
            for(int i=0;i<n;++i) for(int j=i;j<std::min(n,i+k);++j) {
                double d=weight(i,j)*std::pow(z,k-1+i-j);
                p[i]+=d; q[j]+=d;
            }
            return;
        }
        // Periodic resets by length k bound subtraction error even on long documents.
        double factor=std::pow(z,k), f=0.,g=0.;
        for(int i=0;i<n;++i) {
            if(i%k==0) {
                f=g=0.;
                for(int l=0;l<k;++l) {
                    int j=i+l;
                    f=z*f+(j<n ? b[j]:0.);
                    g=z*g+(j<n ? a[n-1-j]:0.);
                }
            } else {
                f=z*f-factor*b[i-1]+(i+k<=n ? b[i+k-1]:0.);
                g=z*g-factor*a[n-i]+(i+k<=n ? a[n-i-k]:0.);
            }
            p[i]=a[i]*std::max(f,0.);
            q[n-i-1]=b[n-i-1]*std::max(g,0.);
        }
    }
    double mass(int l,int r) const {
        if(l>=r) return 0.;
        if(r-l>=k) return probability(B[r]-A[l]);
        // Short test windows are narrower than the answer limit. Every inner pair is legal.
        double m=0.;
        if(simple) {
            double c=0.;
            for(int j=l;j<r;++j){c+=a[j];m+=c*b[j];}
        } else {
            for(int j=l;j<r;++j) for(int i=l;i<=j;++i) m+=weight(i,j);
        }
        return probability(m/normal);
    }
};

struct Flow {
    int n,k;
    Vec fs,ge,ds,de,ps,pe;
    double z;
    Flow(const Law& w, int scale):n(w.n), k(w.k), z(std::exp(-1./scale)) {
        Vec a(n), b(n), x(n), y(n);
        w.endpoints(1,a,b);
        w.endpoints(z,x,y);
        for(int i=0;i<n;++i){
            a[i]/=w.normal; b[i]/=w.normal;
            x[i]/=w.normal; y[i]/=w.normal;
        }
        fs=tail(a,z); ge=head(b,z);
        ds=head(x,z); de=tail(y,z);
        ps=head(x); pe=head(y);
    }
    double retained(int l,int r,double mass) const {
        // fs and ge store weights beginning at distance zero.
        const double m=std::pow(z,r-l-k+1);
        const double u=l>0 ? z*(fs[l]-m*de[r]) : 0.;
        const double v=r<n ? z*(ge[r]-m*ds[l]) : 0.;
        const double both=l>0 && r<n ? z*m*(pe[r]-ps[l]) : 0.;
        return probability(mass-u-v+both);
    }
};

py::array_t<double> coverage(const Array<double>& logits, const Array<Index>& ptr,
                            const Array<Index>& work, int cap, double temperature,
                            const Array<int>& times) {
    need(logits.ndim()==2 && logits.shape(1)==2 && logits.shape(0)>0 &&
         ptr.ndim()==1 && ptr.size()>1 && *ptr.data()==0 &&
         ptr.data()[ptr.size()-1]==logits.shape(0) && cap>=1 && cap<=4096 &&
         temperature>0 && std::isfinite(temperature) &&
         work.ndim()==2 && work.shape(1)==3 && times.ndim()==1 &&
         times.size()<=16);
    for(int s:std::vector<int>(times.data(),times.data()+times.size())) need(s>=1 && s<=65536);
    int h=times.size();
    auto p=ptr.unchecked<1>();
    for(Index d=0;d<ptr.size()-1;++d)
        need(p(d)>=0 && p(d+1)>p(d) && p(d+1)<=logits.shape(0) && p(d+1)-p(d)<=16777216);
    auto q=work.unchecked<2>();
    py::array_t<double> out({work.shape(0),py::ssize_t(1+2*h)});
    auto v=out.mutable_unchecked<2>();
    for(Index u=0;u<work.shape(0);) {
        Index d=q(u,0), end=u+1;
        need(d>=0 && d<ptr.size()-1 && (!u || q(u-1,0)<d));
        while(end<work.shape(0) && q(end,0)==d) ++end;
        int n=p(d+1)-p(d);
        Law law(logits.data()+2*p(d),n,cap,temperature);
        for(Index b=u;b<end;++b) {
            need(q(b,1)>=0 && q(b,2)<=n && q(b,2)>q(b,1) && q(b,2)-q(b,1)>=law.k);
            v(b,0)=law.mass(q(b,1),q(b,2));
        }
        for(int t=0;t<h;++t) {
            const int s=times.data()[t];
            Flow flow(law,s);
            for(Index b=u;b<end;++b) {
                int l=q(b,1), r=q(b,2);
                v(b,1+t)=law.mass(l+(l>0 ? s:0),r-(r<n ? s:0));
                v(b,1+h+t)=flow.retained(l,r,v(b,0));
            }
        }
        u=end;
    }
    return out;
}

py::array_t<int> place(const Array<double>& logits, const Array<Index>& ptr,
                       const Array<int>& widths) {
    need(logits.ndim()==2 && logits.shape(1)==2 && logits.shape(0)>0 &&
         ptr.ndim()==1 && ptr.size()>1 && *ptr.data()==0 &&
         ptr.data()[ptr.size()-1]==logits.shape(0) && widths.ndim()==2 &&
         widths.shape(0)==ptr.size()-1 && widths.shape(1)>0);
    py::array_t<int> out({widths.shape(0),widths.shape(1)});
    auto p=ptr.unchecked<1>();
    auto v=out.mutable_unchecked<2>();
    auto w=widths.unchecked<2>();
    for (Index d=0;d<ptr.size()-1;++d) {
        need(p(d)>=0 && p(d+1)>p(d) && p(d+1)<=logits.shape(0) && p(d+1)-p(d)<=384);
        int n=p(d+1)-p(d);
        Law law(logits.data()+2*p(d),n,30,1.7);
        for (Index u=0;u<w.shape(1);++u) {
            int k=w(d,u);
            need(k>=law.k && k<=n);
            if(k==n) {v(d,u)=0;continue;}
            double first=-1,second=-1; int best=-1;
            for(int l=0;l<=n-k;++l) {
                double z=law.mass(l,l+k)+(k>=50?law.mass(l+10,l+k-10):0.);
                if(z>first) {second=first;first=z;best=l;}
                else second=std::max(second,z);
            }
            v(d,u)=first-second>1.e-9 && law.simple ? best : -1;
        }
    }
    return out;
}
}
PYBIND11_MODULE(_margin,m) {m.def("coverage",&coverage);m.def("place",&place);}
