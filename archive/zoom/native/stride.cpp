// Path queries with two unknown boundaries and independently blocked all-site solves.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
template<class T> using A=py::array_t<T,py::array::c_style>;
using D=std::vector<double>;
using Index=int64_t;
using Clock=std::chrono::steady_clock;
constexpr double inf=std::numeric_limits<double>::infinity();
void need(bool x){if(!x) throw std::invalid_argument("Check path, probes, tolerances or floating-point environment");}
struct Cell {double m,c,u;};

struct Generated {
    Index n;
    int mode;
    Generated(Index length,int regime):n(length),mode(regime){
        need(n>=1 && n<=(Index(1)<<60) && 0<=mode && mode<=3);
    }
    Cell operator()(Index i) const {
        // A counter-based synthetic input. All coefficients are exact binary fractions.
        uint64_t z=uint64_t(i)+UINT64_C(0x9e3779b97f4a7c15);
        z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
        z^=z>>31;
        const double u=double((z>>24)&65535)/32768.-1.;
        const double m=mode>=2?1.:double(16+((z>>16)&255))/128.;
        const int group=mode==0?int((z>>54)&3):3;
        const double c=mode==3?0x1p40:mode==2?0x1p22:
            double((256+(z&511))<<(3*group))/1024.;
        return {m,i+1==n?0.:c,u};
    }
};
struct Stored {
    Index n;
    const double *data;
    Cell operator()(Index i) const {
        const double *x=data+3*i;
        return {x[0],x[1],x[2]};
    }
};

inline double down(double x){return std::nextafter(x,-inf);}
inline double up(double x){return std::nextafter(x,inf);}
inline double nonneg(double x){return std::max(0.,down(x));}
struct I {
    double l,h;
    I(double value=0.):l(value),h(value){}
    I(double low,double high):l(low),h(high){}
};
inline I operator+(I x,I y){return {nonneg(x.l+y.l),up(x.h+y.h)};}
inline I operator*(I x,I y){return {nonneg(x.l*y.l),up(x.h*y.h)};}
inline I operator/(I x,I y){return {nonneg(x.l/y.h),up(x.h/y.l)};}
inline I shifted(double u){
    const double y=1.+u;
    return {nonneg(y),up(y)};
}

struct Side {
    I g,mass,load;
    Side(double edge):g(edge){}
};
struct Accumulator {
    I mass,load;
    Side left,right;
    double lo=-1.,hi=1.,mid=0.,err=1.;
    Accumulator(Cell x,double prev):
        mass(x.m),load(I(x.m)*shifted(x.u)),left(prev),right(x.c){}
    void absorb(Side &s,Cell x,double outer){
        const I a=I(x.m)+s.mass, b=I(outer);
        const I q=I(x.m)*shifted(x.u)+s.load;
        const I denom=(s.g+a)+b;
        const I toward=s.g/denom, away=b/denom;
        mass=mass+toward*a;
        load=load+toward*q;
        s.mass=away*a;
        s.load=away*q;
        s.g=outer==0.?I():toward*b;
    }
    void bounds(){
        const I edge=left.g+right.g;
        const I d=mass+edge;
        const double low=down(down(load.l/d.h)-1.);
        const double high=up(up(up(load.h+up(2.*edge.h))/d.l)-1.);
        lo=std::max(lo,low);
        hi=std::min(hi,high);
        need(d.l>0. && std::isfinite(d.h) && lo<=hi);
        mid=(lo+hi)*.5;
        err=up(std::max(mid-lo,hi-mid));
    }
};

template<class Source>
A<double> local(const Source &f,A<Index> ids,A<double> goals,int cap,bool steps){
    volatile double tiny=std::numeric_limits<double>::min();
    need(std::numeric_limits<double>::is_iec559 && std::fegetround()==FE_TONEAREST &&
         tiny*.5>0. && ids.ndim()==1 && goals.ndim()==1 && ids.size()>0 &&
         goals.size()>0 && cap>=0 && cap<=10000000);
    const Index n=f.n, q=ids.size(), r=goals.size();
    const auto *ix=ids.data();
    const auto *prices=goals.data();
    for(Index j=0;j<r;j++){
        const double p=prices[j];
        need(std::isfinite(p) && (steps?(p>=0 && p<=cap && std::floor(p)==p &&
            (!j || p>prices[j-1])):(p>0 && (!j || p<prices[j-1]))));
    }
    A<double> out(std::vector<py::ssize_t>{q,r,7});
    double *v=out.mutable_data();
    {
        py::gil_scoped_release release;
        for(Index j=0;j<q;j++){
            const Index t=ix[j];
            need(t>=0 && t<n);
            Index a=t,b=t,k=0;
            Accumulator y(f(t),t?f(t-1).c:0.);
            for(int depth=0;;depth++){
                const bool exhausted=(a==0 && b+1==n) || depth==cap;
                y.bounds();
                while(k<r && (exhausted || (steps?depth>=prices[k]:y.err<=prices[k]))){
                    *v++=y.lo; *v++=y.hi; *v++=y.mid; *v++=y.err;
                    *v++=double(b-a+1); *v++=depth;
                    *v++=steps?(depth>=prices[k]):(y.err<=prices[k]);
                    k++;
                }
                if(k==r)break;
                if(a>0){
                    --a;
                    y.absorb(y.left,f(a),a?f(a-1).c:0.);
                }
                if(b+1<n){
                    ++b;
                    const Cell node=f(b);
                    y.absorb(y.right,node,node.c);
                }
            }
        }
    }
    return out;
}

A<double> stored(A<double> data,A<Index> ids,A<double> goals,int limit,bool steps){
    need(data.ndim()==2 && data.shape(0)>0 && data.shape(1)==3);
    Stored source{data.shape(0),data.data()};
    for(Index i=0;i<source.n;i++){
        const Cell x=source(i);
        need(x.m>=0x1p-30 && x.m<=0x1p40 && x.c>=0 && x.c<=0x1p40 &&
            std::abs(x.u)<=1. && (i+1<source.n || x.c==0.));
    }
    return local(source,ids,goals,limit,steps);
}

A<double> sample(Index n,int mode,A<Index> ids){
    Generated source(n,mode);
    need(ids.ndim()==1 && ids.size()>0);
    A<double> out(std::vector<py::ssize_t>{ids.size(),3});
    double *p=out.mutable_data();
    for(Index j=0;j<ids.size();j++){
        const Index i=ids.data()[j];
        need(i>=0 && i<n);
        const Cell x=source(i);
        *p++=x.m; *p++=x.c; *p++=x.u;
    }
    return out;
}

A<double> generated(Index n,int mode,A<Index> ids,A<double> goals,int limit,bool steps){
    return local(Generated(n,mode),ids,goals,limit,steps);
}

// Eliminate interiors onto the two endpoints of each block, then solve the
// smaller path. Regenerate only one block at a time for the residual check.
py::dict whole(Index n,int mode,Index stride,A<Index> ids){
    Generated f(n,mode);
    need(stride>0 && stride<=(1<<21) && n>1 && ids.ndim()==1 && ids.size()>0);
    const Index blocks=(n+stride-2)/stride;
    need(blocks<=(1<<21));
    const auto *ix=ids.data();
    const Index count=ids.size();
    for(Index j=0;j<count;j++) need(ix[j]>=0 && ix[j]<n && (!j || ix[j]>=ix[j-1]));
    A<double> sample(count);
    double *out=sample.mutable_data();
    const Index b=blocks+1;
    const auto t0=Clock::now();
    Clock::time_point t1,t2,t3;
    double bound=0.,maximum=0.,end_error=0.,rms=0.,avg=0.,coarse_error=0.;
    Index obs=0,recovered=0;
    {
        py::gil_scoped_release release;
        D m(b),load(b),c(b),z(b);
        for(Index i=0;i<b;i++){
            const auto x=f(std::min(i*stride,n-1));
            m[i]=x.m;load[i]=x.m*x.u;
        }
        for(Index i=0;i<blocks;i++){
            const Index a=i*stride,last=std::min(n-1,a+stride);
            double left=f(a).c;
            double m0=0.,s0=0.,m1=0.,s1=0.;
            for(Index j=a+1;j<last;j++){
                const auto x=f(j);
                const double val=m1+x.m, rhs=s1+x.m*x.u, inv=1./(left+val+x.c);
                const double l=left*inv,r=x.c*inv;
                m0+=val*l; s0+=rhs*l;
                m1=val*r; s1=rhs*r;
                left=left*r;
            }
            c[i]=left;
            m[i]+=m0;load[i]+=s0;
            m[i+1]+=m1;load[i+1]+=s1;
        }
        t1=Clock::now();
        double carry=0.;
        for(Index i=0;i<b;i++){
            const double mass=m[i]+carry,inv=1./(mass+c[i]);
            z[i]=(load[i]+(i?c[i-1]*z[i-1]:0.))*inv;
            m[i]=c[i]*inv;
            carry=mass*m[i];
        }
        for(Index i=blocks;i-->0;) z[i]+=m[i]*z[i+1];
        t2=Clock::now();
        std::vector<Cell> x(stride+1);
        D y(stride+1),p(stride+1);
        double incoming=0.;
        for(Index i=0;i<blocks;i++){
            const Index a=i*stride,len=std::min(n-1-a,stride);
            for(Index j=0;j<=len;j++) x[j]=f(a+j);
            y[0]=z[i];y[len]=z[i+1];
            // Independent Dirichlet solve with both endpoints fixed.
            double mass0=0.;
            for(Index j=1;j<len;j++){
                const double l=x[j-1].c,r=x[j].c;
                const double mass=x[j].m+mass0+(j==1?l:0.)+(j==len-1?r:0.);
                const double rhs=x[j].m*x[j].u+l*y[j-1]+(j==len-1?r*y[len]:0.);
                const double edge=j==len-1?0.:r;
                p[j]=edge/(mass+edge);
                mass0=mass*p[j];
                y[j]=rhs/(mass+edge);
            }
            for(Index j=len-1;j>0;--j) y[j]+=p[j]*y[j+1];
            const double slope=(z[i+1]-z[i])/double(len);
            for(Index j=0;j<len+(i+1==blocks);j++){
                const double flux=j==len?0.:x[j].c*(y[j]-y[j+1]);
                const double delta=x[j].m*(y[j]-x[j].u)+incoming+flux;
                const double r=std::abs(delta)/x[j].m;
                incoming=-flux;
                need(std::isfinite(r));
                bound=std::max(bound,r);
                if(!j || j==len) end_error=std::max(end_error,r);
                maximum=std::max(maximum,std::abs(y[j]));
                const double gap=std::abs(z[i]+j*slope-y[j]);
                coarse_error=std::max(coarse_error,gap);
                rms+=gap*gap;avg+=gap;
                while(obs<count && a+j==ix[obs]) out[obs++]=y[j];
                recovered++;
            }
        }
        t3=Clock::now();
    }
    need(obs==count && recovered==n);
    py::dict answer;
    answer["recovered"]=recovered;
    answer["retained"]=b;
    answer["bytes"]=sizeof(double)*(4*b+2*(stride+1)+count)+sizeof(Cell)*(stride+1);
    answer["block"]=std::chrono::duration<double>(t1-t0).count();
    answer["solve"]=std::chrono::duration<double>(t2-t1).count();
    answer["check"]=std::chrono::duration<double>(t3-t2).count();
    answer["bound"]=bound;
    answer["endpoint"]=end_error;
    answer["maximum"]=maximum;
    answer["coarse_max"]=coarse_error;
    answer["coarse_mean"]=avg/n;
    answer["coarse_rms"]=std::sqrt(rms/n);
    answer["sample"]=sample;
    return answer;
}
}
PYBIND11_MODULE(_stride,m) {
    m.def("sample",&sample);
    m.def("stored",&stored);
    m.def("generated",&generated);
    m.def("whole",&whole);
}
