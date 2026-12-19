// Read the maximum span and its distribution without an array of all spans.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using A = py::array_t<T,py::array::c_style>;
using D = double;
constexpr float neg = -std::numeric_limits<float>::infinity();

void check(bool good) {
    if (!good) throw std::invalid_argument("Check token counts, nonempty spans and finite proposal logits");
}

struct Two {
    float a=neg,b=neg;
    void add(float v) {
        if (v>a) { b=a; a=v; }
        else if (v>b) b=v;
    }
    void merge(const Two &p) {add(p.a); add(p.b);}
};

struct Workspace {
    int width;
    std::vector<Two> maxima, top;
    std::vector<D> left, right, prefix, suffix, row, column;
    explicit Workspace(int m,int u):width(u),maxima(m),top(m),left(m),right(m),prefix(m),suffix(m),row(m),column(m) {}
    int last(int i,int n) const {return std::min(n,i+width)-1;}
    int first(int j) const {return std::max(0,j-width+1);}
    // Each nonnegative interval sum uses two disjoint pieces, never a difference.
    void moving(const std::vector<D> &source,int n) {
        for(int i=0;i<n;++i) prefix[i]=source[i]+(i%width?prefix[i-1]:0.);
        for(int i=n-1;i>=0;--i) suffix[i]=source[i]+((i+1<n&&(i+1)%width)?suffix[i+1]:0.);
    }
    void summary(const float *s,int n,int a,int b,D temp,float *out) {
        D A=neg,B=neg;
        for(int i=0;i<n;++i) {
            A=std::max(A,D(s[3*i]));
            B=std::max(B,D(s[3*i+1]));
        }
        for(int i=0;i<n;++i) {
            left[i]=std::exp((s[3*i]-A)/temp);
            right[i]=std::exp((s[3*i+1]-B)/temp);
        }
        moving(right,n);
        for(int i=0;i<n;++i) {
            int j=last(i,n);
            row[i]=left[i]*(suffix[i]+(j/width==i/width?0.:prefix[j]));
        }
        moving(left,n);
        D z=0.,mean=0.,disjoint=0.,same=0.,sx=0.,sy=0.,len=0.;
        for(int j=0;j<n;++j) {
            int i=first(j);
            column[j]=right[j]*(prefix[j]+(j/width==i/width?0.:suffix[i]));
            z+=row[j];
            mean+=(s[3*j]-A)*row[j]+(s[3*j+1]-B)*column[j];
            if (j<a) disjoint+=column[j];
            if (j>=b) disjoint+=row[j];
            if (j+b-a<=n) same+=left[j]*right[j+b-a-1];
            sx+=std::abs(j-a)*row[j];
            sy+=std::abs(j+1-b)*column[j];
            len+=(j+1)*column[j]-j*row[j];
        }
        D f1=0.,inside=0.,contains=0.;
        for(int i=first(a);i<b;++i) {
            for(int j=std::max(a,i);j<=last(i,n);++j) {
                const D amount=left[i]*right[j];
                const int overlap=std::min(j+1,b)-std::max(i,a);
                f1+=amount*(2.*overlap/(j+1-i+b-a));
                if (i>=a&&j+1<=b) inside+=amount;
                if (i<=a&&j+1>=b) contains+=amount;
            }
        }
        check(z>0&&std::isfinite(z));
        out[0]=float(left[a]*right[b-1]/z);
        out[1]=float(std::log(z)-mean/(temp*z));
        out[2]=float(f1/z); out[3]=float(disjoint/z);
        out[4]=float(row[a]/z); out[5]=float(column[b-1]/z);
        out[6]=float(same/z); out[7]=float(sx/z); out[8]=float(sy/z);
        out[9]=float(len/z); out[10]=float(inside/z); out[11]=float(contains/z);
    }
    void pairs(const float *s,int n,int a,int b,float peak,float *out) {
        D sum[2][12]={};
        for(int i=0;i<n;++i) {
            for(int j=i;j<=last(i,n);++j) {
                const D shift=(s[3*i]+s[3*j+1])-peak;
                const D t=std::exp(shift*.5);
                const int overlap=std::max(0,std::min(j+1,b)-std::max(i,a));
                const D f1=2.*overlap/(j+1-i+b-a);
                for (int k=0;k<2;++k) {
                    const D p=k?t:t*t;
                    auto *v=sum[k];
                    v[0]+=p;
                    v[1]+=p*shift;
                    v[2]+=p*f1;
                    if(!overlap) v[3]+=p;
                    if(i==a) v[4]+=p;
                    if(j+1==b) v[5]+=p;
                    if(j+1-i==b-a) v[6]+=p;
                    v[7]+=p*std::abs(i-a);
                    v[8]+=p*std::abs(j+1-b);
                    v[9]+=p*(j+1-i);
                    if(i>=a&&j+1<=b) v[10]+=p;
                    if(i<=a&&j+1>=b) v[11]+=p;
                }
            }
        }
        for(int k=0;k<2;++k) {
            const D z=sum[k][0];
            out[12*k]=float(1./z);
            out[12*k+1]=float(std::log(z)-sum[k][1]/(z*(k+1)));
            for(int j=2;j<12;++j) out[12*k+j]=float(sum[k][j]/z);
        }
    }
    void run(const float *s,int n,D *packet,float *extra,bool full,bool direct) {
        Two sum;
        D z[3]={};
        for(int i=0;i<n;++i) {
            for(int k=0;k<3;++k) {
                const float y=s[3*i+k];
                check(std::abs(y)<=80);
                z[k]+=std::exp(D(y));
            }
            if (i%width==0) sum=Two{};
            sum.add(s[3*i+1]);
            maxima[i]=sum;
        }
        for(int i=n-1;i>=0;--i) {
            if (i==n-1||(i+1)%width==0) sum=Two{};
            sum.add(s[3*i+1]);
            top[i]=sum;
        }
        int a=0;
        Two best;
        for(int i=0;i<n;++i) {
            int j=last(i,n);
            Two block=top[i];
            if (j/width!=i/width) block.merge(maxima[j]);
            // Reproduce the original binary32 score comparisons and ties.
            float high=s[3*i]+block.a;
            if (high>best.a) a=i;
            best.add(high);
            best.add(s[3*i]+block.b);
        }
        int b=a+1;
        while(b<=n&&s[3*a]+s[3*(b-1)+1]!=best.a) ++b;
        check(b<=last(a,n)+1);
        packet[0]=a;
        packet[1]=b;
        packet[2]=(std::log(z[0])+std::log(z[1])+std::log(z[2]))/3.;
        packet[3]=D(best.a)-(std::log1p(z[0])+std::log1p(z[1]));
        packet[4]=best.a-std::max(best.b,-100.f);
        packet[5]=D(s[3*((a+b-1)/2)+2])-std::log1p(z[2]);
        if (full && direct) pairs(s,n,a,b,best.a,extra);
        else if (full) {
            summary(s,n,a,b,1.,extra);
            summary(s,n,a,b,2.,extra+12);
        }
    }
};

py::tuple stats(A<float> scores,A<int32_t> lengths,int width,bool full,bool direct) {
    check(scores.ndim()==3&&scores.shape(2)==3&&scores.shape(1)>0&&scores.shape(0)>0&&
          lengths.ndim()==1&&lengths.shape(0)==scores.shape(0)&&width>0&&width<=65536);
    int m=int(scores.shape(1));
    check(m>0&&m<=65536);
    py::ssize_t n=scores.shape(0);
    A<D> packet(std::vector<py::ssize_t>{n,6});
    A<float> extra(std::vector<py::ssize_t>{n,full?24:0});
    auto *p=packet.mutable_data();
    auto *v=extra.mutable_data();
    const auto *s=scores.data();
    const auto *count=lengths.data();
    {
        py::gil_scoped_release release;
        Workspace work(m,width);
        for(py::ssize_t i=0;i<n;++i) {
            check(count[i]>0&&count[i]<=m);
            work.run(s+3*m*i,count[i],p+6*i,full?v+24*i:nullptr,full,direct);
        }
    }
    return py::make_tuple(packet,extra);
}
}
PYBIND11_MODULE(_quote_stats,m) {
    m.def("stats",&stats,py::arg("logits").noconvert(),py::arg("lengths").noconvert(),
          py::arg("width")=30,py::arg("full")=true,py::arg("direct")=false);
}
