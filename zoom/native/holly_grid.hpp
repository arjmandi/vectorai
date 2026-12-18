// Integer mass and grid for one physical passage, THEORY §§1046-53.
#pragma once
#include "holly_path.hpp"
#include <cmath>
#include <numeric>
#include <utility>

namespace holly {
constexpr Mass scale=Mass(1)<<45;
constexpr Mass divisor=Mass(1)<<22;
using Row=std::array<double,3>;
using Bound=std::pair<Mass,Mass>;
using Interval=std::array<int,3>;
inline Mass triangle(int n) {return Mass(n)*(n+1)/2;}
struct Law {
    const double *x,*length;
    double bias,logz;
    int n,w,mode;
    std::vector<double> factor;
    std::vector<Row> moment;
    Law(const double* X,int N,const double* d,int W,double offset,double z,int type):
          x(X),length(d),bias(offset),logz(z),n(N),w(W),mode(type) {
        demand(n>=1 && n<=1000000 && w>=1 && w<=1024 && mode>=0 && mode<=2);
        demand(std::isfinite(offset) && std::isfinite(z));
        if (mode) {
            factor.resize(w+1);
            for (int l=1;l<=w;l++) factor[l]=1./std::sqrt(l*24.);
            moment.resize(n+1);moment[0]={};
            for (int a=0;a<n;a++) {
                Row t=moment[a];
                t[0]+=x[4*a+2];t[1]+=x[4*a+3];t[2]+=(2*a+1)*x[4*a+3];
                moment[a+1]=t;
            }
        }
    }
    inline Mass atom(int a,int b) const {
        int l=b-a;
        double s=(x[4*a]+bias)+x[4*(b-1)+1]+length[l-1];
        if (mode) {
            double u=moment[b][0]-moment[a][0];
            if (mode==2) u+=(moment[b][2]-moment[a][2]-(a+b)*(moment[b][1]-moment[a][1]))/l;
            s+=u*factor[l];
        }
        double q=std::exp(s-logz)*scale;
        demand(q>=0 && q<=2*scale);
        return static_cast<Mass>(q);
    }
    inline Mass exact(int l,int r) const {
        demand(0<=l && l<r && r<=n && r-l<=w);
        Mass t=0;
        for (int i=l;i<r;i++)
            for (int j=i+1;j<=r;j++) {
                t+=atom(i,j);demand(t<=ceiling);
            }
        return t;
    }
    Mass possible() const {
        int q=std::min(n,w);
        return triangle(q)+Mass(n-q)*q;
    }
    // Maximum requested end per start. The next row has all entries we need.
    Mass sweep(const std::vector<Interval>& runs,int first,int last,Records& values) const {
        List right(n);
        for (int k=first;k<last;k++) {
            int i=runs[k][1];right[i]=std::max(right[i],runs[k][2]);
        }
        Mass visits=0;
        for (int i=0;i<n;i++) {
            right[i]=std::max({right[i],i,i?right[i-1]:0});
            visits+=right[i]-i;
        }
        Records h(n+1);
        int k=last-1;
        for (int i=n-1;i>=0;i--) {
            Mass row=0;
            for (int j=i+1;j<=right[i];j++) {
                row+=atom(i,j);
                h[j]+=row;demand(h[j]<=ceiling);
            }
            while (k>=first && runs[k][1]==i) {
                values[k]=h[runs[k][2]];
                k--;
            }
        }
        demand(k==first-1);
        return visits;
    }
};
struct Grid {
    int n,w,step,band;
    Records s,e,north,west;
    Mass entries=0;
    Grid(int N,int W,int D):n(N),w(W),step(D),
        band(std::max(0,std::min(N-1,W-2))),s(n+1),e(n+1) {
        demand(step>0 && step<=1000000 && w>0 && n>0);
        std::size_t count=std::size_t((n-1)/step)*band;
        north.resize(count); west.resize(count);
    }
    std::size_t slots() const {return s.size()+e.size()+north.size()+west.size();}
    std::size_t index(int cut,int delta) const {
        return std::size_t(cut/step-1)*band+(delta-1);
    }
    template<class Atom> void write(Atom point) {
        Records scratch(n+1);
        for (int i=n-1;i>=0;i--) {
            Mass sum=0;
            int edge=std::min(n,i+w);
            for (int j=i+1;j<=edge;j++) {
                Mass t=point(i,j);
                demand(t>=0 && t<=ceiling);
                sum+=t;demand(sum<=ceiling);
                s[i+1]+=t;e[j]+=t;
                demand(e[j]<=ceiling);
                if (j-i>band) continue;
                scratch[j]+=sum;
                demand(scratch[j]<=ceiling);
                if (!i || j==n) continue;
                bool a=i%step==0,b=j%step==0;
                if (a) north[index(i,j-i)]=scratch[j];
                if (b) west[index(j,j-i)]=scratch[j];
                entries+=a||b;
            }
        }
        for (int i=1;i<=n;i++) {
            s[i]+=s[i-1];e[i]+=e[i-1];
            demand(0<=e[i] && e[i]<=s[i] && s[i]<=ceiling);
        }
        demand(s[n]==e[n]);
        entries+=2*n-1; // omit two zero origins and one repeated total
        demand(entries<=Mass(slots()));
    }
    Mass h(int i,int j) const {
        demand(0<=i && i<=n && 0<=j && j<=n);
        if (i>=j) return 0;
        if (j-i>=w-1 || !i || j==n) return e[j]-s[i];
        if (i%step==0) return north[index(i,j-i)];
        demand(j%step==0);
        return west[index(j,j-i)];
    }
    Bound bounds(int l,int r,bool ordered) const {
        demand(0<=l && l<r && r<=n);
        if (l%step==0 || r%step==0 || r==n) {
            Mass t=h(l,r);
            return {t,t};
        }
        int a=l/step*step,c=std::min(n,a+step);
        int g=(r-1)/step*step,b=std::min(n,g+step);
        Mass x=h(c,r),y=h(l,g),z=h(c,g),v=h(l,b),u=h(a,r),t=h(a,b);
        Mass lo=std::max(x+y-z,v+u-t);
        Mass cb=h(c,b),ag=h(a,g);
        Mass hi=std::min(v-cb+x,u-ag+y);
        demand(0<=lo && lo<=hi && hi<=s[n]);
        if (lo==hi || !ordered) return {lo,hi};
        Mass known=x+y-z;
        auto start=[&](int k) {
            int p=std::clamp(k,a,c);
            return t-h(p,b)-ag+h(p,g);
        };
        auto end=[&](int k) {
            int p=std::clamp(k,g,b);
            return h(a,p)-h(c,p)-ag+z;
        };
        Mass base=end(r)-start(l);
        demand(known+std::max(Mass(0),base)==lo);
        if (a==g) {
            Mass least=ceiling;
            for (int k=l;k<=r;k++) least=std::min(least,start(k)-end(k));
            hi=std::min(hi,known+base+least);
        }
        if (a!=g || c-a>w) {
            int cut=r-w+1;
            Mass least=cut>l?base:ceiling;
            for (int k=cut;k<=l;k++) least=std::min(least,end(k+w-1)-start(k));
            hi=std::min(hi,known+least);
        }
        demand(lo<=hi);
        return {lo,hi};
    }
};
} // namespace holly
