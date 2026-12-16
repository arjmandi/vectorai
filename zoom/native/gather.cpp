// Joint support of *different* query tokens. Distances are in the document.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using A=py::array_t<T,py::array::c_style | py::array::forcecast>;
using Vec=std::vector<double>;
constexpr int BASE=12, GROUP=7, LEVELS=3, TOTAL=BASE+GROUP*LEVELS*3;
constexpr int scale[LEVELS]={4,16,64};

void need(bool x){ if(!x) throw std::invalid_argument("Check token supports, scales or masks"); }

// y[t] = sum_i x[i]*K(i,t). The center contributes once.
void kernel(const double* x,double* y,int n,int s,bool box) {
    if(box) {
        double g=0.;
        for(int i=0;i<std::min(n,s);++i) g+=x[i];
        for(int i=0;i<n;++i){
            if(i+s<n) g+=x[i+s];
            if(i>s) g-=x[i-s-1];
            y[i]=g;
        }
    } else {
        const double z=std::exp(-1./s);
        double g=0.;
        for(int i=0;i<n;++i) {
            g=x[i]+z*g;
            y[i]=g;
        }
        g=0.;
        for(int i=n-1;i>=0;--i) {
            y[i]+=g;
            g=z*(x[i]+g);
        }
    }
}

A<double> gradient(const A<double>& values,int s,bool box) {
    need(values.ndim()==2 && values.shape(1)>0 && values.shape(1)<=1048576 &&
        values.shape(0)>0 && values.shape(0)<=4096 && s>0 && s<=65536);
    int h=values.shape(0),n=values.shape(1);
    auto a=values.unchecked<2>();
    A<double> out({h,n});
    Vec z(n),total(n);
    for(int j=0;j<h;++j) for(int i=0;i<n;++i) {
        need(std::isfinite(a(j,i)));
        total[i]+=a(j,i);
    }
    for(int j=0;j<h;++j) {
        for(int i=0;i<n;++i) z[i]=total[i]-a(j,i);
        kernel(z.data(),out.mutable_data(j,0),n,s,box);
    }
    return out;
}

void joint(int n,int h,int first,int end,int s,bool box,const Vec& p,const Vec& w,
           const Vec& total,double* out) {
    // w sums to one. Each row of p carries its token's weight.
    Vec g(n),self(n),uniform(n,1./n);
    kernel(total.data(),g.data(),n,s,box);
    kernel(uniform.data(),self.data(),n,s,box);
    double null=0., maximum=0.,near=0.;
    const double z=std::exp(-1./s);
    for(int i=0;i<n;++i){
        null+=self[i]/n;
        maximum=std::max(maximum,g[i]);
        int gap=std::max({0,first-i,i+1-end});
        near+=total[i]*(box?double(gap<=s):std::pow(z,gap));
    }
    double weight=0.,sum=0.,second=0.,low=1.,high=0.;
    for(int j=0;j<h;++j) {
        const double* r=p.data()+n*j;
        double m=w[j]*(1-w[j]);
        if(h==1 || m<=0.) continue;
        kernel(r,self.data(),n,s,box);
        double c=0.;
        for(int i=0;i<n;++i) c+=r[i]*(g[i]-self[i]);
        double f=std::clamp(c/m,0.,1.);
        low=std::min(low,f);
        high=std::max(high,f);
        sum+=m*f;
        second+=m*f*f;
        weight+=m;
    }
    double average=weight>0?sum/weight:0.;
    out[0]=average;
    out[1]=weight>0?average-null:0.;
    out[2]=weight>0?low:0.;
    out[3]=high;
    out[4]=weight>0?std::sqrt(std::max(0.,second/weight-average*average)):0.;
    out[5]=maximum;
    out[6]=near;
}

A<double> analyze(const A<float>& scores,const A<float>& gate,const A<int>& shapes,int mode) {
    need(scores.ndim()==3 && gate.ndim()==2 && shapes.ndim()==2 &&
         scores.shape(0)==gate.shape(0) && scores.shape(0)==shapes.shape(0) &&
         scores.shape(1)==gate.shape(1) && shapes.shape(1)==4 &&
         mode>=-1 && mode<=3);
    int count=scores.shape(0);
    A<double> result({count,TOTAL});
    std::fill(result.mutable_data(),result.mutable_data()+result.size(),0.);
    auto a=scores.unchecked<3>();
    auto b=gate.unchecked<2>();
    auto use=shapes.unchecked<2>();
    for(int k=0;k<count;++k) {
        int h=use(k,0),n=use(k,1),first=use(k,2),end=use(k,3);
        need(n>=1 && n<=384 && h>=1 && h<=384 && n<=scores.shape(2) &&
             h<=scores.shape(1) && first>=0 && first<end && end<=n);
        Vec w(h),p(n*h),point(n*h),sum(n),peaks(n);
        double z=0.,max_gate=0.;
        for(int j=0;j<h;++j) {
            w[j]=b(k,j);
            need(w[j]>0. && w[j]<=2.);
            max_gate=std::max(max_gate,w[j]);
            z+=w[j];
        }
        double* out=result.mutable_data(k,0);
        out[3]=1.01;
        out[4]=-1.01;
        for(int j=0;j<h;++j) {
            w[j]/=z;
            int pos=0;
            double top=a(k,j,0);
            for(int t=0;t<n;++t) {
                double v=a(k,j,t);
                need(v>=-1.0001 && v<=1.0001);
                if(v>top) {top=v;pos=t;}
            }
            double* row=p.data()+j*n;
            double norm=0.,total=0.;
            for(int t=0;t<n;++t) {
                row[t]=std::exp(24.*(a(k,j,t)-top));
                norm+=row[t];
            }
            for(int t=0;t<n;++t) {
                row[t]*=w[j]/norm;
                sum[t]+=row[t];
                total+=row[t]*a(k,j,t);
            }
            point[j*n+pos]=w[j];
            peaks[pos]+=w[j];
            out[0]+=7.*b(k,j)*top;
            out[1]+=top/h;
            out[2]+=w[j]*top;
            out[3]=std::min(out[3],top);
            out[4]=std::max(out[4],top);
            out[5]+=w[j]*top*top;
            out[6]+=w[j]/norm;
            out[7]+=total;
            out[8]+=w[j]*std::log(norm)+24.*(w[j]*top-total);
            out[9]+=w[j]*w[j];
        }
        out[5]=std::sqrt(std::max(0.,out[5]-out[2]*out[2]));
        out[10]=z/h;
        out[11]=max_gate;
        for(int view=1;view<=3;++view){
            if(mode>=0 && view!=mode) continue;
            for(int l=0;l<LEVELS;++l)
                joint(n,h,first,end,scale[l],view==2,view==1?point:p,w,
                      view==1?peaks:sum,out+BASE+GROUP*((view-1)*LEVELS+l));
        }
    }
    return result;
}
}
PYBIND11_MODULE(_gather,m) {m.def("gradient",&gradient);m.def("analyze",&analyze);}
