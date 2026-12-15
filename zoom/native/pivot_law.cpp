// An unordered subset is described conditionally by a proposed marked pivot.
// Return its marginals, and a monotone dual iteration for matching directed edges.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
namespace py=pybind11;
using Vec=std::vector<double>;
using Real=py::array_t<double,py::array::c_style | py::array::forcecast>;
using Indices=py::array_t<int,py::array::c_style | py::array::forcecast>;

// Return e_d and store each weighted inclusion numerator. No cancellation.
static double esp(const double* w,int n,int d,double* out,Vec& f,Vec& g) {
    double a=0,b=0,c=0;
    for(int i=0;i<n;++i){
        f[i]=a; g[i]=b;
        c+=w[i]*b;
        b+=w[i]*a;
        a+=w[i];
    }
    const double z=d==1?a:(d==2?b:c);
    double r=0,s=0;
    for(int i=n-1;i>=0;--i){
        out[i]=w[i]*(d==1?1:(d==2?f[i]+r:g[i]+s+f[i]*r));
        s+=w[i]*r;
        r+=w[i];
    }
    return z;
}

static py::tuple balance(Real base,Real weights,int r,Indices cuts,bool detail){
    if(base.ndim()!=2 || weights.ndim()!=3 || cuts.ndim()!=1 || cuts.size()==0 ||
       base.shape(0)==0||weights.shape(0)!=base.shape(0)||weights.shape(1)!=base.shape(1)
       ||weights.shape(1)!=weights.shape(2)||r<2||r>4||base.shape(1)<r||base.shape(1)>4096)
        throw std::invalid_argument("Check conditional law");
    int n=base.shape(0),m=base.shape(1),d=r-1,l=cuts.size();
    auto step=cuts.unchecked<1>();
    for(int k=0;k<l;++k)
        if(step(k)<0 || step(k)>4096 || (k&&step(k)<=step(k-1)))
            throw std::invalid_argument("Check balancing steps");
    Real result({n,l,m}), stats({n,l,3}), coef({n,m}), adjusted({detail?n:0,m,m});
    auto a=result.mutable_unchecked<3>();
    auto s=stats.mutable_unchecked<3>();
    Vec v(m*m),edge(m*m),root(m),b(m),f(m),g(m),total(m),marginal(m);
    for(int q=0;q<n;++q){
        const double *x=base.data()+q*m;
        std::copy_n(weights.data()+q*m*m,m*m,v.begin());
        double *p=coef.mutable_data()+q*m;
        double sum=0;
        for(int i=0;i<m;++i){
            if(!(x[i]>0) || !std::isfinite(x[i]))
                throw std::invalid_argument("Nonpositive unary");
            double *row=v.data()+i*m;
            for(int j=0;j<m;++j)
                if(i!=j && (!(row[j]>0)||!std::isfinite(row[j])))
                    throw std::invalid_argument("Nonpositive edge");
            row[i]=0;
            b.assign(x,x+m);
            b[i]=0;
            p[i]=x[i]*esp(b.data(),m,d,total.data(),f,g);
            sum+=p[i];
            p[i]/=esp(row,m,d,total.data(),f,g);
        }
        for(int i=0;i<m;++i)p[i]/=sum;
        int seen=0;
        for(int round=0;round<=step(l-1);++round){
            double z=0;
            for(int i=0;i<m;++i){
                double *arcs=edge.data()+i*m;
                double u=esp(v.data()+i*m,m,d,arcs,f,g);
                z+=(root[i]=p[i]*u);
                for(int j=0;j<m;++j)arcs[j]*=p[i];
            }
            if(!(z>0) || !std::isfinite(z))
                throw std::runtime_error("Invalid pivot mass");
            bool save=round==step(seen);
            double diff=0,entropy=0;
            if(save)std::copy(root.begin(),root.end(),marginal.begin());
            for(int i=0;i<m;++i)for(int j=0;j<i;++j){
                int left=i*m+j,right=j*m+i;
                double u=edge[left],w=edge[right];
                if(!(u>0&&w>0))throw std::runtime_error("Underflow in conditional law");
                if(save){
                    marginal[j]+=u;
                    marginal[i]+=w;
                    diff+=std::abs(u-w);
                    double t=std::sqrt(u)-std::sqrt(w);
                    entropy+=t*t;
                }
                if(round<step(l-1)){
                    // Antisymmetric multiplier. Products over the two directions stay fixed.
                    double ratio=std::sqrt(w/u);
                    double scale=d==1?ratio:d==2?std::sqrt(ratio):std::cbrt(ratio);
                    v[left]*=scale;
                    v[right]/=scale;
                }
            }
            if(save){
                for(int i=0;i<m;++i)a(q,seen,i)=marginal[i]/(z*r);
                s(q,seen,0)=z;
                s(q,seen,1)=diff/(d*z);
                s(q,seen,2)=entropy/(d*z);
                ++seen;
            }
        }
        if(detail)std::copy(v.begin(),v.end(),adjusted.mutable_data()+q*m*m);
    }
    return py::make_tuple(result,stats,coef,adjusted);
}

static Real clique(Real weights,int r){
    if(weights.ndim()!=3 || weights.shape(0)<1||weights.shape(1)<r||
       weights.shape(1)!=weights.shape(2)||weights.shape(1)>1024||r<2||r>4)
        throw std::invalid_argument("Check affinity matrix");
    int n=weights.shape(0),m=weights.shape(1);
    Real sums({n,m});
    Vec z(m);
    for(int q=0;q<n;++q){
        const double *w=weights.data()+q*m*m;
        double *s=sums.mutable_data()+q*m;
        std::fill_n(s,m,0.);
        for(int i=0;i<m;++i){
            const auto wi=w+i*m;
            for(int j=i+1;j<m;++j){
                const auto wj=w+j*m;
                if(r==2){
                    s[i]+=wi[j];s[j]+=wi[j];continue;
                }
                for(int k=j+1;k<m;++k)z[k]=wi[k]*wj[k];
                double pair=0;
                for(int k=j+1;k<m;++k){
                    double x=wi[j]*z[k];
                    if(r==3){s[k]+=x;pair+=x;continue;}
                    const auto wk=w+k*m;
                    double part=0;
                    for(int t=k+1;t<m;++t){
                        double a=x*z[t]*wk[t];
                        s[t]+=a;part+=a;
                    }
                    pair+=part;
                    s[k]+=part;
                }
                s[i]+=pair;s[j]+=pair;
            }
        }
    }
    return sums;
}
PYBIND11_MODULE(_pivot_law,m){
    m.def("balance",&balance);
    m.def("clique",&clique);
}
