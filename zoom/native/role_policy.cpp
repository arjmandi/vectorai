// Coefficients of an unordered set of at most four distinct source assignments.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Real=py::array_t<double,py::array::c_style>;
using Int=py::array_t<int32_t,py::array::c_style>;
using State=std::array<double,16>;
using Sizes=std::array<double,5>;
using Row=std::array<double,4>;
constexpr int pop[16]={0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};

static void require(bool ok) {
    if (!ok) throw std::invalid_argument("Check inputs to role policy");
}
static State unit() {
    State x{};
    x[0]=1.;
    return x;
}
static void insert(State& a,const double *w) {
    for(int m=15; m>=1; --m) {
        double add=0;
        for(int r=0; r<4; ++r) if(m&(1<<r))
            add+=a[m^(1<<r)]*w[r];
        a[m]+=add;
    }
}
static Sizes degrees(const State& a) {
    Sizes z{};
    for(int m=0;m<16;++m) z[pop[m]]+=a[m];
    return z;
}
static void extent(Real w) {
    require(w.ndim()==3 && w.shape(0)>=1 && w.shape(0)<=16384 &&
            w.shape(1)>=4 && w.shape(1)<=512 && w.shape(2)==4);
    for(py::ssize_t j=0;j<w.size();++j)
        require(w.data()[j]>=1.e-60 && w.data()[j]<=4.000001);
}
static double dot(const double *w,const Row &a) {
    return w[0]*a[0]+w[1]*a[1]+w[2]*a[2]+w[3]*a[3];
}
static Row next_value(const State& s,const Sizes& factor) {
    Row z{};
    for(int r=0;r<4;++r)
        for(int m=0;m<16;++m) if(!(m&(1<<r)))
            z[r]+=factor[pop[m]+1]*s[m];
    return z;
}
static double eval(const State& s,const Sizes& factor) {
    double v=0.;
    for(int m=1;m<16;++m) v+=factor[pop[m]]*s[m];
    return v;
}

// Reverse differentiation of the normalized degree sums. All operations
// are nonnegative. Subtracting nearly equal normalizers is unnecessary.
static void influence(const double* w,int n,const std::vector<State>& records,
                      const Sizes &coefficient,double* out) {
    State adj{};
    for(int m=1;m<16;++m) adj[m]=coefficient[pop[m]];
    for(int j=n-1;j>=0;--j) {
        const double* a=w+4*j;
        double g=0.;
        // The adjoint travels from higher masks to lower masks. Visiting
        // lower masks first keeps later source coordinates unmodified.
        for(int m=1;m<16;++m) {
            double add=0.;
            for(int r=0;r<4;++r) if(m&(1<<r)) {
                int k=m^(1<<r);
                double portion=adj[m]*a[r];
                add+=portion*records[j][k];
                adj[k]+=portion;
            }
            g+=add;
        }
        out[j]=g;
    }
}

py::tuple signals(Real weight,Real finish,Real credit) {
    extent(weight);
    const int batch=weight.shape(0),n=weight.shape(1);
    require(finish.ndim()==1 && credit.ndim()==1 && finish.size()==5 && credit.size()==5);
    for(int k=0;k<=4;++k) {
        require(finish.data()[k]>=0 && finish.data()[k]<=1.00001);
        require(credit.data()[k]>=0 && credit.data()[k]<=1.00001);
    }
    Real factors({batch,5}), partial({batch,n}), shared({batch,n}), normal({batch,5});
    std::vector<State> records(n+1);
    for(int b=0;b<batch;++b) {
        const auto w=weight.data()+4*n*b;
        records[0]=unit();
        for(int j=0;j<n;++j) {
            records[j+1]=records[j];
            insert(records[j+1],w+4*j);
        }
        Sizes z=degrees(records.back()),f{},c{},a{};
        for(int k=1;k<=4;++k) {
            require(z[k]>0. && std::isfinite(z[k]));
            f[k]=finish.data()[k]/z[k];
            c[k]=credit.data()[k]/z[k];
            a[k]=f[k]/k;
        }
        std::copy(z.begin(),z.end(),normal.mutable_data()+b*5);
        std::copy(f.begin(),f.end(),factors.mutable_data()+b*5);
        influence(w,n,records,c,partial.mutable_data()+b*n);
        influence(w,n,records,a,shared.mutable_data()+b*n);
    }
    return py::make_tuple(factors,partial,shared,normal);
}

py::tuple display(Real weight,Real factors,Real partial,Real reference,Int cost,Int caps,
                  Real discount,bool dynamic) {
    extent(weight);
    const int rows=weight.shape(0),n=weight.shape(1);
    require(factors.ndim()==2 && factors.shape(0)==rows && factors.shape(1)==5);
    require(cost.ndim()==2 && cost.shape(0)==rows && cost.shape(1)==n);
    require(caps.ndim()==1 && caps.size()>0 && caps.size()<=16);
    for(auto &t : {partial,reference,discount}) {
        require(t.ndim()==2 && t.shape(0)==rows && t.shape(1)==n);
    }
    int levels=caps.size();
    for(int k=0;k<levels;++k)
        require(caps.data()[k]>=0 && caps.data()[k]<=1000000 && (k==0 || caps.data()[k]>=caps.data()[k-1]));
    Int order({rows,n}), count({rows,levels}), spent({rows,levels});
    std::fill_n(order.mutable_data(),order.size(),-1);
    Real success({rows,levels}),fraction({rows,levels});
    for(int b=0;b<rows;++b) {
        auto w=weight.data()+b*n*4;
        auto used=order.mutable_data()+b*n;
        auto h=partial.data()+b*n;
        auto score=reference.data()+b*n;
        auto len=cost.data()+b*n;
        auto scale=discount.data()+b*n;
        for(int j=0;j<n;++j) require(len[j]>0 && len[j]<=100000000 && h[j]>=0 && h[j]<=1.00001 &&
            std::abs(score[j])<1.e12 && scale[j]>0 && scale[j]<1.e12);
        Sizes f;
        std::copy_n(factors.data()+b*5,5,f.begin());
        for(double v:f) require(v>=0. && v<=1.e248);
        State s=unit();
        int paid=0, size=0;
        double covered=0.;
        bool active[512]={};
        for(int l=0;l<levels;++l) {
            int cap=caps.data()[l];
            while(size<n && paid<cap) {
                Row direction=dynamic?next_value(s,f):Row{};
                double best=-INFINITY;
                int next=-1;
                for(int j=0;j<n;++j) if(!active[j] && len[j]<=cap-paid) {
                    const double gain=dynamic ? dot(w+4*j,direction)+0.5*h[j] : score[j];
                    const double value=gain*scale[j];
                    require(std::isfinite(value));
                    if(value>best) { best=value; next=j; }
                }
                if(next<0) break;
                insert(s,w+4*next);
                active[next]=true;
                paid+=len[next];
                used[size++]=next;
                covered+=h[next];
            }
            int u=b*levels+l;
            count.mutable_data()[u]=size;
            spent.mutable_data()[u]=paid;
            success.mutable_data()[u]=eval(s,f);
            fraction.mutable_data()[u]=covered;
        }
    }
    return py::make_tuple(order,count,spent,success,fraction);
}

py::tuple population(Real weight,Int keys) {
    extent(weight);
    const int rows=weight.shape(0),n=weight.shape(1);
    require(keys.ndim()==2 && keys.shape(0)==rows && keys.shape(1)==4);
    Real target({rows}),total({rows}),values({rows,16});
    for(int b=0;b<rows;++b) {
        State shown=unit(),all=unit();
        auto w=weight.data()+b*n*4;
        for(int j=0;j<n;++j) insert(all,w+4*j);
        int k=0;
        auto idx=keys.data()+4*b;
        for(int r=0;r<4;++r) {
            int j=idx[r];
            if(j==-1) continue;
            require(j>=0 && j<n);
            for(int a=0;a<r;++a) require(j!=idx[a]);
            insert(shown,w+4*j);
            ++k;
        }
        target.mutable_data()[b]=degrees(shown)[k];
        total.mutable_data()[b]=degrees(all)[k];
        std::copy(all.begin(),all.end(),values.mutable_data()+b*16);
    }
    return py::make_tuple(target,total,values);
}

PYBIND11_MODULE(_role_policy,m) {
    m.def("signals",&signals,py::arg("weight").noconvert(),py::arg("finish").noconvert(),
          py::arg("credit").noconvert());
    m.def("display",&display,py::arg("weight").noconvert(),py::arg("factors").noconvert(),
          py::arg("partial").noconvert(),py::arg("reference").noconvert(),py::arg("cost").noconvert(),
          py::arg("caps").noconvert(),py::arg("discount").noconvert(),py::arg("dynamic"));
    m.def("population",&population,py::arg("weight").noconvert(),py::arg("keys").noconvert());
}
