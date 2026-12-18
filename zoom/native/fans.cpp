// Pool question directions, then evaluate support values over word postings.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using A = py::array_t<T,py::array::c_style>;
using F=A<float>;
using I=A<int32_t>;
using V=A<double>;
using Bits=uint32_t;
constexpr int N=32,D=96;

void check(bool v) {
    if(!v) throw std::invalid_argument("Check direction pools");
}

struct Tree {
    Bits group[N+1][N]{};
    double loss[N+1]{}, length[N]{}, g[N][N]{};
    double norms[N+1][N]{};
    explicit Tree(const V& G) {
        check(G.ndim()==2 && G.shape(0)==N && G.shape(1)==N);
        double matrix[N][N], cost[N][N];
        Bits mask[N];
        for(int i=0;i<N;++i) {
            for(int j=0;j<N;++j) {
                double d=G.data()[i*N+j];
                check(std::isfinite(d) && std::abs(d)<=256. &&
                      std::abs(d-G.data()[j*N+i])<1.e-7);
                matrix[i][j]=g[i][j]=d;
            }
            check(g[i][i]>0);
            length[i]=std::sqrt(g[i][i]);
            mask[i]=Bits(1)<<i;
        }
        auto pair_cost=[&](int i,int j) {
            double e=matrix[i][i]+matrix[j][j]+2*matrix[i][j];
            double d=std::sqrt(matrix[i][i])+std::sqrt(matrix[j][j])
                    -std::sqrt(std::max(0.,e));
            cost[i][j]=cost[j][i]=std::max(0.,d);
        };
        for(int i=0;i<N;++i) for(int j=i+1;j<N;++j) pair_cost(i,j);
        double total=0.;
        for(double x:length) total+=x;
        for(int m=N;m>=1;--m) {
            int k=0,a=-1,b=-1;
            double remaining=0., low=1e30;
            for(int i=0;i<N;++i) if(mask[i]) {
                group[m][k]=mask[i];
                double l=std::sqrt(matrix[i][i]);
                norms[m][k++]=l;
                remaining+=l;
                // The first slot of a group is its least original direction.
                for(int j=i+1;j<N;++j) if(mask[j] && cost[i][j]<low) {
                    a=i;b=j;low=cost[i][j];
                }
            }
            check(k==m);
            loss[m]=std::max(0.,(total-remaining)/N);
            if(m==1) break;
            check(a>=0 && b>a);
            mask[a]|=mask[b];mask[b]=0;
            matrix[a][a]=std::max(0.,matrix[a][a]+matrix[b][b]+2*matrix[a][b]);
            for(int i=0;i<N;++i) if(mask[i] && i!=a) {
                matrix[a][i]+=matrix[b][i];
                matrix[i][a]=matrix[a][i];
                pair_cost(a,i);
            }
        }
    }

    I split(int m) const {
        check(m>=1 && m<=N);
        I ids(N);
        for(int h=0;h<m;++h) for(int i=0;i<N;++i)
            if(group[m][h] & (Bits(1)<<i)) ids.mutable_data()[i]=h;
        return ids;
    }

    // code 0 = sum, 1 = unit rescaling, 2 = weighted representative.
    py::tuple reduced(const F& x,int m,int code,double ceiling) const {
        check(x.ndim()==2 && x.shape(0)==N && x.shape(1)==D && m>=1 && m<=N
              && code>=0 && code<=2 && ceiling>=0.);
        while(m<N && loss[m]>ceiling) ++m;
        F out({m,D});
        for(int k=0;k<m;++k) {
            Bits bits=group[m][k];
            double s[D]{}, mass=0., best=-1.e36;
            int first=-1, winner=-1;
            for(int i=0;i<N;++i) if(bits & (Bits(1)<<i)) {
                if(first<0) first=i;
                mass+=length[i];
                if(code==2) {
                    double dot=0.;
                    for(int j=0;j<N;++j) if(bits & (Bits(1)<<j)) dot+=g[i][j];
                    if(dot/length[i]>best) {best=dot/length[i];winner=i;}
                } else {
                    auto z=x.data()+i*D;
                    for(int j=0;j<D;++j) s[j]+=z[j];
                }
            }
            auto v=out.mutable_data()+k*D;
            if(code==2 || (code==1 && norms[m][k]<=1.e-9)) {
                int i=code==2?winner:first;
                check(i>=0);
                double l=mass/length[i];
                for(int j=0;j<D;++j) v[j]=static_cast<float>(x.data()[i*D+j]*l);
            } else {
                double c=code==1?mass/norms[m][k]:1.;
                for(int j=0;j<D;++j) v[j]=static_cast<float>(c*s[j]);
            }
        }
        return py::make_tuple(out,loss[m]);
    }
};

struct Support {
    int G,VV;
    bool marker;
    std::vector<int> ptr;
    std::vector<uint16_t> group;
    Support(int n,I p,I g,bool extra):G(n),marker(extra) {
        check(n>=1 && n<=65535 && p.ndim()==1 && g.ndim()==1 && p.size()>=2
              && p.size()<=65536 && g.size()<=8388608);
        VV=p.size()-1;
        ptr.assign(p.data(),p.data()+p.size());
        check(ptr[0]==0 && ptr[VV]==g.size());
        for(int v=0;v<VV;++v) check(ptr[v]<=ptr[v+1]);
        group.resize(g.size());
        for(int i=0;i<g.size();++i) {
            int j=g.data()[i];
            check(j>=0 && j<G);
            group[i]=uint16_t(j);
        }
    }
    template<bool counters>
    py::tuple calculate(const F& products) const {
        int cols=VV+(marker?G:0);
        check(products.ndim()==2 && products.shape(0)>0 && products.shape(0)<=N
              && products.shape(1)==cols);
        V sums(G);
        auto y=sums.mutable_data();
        std::fill_n(y,G,0.);
        std::vector<float> scratch(G);
        auto z=scratch.data();
        int64_t updates=0,positive=0;
        for(int k=0;k<products.shape(0);++k) {
            const float* t=products.data()+k*cols;
            if(marker) {
                for(int i=0;i<G;++i) z[i]=std::max(0.f,t[VV+i]);
            } else std::fill_n(z,G,0.f);
            for(int j=0;j<VV;++j) {
                float a=t[j];
                if(a<=0.f) continue;
                if(counters) {updates+=ptr[j+1]-ptr[j]; ++positive;}
                for(int at=ptr[j];at<ptr[j+1];++at) {
                    int i=group[at];
                    z[i]=std::max(a,z[i]);
                }
            }
            for(int i=0;i<G;++i) y[i]+=z[i];
        }
        return py::make_tuple(sums,positive,updates);
    }
    int64_t bytes() const {return 4*ptr.size()+2*group.size();}
};
}

PYBIND11_MODULE(_fans,m) {
    py::class_<Tree>(m,"Tree",py::module_local())
        .def(py::init<const V&>(),py::arg("gram").noconvert())
        .def("split",&Tree::split)
        .def("reduced",&Tree::reduced,py::arg("x").noconvert(),py::arg("width"),
             py::arg("code"),py::arg("ceiling"));
    py::class_<Support>(m,"Support")
        .def(py::init<int,I,I,bool>(),py::arg("groups"),py::arg("ptr").noconvert(),
             py::arg("group").noconvert(),py::arg("marker"))
        .def("value",&Support::calculate<false>,py::arg("dots").noconvert())
        .def("count",&Support::calculate<true>,py::arg("dots").noconvert())
        .def("bytes",&Support::bytes);
}
