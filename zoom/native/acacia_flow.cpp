// Pairwise conditional-gradient steps. Certificates are recomputed independently in Python.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
template <class T> using Input = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Word=std::uint64_t;
using Real=std::vector<double>;
using Column=std::vector<std::uint16_t>;

void need(bool x) {
    if (!x) throw std::invalid_argument("Invalid forecast, membership or motion");
}

struct Atlas {
    const Word* bits;
    int n,m,w;
    std::vector<Column> columns;
    std::vector<int> size;
    int built=0;
    Atlas(const Word* p, int nr, int nc)
        : bits(p),n(nr),m(nc),w((nc+63)/64),columns(nr),size(nr) {
        for(int i=0;i<n;++i){
            for(int j=0;j<w;++j) size[i]+=__builtin_popcountll(row(i)[j]);
            need(m%64==0 || (row(i)[w-1]>>(m%64))==0);
        }
        need(size[0]==0);
    }
    const Word* row(int i) const { return bits+std::size_t(w)*i; }
    const Column& gram(int i) {
        auto& c=columns[i];
        if(!c.empty()) return c;
        c.resize(n);
        ++built;
        for(int k=0;k<n;++k){
            int z=0;
            for(int j=0;j<w;++j) z+=__builtin_popcountll(row(k)[j]&row(i)[j]);
            c[k]=std::uint16_t(z);
        }
        return c;
    }
    Real product(const double* p) const {
        Real out(n);
        for(int i=0;i<n;++i){
            for(int j=0;j<w;++j){
                Word x=row(i)[j];
                while(x){
                    out[i]+=p[64*j+__builtin_ctzll(x)];
                    x&=x-1;
                }
            }
        }
        return out;
    }
};

struct Step {
    double alpha=0, improved=0;
    Step(double dot, double norm, double cap){
        if (dot>0 && norm>0 && cap>0){
            alpha=std::min(cap,dot/norm);
            improved=alpha*(2*dot-alpha*norm);
        }
    }
};

struct Solver {
    Atlas& a;
    Real weights, initial, score;
    int count=0, paired=0;
    Solver(Atlas& g, const double* p)
       :a(g),weights(g.n),initial(g.product(p)),score(initial) {
        weights[0]=1;
    }

    bool advance() {
        double base=0,norm=0;
        int pos=0,neg=-1;
        for(int i=0;i<a.n;++i){
            if(score[i]>score[pos]) pos=i;
            if(weights[i]>0){
                base+=weights[i]*score[i];
                norm+=weights[i]*(initial[i]-score[i]);
                if(neg<0 || score[i]<score[neg]) neg=i;
            }
        }
        need(neg>=0);
        double gap=score[pos]-base;
        if(gap<=1.e-13) return false;
        const auto& g=a.gram(pos);
        Step forward(gap,a.size[pos]-2*(initial[pos]-score[pos])+norm,1);
        Step transfer(score[pos]-score[neg],a.size[pos]+a.size[neg]-2*int(g[neg]),weights[neg]);
        if(transfer.improved>forward.improved){
            const auto& lose=a.gram(neg);
            for(int i=0;i<a.n;++i)
                score[i]-=transfer.alpha*(int(g[i])-int(lose[i]));
            weights[pos]+=transfer.alpha;
            weights[neg]-=transfer.alpha;
            ++paired;
        }else if(forward.improved>0){
            for(int i=0;i<a.n;++i){
                score[i]-=forward.alpha*(double(g[i])-initial[i]+score[i]);
                weights[i]*=1-forward.alpha;
            }
            weights[pos]+=forward.alpha;
        }else return false;
        ++count;
        return true;
    }
};

py::tuple solve(Input<Word> bits,Input<double> p,const std::vector<int>& stages){
    need(bits.ndim()==2 && p.ndim()==1 && p.size()>=1 && p.size()<=8192);
    need(bits.shape(0)>0 && bits.shape(0)<1000000 && bits.shape(1)==(p.size()+63)/64);
    need(!stages.empty() && stages.front()>0 && stages.back()<=100000);
    for(std::size_t j=1;j<stages.size();++j) need(stages[j-1]<stages[j]);
    for(int j=0;j<p.size();++j) need(p.data()[j]>=0 && p.data()[j]<=1);
    Atlas a(bits.data(),int(bits.shape(0)),int(p.size()));
    Solver f(a,p.data());
    py::array_t<double> coeff({int(stages.size()),a.n});
    py::array_t<int> work({int(stages.size()),3});
    bool active=true;
    for(int j=0;j<int(stages.size());++j){
        while(active && f.count<stages[j]) active=f.advance();
        std::copy(f.weights.begin(),f.weights.end(),coeff.mutable_data()+std::size_t(j)*a.n);
        int* r=work.mutable_data()+j*3;
        r[0]=f.count; r[1]=f.paired; r[2]=a.built;
    }
    return py::make_tuple(coeff,work);
}

// A conventional pairwise implication repair. Equal columns imply both directions.
py::array_t<std::int64_t> order(Input<Word> bits,Input<std::int64_t> p,int loops) {
    need(bits.ndim()==2 && p.ndim()==1 && p.size()>0 && p.size()<=8192);
    need(bits.shape(0)>0 && bits.shape(0)<1000000 && bits.shape(1)==(p.size()+63)/64);
    need(loops>=0 && loops<=64);
    const int m=int(p.size()),n=int(bits.shape(0)),w=(n+63)/64;
    std::vector<Word> columns(std::size_t(m)*w);
    std::vector<int> count(m);
    for(int k=0;k<n;++k){
        auto* r=bits.data()+k*bits.shape(1);
        for(int j=0;j<m;++j) if(r[j>>6]>>(j&63)&1){
            columns[std::size_t(j)*w+(k>>6)]|=Word(1)<<(k&63);
            ++count[j];
        }
    }
    py::array_t<std::int64_t> out(m);
    auto* y=out.mutable_data();
    for(int j=0;j<m;++j){
        need(p.data()[j]>=0 && p.data()[j]<=(1<<23));
        y[j]=count[j]?p.data()[j]:0;
    }
    std::vector<std::pair<int,int>> pairs;
    for(int i=0;i<m;++i) if(count[i]){
        for(int j=0;j<m;++j) if(i!=j && count[i]<=count[j]){
            bool ok=true;
            for(int k=0;k<w;++k) if(columns[std::size_t(i)*w+k]&~columns[std::size_t(j)*w+k]){
                ok=false;break;
            }
            if(ok) pairs.emplace_back(i,j);
        }
    }
    for(int r=0;r<loops;++r){
        bool changed=false;
        for(auto e:pairs) if(y[e.first]>y[e.second]){
            auto total=y[e.first]+y[e.second];
            y[e.first]=total/2;
            y[e.second]=(total+1)/2;
            changed=true;
        }
        if(!changed) break;
    }
    return out;
}
} // namespace
PYBIND11_MODULE(_acacia_flow,m) {
    m.def("solve",&solve);
    m.def("order",&order);
}
