// Frozen symmetric trees and local observation features in feature-major order.
// Keep one vector of scores per request. No shared scratch across invocations.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using M=py::array_t<T,py::array::c_style>;
using F=M<float>;
using D=M<double>;
using I=M<int32_t>;
constexpr int maxdocs=512;
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("Check river arrays or input bounds");
}

struct Tree {
    std::array<int,6> keys;
    std::array<float,6> thresholds;
    std::array<double,64> value;
};

class Forest {
    int width;
    std::vector<Tree> trees;
public:
    Forest(int w, const I &keys, const F &cuts, const D &leaves):width(w) {
        check(width>=1 && width<=1024 && keys.ndim()==2 && keys.shape(1)==6);
        check(keys.shape(0)>=1 && keys.shape(0)<=4096 && cuts.ndim()==2 && leaves.ndim()==2);
        auto n=keys.shape(0);
        check(n==cuts.shape(0) && n==leaves.shape(0) && cuts.shape(1)==6 && leaves.shape(1)==64);
        trees.resize(n);
        for (int i=0;i<n;++i) {
            Tree& t=trees[i];
            std::copy_n(keys.data()+6*i,6,t.keys.begin());
            std::copy_n(cuts.data()+6*i,6,t.thresholds.begin());
            std::copy_n(leaves.data()+64*i,64,t.value.begin());
            for(int j:t.keys) check(j>=0 && j<width);
            for(float b:t.thresholds) check(std::isfinite(b));
            for(double f:t.value) check(std::isfinite(f));
        }
    }

    D read(const F& x) const {
        check(x.ndim()==2 && x.shape(0)==width && x.shape(1)>0 && x.shape(1)<=maxdocs);
        const int n=static_cast<int>(x.shape(1));
        for(auto v=x.data();v!=x.data()+x.size();++v) check(std::isfinite(*v));
        D out(n);
        auto y=out.mutable_data();
        std::fill_n(y,n,0.);
        alignas(64) uint32_t leaf[maxdocs];
        for (const Tree& t:trees) {
            const float* p[6];
            for(int b=0;b<6;++b)p[b]=x.data()+n*t.keys[b];
            const float* d=t.thresholds.data();
            // The six tests can be vectorized before the indirect leaf read.
            for(int i=0;i<n;++i) {
                leaf[i]=uint32_t(p[0][i]>d[0])
                       |(uint32_t(p[1][i]>d[1])<<1)
                       |(uint32_t(p[2][i]>d[2])<<2)
                       |(uint32_t(p[3][i]>d[3])<<3)
                       |(uint32_t(p[4][i]>d[4])<<4)
                       |(uint32_t(p[5][i]>d[5])<<5);
            }
            for(int i=0;i<n;++i) y[i]+=t.value[leaf[i]];
        }
        for(int i=0;i<n;++i)check(std::isfinite(y[i]));
        return out;
    }
    int bytes() const {return static_cast<int>(trees.size()*sizeof(Tree));}
};

struct Stats {
    double sum=0.,square=0.,plus=0.;
    float hi=-INFINITY,lo=INFINITY;
    int n=0;
    void push(float v) {
        ++n; sum+=v; square+=double(v)*v;
        if(v>0) plus+=double(v)*v;
        hi=std::max(hi,v); lo=std::min(lo,v);
    }
    double mean() const {return sum/n;}
    double sd() const {return std::sqrt(std::max(0.,square/n-mean()*mean()));}
};

// Features of a single passage never use any other observation. Mean and
// dispersion are accumulated in double; this can shift a near-threshold split.
F local(const F& values, const I& which, const F& basis) {
    check(values.ndim()==3 && values.shape(0)==5 && values.shape(1)==32);
    check(values.shape(2)>0 && values.shape(2)<=maxdocs && which.ndim()==1);
    check(which.size()>0 && which.size()<=29 && basis.ndim()==2 && basis.shape(0)==4);
    check(basis.shape(1)==which.size());
    const int n=static_cast<int>(values.shape(2)),k=static_cast<int>(which.size());
    bool content[32]={};
    for(int j=0;j<k;++j) {
        int a=which.data()[j];
        check(a>=1 && a<=30 && (!j || a>which.data()[j-1]));
        content[a]=true;
    }
    for(int j=0;j<4*k;++j) {
        float v=basis.data()[j];
        check(v>=0.f && v<=1.00001f);
    }
    for(int j=0;j<5*32*n;++j) {
        float v=values.data()[j];
        check(v>=-4.01f && v<=4.01f);
    }
    F out({34,n});
    for(int i=0;i<n;++i) {
        const float* x=values.data()+i;
        const int jump=32*n;
        int pos=0;
        auto y=out.mutable_data()+i;
        auto emit=[&](double v){y[(pos++)*n]=static_cast<float>(v);};
        auto five=[&](const Stats& s){
            emit(s.mean());emit(s.sd());emit(s.hi);emit(s.lo);emit(s.plus/s.n);
        };
        double total=0.,other=0.;
        for(int j=0;j<32;++j) {
            total+=x[j*n];
            if(!content[j])other+=x[j*n];
        }
        other/=(32-k);
        Stats value,center,gap,avg,sd,at,move;
        double group[4]={};
        float previous=0;
        int still=0;
        if(k==1){move.push(0.f);still=1;}
        for(int j=0;j<k;++j) {
            const int a=which.data()[j]*n;
            const float v=x[a], mu=x[a+2*jump], u=x[a+4*jump];
            value.push(v);center.push(v-mu);gap.push(x[a+jump]);
            avg.push(mu);sd.push(x[a+3*jump]);at.push(u);
            if(j) {
                const float d=std::abs(u-previous);
                move.push(d); still+=(d<1.e-8f);
            }
            previous=u;
            for(int b=0;b<4;++b) group[b]+=double(basis.data()[j+b*k])*v;
        }
        emit(total/32);five(value);five(center);
        emit(x[which.data()[0]*n]);emit(x[which.data()[k-1]*n]);
        emit(x[0]);emit(x[n]);emit(other);emit(value.mean()-other);
        emit(gap.mean());emit(gap.hi);emit(gap.sd());
        emit(avg.mean());emit(sd.mean());emit(at.sd());emit(at.lo);emit(at.hi);
        emit(move.mean());emit(move.lo);emit(double(still)/move.n);
        auto mm=std::minmax_element(group,group+4);
        emit(group[0]);emit(group[3]);emit(*mm.second);emit(*mm.first);
        emit(*mm.second-*mm.first);emit(std::abs(group[0]-group[3]));
        check(pos==34);
    }
    return out;
}
}

PYBIND11_MODULE(_river,m) {
    py::class_<Forest>(m,"Forest",py::module_local())
        .def(py::init<int,const I&,const F&,const D&>())
        .def("read",&Forest::read,py::arg("features").noconvert())
        .def_property_readonly("bytes",&Forest::bytes);
    m.def("local",&local,py::arg("fields").noconvert(),py::arg("terms").noconvert(),
          py::arg("basis").noconvert());
}
