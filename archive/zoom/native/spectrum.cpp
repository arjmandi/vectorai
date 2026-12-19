// Read selected spectral rows without changing reduction order with batch size.
// Build lexical nominations before touching any dense paragraph row.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using M = py::array_t<T, py::array::c_style>;
using F = M<float>;
using D = M<double>;
using I = M<int32_t>;

inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("Check sparse postings or spectral input");
}

template<class T>
D observe(const M<T>& bank, const I& which, const D& vectors) {
    check(bank.ndim()==2 && bank.shape(0)>0 && bank.shape(1)>0);
    check(which.ndim()==1 && which.size()>0 && which.size()<=100000);
    check(vectors.ndim()==2 && vectors.shape(1)==bank.shape(1));
    check(vectors.shape(0)>0 && vectors.shape(0)<=1024 && bank.shape(1)<=65536);
    int h=which.size(), n=vectors.shape(0), w=bank.shape(1);
    D result({n,h});
    for (int i=0;i<h;++i) {
        int idx=which.data()[i];
        check(idx>=0 && idx<bank.shape(0));
        auto row=bank.data()+size_t(idx)*w;
        for (int b=0;b<n;++b) {
            auto q=vectors.data()+size_t(b)*w;
            double s0=0.,s1=0.,s2=0.,s3=0.;
            int j=0;
            for (;j+4<=w;j+=4) {
                s0+=row[j]*q[j];
                s1+=row[j+1]*q[j+1];
                s2+=row[j+2]*q[j+2];
                s3+=row[j+3]*q[j+3];
            }
            double total=(s0+s1)+(s2+s3);
            for (;j<w;++j) total+=row[j]*q[j];
            check(std::isfinite(total));
            result.mutable_data()[b*h+i]=total;
        }
    }
    return result;
}

using Postings = std::tuple<I,I,F>;

struct Table {
    std::vector<int> ptr,docs;
    std::vector<float> value;
    Table(const Postings &input,int n) {
        auto &[a,b,c]=input;
        check(a.ndim()==1 && b.ndim()==1 && c.ndim()==1);
        check(b.size()==c.size() && a.size()>=1 && a.size()<=10000001);
        check(a.data()[0]==0 && a.data()[a.size()-1]==b.size());
        for (auto i=1;i<a.size();++i) check(a.data()[i]>=a.data()[i-1]);
        for (int i=0;i<b.size();++i)
            check(b.data()[i]>=0 && b.data()[i]<n && std::isfinite(c.data()[i]));
        ptr.assign(a.data(),a.data()+a.size());
        docs.assign(b.data(),b.data()+b.size());
        value.assign(c.data(),c.data()+c.size());
    }

    void add(int word,float w,float *out) const {
        check(word>=0 && size_t(word)+1<ptr.size() && std::isfinite(w));
        for (int p=ptr[word];p<ptr[word+1];++p) {
            int j=docs[p];
            out[j]=std::fma(w,value[p],out[j]);
        }
    }

    size_t bytes() const {
        return sizeof(int)*(ptr.size()+docs.size())+sizeof(float)*value.size();
    }
};

using Counts=std::vector<std::pair<int,int>>;

// Preserve first occurrence order and ignore vocabulary misses.
Counts count(const I& sequence) {
    check(sequence.ndim()==1 && sequence.size()<=65536);
    Counts v;
    std::unordered_map<int,int> idx;
    for (auto i=0;i<sequence.size();++i) {
        int t=sequence.data()[i];
        check(t>=-1);
        if(t<0)continue;
        auto [p,inserted]=idx.emplace(t,int(v.size()));
        if (inserted) v.emplace_back(t,1);
        else ++v[p->second].second;
    }
    return v;
}

struct Scale {
    double mean,inv;
    Scale(const float *x,int n) {
        double s0=0.,s1=0.,s2=0.,s3=0.;
        int i=0;
        for (;i+4<=n;i+=4) {
            s0+=x[i]; s1+=x[i+1]; s2+=x[i+2]; s3+=x[i+3];
        }
        for (;i<n;++i) s0+=x[i];
        mean=((s0+s1)+(s2+s3))/n;
        s0=s1=s2=s3=0.;
        i=0;
        for (;i+4<=n;i+=4) {
            double a=x[i]-mean,b=x[i+1]-mean,c=x[i+2]-mean,d=x[i+3]-mean;
            s0+=a*a; s1+=b*b; s2+=c*c; s3+=d*d;
        }
        for (;i<n;++i) {double d=x[i]-mean;s0+=d*d;}
        double v=((s0+s1)+(s2+s3))/n;
        check(std::isfinite(v) && std::isfinite(mean));
        inv=1./std::max(1.e-6,std::sqrt(v));
    }
    inline double operator()(float x) const {return (double(x)-mean)*inv;}
};

class Nominations {
    int m,a;
    double average;
    std::vector<int> lengths;
    std::vector<Table> table;
    static constexpr int k=128;
public:
    Nominations(const I& words, const std::vector<Postings>& input) {
        check(words.ndim()==1 && words.size()>=k && words.size()<=1000000);
        check(input.size()==7 || input.size()==8);
        m=words.size();
        a=input.size();
        lengths.assign(words.data(),words.data()+m);
        for (int b:lengths) check(b>=0);
        average=std::accumulate(lengths.begin(),lengths.end(),0.)/m;
        check(average>0.);
        table.reserve(a);
        for (const auto& t:input) table.emplace_back(t,m);
    }

    size_t bytes() const {
        size_t n=m*sizeof(int);
        for (const Table& t:table) n+=t.bytes();
        return n;
    }

    std::pair<I,F> rank(const I& words,const I& stems,const I& pairs,
                        const I& expansion,const F& weights,const F& question) const {
        check(question.ndim()==1 && question.size()==4);
        for (int i=0;i<4;++i) check(std::isfinite(question.data()[i]));
        check(expansion.ndim()==1 && weights.ndim()==1 && expansion.size()==weights.size());
        check(expansion.size()<=65536 && (a==8 || !weights.size()));
        std::vector<float> raw((a+1)*m,0.f);
        auto x=[&](int i){return raw.data()+i*m;};
        for (auto [w,h]:count(words)) table[0].add(w,h,x(0));
        for (auto [w,h]:count(stems)) {
            table[1].add(w,h,x(1));
            table[2].add(w,1.f+std::log(float(h)),x(2));
            for (int j=3;j<=5;++j)table[j].add(w,1.f,x(j));
        }
        for (auto [w,h]:count(pairs)) table[6].add(w,h,x(6));
        for (int j=0;j<expansion.size();++j)
            table[7].add(expansion.data()[j],weights.data()[j],x(7));

        std::vector<Scale> scale;
        scale.reserve(a+1);
        for (int b=0;b<a;++b)scale.emplace_back(x(b),m);
        auto focus=x(a);
        for (int i=0;i<m;++i) {
            double p=scale[0](x(0)[i])+scale[1](x(1)[i])+scale[2](x(2)[i])+
                     0.35*scale[6](x(6)[i]);
            double s=a==8 ? 1.5*scale[7](x(7)[i]) : 0.;
            focus[i]=float(4.*p/3.+s);
        }
        scale.emplace_back(focus,m);
        std::vector<int> ids(m);
        std::iota(ids.begin(),ids.end(),0);
        auto better=[&](int i,int j) {
            return focus[i]==focus[j] ? i<j : focus[i]>focus[j];
        };
        if (m>k)std::nth_element(ids.begin(),ids.begin()+k,ids.end(),better);
        std::sort(ids.begin(),ids.begin()+k,better);
        I selected(k);
        std::copy_n(ids.begin(),k,selected.mutable_data());
        F out({8+4*(a+1),int(k)});
        float *y=out.mutable_data();
        for (int i=0;i<k;++i) {
            int j=ids[i];
            y[i]=lengths[j];
            y[k+i]=lengths[j]/average;
            y[2*k+i]=double(j)/m;
            y[3*k+i]=m;
        }
        for (int b=0;b<=a;++b) {
            float *f=y+(4+4*b)*k;
            const float *row=x(b);
            float peak=-INFINITY;
            std::array<int,k> order{};
            for (int i=0;i<k;++i) {
                f[i]=row[ids[i]];
                f[k+i]=scale[b](f[i]);
                peak=std::max(peak,f[k+i]);
                order[i]=i;
            }
            std::sort(order.begin(),order.end(),[&](int i,int j){return f[i]>f[j];});
            int rank=0;
            for(int i=0;i<k;++i) {
                if (i && f[order[i]]!=f[order[i-1]])rank=i;
                f[3*k+order[i]]=float(rank);
                f[2*k+i]=f[k+i]-peak;
            }
        }
        for (int i=0;i<4;++i)
            std::fill_n(y+(8+4*a+i)*k,k,question.data()[i]);
        return {selected,out};
    }
};
}

PYBIND11_MODULE(_spectrum,m) {
    m.def("observe",&observe<float>,py::arg("bank").noconvert(),py::arg("which").noconvert(),
          py::arg("vectors").noconvert());
    m.def("observe",&observe<double>,py::arg("bank").noconvert(),py::arg("which").noconvert(),
          py::arg("vectors").noconvert());
    py::class_<Nominations>(m,"Nominations")
        .def(py::init<const I&,const std::vector<Postings>&>())
        .def_property_readonly("bytes",&Nominations::bytes)
        .def("rank",&Nominations::rank);
}
