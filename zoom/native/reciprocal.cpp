// Word statistics for links between two passages conditioned on the current question.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using M=py::array_t<T,py::array::c_style>;
using F=M<float>;
using I=M<int32_t>;
constexpr int width=12;
constexpr int pair_width=2*width+10;
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("Check reciprocal word arrays");
}
struct Word {
    float df, idf, cap;
    int word;
};
void add(float *x, const Word& t, int f) {
    x[0] += 1;
    x[1] += t.idf;
    x[2] = std::max(x[2],t.idf);
    x[3] = std::max(x[3],t.df);
    x[4] += t.cap;
    x[5] = std::max(x[5],t.idf*t.cap);
    x[6] = std::max(x[6],t.df*t.cap);
    x[7] += t.idf*f;
    x[8] = std::max(x[8],float(f));
    x[9] += f;
    x[10] += (t.cap>=.5f);
    x[11] = std::max(x[11],t.idf*f);
}
class Index {
    int docs,chunks;
    std::vector<int> ptr, token, count;
    std::vector<uint64_t> presence;
    std::vector<Word> stats;
    int joint(int i,int j) const {
        const auto* u=presence.data()+size_t(i)*chunks;
        const auto* v=presence.data()+size_t(j)*chunks;
        int n=0;
        for(int k=0;k<chunks;k++) n+=__builtin_popcountll(u[k]&v[k]);
        return n;
    }
    std::vector<int> row(int i) const {
        check(i>=0 && i+1<int(ptr.size()));
        std::vector<int> mark(stats.size(),0);
        for(int k=ptr[i];k<ptr[i+1];k++) mark[token[k]]=count[k];
        return mark;
    }
public:
    Index(const I& offset,const I& ids,const I& freq,const F& upper,int n) {
        check(n>=2 && n<=100000 && offset.ndim()==1 && offset.size()>n+1 &&
              offset.size()<=1000000 && offset.data()[0]==0 && ids.ndim()==1 &&
              ids.size()<=100000000 && offset.data()[offset.size()-1]==ids.size() &&
              freq.ndim()==1 && freq.size()==ids.size() && upper.ndim()==1 &&
              upper.size()<=1000000);
        docs=n;
        chunks=(docs+63)/64;
        check(size_t(chunks)*upper.size()<=50000000);
        ptr.assign(offset.data(),offset.data()+offset.size());
        token.assign(ids.data(),ids.data()+ids.size());
        count.assign(freq.data(),freq.data()+freq.size());
        presence.assign(size_t(chunks)*upper.size(),0);
        std::vector<int> last(upper.size(),-1), df(upper.size(),0);
        for (int i=0;i+1<int(ptr.size());i++) {
            check(ptr[i]<=ptr[i+1] && ptr[i+1]<=int(ids.size()));
            for(int j=ptr[i];j<ptr[i+1];j++) {
                int w=token[j];
                check(w>=0 && w<upper.size() && count[j]>0 && count[j]<=1000000 && last[w]!=i);
                last[w]=i;
                if(i<docs) {
                    df[w]++;
                    presence[size_t(w)*chunks+i/64]|=uint64_t(1)<<(i%64);
                }
            }
        }
        for(int i=0;i<upper.size();i++) {
            float cap=upper.data()[i];
            check(df[i]>0 && cap>=0 && cap<=1);
            stats.push_back({float(df[i]),float(std::log((docs+1.)/(df[i]+1.))),cap,i});
        }
    }
    F nodes(int question, const I& which) const {
        check(question>=0 && question<int(ptr.size())-1-docs && which.ndim()==1 && which.size()<=docs);
        auto q=row(docs+question);
        int n=which.size();
        F result({n,width+3});
        std::fill_n(result.mutable_data(),result.size(),0.f);
        for (int i=0;i<n;i++) {
            int k=which.data()[i];check(k>=0 && k<docs);
            float* x=result.mutable_data()+i*(width+3);
            for (int j=ptr[k];j<ptr[k+1];j++) {
                const auto& t=stats[token[j]];
                x[width]+=1;
                x[width+1]+=t.cap;
                x[width+2]+=t.idf;
                if(q[t.word]) add(x,t,count[j]);
            }
        }
        return result;
    }
    F pairs(int question,const I& a,const I& b) const {
        check(question>=0 && question<int(ptr.size())-1-docs && a.ndim()==1 &&
              b.ndim()==1 && a.size()==b.size() && a.size()<=5000000);
        const auto q=row(docs+question);
        int n=a.size();
        F result({n,pair_width});
        std::fill_n(result.mutable_data(),result.size(),0.f);
        std::vector<int> mark(stats.size(),0), shared;
        int prev=-1;
        for(int k=0;k<n;k++) {
            int left=a.data()[k],right=b.data()[k];
            check(left>=0 && left<docs && right>=0 && right<docs && left!=right);
            if(left!=prev) {
                if(prev>=0) for(int j=ptr[prev];j<ptr[prev+1];j++) mark[token[j]]=0;
                for(int j=ptr[left];j<ptr[left+1];j++) mark[token[j]]=count[j];
                prev=left;
            }
            shared.clear();
            float* base=result.mutable_data()+size_t(k)*pair_width;
            auto* x=base+2*width;
            x[0]=std::abs(left-right);
            for(int j=ptr[right];j<ptr[right+1];j++) {
                int w=token[j];
                if(!mark[w]) continue;
                auto& t=stats[w];
                add(base+(q[w]>0)*width,t,std::min(mark[w],count[j]));
                for(int h:shared) {
                    auto& s=stats[h];
                    int c=joint(w,h);
                    check(c>=2);
                    float u=1.f/c, l=std::max(t.df,s.df), g=std::max(t.df*t.cap,s.df*s.cap);
                    int seen=(q[w]>0)+(q[h]>0);
                    x[1] += 1;
                    x[2] = std::max(x[2],u);
                    x[3+seen] = std::max(x[3+seen],u);
                    x[6] = std::max(x[6],u*l);
                    x[7] = std::max(x[7],u*g);
                    x[8] = std::max(x[8],u*std::min(t.df,s.df));
                    x[9] = std::max(x[9],u*t.df*s.df/docs);
                }
                shared.push_back(w);
            }
        }
        return result;
    }
};
}
PYBIND11_MODULE(_reciprocal,m) {
    py::class_<Index>(m,"Index",py::module_local())
        .def(py::init<const I&,const I&,const I&,const F&,int>(),
            py::arg("ptr").noconvert(),py::arg("ids").noconvert(),
            py::arg("count").noconvert(),py::arg("cap").noconvert(),py::arg("n"))
        .def("nodes",&Index::nodes,py::arg("question"),py::arg("ids").noconvert())
        .def("pairs",&Index::pairs,py::arg("question"),py::arg("source").noconvert(),py::arg("target").noconvert());
}
