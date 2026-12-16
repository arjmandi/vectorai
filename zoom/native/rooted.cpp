// Joint lexical patterns of the question and its first three proposed paragraphs.
// The document vocabulary is immutable. No label, feedback bit or other request
// enters the word statistics for a prediction.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using M=py::array_t<T,py::array::c_style>;
using F=M<float>;
using I=M<int32_t>;
constexpr int stride=10;
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("Check ROOTED lexical arrays");
}

void collect(float* x, float idf, float cap, int tf) {
    x[0] += 1;
    x[1] += idf;
    x[2] = std::max(x[2], idf);
    x[3] = std::max(x[3], 12.f-idf);
    x[4] += cap;
    x[5] += cap*idf;
    x[6] = std::max(x[6], cap*idf);
    x[7] = std::max(x[7], cap*(12.f-idf));
    x[8] += tf;
    x[9] = std::max(x[9], cap*tf);
}

// Layout: one bank for terms in the question, three banks for its first
// paragraphs split by question visibility, then one pair of banks for
// terms present in every document of each nonempty hypothetical subset.
constexpr int banks=1+6+2*7;
F overlap(const I& ids, const I& ptr, const I& tokens, const I& count,
          const F& feat, int docs) {
    check(ids.ndim()==2 && ids.shape(0)>0 && ids.shape(0)<=4096 &&
          ids.shape(1)>=4 && ids.shape(1)<=512 && docs>=4 && docs<=1000000);
    int q=ids.shape(0), n=ids.shape(1);
    check(ptr.ndim()==1 && ptr.shape(0)==docs+q+1 && ptr.data()[0]==0 &&
          tokens.ndim()==1 && count.ndim()==1 && count.size()==tokens.size() &&
          tokens.size()==ptr.data()[docs+q] && feat.ndim()==2 && feat.shape(1)==2);
    const int *p=ptr.data(), *d=tokens.data(), *c=count.data();
    for (int j=0;j<docs+q;j++) check(p[j]<=p[j+1]);
    for (py::ssize_t j=0;j<tokens.size();j++)
        check(d[j]>=0 && d[j]<feat.shape(0) && c[j]>0);
    for(py::ssize_t j=0;j<feat.shape(0);j++)
        check(feat.data()[2*j]>=0 && feat.data()[2*j]<=12 &&
              feat.data()[2*j+1]>=0 && feat.data()[2*j+1]<=1);
    for (py::ssize_t j=0;j<ids.size();j++) check(ids.data()[j]>=0 && ids.data()[j]<docs);
    std::vector<uint8_t> mark(feat.shape(0),0);
    F out({q,n-3,banks,stride});
    std::fill_n(out.mutable_data(),out.size(),0.f);
    for (int row=0;row<q;row++) {
        const int* which=ids.data()+row*n;
        const int group[4]={which[0],which[1],which[2],docs+row};
        for(int i=0;i<4;i++) {
            int k=group[i];
            for(int j=p[k];j<p[k+1];j++) mark[d[j]]|=1<<i;
        }
        for (int i=3;i<n;i++) {
            int k=which[i];
            auto head=out.mutable_data()+((row*(n-3)+i-3)*banks)*stride;
            for (int j=p[k];j<p[k+1];j++) {
                int word=d[j], bits=mark[word];
                if (!bits) continue;
                float idf=feat.data()[2*word], cap=feat.data()[2*word+1];
                int seen=bits>>3, m=bits&7;
                if (seen) collect(head,idf,cap,c[j]);
                for (int r=0;r<3;r++) {
                    if (m&(1<<r))
                        collect(head+(1+2*r+seen)*stride,idf,cap,c[j]);
                }
                for (int s=m;s;s=(s-1)&m)
                    collect(head+(7+2*(s-1)+seen)*stride,idf,cap,c[j]);
            }
        }
        for (int k:group)
            for(int j=p[k];j<p[k+1];j++) mark[d[j]]=0;
    }
    return out;
}
}

PYBIND11_MODULE(_rooted, m) {
    m.def("overlap",&overlap,py::arg("ids").noconvert(),py::arg("ptr").noconvert(),
          py::arg("tokens").noconvert(),py::arg("count").noconvert(),
          py::arg("feat").noconvert(),py::arg("docs"));
}
