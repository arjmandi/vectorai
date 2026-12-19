// WordPiece alignments within a paid lexical proposal. The corpus contributes
// document frequencies only. No labels or question vectors enter this part.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template<class T> using Row = py::array_t<T, py::array::c_style>;
using F = Row<float>;
using I = Row<int32_t>;
using W = Row<uint16_t>;
constexpr int V = 30522, Q = 32, WIDTH = 28;
static void check(bool b) {
    if (!b) throw std::invalid_argument("Check token and document layout");
}

class Lex {
    std::vector<uint16_t> token;
    std::vector<int> ptr;
    std::vector<float> idf;
public:
    Lex(W x, I p, W skip) : idf(V) {
        check(x.ndim()==1 && p.ndim()==1 && p.size()>=2 && p.size()<=65536 &&
              skip.ndim()==1 && *p.data()==0 && p.data()[p.size()-1]==x.size());
        token.assign(x.data(), x.data()+x.size());
        ptr.assign(p.data(), p.data()+p.size());
        std::vector<int> stamp(V, -1);
        for (int i=0; i+1<int(ptr.size()); ++i) {
            const int a=ptr[i], b=ptr[i+1];
            check(a>=0 && b>=0 && b<=int(token.size()) && b-a>=3 && b-a<=300);
            check(token[a]==101 && token[a+1]==2 && token[b-1]==102);
            for (int j=a+2; j<b-1; ++j) {
                int k=token[j];
                check(k<V);
                if (stamp[k]!=i) { ++idf[k]; stamp[k]=i; }
            }
        }
        for (auto &v : idf) v=std::log((float(ptr.size()))/(v+.5f));
        for (int i=0; i<skip.size(); ++i) {
            check(skip.data()[i]<V);
            idf[skip.data()[i]] = 0;
        }
    }

    std::size_t bytes() const {
        return sizeof(uint16_t)*token.size()+sizeof(int)*ptr.size()+sizeof(float)*idf.size();
    }

    F read(W q, I keys) const {
        check(q.ndim()==1 && q.size()==Q && q.data()[0]==101 && q.data()[1]==1);
        check(keys.ndim()==1 && keys.size()>=1 && keys.size()<=65535);
        int n=int(keys.size()), end=Q-1;
        while (end>1 && q.data()[end]==103) --end;
        check(end>=2 && q.data()[end]==102);
        std::array<int,Q> words{};
        std::array<float,Q> rarity{};
        int count=0;
        float all=0.f;
        for (int j=2; j<end; ++j) {
            int k=q.data()[j];
            check(k<V);
            if (!idf[k]) continue;
            words[count]=k;
            rarity[count++]=idf[k];
            all+=idf[k];
        }
        F out({n, WIDTH});
        auto base=out.mutable_data();
        for (int i=0; i<n; ++i) {
            int id=keys.data()[i];
            check(id>=0 && id<int(ptr.size())-1);
            const int a=ptr[id]+2, b=ptr[id+1]-1;
            std::array<int,Q> freq{}, last{}, order{}, match{};
            std::array<double,Q> weighted{}, run{};
            last.fill(-1000);
            float best=0, total=0, adjacent=0, near=0, early=0, late=0, rare=0;
            int first=b, final=a, high=0, sequence=0, gap=301, positions=0;
            double chain=0, contiguous=0;
            for (int j=a; j<b; ++j) {
                int k=token[j];
                bool found=false;
                for (int d=count-1; d>=0; --d) {
                    if (words[d]!=k) {
                        match[d+1]=0;
                        run[d+1]=0.;
                        continue;
                    }
                    ++freq[d];
                    if (d>0) {
                        int diff=j-last[d-1];
                        adjacent+=diff==1;
                        near+=diff<=6;
                        gap=std::min(gap,diff);
                    }
                    last[d]=j;
                    first=std::min(first,j);
                    final=std::max(final,j);
                    found=true;
                    match[d+1]=1+match[d];
                    run[d+1]=rarity[d]+run[d];
                    high=std::max(high,match[d+1]);
                    contiguous=std::max(contiguous,run[d+1]);
                    order[d+1]=std::max(order[d+1],order[d]+1);
                    weighted[d+1]=std::max(weighted[d+1],weighted[d]+rarity[d]);
                }
                if (!found) continue;
                ++positions;
                for (int d=1; d<=count; ++d) {
                    order[d]=std::max(order[d],order[d-1]);
                    weighted[d]=std::max(weighted[d],weighted[d-1]);
                }
            }
            sequence=order[count];
            chain=weighted[count];
            float hits=0, pair=0, total_tf=0, missing=0, balance=0;
            int peak=0;
            for (int d=0; d<count; ++d) {
                if (!freq[d]) {
                    missing=std::max(missing,rarity[d]);
                    continue;
                }
                hits+=1;
                best=std::max(best,rarity[d]);
                total+=rarity[d];
                if (d*2<count) early+=rarity[d];
                else late+=rarity[d];
                rare+=rarity[d]>=3.0f;
                peak=std::max(peak,freq[d]);
                total_tf+=rarity[d]*std::log1p(float(freq[d]));
                if (d && freq[d-1]) pair+=rarity[d]+rarity[d-1];
                balance+=rarity[d]*(2.f*d+1.f-count)/std::max(1,count);
            }
            float parts[WIDTH]={
                float(count),all,float(b-a),best,total,hits,rare,
                total/std::max(.01f,all),hits/std::max(1,count),early,late,
                std::min(early,late),balance,total_tf,missing,pair,
                float(peak),float(positions),positions/float(std::max(1,b-a)),
                hits?float(first-a):-1.f,hits?float(final-first):-1.f,
                float(high),float(sequence),float(chain),float(contiguous),
                adjacent,near,float(gap)
            };
            std::copy(parts,parts+WIDTH,base+i*WIDTH);
        }
        return out;
    }
};

PYBIND11_MODULE(_rapid,m) {
    py::class_<Lex>(m,"Lex")
        .def(py::init<W,I,W>(),py::arg("words").noconvert(),py::arg("ptr").noconvert(),
             py::arg("skip").noconvert())
        .def("read",&Lex::read,py::arg("tokens").noconvert(),py::arg("keys").noconvert())
        .def("bytes",&Lex::bytes);
}
