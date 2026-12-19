// Ordered scores for a compact list of candidates. Returns one column per feature
// so tree inference receives contiguous observations without a second transpose.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
template<class T>using A=py::array_t<T,py::array::c_style | py::array::forcecast>;
using I=A<int>;
using F=A<float>;
using D=A<double>;

struct Dictionary{
    I ptr,terms;
    F value;
    int m;
    Dictionary(I a,I b,F c,int n):ptr(a),terms(b),value(c),m(n){
        if(ptr.ndim()!=1||terms.ndim()!=1||value.ndim()!=1||m<1||!ptr.size()||
           value.size()!=terms.size()||ptr.data()[0]!=0||ptr.data()[ptr.size()-1]!=value.size())
            throw std::invalid_argument("Check posting list dimensions");
        for(int i=1;i<ptr.size();++i) if(ptr.data()[i]<ptr.data()[i-1])throw std::invalid_argument("Corrupt postings");
        for(int i=0;i<terms.size();++i) if(terms.data()[i]<0||terms.data()[i]>=m)
            throw std::invalid_argument("Invalid document");
    }
    F apply(I index,I active,F weight) const {
        if(index.ndim()!=1||index.size()<2||active.ndim()!=1||weight.ndim()!=1||
           active.size()!=weight.size()||index.data()[0]!=0||index.data()[index.size()-1]!=weight.size())
            throw std::invalid_argument("Check postings requested");
        int n=index.size()-1;
        F out({n,m});
        std::fill_n(out.mutable_data(),out.size(),0.f);
        for(int i=0;i<n;++i){
            auto u=out.mutable_data()+i*m;
            int lo=index.data()[i],hi=index.data()[i+1];
            if(hi<lo||hi>active.size())throw std::invalid_argument("Invalid request spans");
            for(int j=lo;j<hi;++j){
                int w=active.data()[j];
                if(w<0||w>=ptr.size()-1)throw std::invalid_argument("Requested term out of bounds");
                auto a=ptr.data()+w;
                float z=weight.data()[j];
                for(int t=*a;t<a[1];++t)u[terms.data()[t]]=std::fma(z,value.data()[t],u[terms.data()[t]]);
            }
        }
        return out;
    }
};

struct Row{uint32_t k,i;};
struct Ranks{
    std::vector<Row> one,two;
    std::vector<int> rank;
    int m;
    Ranks(int m):one(m),two(m),rank(m),m(m){}
    void calculate(const float *x) {
        // Descending numeric order. Equal finite float values receive the same rank.
        int n=0,positive=0;
        for(int i=0;i<m;++i) {
            if(x[i]==0.f)continue;
            positive+=int(x[i]>0.f);
            uint32_t v;
            std::memcpy(&v,x+i,sizeof(v));
            one[n++]={v ^ ((v>>31)?0u:0x7fffffffu),uint32_t(i)};
        }
        if(n<m)std::fill(rank.begin(),rank.end(),positive);
        if(!n)return;
        Row* a=one.data();
        Row* b=two.data();
        if(n<240){
            std::sort(a,a+n,[](const Row& x,const Row& y){return x.k<y.k;});
        }else{
            for(int shift=0;shift<32;shift+=11) {
                unsigned int tab[2048]={};
                for(int j=0;j<n;++j)++tab[(a[j].k>>shift)&2047];
                int bit=shift==22?1024:2048;
                unsigned int p=0;
                for(int j=0;j<bit;++j){int c=tab[j];tab[j]=p;p+=c;}
                for(int j=0;j<n;++j)b[tab[(a[j].k>>shift)&2047]++]=a[j];
                std::swap(a,b);
            }
        }
        int r=0;
        for(int j=0;j<n;++j){
            if(j==0||a[j].k!=a[j-1].k)r=j+(j>=positive?m-n:0);
            rank[a[j].i]=r;
        }
    }
};

static F build(I ids,I lengths, F question, std::vector<F> scores, std::vector<F> normalized,
               std::vector<F> context, D decay){
    if(ids.ndim()!=2||!ids.size()||lengths.ndim()!=1||lengths.size()<ids.shape(1)||
       question.ndim()!=2||question.shape(0)!=ids.shape(0)||question.shape(1)!=4||
       scores.empty()||scores.size()!=normalized.size()||decay.ndim()!=1)
        throw std::invalid_argument("Missing score inputs");
    int n=ids.shape(0),m=lengths.size(),k=ids.shape(1),a=scores.size(),d=context.size(),g=decay.size();
    if(a>1000||d>10||g>20||m>10000000||size_t(n)*size_t(k)>100000000)
        throw std::invalid_argument("Oversized compact rank table");
    auto check=[&](const std::vector<F>& arr){
        for(const auto& z:arr) if(z.ndim()!=2||z.shape(0)!=n||z.shape(1)!=m)
            throw std::invalid_argument("Incompatible score shapes");
    };
    check(scores);check(normalized);check(context);
    Ranks chain(m);
    std::vector<float> prev(m),next(m);
    double avg=0;
    for(int i=0;i<m;++i)avg+=lengths.data()[i];
    avg/=m;
    const int size=n*k;
    F out({8+4*a+3*d*g,size});
    for(int q=0;q<n;++q){
        auto idx=ids.data()+q*k;
        auto y=out.mutable_data()+q*k;
        for(int j=0;j<k;++j){
            int pos=idx[j];
            if(pos<0||pos>=m)throw std::invalid_argument("Candidate rank out of range");
            y[j]=lengths.data()[pos];y[size+j]=y[j]/avg;
            y[2*size+j]=pos/double(m);y[3*size+j]=m;
        }
        int f=4;
        for(int z=0;z<a;++z){
            auto raw=scores[z].data()+q*m;
            auto scaled=normalized[z].data()+q*m;
            chain.calculate(raw);
            float peak=*std::max_element(scaled,scaled+m);
            auto v=y+f*size;
            for(int j=0;j<k;++j){
                int i=idx[j];
                v[j]=raw[i];v[size+j]=scaled[i];v[2*size+j]=scaled[i]-peak;v[3*size+j]=chain.rank[i];
            }
            f+=4;
        }
        for(const auto& z:context) {
            auto x=z.data()+q*m;
            for(int b=0;b<g;++b){
                double p=0,r=0,h=decay.data()[b];
                for(int j=0;j<m;++j){
                    int w=m-j-1;
                    prev[j]=static_cast<float>(p);next[w]=static_cast<float>(r);
                    p=(1.-h)*x[j]+h*p;
                    r=(1.-h)*x[w]+h*r;
                }
                auto v=y+f*size;
                for(int j=0;j<k;++j){
                    int i=idx[j];
                    v[j]=prev[i];v[size+j]=next[i];v[2*size+j]=prev[i]+next[i];
                }
                f+=3;
            }
        }
        for(int b=0;b<4;++b)std::fill_n(y+(f+b)*size,k,question.data()[q*4+b]);
    }
    return out;
}
static I ranks(F x){
    if(x.ndim()!=2||!x.size())throw std::invalid_argument("Check raw score matrix");
    int n=x.shape(0),m=x.shape(1);
    I out({n,m});
    Ranks r(m);
    for(int i=0;i<n;++i){
        r.calculate(x.data()+i*m);
        std::copy(r.rank.begin(),r.rank.end(),out.mutable_data()+i*m);
    }
    return out;
}
PYBIND11_MODULE(_quick_book,m){
    py::class_<Dictionary>(m,"Dictionary")
        .def(py::init<I,I,F,int>()).def("apply",&Dictionary::apply);
    m.def("build",&build);m.def("ranks",&ranks);
}
