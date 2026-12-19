// Form only the requested directed pair features, preserving the original
// float32 thresholds, double dot products and word-index order of the reference.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
template<class T>using A=py::array_t<T,py::array::c_style | py::array::forcecast>;
using I=A<int>;
using F=A<float>;
using B=A<unsigned char>;

struct Kernel {
    I offsets, terms, words;
    F bank,dense;

    Kernel(I offsets,I terms,I words,F bank,F dense):
        offsets(offsets),terms(terms),words(words),bank(bank),dense(dense) {
        if(offsets.ndim()!=1||terms.ndim()!=1||words.ndim()!=1||!words.size()||
           bank.ndim()!=2||bank.shape(1)!=6||dense.ndim()!=2||!dense.shape(1)||
           words.size()!=dense.shape(0)||offsets.size()!=1+words.size()||
           offsets.data()[0]!=0||offsets.data()[words.size()]!=terms.size())
           throw std::invalid_argument("Check document shapes");
        for(int i=0;i<words.size();++i) {
            if(words.data()[i]<=0||offsets.data()[i]>offsets.data()[i+1])throw std::invalid_argument("Bad word index");
        }
        for(int i=0;i<terms.size();++i) if(terms.data()[i]<0||terms.data()[i]>=bank.shape(0))
            throw std::invalid_argument("Bad term");
    }

    F edges(I owner,I root,I dest,I ids,F x,F query,F topic,B mask,F weights,F adjusted,B named) const {
        int n=owner.size();
        if(owner.ndim()!=1||root.ndim()!=1||dest.ndim()!=1||root.size()!=n||dest.size()!=n||
           ids.ndim()!=2||x.ndim()!=3||query.ndim()!=2||topic.ndim()!=3||mask.ndim()!=3||
           weights.ndim()!=3||adjusted.ndim()!=3||named.ndim()!=2)
           throw std::invalid_argument("Bad input dimensions");
        int b=ids.shape(0),m=ids.shape(1),h=x.shape(2),k=mask.shape(2),v=dense.shape(1);
        if(h!=73||x.shape(0)!=b||x.shape(1)!=m||query.shape(0)!=b||query.shape(1)!=m||
           topic.shape(0)!=b||topic.shape(1)!=m||topic.shape(2)!=2||mask.shape(0)!=b||
           mask.shape(1)!=m||k!=32||weights.shape(0)!=b||weights.shape(1)!=2||weights.shape(2)!=k||
           adjusted.shape(0)!=b||adjusted.shape(1)!=2||adjusted.shape(2)!=k||
           named.shape(0)!=b||named.shape(1)!=bank.shape(0))
            throw std::invalid_argument("Bad request bank");
        F out({n,152});
        const int* ptr=offsets.data();
        const int* term=terms.data();
        for(int z=0;z<n;++z) {
            int q=owner.data()[z],i=root.data()[z],j=dest.data()[z];
            if(q<0||q>=b||i<0||j<0||i>=m||j>=m)throw std::invalid_argument("Invalid pair");
            int u=q*m+i,w=q*m+j;
            int p=ids.data()[u],r=ids.data()[w];
            if(p<0||p>=words.size()||r<0||r>=words.size())throw std::invalid_argument("Address outside book");
            float *a=out.mutable_data()+z*152;
            auto first=x.data()+u*h, last=x.data()+w*h;
            std::copy_n(last,h,a);
            std::copy_n(first,37,a+h);
            a+=h+37;

            double dot=0.;
            auto s=dense.data()+p*v,t=dense.data()+r*v;
            for(int l=0;l<v;++l)dot+=double(s[l])*double(t[l]);
            float d=static_cast<float>(dot);
            *a++=d;
            *a++=std::abs(p-r);
            *a++=(p>r)-(p<r);
            *a++=d-query.data()[w];
            *a++=d-query.data()[u];
            *a++=double(words.data()[p])/words.data()[r];
            *a++=first[0]-last[0];
            *a++=first[0]+last[0];

            auto ta=mask.data()+u*k,tb=mask.data()+w*k;
            double sum[4]={};
            int running=0,pos=0;
            const auto one=weights.data()+q*2*k,two=adjusted.data()+q*2*k;
            for(int l=0;l<k;++l) {
                if(ta[l]&&tb[l]) {
                    ++running;
                    sum[0]+=one[l];sum[1]+=one[l+k];
                    sum[2]+=two[l];sum[3]+=two[l+k];
                }
                if(l==0||l==2||l==7||l==31)a[10+pos++]=running;
            }
            for(int l=0;l<2;++l) {
                float share=sum[l],base=topic.data()[2*u+l],child=topic.data()[2*w+l];
                *a++=share;
                *a++=share/(base+.01f);
                *a++=share/(child+.01f);
                *a++=sum[2+l];
                *a++=base+child-2.f*share;
            }
            a+=4;
            int l=ptr[p],end=ptr[p+1],b0=ptr[r],er=ptr[r+1];
            double rootlen=1+end-l,childlen=1+er-b0,denom=std::sqrt(rootlen*childlen);
            float feat[10]={};
            auto flags=named.data()+q*named.shape(1);
            while(l<end&&b0<er){
                if(term[l]<term[b0]){++l; continue;}
                if(term[l]>term[b0]){++b0; continue;}
                int wd=term[l];
                auto row=bank.data()+6*wd;
                for(int z0=0;z0<6;++z0)feat[z0]+=row[z0];
                if(flags[wd]){
                    feat[6]+=1.f;
                    feat[7]+=row[1];
                }else{
                    feat[8]+=row[2];
                    feat[9]+=row[1];
                }
                ++l;++b0;
            }
            for(int l0=0;l0<10;++l0) {
                *a++=feat[l0];
                if(l0<3||l0==6||l0==9){
                    *a++=feat[l0]/denom;
                    *a++=feat[l0]/childlen;
                }
            }
        }
        return out;
    }
};
PYBIND11_MODULE(_origin_edges,m) {
    py::class_<Kernel>(m,"Kernel")
        .def(py::init<I,I,I,F,F>())
        .def("edges",&Kernel::edges);
}
