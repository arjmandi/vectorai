// Word-level gains and all neighboring second differences of the optimal ordered match.
#include <pybind11/numpy.h>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using B=py::array_t<bool,py::array::c_style|py::array::forcecast>;
using Row=std::vector<int>;
void forward(int* a,const int* x,int start,int stop,const int* y,int m) {
    for(int k=start;k<stop;k++){
        int corner=0;
        for(int j=1;j<=m;++j){
            int old=a[j];
            a[j]=x[k]==y[j-1]?corner+1:std::max(old,a[j-1]);
            corner=old;
        }
    }
}
void backward(int* a,const int* x,int start,int stop,const int* y,int m){
    for(int k=stop-1;k>=start;--k){
        int corner=0;
        for(int j=m-1;j>=0;--j){
            int old=a[j];
            a[j]=x[k]==y[j]?corner+1:std::max(old,a[j+1]);
            corner=old;
        }
    }
}
py::tuple margins(const I &terms,const I &ptr,const I& target,const B& visible){
    if(terms.ndim()!=1 || ptr.ndim()!=1 || target.ndim()!=1 || visible.ndim()!=2 ||
       !visible.size() || visible.shape(1)+1!=ptr.size() || ptr.data()[0]!=0 ||
       terms.size()>10000000 || target.size()>100000 || visible.size()>30000000 ||
       (visible.shape(1)+1LL)*(target.size()+1LL)>50000000LL)
        throw std::invalid_argument("Check sizes of terms, addresses and observations");
    const int *p=ptr.data(),*x=terms.data(),*y=target.data();
    int n=visible.shape(1),draws=visible.shape(0),m=target.size(),width=m+1;
    for(int i=0;i<n;++i)if(p[i]>p[i+1])throw std::invalid_argument("Nonmonotone pointer");
    if(p[n]!=terms.size())throw std::invalid_argument("Misplaced word boundary");
    I output({draws,n,4}),base(draws);
    Row prefix((n+1)*width),excl(width),incl(width),temp(width);
    for(int s=0;s<draws;++s){
        const bool* used=visible.data(s);
        for(int i=0;i<n;++i){
            int* r=prefix.data()+i*width;
            std::copy(r,r+width,r+width);
            if(used[i])forward(r+width,x,p[i],p[i+1],y,m);
        }
        int value=prefix[n*width+m];
        base.mutable_data()[s]=value;
        std::fill(excl.begin(),excl.end(),0);
        std::fill(incl.begin(),incl.end(),0);
        for(int i=n-1;i>=0;--i){
            const int* left=prefix.data()+i*width;
            const int* plus=left+width;
            if(!used[i]){
                std::copy(left,left+width,temp.begin());
                forward(temp.data(),x,p[i],p[i+1],y,m);
                plus=temp.data();
            }
            int a=0,b=0,c=0,d=0;
            for(int j=0;j<=m;++j){
                a=std::max(a,left[j]+excl[j]);
                b=std::max(b,plus[j]+excl[j]);
                c=std::max(c,left[j]+incl[j]);
                d=std::max(d,plus[j]+incl[j]);
            }
            bool next=i+1<n && used[i+1];
            int lo=next?c:a,hi=next?d:b;
            if((used[i]?hi:lo)!=value || hi<lo || hi-lo>p[i+1]-p[i])
                throw std::runtime_error("Optimal alignment inconsistency");
            int *o=output.mutable_data(s,i);
            o[0]=hi-lo;
            o[1]=hi>lo;
            o[2]=d>std::max(b,c);
            o[3]=d-c-b+a;
            if(next)excl.swap(incl);
            std::copy(excl.begin(),excl.end(),incl.begin());
            backward(incl.data(),x,p[i],p[i+1],y,m);
        }
    }
    return py::make_tuple(output,base);
}
}
PYBIND11_MODULE(_word_change,m){m.def("margins",&margins);}
