// Value of the best word-limited answer when each possible review is left out.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cmath>

namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;

void add(double* a,int cap,int c,double v){
    if(c>cap || v<=0)return;
    for(int left=cap;left>=c;left--)a[left]=std::max(a[left],v+a[left-c]);
}

double join(const double* x,const double* y,int cap){
    double best=0;
    for(int i=0;i<=cap;i++)best=std::max(best,x[i]+y[cap-i]);
    return best;
}

D profile(const I& words,const D& gains,int cap,int size,int method){
    if(words.ndim()!=2 || gains.ndim()!=2 || words.shape(0)!=gains.shape(0) ||
       words.shape(1)!=gains.shape(1) || cap<1 || cap>100000 || size<1 || size>words.shape(1)
       || size*(cap+1LL)>50000000LL || method<0 || method>2)
        throw std::invalid_argument("Check value dimensions");
    const int n=words.shape(0),p=words.shape(1),stride=cap+1;
    D out({n,size,2});
    auto a=out.mutable_unchecked<3>();
    std::vector<double> prefix,tail;
    std::vector<int> order;
    for(int q=0;q<n;q++){
        const int* c=words.data(q);
        const double* u=gains.data(q);
        for(int i=0;i<p;i++)
            if(c[i]<=0 || !std::isfinite(u[i]) || u[i]<0 || u[i]>1e30)
                throw std::invalid_argument("Invalid costs or utility");
        if(method==0){
            // Candidates that cannot be observed enter only once in the reverse sweep.
            prefix.assign(size*stride,0.);
            tail.assign(stride,0.);
            for(int i=1;i<size;i++){
                double *row=prefix.data()+i*stride;
                std::copy(row-stride,row,row);
                add(row,cap,c[i-1],u[i-1]);
            }
            for(int i=p-1;i>=0;i--){
                if(i<size){
                    const double* before=prefix.data()+i*stride;
                    a(q,i,0)=join(before,tail.data(),cap);
                    a(q,i,1)=c[i]>cap?-1.:join(before,tail.data(),cap-c[i]);
                }
                add(tail.data(),cap,c[i],u[i]);
            }
        }else if(method==1){
            order.resize(p);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int i,int j){return u[i]/c[i]>u[j]/c[j];});
            auto fraction=[&](int skip,int room){
                double sum=0;
                for(int j:order)if(j!=skip && c[j]<=cap){
                    sum+=u[j]*std::min(room,c[j])/c[j];
                    if(room<=c[j])break;
                    room-=c[j];
                }
                return sum;
            };
            for(int i=0;i<size;i++){
                a(q,i,0)=fraction(i,cap);
                a(q,i,1)=c[i]>cap?-1.:fraction(i,cap-c[i]);
            }
        }else{
            for(int i=0;i<size;i++){
                tail.assign(stride,0.);
                for(int j=0;j<p;j++)if(i!=j)add(tail.data(),cap,c[j],u[j]);
                a(q,i,0)=tail[cap];
                a(q,i,1)=c[i]>cap?-1.:tail[cap-c[i]];
            }
        }
    }
    return out;
}
}
PYBIND11_MODULE(_withhold,m){m.def("profile",&profile);}
