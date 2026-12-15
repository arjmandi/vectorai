// Evaluate a small dynamic suffix of a fixed ensemble without reloading constant features.
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include <cstdint>
namespace py=pybind11;
template<class T> using M=py::array_t<T,py::array::c_style|py::array::forcecast>;

M<double> evaluate(const M<float>& x, const M<uint8_t>& base,const M<double>& fixed,
                   const M<double>& value,const M<int>& variable,const M<float>& border,
                   const M<int>& bits,const M<int>& terms){
    if(x.ndim()!=3 || base.ndim()!=2 || fixed.ndim()!=1 || value.ndim()!=2 ||
       variable.ndim()!=2 || border.ndim()!=2 || bits.ndim()!=2 || terms.ndim()!=1 ||
       x.shape(0)<1 || x.shape(1)<1 || x.shape(2)<1)
        throw std::invalid_argument("Check scenario and partially evaluated tree matrices");
    const auto t=base.shape(1), n=x.shape(1), p=x.shape(2), d=variable.shape(1), w=value.shape(1);
    if(base.shape(0)!=n || fixed.shape(0)!=n || value.shape(0)!=t ||
       variable.shape(0)!=t || border.shape(0)!=t || bits.shape(0)!=t || terms.shape(0)!=t ||
       border.shape(1)!=d || bits.shape(1)!=d || w<1 || w>256 || (w&(w-1)) || d>8)
        throw std::invalid_argument("Inconsistent tree shapes");
    for(py::ssize_t a=0;a<t;++a){
        if(terms.data()[a]<1 || terms.data()[a]>d) throw std::invalid_argument("Check terms");
        for(int j=0;j<terms.data()[a];++j){
            int k=variable.data()[a*d+j];
            int b=bits.data()[a*d+j];
            if(k<0 || k>=p || b<1 || b>=w || (b&(b-1)))
                throw std::invalid_argument("Invalid feature or bit");
        }
    }
    for(py::ssize_t i=0;i<base.size();++i)
        if(base.data()[i]>=w) throw std::invalid_argument("Bad leaf index");
    auto out=M<double>({x.shape(0),n});
    for(py::ssize_t s=0;s<x.shape(0);++s){
        for(py::ssize_t i=0;i<n;++i){
            const auto* row=x.data()+(s*n+i)*p;
            double sum=fixed.data()[i];
            for(py::ssize_t a=0;a<t;++a){
                int leaf=base.data()[i*t+a];
                auto first=a*d;
                for(int j=0;j<terms.data()[a];++j){
                    auto l=first+j;
                    int k=variable.data()[l];
                    leaf|=(row[k]>border.data()[l])?bits.data()[l]:0;
                }
                sum+=value.data()[a*w+leaf];
            }
            out.mutable_data()[s*n+i]=sum;
        }
    }
    return out;
}

PYBIND11_MODULE(_conditional_tree,m){
    m.def("evaluate",&evaluate);
}
