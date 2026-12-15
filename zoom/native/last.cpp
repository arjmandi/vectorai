// Read signed context coefficients directly, without materializing a passage vector.
// All indices are checked before use. A bit group is either one nibble or one byte.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using Array = py::array_t<T,py::array::c_style>;
using F = Array<float>;
using B = Array<uint8_t>;
using D = Array<double>;
using I = Array<int32_t>;
constexpr int R=32, C=96;

void require(bool ok) {
    if (!ok) throw std::invalid_argument("Check record, slice and query dimensions");
}

template<class T>
I best(Array<T> values, int n) {
    require(values.ndim()==1 && values.size()>=n && values.size()<=65535 && n>=1);
    auto a=values.data();
    int g=values.size();
    I order(g);
    auto ids=order.mutable_data();
    for(int i=0;i<g;++i) {
        require(std::isfinite(a[i]));
        ids[i]=i;
    }
    auto cmp = [a](int u,int v) { return a[u]==a[v] ? u<v : a[u]>a[v]; };
    if(n<g) std::nth_element(ids,ids+n,ids+g,cmp);
    std::sort(ids,ids+n,cmp);
    if(n==g) return order;
    I out(n);
    std::copy_n(ids,n,out.mutable_data());
    return out;
}

void bounds(I ids, int g) {
    require(ids.ndim()==1 && ids.size()>0 && ids.size()<=65535);
    for(int j=0;j<ids.size();++j) require(ids.data()[j]>=0 && ids.data()[j]<g);
}

py::tuple gather(F full,I end,I which) {
    require(full.ndim()==2 && full.shape(1)==C && full.shape(0)<=20000000 &&
            end.ndim()==1 && end.size()>=2 && end.size()<=65536);
    int g=end.size()-1;
    bounds(which,g);
    auto a=which.data();
    auto p=end.data();
    int n=which.size();
    I ptr(n+1); auto s=ptr.mutable_data();
    s[0]=0;
    for(int k=0;k<n;++k) {
        int j=a[k];
        require(p[j]>=0 && p[j+1]>p[j] && p[j+1]<=full.shape(0) && p[j+1]-p[j]<=300);
        s[k+1]=s[k]+(p[j+1]-p[j]);
    }
    require(s[n]<=8388608);
    F x({s[n],C});
    for(int k=0;k<n;++k)
        std::copy_n(full.data()+static_cast<size_t>(p[a[k]])*C,(s[k+1]-s[k])*C,
                    x.mutable_data()+static_cast<size_t>(s[k])*C);
    return py::make_tuple(x,ptr);
}

struct Signs {
    int groups,types,width;
    std::vector<int> end,slot;
    std::vector<uint8_t> code;
    std::vector<float> amplitude,shift;

    Signs(I ptr,I slots,int vocab,B packed,F magnitudes,F offsets) {
        require(ptr.ndim()==1 && ptr.size()>1 && ptr.size()<=65536 &&
                slots.ndim()==1 && slots.size()>0 && slots.size()<=8388608 &&
                packed.ndim()==2 && packed.shape(0)==slots.size() &&
                packed.shape(1)>0 && packed.shape(1)<=12 &&
                magnitudes.ndim()==1 && magnitudes.size()==slots.size() &&
                offsets.ndim()==1 && offsets.size()==slots.size() &&
                vocab>0 && vocab<=65535);
        types=vocab;
        groups=ptr.size()-1;
        width=packed.shape(1);
        end.assign(ptr.data(),ptr.data()+ptr.size());
        require(end.front()==0 && end.back()==slots.size());
        for(int i=0;i<groups;++i) require(end[i]<=end[i+1]);
        slot.assign(slots.data(),slots.data()+slots.size());
        for(int i:slot) require(i>=0 && i<types);
        code.assign(packed.data(),packed.data()+packed.size());
        amplitude.assign(magnitudes.data(),magnitudes.data()+magnitudes.size());
        shift.assign(offsets.data(),offsets.data()+offsets.size());
        for(float x:amplitude) require(std::isfinite(x) && x>=0 && x<=256);
        for(float x:shift) require(std::isfinite(x) && std::abs(x)<=128);
    }
    size_t size() const {
        return sizeof(int)*(end.size()+slot.size())+code.size()+
               sizeof(float)*(amplitude.size()+shift.size());
    }

    F lookup(F projection,int bits) const {
        require((bits==4 || bits==8) && projection.ndim()==2 &&
                projection.shape(0)==width*8 && projection.shape(1)==R);
        int blocks=width*8/bits, rows=1<<bits;
        F table({blocks,rows,R});
        for(int i=0;i<blocks;++i) {
            auto a=projection.data()+i*bits*R;
            auto p=table.mutable_data()+i*rows*R;
            for(int j=0;j<R;++j) p[j]=0;
            // Each stage appends an opposite face to the existing cube.
            for(int k=0;k<bits;++k) {
                for(int l=0;l<(1<<k);++l) {
                    auto x=p+l*R;
                    auto y=x+(1<<k)*R;
                    for(int j=0;j<R;++j) {
                        float step=0.5f*a[k*R+j];
                        y[j]=x[j]+step;
                        x[j]-=step;
                    }
                }
            }
        }
        return table;
    }

    template<int K>
    D compute(I addresses, F center,F slope,F marker,D bias,F table) const {
        bounds(addresses,groups);
        require(center.ndim()==2 && center.shape(0)==types && center.shape(1)==R &&
                slope.ndim()==1 && slope.size()==R &&
                (marker.size()==0 || (marker.ndim()==2 && marker.shape(0)==groups && marker.shape(1)==R)) &&
                bias.ndim()==1 && bias.size()==groups && table.ndim()==3 &&
                table.shape(0)==width*8/K && table.shape(1)==(1<<K) && table.shape(2)==R);
        D result(addresses.size());
        const float *t=table.data();
        for(int i=0;i<addresses.size();++i) {
            int g=addresses.data()[i];
            alignas(64) float maximum[R]={};
            if(marker.size()) for(int j=0;j<R;++j)
                maximum[j]=std::max(0.f,marker.data()[g*R+j]);
            for(int e=end[g];e<end[g+1];++e) {
                alignas(64) float residual[R]={};
                const uint8_t* id=code.data()+e*width;
                for(int s=0;s<width;++s) {
                    int z=id[s];
                    if constexpr(K==4) {
                        const float *lo=t+(32*s+(z&15))*R;
                        const float *hi=t+(32*s+16+(z>>4))*R;
                        for(int j=0;j<R;++j) residual[j]+=lo[j]+hi[j];
                    } else {
                        const float *a=t+(256*s+z)*R;
                        for(int j=0;j<R;++j) residual[j]+=a[j];
                    }
                }
                const float *c=center.data()+slot[e]*R;
                const float *a=slope.data();
                float m=amplitude[e], d=shift[e];
                for(int j=0;j<R;++j) {
                    float v=c[j]+(m*residual[j]+d*a[j]);
                    maximum[j]=std::max(maximum[j],v);
                }
            }
            double sum=0;
            for(int j=0;j<R;++j) sum+=maximum[j];
            result.mutable_data()[i]=sum/R+bias.data()[g];
        }
        return result;
    }

    D read(I addresses,F center,F slope,F marker,D bias,F table) const {
        require(table.ndim()==3);
        if(table.shape(1)==16) return compute<4>(addresses,center,slope,marker,bias,table);
        return compute<8>(addresses,center,slope,marker,bias,table);
    }
};
}

PYBIND11_MODULE(_last,m) {
    m.def("best",&best<double>);
    m.def("best32",&best<float>);
    m.def("gather",&gather);
    py::class_<Signs>(m,"Signs")
        .def(py::init<I,I,int,B,F,F>())
        .def("size",&Signs::size)
        .def("lookup",&Signs::lookup)
        .def("read",&Signs::read);
}
