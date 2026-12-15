// Support values and the exposed faces selected by a finite set of directions.
// A packed passage always has an additional vertex at the origin. Posting
// lists below the zero response can be skipped exactly, including ties.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using Array = py::array_t<T,py::array::c_style>;
using F = Array<float>;
using I = Array<int32_t>;
using L = long long;
constexpr int width = 32;

void require(bool ok) {
    if(!ok) throw std::invalid_argument("Invalid support block");
}

void matrix(F dot) {
    require(dot.ndim()==2 && dot.shape(0)>0 && dot.shape(0)<=65536 &&
            dot.shape(0)%width==0 && dot.shape(1)>=1 && dot.shape(1)<=8388608);
}

py::tuple dense(F dot, I offset, bool gradient) {
    matrix(dot);
    require(offset.ndim()==1 && offset.size()>=2 && offset.size()<=65536);
    int G=offset.size()-1, R=dot.shape(0), V=dot.shape(1);
    auto p=offset.data();
    require(p[0]==0 && p[G]==V);
    for(int g=0;g<G;++g) require(p[g]<p[g+1]);
    Array<double> res({R/width,G});
    I win(gradient?V:0);
    auto out=res.mutable_data();
    auto counts=win.mutable_data();
    std::fill_n(out,res.size(),0.);
    if(gradient) std::fill_n(counts,V,0);
    for(int i=0;i<R;++i) {
        auto z=dot.data()+L(i)*V;
        auto y=out+(i/width)*G;
        if(gradient) {
            for(int g=0;g<G;++g) {
                int w=p[g];
                float m=z[w];
                for(int j=w+1;j<p[g+1];++j) {
                    if(z[j]>m) w=j;
                    m=std::max(m,z[j]);
                }
                y[g]+=m;
                ++counts[w];
            }
        } else {
            for(int g=0;g<G;++g) {
                int j=p[g];
                float m=z[j++];
                for(;j+7<p[g+1];j+=8) {
                    float a=std::max(std::max(z[j],z[j+1]),std::max(z[j+2],z[j+3]));
                    float b=std::max(std::max(z[j+4],z[j+5]),std::max(z[j+6],z[j+7]));
                    m=std::max(m,std::max(a,b));
                }
                for(;j<p[g+1];++j) m=std::max(m,z[j]);
                y[g]+=m;
            }
        }
    }
    return py::make_tuple(res,win);
}

// The lists store group indices. Each entry can move by its own signed
// scalar along one shared direction. Both signs of the projection occur.
struct Reader {
    int G,V,E;
    std::vector<int> ptr,idx;
    std::vector<float> bump,lo,hi;

    Reader(int groups,I ends,I groups_of,F slopes): G(groups) {
        require(G>=1 && G<=65535 && ends.ndim()==1 && groups_of.ndim()==1 &&
                ends.size()>=2 && ends.size()<=65536 &&
                groups_of.size()<=8388608 && slopes.ndim()==1 &&
                (slopes.size()==0 || slopes.size()==groups_of.size()));
        V=ends.size()-1;
        E=groups_of.size();
        ptr.assign(ends.data(),ends.data()+V+1);
        idx.assign(groups_of.data(),groups_of.data()+E);
        require(ptr[0]==0 && ptr[V]==E);
        for(int v=0;v<V;++v) require(ptr[v]<=ptr[v+1]);
        for(int j:idx) require(j>=0 && j<G);
        if(slopes.size()) {
            bump.assign(slopes.data(),slopes.data()+E);
            lo.assign(V,0);
            hi.assign(V,0);
            for(int v=0;v<V;++v) for(int j=ptr[v];j<ptr[v+1];++j) {
                require(std::isfinite(bump[j]));
                lo[v]=std::min(lo[v],bump[j]);
                hi[v]=std::max(hi[v],bump[j]);
            }
        }
    }

    template<bool displaced, bool grad>
    py::tuple run(F dot,F plane,F extra,float floor) const {
        int R=dot.shape(0);
        bool has_extra=extra.size()>0;
        Array<double> res({R/width,G});
        I selected(grad?E:0), aux(grad&&has_extra?G:0);
        auto out=res.mutable_data();
        auto counts=selected.mutable_data();
        auto other=aux.mutable_data();
        std::fill_n(out,res.size(),0.);
        if(grad) std::fill_n(counts,E,0);
        if(grad && has_extra) std::fill_n(other,G,0);
        std::vector<float> values(G);
        std::vector<int> winners(grad?G:0);
        L opened=0,probes=0;
        for(int i=0;i<R;++i) {
            auto z=dot.data()+L(i)*V;
            float a=displaced ? plane.data()[i] : 0;
            auto extreme=a>=0 ? hi.data() : lo.data();
            if(has_extra) {
                auto u=extra.data()+L(i)*G;
                for(int g=0;g<G;++g) {
                    values[g]=std::max(0.f,u[g]);
                    if(grad) winners[g]=u[g]>0 ? -2 : -1;
                }
            } else {
                std::fill_n(values.data(),G,0.f);
                if(grad) std::fill_n(winners.data(),G,-1);
            }
            for(int v=0;v<V;++v) {
                float base=z[v];
                float limit=displaced ? base+a*extreme[v] : base;
                if(limit<=floor) continue;
                ++opened;
                probes+=ptr[v+1]-ptr[v];
                for(int j=ptr[v];j<ptr[v+1];++j) {
                    float val=displaced ? base+a*bump[j] : base;
                    int g=idx[j];
                    if(grad && val>values[g]) winners[g]=j;
                    values[g]=std::max(values[g],val);
                }
            }
            auto y=out+(i/width)*G;
            for(int g=0;g<G;++g) {
                y[g]+=values[g];
                if(grad) {
                    int w=winners[g];
                    if(w>=0) ++counts[w];
                    if(has_extra && w==-2) ++other[g];
                }
            }
        }
        return py::make_tuple(res,selected,aux,opened,probes);
    }

    py::tuple read(F dot,F plane,F extra,bool gradient,float floor) const {
        matrix(dot);
        int R=dot.shape(0);
        require(dot.shape(1)==V && plane.ndim()==1 &&
                plane.size()==(bump.empty()?0:R) &&
                (extra.size()==0 || (extra.ndim()==2 && extra.shape(0)==R && extra.shape(1)==G)) &&
                floor>=0 && std::isfinite(floor));
        if(bump.empty()) {
            if(gradient) return run<false,true>(dot,plane,extra,floor);
            return run<false,false>(dot,plane,extra,floor);
        }
        if(gradient) return run<true,true>(dot,plane,extra,floor);
        return run<true,false>(dot,plane,extra,floor);
    }
};
}

PYBIND11_MODULE(_vertices,m) {
    m.def("dense",&dense,py::arg("dot").noconvert(),py::arg("offset").noconvert(),
          py::arg("gradient"));
    py::class_<Reader>(m,"Reader")
        .def(py::init<int,I,I,F>(),py::arg("groups"),py::arg("ends").noconvert(),
             py::arg("group_ids").noconvert(),py::arg("slopes").noconvert())
        .def("read",&Reader::read,py::arg("dot").noconvert(),py::arg("plane").noconvert(),
             py::arg("extra").noconvert(),py::arg("gradient"),py::arg("floor"));
}
