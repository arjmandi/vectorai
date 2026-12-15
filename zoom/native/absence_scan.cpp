// Forward and adjoint of the two states of a non-overlapping interval process.
#include <pybind11/numpy.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Scores = py::array_t<float, py::array::c_style>;
using Mask = py::array_t<bool, py::array::c_style>;
struct Shape {
    int b, n;
    Shape(const Scores& v, const Mask& ok) {
        if (v.ndim()!=3 || ok.ndim()!=2 || v.shape(0)!=ok.shape(0) ||
            v.shape(1)!=ok.shape(1) || v.shape(2)!=2 ||
            v.shape(0)<1 || v.shape(1)<1 || v.size()>500000000)
            throw std::invalid_argument("Check field axes");
        b=int(v.shape(0));
        n=int(v.shape(1));
    }
};

// For y = log(exp(left)+exp(right)), share is dy/dright.
double advance(double left, double right, double& share) {
    double r = std::exp(-std::abs(left-right));
    share = (right>=left ? 1.0 : r) / (1.0+r);
    return std::max(left,right)+std::log1p(r);
}

py::tuple normalizer(const Scores& values, const Mask& valid, bool many) {
    Shape a(values,valid);
    py::array_t<double> z(a.b);
    Scores gradient({a.b,a.n,2});
    const float *x=values.data();
    const bool *m=valid.data();
    float* g=gradient.mutable_data();
    double* score=z.mutable_data();
    std::vector<double> start(a.n),end(a.n);
    {
        py::gil_scoped_release release;
        std::fill(g,g+values.size(),0.0f);
        for(int j=0; j<a.b; ++j) {
            double outside=0., inside=-INFINITY;
            for(int i=0; i<a.n; ++i) {
                int k=j*a.n+i;
                if(!m[k]) continue;
                if(!std::isfinite(x[2*k]) || !std::isfinite(x[2*k+1]))
                    throw std::invalid_argument("Non-finite endpoint");
                inside=advance(inside,(many?outside:0)+x[2*k],start[i]);
                outside=advance(outside,inside+x[2*k+1],end[i]);
            }
            score[j]=outside;
            double df=1., dg=0.;
            for(int i=a.n-1; i>=0; --i) {
                int k=j*a.n+i;
                if(!m[k]) continue;
                double db=df*end[i];
                g[2*k+1]=float(db);
                df*=1-end[i];
                dg+=db;
                double da=dg*start[i];
                g[2*k]=float(da);
                if(many) df+=da;
                dg*=1-start[i];
            }
        }
    }
    return py::make_tuple(z,gradient);
}

// Maximum-weight paths. Store a backpointer only at the end of a chosen interval.
// Extra outputs permit scoring both existence and location of an answer.
py::tuple winners(const Scores& values, const Mask& valid, double fee) {
    Shape a(values,valid);
    if (!std::isfinite(fee)) throw std::invalid_argument("Non-finite charge");
    py::array_t<double> data({a.b,11});
    py::array_t<int> links({a.b,a.n});
    const float* x=values.data();
    const bool* m=valid.data();
    double* v=data.mutable_data();
    int* path=links.mutable_data();
    {
        py::gil_scoped_release release;
        std::fill(path,path+values.size()/2,-1);
        for(int j=0; j<a.b; ++j) {
            double max_s=-INFINITY, next_s=-INFINITY, best=-INFINITY, second=-INFINITY;
            double open=-INFINITY, closed=0., one=0., multi=0.;
            double log_s=-INFINITY, log_w=-INFINITY, log_e=-INFINITY, unused;
            int at=-1, begin=-1, left=-1, right=-1, nt=0;
            for(int i=0; i<a.n; ++i) {
                int k=j*a.n+i;
                if(!m[k]) continue;
                double s=x[2*k], e=x[2*k+1];
                if(!std::isfinite(s)||!std::isfinite(e))
                    throw std::invalid_argument("Non-finite endpoint");
                ++nt;
                if(s>max_s) {
                    next_s=max_s;
                    max_s=s;
                    at=i;
                } else next_s=std::max(next_s,s);
                double candid=max_s+e;
                if(candid>best) {
                    second=best;
                    best=candid; left=at;right=i;
                } else second=std::max(second,candid);
                second=std::max(second,next_s+e);
                if(closed+s-fee>open) {
                    open=closed+s-fee;
                    begin=i;
                }
                if(open+e>closed) {
                    closed=open+e;
                    path[k]=begin;
                }
                log_s=advance(log_s,s,unused);
                log_e=advance(log_e,e,unused);
                one=advance(one,log_s+e,unused);
                log_w=advance(log_w,multi+s,unused);
                multi=advance(multi,log_w+e,unused);
            }
            double* y=v+11*j;
            y[0]=left; y[1]=right; y[2]=best; y[3]=second;
            y[4]=one; y[5]=multi; y[6]=closed; y[7]=log_s; y[8]=log_e;
            y[9]=max_s; y[10]=nt;
        }
    }
    return py::make_tuple(data,links);
}
} // namespace

PYBIND11_MODULE(_absence_scan,m) {
    m.def("normalizer",&normalizer,py::arg("values").noconvert(),py::arg("valid").noconvert(),py::arg("many"));
    m.def("winners",&winners,py::arg("values").noconvert(),py::arg("valid").noconvert(),py::arg("fee"));
}
