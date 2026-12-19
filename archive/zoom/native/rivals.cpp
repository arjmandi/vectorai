// Sweep the ascending score atoms. Column order decides ties.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace py = pybind11;
using Vec = py::array_t<double, py::array::forcecast | py::array::c_style>;
using Mask = py::array_t<bool, py::array::forcecast | py::array::c_style>;

static Vec solve(Vec score, Vec joint, Mask active) {
    if(score.ndim()!=3 || joint.ndim()!=4 || active.ndim()!=2 ||
       score.shape(0)<1 || score.shape(0)>std::numeric_limits<int>::max() ||
       score.shape(1)<1 || score.shape(1)>8 || score.shape(2)<1 || score.shape(2)>64 ||
       joint.shape(3)!=3) throw std::invalid_argument("Check field size");
    for(int h=0;h<3;++h)
        if(score.shape(h)!=joint.shape(h) || (h<2 && score.shape(h)!=active.shape(h)))
            throw std::invalid_argument("Check field alignment");
    const int n=score.shape(0),m=score.shape(1),k=score.shape(2);
    auto s=score.unchecked<3>();
    auto p=joint.unchecked<4>();
    auto a=active.unchecked<2>();
    Vec result({n,m,3});
    std::fill(result.mutable_data(),result.mutable_data()+result.size(),0.);
    auto y=result.mutable_unchecked<3>();
    for(int b=0;b<n;++b){
        double masses[8][64]={};
        bool valid=false;
        for(int i=0;i<m;++i){
            if(!a(b,i)) continue;
            valid=true;
            double sum=0.;
            for(int t=0;t<k;++t){
                if(!std::isfinite(s(b,i,t)) || (t>0 && s(b,i,t)<s(b,i,t-1)))
                    throw std::invalid_argument("Scores must be sorted");
                for(int d=0;d<3;++d){
                    const double v=p(b,i,t,d);
                    if(!std::isfinite(v) || v<0.) throw std::invalid_argument("Invalid probability");
                    masses[i][t]+=v;
                }
                sum+=masses[i][t];
            }
            if(std::abs(sum-1.)>1e-10) throw std::invalid_argument("Missing source probability");
        }
        if(!valid) throw std::invalid_argument("Empty race");
        for(int i=0;i<m;++i){
            if(!a(b,i)) continue;
            int edge[8]={};
            double cdf[8]={};
            for(int t=0;t<k;++t){
                if(masses[i][t]==0.) continue;
                double prob=1.;
                for(int j=0;j<m;++j) if(i!=j && a(b,j)){
                    int& r=edge[j];
                    while(r<k && (s(b,j,r)<s(b,i,t) || (s(b,j,r)==s(b,i,t) && j>i))){
                        cdf[j]+=masses[j][r++];
                    }
                    prob*=cdf[j];
                }
                for(int d=0;d<3;++d) y(b,i,d)+=prob*p(b,i,t,d);
            }
        }
    }
    return result;
}
PYBIND11_MODULE(_rivals,m) { m.def("solve",&solve); }
