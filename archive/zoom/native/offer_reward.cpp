// Integrate several reward functions of the SAME winning address.
// For candidate j each atom stores its own null probability and the first
// moments already multiplied by that probability. No tail subtraction.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace py=pybind11;
using D=py::array_t<double,py::array::c_style | py::array::forcecast>;
using I=py::array_t<int,py::array::c_style | py::array::forcecast>;
struct Atom{
    double strength,null,quality,hit;
    int address;
};
static bool earlier(const Atom& a,const Atom& b){
    return a.strength<b.strength || (a.strength==b.strength && a.address>b.address);
}

static D moments(D atom,D prior,I tasks,bool force){
    if(atom.ndim()!=5 || prior.ndim()!=3 || tasks.ndim()!=3 || atom.shape(4)!=4 ||
       prior.shape(2)!=3 || !atom.size() || !tasks.size() ||
       atom.shape(0)!=tasks.shape(0)||atom.shape(1)!=tasks.shape(2)||
       prior.shape(0)!=atom.shape(0)||prior.shape(1)!=atom.shape(1))
       throw std::invalid_argument("Check response shapes");
    int n=atom.shape(0),k=atom.shape(1),w=atom.shape(2),c=atom.shape(3),m=tasks.shape(1);
    if(k>64||c>2048||w>128)throw std::invalid_argument("Excessive menu");
    D values({n,m,k,2});
    std::fill(values.mutable_data(),values.mutable_data()+values.size(),0.);
    auto y=values.mutable_unchecked<4>();
    auto pick=tasks.unchecked<3>();
    auto direct=prior.unchecked<3>();
    auto z=atom.unchecked<5>();
    std::vector<Atom> v(k*w*c+k);
    std::vector<int> next(k),stop(k);
    std::vector<double> mass(k);
    auto valid=[](const Atom& a){
        return std::isfinite(a.strength)&&std::isfinite(a.null)&&std::isfinite(a.quality)
            &&std::isfinite(a.hit)&&a.null>=0&&a.quality>=0&&a.quality<=a.hit+1.e-10;
    };
    for(int r=0;r<n;++r){
        for(int i=0;i<k;++i){
            auto& free=v[k*w*c+i];
            free={direct(r,i,0),1.,direct(r,i,1),direct(r,i,2),i};
            if(!valid(free))throw std::invalid_argument("Invalid initial moment");
            for(int j=0;j<w;++j){
                int first=(i*w+j)*c;
                double total=0;
                for(int l=0;l<c;++l){
                    auto& a=v[first+l];
                    a={z(r,i,j,l,0),z(r,i,j,l,1),z(r,i,j,l,2),z(r,i,j,l,3),i};
                    if(!valid(a))throw std::invalid_argument("Invalid purchased moment");
                    total+=a.null;
                }
                if(std::abs(total-1.)>1e-8)throw std::invalid_argument("Invalid probabilities");
                std::sort(v.begin()+first,v.begin()+first+c,earlier);
            }
        }
        for(int h=0;h<m;++h){
            int d=0,base=-1;
            for(int i=0;i<k;++i){
                int u=pick(r,h,i);
                if(u<0 || u>w)throw std::invalid_argument("Unrecognized width");
                if(!u){
                    int site=k*w*c+i;
                    if(base<0||earlier(v[base],v[site]))base=site;
                }else{
                    next[d]=(i*w+u-1)*c;
                    stop[d]=next[d]+c;
                    mass[d++]=0;
                }
            }
            int steps=d*c;
            if(base>=0&&(!force||d==0)){
                next[d]=base;
                stop[d]=base+1;
                mass[d++]=0;
                ++steps;
            }
            for(int t=0;t<steps;++t){
                int a=-1;
                for(int j=0;j<d;++j)
                    if(next[j]<stop[j]&&(a<0||earlier(v[next[j]],v[next[a]])))a=j;
                if(a<0)throw std::runtime_error("Support missing");
                const auto& item=v[next[a]++];
                double p=1.;
                for(int j=0;j<d;++j)if(a!=j)p*=mass[j];
                y(r,h,item.address,0)+=item.quality*p;
                y(r,h,item.address,1)+=item.hit*p;
                mass[a]+=item.null;
            }
        }
    }
    return values;
}
PYBIND11_MODULE(_offer_reward,m) {m.def("moments",&moments);}
