// Sweep the prefix once per time. Newly read positions enter the sorted winners.
// The unchanged suffix is already ordered, so each queried merge needs at most K steps.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
template<class T>using A=py::array_t<T,py::array::c_style|py::array::forcecast>;
using D=A<double>;using I=A<int>;

struct Entry{double z;int id,index;};
inline bool before(Entry a,Entry b){
    return a.z>b.z||(a.z==b.z&&a.id<b.id);
}

static D forecast(D seen,I ids,D shift,D label,I neighbors,D discount,I actions,I sizes){
    if(seen.ndim()!=2||ids.ndim()!=2||shift.ndim()!=2||label.ndim()!=2||neighbors.ndim()!=2
       || !seen.size()||seen.shape(1)>32||ids.shape(0)!=seen.shape(0)||ids.shape(1)!=seen.shape(1)
       ||shift.shape(1)!=seen.shape(1)||label.shape(1)!=seen.shape(1)||label.shape(0)!=shift.shape(0)
       ||!neighbors.size()||neighbors.shape(0)!=seen.shape(0)||discount.ndim()!=1||
       !discount.size()||discount.size()>seen.shape(1)||actions.ndim()!=2||actions.shape(1)!=3||
       !actions.size()||sizes.ndim()!=1||!sizes.size())throw std::invalid_argument("Check layout");
    for(auto x:{seen,shift,label,discount})for(long j=0;j<x.size();++j)
        if(!std::isfinite(x.data()[j])||std::abs(x.data()[j])>1.e6)throw std::invalid_argument("Invalid data");
    int n=int(seen.shape(0)),d=int(seen.shape(1)),k=int(discount.size()),
        m=int(actions.shape(0)),p=int(sizes.size()),ns=int(neighbors.shape(1));
    for(int h=0;h<p;++h)if(sizes.data()[h]<1||sizes.data()[h]>ns)
        throw std::invalid_argument("Check neighborhood");
    int index[4][33][2];
    for(auto &row:index)for(auto &cell:row)for(int &v:cell)v=-1;
    auto act=actions.unchecked<2>();
    for(int j=0;j<m;++j){
        int w=act(j,0),b=act(j,1),c=act(j,2);
        if(!w)continue;
        if(w<1||w>d||b<1||b>4||c<0||c>1||index[b-1][w][c]!=-1)
            throw std::invalid_argument("Check time or count");
        index[b-1][w][c]=j;
    }
    D out({n,p,m});
    auto dest=out.mutable_unchecked<3>();
    std::vector<double> accum(m);
    for(int r=0;r<n;++r){
        Entry orig[32];
        for(int i=0;i<d;++i) {
            orig[i]={seen.data()[r*d+i],ids.data()[r*d+i],i};
            if(i&&before(orig[i],orig[i-1]))throw std::invalid_argument("Need ordered titles");
        }
        std::fill(accum.begin(),accum.end(),0.);
        for(int h=0;h<ns;++h){
            int row=neighbors.data()[r*ns+h];
            if(row<0||row>=shift.shape(0))throw std::invalid_argument("No such donor");
            auto delta=shift.data()+row*d;
            auto marked=label.data()+row*d;
            auto disc=discount.data();
            double baseline=0.;
            for(int i=0;i<k;++i)baseline+=marked[i]*disc[i];
            for(int time=0;time<4;++time){
                Entry active[32];
                int keep=0;
                for(int w=1;w<=d;++w){
                    Entry new_item=orig[w-1];
                    new_item.z+=delta[w-1]*(time+1)*.25;
                    if(keep<k||before(new_item,active[k-1])){
                        int ix=std::min(keep,k-1);
                        while(ix&&before(new_item,active[ix-1])){active[ix]=active[ix-1];--ix;}
                        active[ix]=new_item;
                        keep=std::min(keep+1,k);
                    }
                    for(int mix=0;mix<=1;++mix){
                        int slot=index[time][w][mix];
                        if(slot<0)continue;
                        double total=0.;
                        int a=0,b=w;
                        for(int i=0;i<k;++i){
                            bool read=a<keep&&(!mix||b==d||before(active[a],orig[b]));
                            int j=read?active[a++].index:orig[b++].index;
                            total+=marked[j]*disc[i];
                        }
                        accum[slot]+=total-baseline;
                    }
                }
            }
            for(int j=0;j<p;++j)if(sizes.data()[j]==h+1){
                for(int a=0;a<m;++a)dest(r,j,a)=accum[a]/double(h+1);
            }
        }
    }
    return out;
}

PYBIND11_MODULE(_discount_moves,m){m.def("forecast",&forecast);}
