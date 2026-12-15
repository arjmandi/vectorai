// Integer max-plus prefix convolution. On a tie use fewer items of the later title.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>
namespace py=pybind11;
using Int=std::int64_t;
using Values=py::array_t<Int,py::array::c_style | py::array::forcecast>;
using Indices=py::array_t<int,py::array::c_style | py::array::forcecast>;

static py::tuple solve(Values open,Values hidden,Indices widths,int style) {
    if(open.ndim()!=3 || hidden.ndim()!=3 || widths.ndim()!=1 ||
       widths.size()==0 || open.shape(0)!=hidden.shape(0) ||
       open.shape(0)==0 || open.shape(1)<1 || open.shape(2)<2 ||
       hidden.shape(2)<2 || hidden.shape(2)>4097 ||
       open.shape(1)+hidden.shape(1)>4096 || open.shape(2)>4097 ||
       style<0 || style>2)
        throw std::invalid_argument("Check library layout");
    const int n=open.shape(0), b=open.shape(1), k=open.shape(2)-1;
    const int h=hidden.shape(1), m=hidden.shape(2)-1, s=widths.size();
    auto a=open.unchecked<3>();
    auto un=hidden.unchecked<3>();
    auto count=widths.unchecked<1>();
    for(int j=0;j<s;++j)
        if(count(j)<1 || count(j)>k)throw std::invalid_argument("Unknown target width");
    Indices allocation({n,s,b});
    Values result({n,s}),bound({n,s});
    auto pick=allocation.mutable_unchecked<3>();
    auto exact=result.mutable_unchecked<2>();
    auto ceiling=bound.mutable_unchecked<2>();
    std::vector<Int> prev(k+1),next(k+1);
    std::vector<int> choice(b*(k+1));
    Int limit=Int(1)<<42;
    for(int q=0;q<n;++q){
        std::fill(prev.begin(),prev.end(),0);
        // The first title takes all remaining slots even when the value plateaus.
        for(int i=0;i<b+h;++i) {
            const bool known=i<b;
            const int size=known?k:m;
            const Int *v=known?&a(q,i,0):&un(q,i-b,0);
            if(v[0]!=0 || v[size]>limit || !std::is_sorted(v,v+size+1))
                throw std::invalid_argument("Need a bounded nondecreasing utility");
            if(i==0){ std::copy(v,v+k+1,prev.begin()); }
            else if(!known && style==0){
                for(auto& value:prev)value+=v[size];
            }else{
                const int top=known?k:(style==1?1:std::min(k,m));
                next=prev;
                int *act=known?choice.data()+i*(k+1):nullptr;
                if(act)std::fill_n(act,k+1,0);
                for(int r=1;r<=top;++r){
                    const Int gain=(!known && style==1)?v[size]:v[r];
                    if((known || style==2) && gain==v[r-1])continue;
                    if(known){
                        for(int t=r;t<=k;++t){
                            Int x=prev[t-r]+gain;
                            if(x>next[t]){next[t]=x;act[t]=r;}
                        }
                    }else{
                        for(int t=r;t<=k;++t)
                            next[t]=std::max(next[t],prev[t-r]+gain);
                    }
                }
                std::swap(prev,next);
            }
            if(i==b-1){
                for(int j=0;j<s;++j){
                    int t=count(j);
                    exact(q,j)=prev[t];
                    for(int z=b-1;z>=1;--z){
                        int amount=choice[z*(k+1)+t];
                        pick(q,j,z)=amount;
                        t-=amount;
                    }
                    pick(q,j,0)=t;
                }
            }
        }
        for(int j=0;j<s;++j)ceiling(q,j)=prev[count(j)];
    }
    return py::make_tuple(allocation,result,bound);
}
PYBIND11_MODULE(_library_dp,m){m.def("solve",&solve);}
