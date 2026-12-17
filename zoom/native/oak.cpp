// Two blocks. One unit of integer repair at any missed price endpoint.
#include "oak_types.h"

namespace oak {
struct Edge {
    cents twice;
    int row;
    std::int8_t first, length;
    int start(const int* gains) const {return gains[2*row+first];}
    int end(const int* gains) const {return gains[2*row+first+length-1];}
};
using List=std::vector<Edge>;

void merge(List& events,const int* gains,int n) {
    events.clear();
    events.reserve(2*n);
    for(int i=0;i<n;++i) {
        const cents a=gains[2*i],d=gains[2*i+1];
        if(a>=d) {
            events.push_back({2*a,i,0,1});
            events.push_back({2*d,i,1,1});
        } else {
            events.push_back({a+d,i,0,2});
        }
    }
    std::sort(events.begin(),events.end(),[](const Edge& a,const Edge& b){
        if(a.twice!=b.twice) return a.twice>b.twice;
        return a.row!=b.row ? a.row<b.row : a.first<b.first;
    });
}

// One scan reports the complete curve. Optionally compare its two simple bounds.
template<bool diagnostics>
py::object values(const I& data) {
    accept(data,2);
    int n=int(data.shape(0)),m=2*n+1;
    const int* g=data.data();
    List events;
    merge(events,g,n);
    std::vector<int> high(events.size()+1,std::numeric_limits<int>::min());
    for(int j=int(events.size())-1;j>=0;--j)
        high[j]=std::max(events[j].start(g),high[j+1]);
    D exact(m),greedy(diagnostics?m:0),twice(diagnostics?m:0);
    auto target=exact.mutable_data(),cheap=greedy.mutable_data(),upper=twice.mutable_data();
    cents value=0;
    int k=0,lo=std::numeric_limits<int>::max();
    int index=0;
    target[0]=0;
    if constexpr(diagnostics) cheap[0]=upper[0]=0;
    for(const Edge& edge:events) {
        lo=std::min(lo,edge.end(g));
        if(edge.length==2) {
            ++k;
            target[k]=value+std::max<cents>(high[index],edge.twice-lo);
            if constexpr(diagnostics) {
                cheap[k]=value+edge.start(g);
                upper[k]=2*value+edge.twice;
            }
            value+=edge.twice;
        } else value+=edge.start(g);
        target[++k]=value;
        if constexpr(diagnostics) {
            cheap[k]=value;
            upper[k]=2*value;
        }
        ++index;
    }
    check(k==2*n);
    if constexpr(diagnostics) return py::make_tuple(exact,greedy,twice);
    return exact;
}

// Recover one allocation. When equal, prefer adding to the earlier prefix.
// On the two scans choose the first event among tied repair candidates.
void restore(List& events,const int* g,int n,int k,std::int8_t* result,bool nested) {
    check(k>=0 && k<=2*n);
    std::fill(result,result+n,0);
    if(!k) return;
    if(k==2*n) {
        std::fill(result,result+n,2);
        return;
    }
    merge(events,g,n);
    int lo=std::numeric_limits<int>::max(),lose=-1;
    for(int j=0;j<int(events.size());++j) {
        const auto& e=events[j];
        if(e.end(g)<lo) {
            lo=e.end(g);
            lose=e.row;
        }
        if(k<e.length) {
            check(k==1 && e.length==2 && !result[e.row]);
            if(nested) {
                result[e.row]=1;
                return;
            }
            int add=-1,high=std::numeric_limits<int>::min();
            for(int r=j;r<int(events.size());++r)
                if(events[r].start(g)>high) {
                    high=events[r].start(g);
                    add=events[r].row;
                }
            if(high>=e.twice-lo) {
                check(add>=0 && result[add]<2);
                ++result[add];
            } else {
                result[e.row]=2;
                check(lose>=0 && result[lose]>=1);
                --result[lose];
            }
            return;
        }
        result[e.row]+=e.length;
        k-=e.length;
        if(!k) return;
    }
    check(false);
}

B batch(const I& data,const I& ptr,const I& cost,bool nested) {
    accept(data,2);
    check(ptr.ndim()==1 && cost.ndim()==1 && cost.size()>0 &&
          ptr.size()==cost.size()+1 && ptr.data()[0]==0 &&
          ptr.data()[cost.size()]==data.shape(0));
    B plan(data.shape(0));
    List events;
    for(py::ssize_t q=0;q<cost.size();++q) {
        const int a=ptr.data()[q],b=ptr.data()[q+1];
        check(a>=0 && a<=b && b<=data.shape(0));
        restore(events,data.data()+2*a,b-a,cost.data()[q],plan.mutable_data()+a,nested);
    }
    return plan;
}
}
PYBIND11_MODULE(_oak,m) {
    m.def("values",&oak::values<false>,py::arg("gains").noconvert());
    m.def("gaps",&oak::values<true>,py::arg("gains").noconvert());
    m.def("batch",&oak::batch,py::arg("gains").noconvert(),py::arg("ptr").noconvert(),
         py::arg("cost").noconvert(),py::arg("nested")=false);
    m.def("reference",&oak::reference,py::arg("gains").noconvert());
}
