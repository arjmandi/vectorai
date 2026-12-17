// Full-depth price sweep with bounded integer correction, for a small fixed b.
#include "oak_types.h"
#include <set>

namespace oak {
struct Move {
    int i, start, end;
    cents gain;
    int width() const {return end-start;}
};
using Key=std::pair<cents,int>;
using Ranking=std::set<Key>;
struct Option {
    int i,h;
    cents gain;
};

D solve(const I& data) {
    accept(data);
    const int n=int(data.shape(0)),b=int(data.shape(1));
    const int limit=2*b-1,R=limit*b;
    const auto offset=[&](int i,int j){return (b+1)*i+j;};
    std::vector<cents> height(n*(b+1),0);
    std::vector<Move> moves;
    moves.reserve(n*b);
    for(int i=0;i<n;++i) {
        cents* u=height.data()+offset(i,0);
        std::array<int,maxdepth+1> stack={};
        int size=1;
        for(int j=1;j<=b;++j) {
            u[j]=u[j-1]+data.data()[b*i+j-1];
            while(size>=2) {
                int a=stack[size-2],z=stack[size-1];
                // Preserve intermediate points on straight edges.
                if((u[z]-u[a])*(j-z)>=(u[j]-u[z])*(z-a)) break;
                --size;
            }
            stack[size++]=j;
        }
        for(int t=1;t<size;++t) {
            int a=stack[t-1],z=stack[t];
            moves.push_back({i,a,z,u[z]-u[a]});
        }
    }
    std::sort(moves.begin(),moves.end(),[](const Move& a,const Move& b){
        cents x=a.gain*b.width(),y=b.gain*a.width();
        if(x!=y) return x>y;
        return a.i!=b.i ? a.i<b.i : a.start<b.start;
    });

    std::vector<Ranking> top(2*b+1);
    auto change=[&](int i,int j,bool install) {
        auto u=height.data()+offset(i,0);
        for(int a=0;a<=b;++a) if(j!=a) {
            auto& order=top[b+a-j];
            const Key key{u[j]-u[a],i};
            if(install) check(order.insert(key).second);
            else check(order.erase(key)==1);
        }
    };
    for(int i=0;i<n;++i) change(i,0,true);

    std::vector<Option> options;
    options.reserve(2*b*limit);
    std::vector<cents> prev(2*R+1),best(2*R+1);
    D result(n*b+1);
    auto y=result.mutable_data();
    int spent=0;
    cents value=0;
    y[0]=0;
    for(const auto& edge:moves) {
        if(edge.width()>1) {
            options.clear();
            for(int h=-b;h<=b;++h) if(h) {
                const auto& group=top[h+b];
                int j=0;
                for(auto it=group.begin();it!=group.end() && j<limit;++j,++it)
                    options.push_back({it->second,h,-it->first});
            }
            std::sort(options.begin(),options.end(),
                    [](const Option& a,const Option& b){return a.i<b.i;});
            std::fill(prev.begin(),prev.end(),impossible);
            prev[R]=0;
            int lo=R,hi=R;
            for(int first=0;first<int(options.size());) {
                int last=first;
                int left=lo,right=hi;
                best=prev;
                while(last<int(options.size()) && options[last].i==options[first].i) {
                    const auto& v=options[last++];
                    int a=std::max(lo,-v.h),z=std::min(hi,2*R-v.h);
                    for(int t=a;t<=z;++t) if(prev[t]!=impossible)
                        best[t+v.h]=std::max(best[t+v.h],prev[t]+v.gain);
                    left=std::min(left,a+v.h);
                    right=std::max(right,z+v.h);
                }
                lo=left;
                hi=right;
                prev.swap(best);
                first=last;
            }
            for(int j=1;j<edge.width();++j) {
                check(prev[R+j]!=impossible);
                y[spent+j]=value+prev[R+j];
            }
        }
        spent+=edge.width();
        value+=edge.gain;
        y[spent]=value;
        change(edge.i,edge.start,false);
        change(edge.i,edge.end,true);
    }
    check(spent==n*b);
    return result;
}
}
PYBIND11_MODULE(_oak_more,m) {
    m.def("values",&oak::solve,py::arg("gains").noconvert());
}
