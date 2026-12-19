// Exact dynamic programming over nested source windows with a finite menu of widths.
// Every legal endpoint pair remains distinct, including spans longer than a candidate window.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <vector>

namespace py = pybind11;
namespace {
constexpr double none = -std::numeric_limits<double>::infinity();
using Real = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Widths = std::vector<std::vector<int>>;
struct Window {
    double score=none, mass=0.;
    int loc=-1, next=-1;
};
struct Row {
    int width;
    std::vector<Window> cells;
};

struct Intervals {
    int n, cap;
    std::vector<double> begin, end, small;
    Intervals(const Real& scores, int longest, double temp) {
        if (scores.ndim()!=2 || scores.shape(1)<2 || scores.shape(0)<1 ||
            scores.shape(0)>1024 || longest<1 || longest>128 ||
            !std::isfinite(temp) || temp<1e-8)
            throw std::invalid_argument("Check posterior shape");
        n = int(scores.shape(0));
        cap = std::min(n,longest);
        auto val = scores.unchecked<2>();
        for(int i=0;i<n;++i)
            for(int j=0;j<2;++j)
                if(!(std::abs(val(i,j))<1e20))
                    throw std::invalid_argument("Check logits");
        begin.resize(n+1); end.resize(n+1);
        // small[d*n+i] is occupied first by weights of spans of length d,
        // then by the sum of all weights for start i and length <= d.
        small.resize((cap+1)*n);
        double high=none;
        for(int d=1;d<=cap;++d) for(int i=0;i+d<=n;++i)
            high=std::max(high,val(i,0)+val(i+d-1,1));
        double sum=0.;
        for(int d=1;d<=cap;++d) for(int i=0;i+d<=n;++i) {
            double w=std::exp(((val(i,0)+val(i+d-1,1))-high)/temp);
            sum+=w;
            begin[i+1]+=w; end[i+d]+=w;
            small[d*n+i]=small[(d-1)*n+i]+w;
        }
        // Replace by contained joint mass, not the sum of two separate marginals.
        for(int d=1;d<=cap;++d) for(int i=0;i+d<=n;++i) {
            small[d*n+i]/=sum;
            if(d>1) small[d*n+i]+=small[(d-1)*n+i+1];
        }
        for(int i=1;i<=n;++i) {
            begin[i]=begin[i-1]+begin[i]/sum;
            end[i]=end[i-1]+end[i]/sum;
        }
    }
    double get(int i,int w) const {
        if(w<=0) return 0.;
        if(w<=cap) return std::min(1.,small[w*n+i]);
        return std::clamp(end[i+w]-begin[i],0.,1.);
    }
};

Real path(const Real& logits, Widths widths, const std::vector<double>& depth,
          const std::vector<int>& shoulder, double benefit, double price,
          const std::vector<double>& floors, int cap, double temp) {
    Intervals mass(logits,cap,temp);
    int l=int(widths.size()),n=mass.n;
    if(l<1||l>24||int(depth.size())!=l||int(shoulder.size())!=l||int(floors.size())!=l||
        !(price>=0&&price<1e12&&benefit>=0&&benefit<1e12))
        throw std::invalid_argument("Check costs and stages");
    std::vector<std::vector<Row>> dp(l);
    for(int stage=l-1;stage>=0;--stage) {
        auto& menu=widths[stage];
        if(menu.size()<1||menu.size()>64||!(depth[stage]>0&&depth[stage]<1e6)||
           shoulder[stage]<0||shoulder[stage]>4096||!(floors[stage]>=0&&floors[stage]<=1))
            throw std::invalid_argument("Check schedule");
        for(int& w:menu) {
            if(w<=0) throw std::invalid_argument("Invalid width");
            w=std::min(n,w);
        }
        std::sort(menu.begin(),menu.end());
        menu.erase(std::unique(menu.begin(),menu.end()),menu.end());
        for(int w:menu) {
            Row row{w,std::vector<Window>(n-w+1)};
            if(stage+1==l) {
                for(auto& c:row.cells) c.score=0.;
            } else {
                for(int t=0;t<int(dp[stage+1].size());++t) {
                    const Row& child=dp[stage+1][t];
                    const int delta=w-child.width;
                    if(delta<0) continue;
                    std::deque<int> q;
                    for(int j=0;j<int(child.cells.size());++j) {
                        auto v=child.cells[j].score;
                        while(!q.empty() && q.front()<j-delta) q.pop_front();
                        while(!q.empty() && child.cells[q.back()].score<v) q.pop_back();
                        q.push_back(j);
                        if(j>=delta) {
                            auto& x=row.cells[j-delta];
                            double candidate=child.cells[q.front()].score;
                            if(candidate>x.score) {
                                x.score=candidate; x.loc=q.front(); x.next=t;
                            }
                        }
                    }
                }
            }
            int r=shoulder[stage];
            for(int j=0;j<=n-w;++j) {
                auto& cell=row.cells[j];
                cell.mass=mass.get(j,w);
                if(cell.mass+1e-13<floors[stage]) cell.score=none;
                else cell.score+=depth[stage]*(cell.mass+benefit*mass.get(j+r,w-2*r)-price*w);
            }
            dp[stage].push_back(std::move(row));
        }
    }
    int t=-1,loc=-1;
    double best=none;
    for(int h=0;h<int(dp.front().size());++h)
        for(int i=0;i<int(dp[0][h].cells.size());++i) {
            auto v=dp[0][h].cells[i].score;
            if(v>best) { best=v;t=h;loc=i; }
        }
    if(t<0) throw std::invalid_argument("No eligible path");
    Real result({l,4});
    auto a=result.mutable_unchecked<2>();
    for(int stage=0;stage<l;++stage) {
        const auto& r=dp[stage][t];
        const auto& x=r.cells[loc];
        a(stage,0)=loc; a(stage,1)=loc+r.width;
        a(stage,2)=x.mass; a(stage,3)=x.score;
        t=x.next; loc=x.loc;
    }
    return result;
}
}
PYBIND11_MODULE(_focus_path,m){m.def("path",&path);}
