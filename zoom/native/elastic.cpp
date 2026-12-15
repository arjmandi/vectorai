// Independent complete-support menus coupled through one document's actual word bill.
// Integer values relative to the empty display, rational fractional price and exact residual DP.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
template<class T> using Buf=py::array_t<T,py::array::c_style | py::array::forcecast>;
using Z=std::int64_t;
struct Item {int cost; Z score;};
struct Slope {int j,step; Z gain; Item end;};
constexpr double scale=double(1u<<24);
constexpr Z neg=std::numeric_limits<Z>::min()/4;
constexpr int maxwidth=8192;

static Z objective(double x,double sum,double power) {
    double v=x;
    if(power>0.) {
        const double omitted=std::max(0.,sum-x);
        v=std::exp(-power*omitted)*(-std::expm1(-power*x))/power;
    }
    return std::llround(v*scale);
}

static py::tuple solve(Buf<double> scores, Buf<int> lengths, Buf<int> locks,
                        Buf<int> bounds, int cash,double power,int mode) {
    auto s=scores.unchecked<2>();
    auto c=lengths.unchecked<1>();
    auto lock=locks.unchecked<2>();
    auto limit=bounds.unchecked<1>();
    if(s.shape(0)<1 || s.shape(0)>100000 || s.shape(1)<1 || s.shape(1)>256 ||
       s.shape(0)!=c.shape(0) || s.shape(0)!=lock.shape(0) || s.shape(1)!=lock.shape(1) ||
       s.shape(1)!=limit.shape(0) || cash<0 || cash>1000000 ||
       !std::isfinite(power) || power<0 || power>128 || mode<0 || mode>2)
        throw std::invalid_argument("Check document, prices and cash");
    const int n=s.shape(0),d=s.shape(1);
    std::vector<int> floor(d),width(d);
    std::vector<double> initial(d),total(d);
    int left=cash;
    Z traces=0;
    for(int j=0;j<d;++j) {
        if(limit(j)<0 || limit(j)>maxwidth) throw std::invalid_argument("Invalid cap");
        Z paid=0,space=0;
        for(int i=0;i<n;++i) {
            if(c(i)<1 || !std::isfinite(s(i,j)) || s(i,j)<0. || lock(i,j)<-1 || lock(i,j)>1)
                throw std::invalid_argument("Invalid costs, rewards or locks");
            total[j]+=s(i,j);
            if(lock(i,j)>0) { paid+=c(i);initial[j]+=s(i,j); }
            if(!lock(i,j)) space+=c(i);
        }
        if(total[j]>20000.) throw std::invalid_argument("Objective outside integer scale");
        if(paid>limit(j) || paid>left) throw std::invalid_argument("Cannot retain previous view");
        floor[j]=int(paid); left-=floor[j];
        width[j]=int(std::min<Z>(limit(j)-paid,space));
        traces+=Z(width[j]+1)*n;
    }
    if(traces>100000000)
        throw std::invalid_argument("Requested menus are too large");
    Buf<bool> mask({n,d});
    auto pick=mask.mutable_unchecked<2>();
    Buf<int> money(d);auto charge=money.mutable_unchecked<1>();
    Z numerator=0,denominator=1,lower=0,upper=0,ratio=0,states=0,value=0,items=0,kept=0;
    int spent=cash-left,active=0;
    {
        py::gil_scoped_release release;
        std::vector<std::vector<unsigned char>> take(d);
        std::vector<std::vector<Item>> menu(d);
        std::vector<Item> at(d);
        std::vector<Slope> edges;
        Z current=0;
        for(int j=0;j<d;++j) {
            const int cap=width[j],stride=cap+1;
            auto& save=take[j];
            save.assign(n*stride,0);
            std::vector<double> best(stride,initial[j]);
            for(int i=0;i<n;++i) {
                if(lock(i,j)!=0 || c(i)>cap) continue;
                for(int b=cap;b>=c(i);--b) {
                    const double v=best[b-c(i)]+s(i,j);
                    if(v>best[b]) {best[b]=v;save[i*stride+b]=1;}
                }
            }
            auto& row=menu[j];
            std::vector<Item> hull;
            for(int b=0;b<=cap;++b) {
                if(b && best[b]<=best[b-1]) continue;
                Item u{b,objective(best[b],total[j],power)};
                if(!row.empty() && u.score<=row.back().score) continue;
                row.push_back(u);
                while(hull.size()>1) {
                    const auto a=hull[hull.size()-2],z=hull.back();
                    if((z.score-a.score)*(b-z.cost)>(u.score-z.score)*(z.cost-a.cost)) break;
                    hull.pop_back();
                }
                hull.push_back(u);
            }
            at[j]=row.front();current+=at[j].score;items+=row.size();
            for(size_t h=1;h<hull.size();++h)
                edges.push_back({j,hull[h].cost-hull[h-1].cost,
                                  hull[h].score-hull[h-1].score,hull[h]});
        }
        std::sort(edges.begin(),edges.end(),[](Slope a,Slope b) {
            const Z delta=a.gain*b.step-b.gain*a.step;
            if(delta) return delta>0;
            return a.j<b.j;
        });
        int spare=left;
        for(const auto& e:edges) {
            if(e.step>spare) {denominator=e.step;numerator=e.gain;break;}
            spare-=e.step; current+=e.gain;at[e.j]=e.end;
        }
        upper=current*denominator+spare*numerator;
        std::vector<Item> solution=at;
        lower=current;
        int change=-1;
        Item fill{0,0};
        for(int j=0;j<d;++j) for(Item u:menu[j]) {
            if(u.cost>at[j].cost+spare) break;
            if(current+u.score-at[j].score>lower) {
                change=j; fill=u; lower=current+u.score-at[j].score;
            }
        }
        if(change>=0) solution[change]=fill;
        const Z gap=upper-lower*denominator;
        if(gap<0) throw std::logic_error("Contradictory price and lower bound");
        if(mode!=0) {
            int room=left,maximum=0;
            std::vector<int> open;
            for(int j=0;j<d;++j) {
                auto& row=menu[j];
                if(mode==1) {
                    row.erase(std::remove_if(row.begin(),row.end(),[&](Item u) {
                        Z lost=(at[j].score-u.score)*denominator+numerator*(u.cost-at[j].cost);
                        if(lost<0) throw std::logic_error("Invalid price loss");
                        return lost>gap;
                    }),row.end());
                }
                if(row.empty()) throw std::logic_error("No feasible quotation");
                kept+=row.size();
                room-=row.front().cost; maximum+=row.back().cost-row.front().cost;
                solution[j]=row.front();
                if(row.size()>1) open.push_back(j);
            }
            room=std::min(room,maximum);
            active=int(open.size());
            if(room<0 || Z(room+1)*active>50000000)
                throw std::invalid_argument("Residual document table is too large");
            std::vector<std::uint16_t> trace(Z(room+1)*active);
            std::vector<Z> base(room+1,neg),next(room+1);
            base[0]=0;
            int edge=0;
            for(int h=0;h<active;++h) {
                const auto& row=menu[open[h]];
                const int bound=std::min(room,edge+row.back().cost-row.front().cost);
                std::fill(next.begin(),next.begin()+bound+1,neg);
                for(size_t r=0;r<row.size();++r) {
                    const int used=row[r].cost-row.front().cost;
                    const int cap=std::min(room-used,edge);
                    if(cap<0) break;
                    states+=cap+1;
                    for(int t=0;t<=cap;++t) {
                        if(base[t]==neg) continue;
                        const Z score=base[t]+row[r].score;
                        if(score>next[t+used]) {
                            trace[Z(h)*(room+1)+t+used]=std::uint16_t(r);
                            next[t+used]=score;
                        }
                    }
                }
                base.swap(next);edge=bound;
            }
            int q=int(std::max_element(base.begin(),base.begin()+edge+1)-base.begin());
            for(int h=active-1;h>=0;--h) {
                int j=open[h];
                auto& row=menu[j];
                solution[j]=row[trace[Z(h)*(room+1)+q]];
                q-=solution[j].cost-row.front().cost;
            }
            if(q) throw std::logic_error("Replay of capacity failed");
        }
        for(int j=0;j<d;++j) {
            value+=solution[j].score;
            int size=solution[j].cost;
            charge(j)=floor[j]+size;
            spent+=size;
            for(int i=n-1;i>=0;--i) {
                bool optional=take[j][i*(width[j]+1)+size];
                pick(i,j)=lock(i,j)>0 || optional;
                if(optional) size-=c(i);
            }
            if(size!=0) throw std::logic_error("Unused money inside an efficient option");
        }
        ratio=value*denominator;
        if(ratio>upper || value<lower || spent>cash)
            throw std::logic_error("Inconsistent bill or price bound");
    }
    return py::make_tuple(mask,money,value,spent,upper,denominator,numerator,lower,items,kept,active,states);
}
}
PYBIND11_MODULE(_elastic,m) {m.def("solve",&solve);}
