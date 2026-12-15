// Multiple-choice knapsack with an exact rational shadow price and reduced-cost pruning.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace py = pybind11;
namespace {
using Int = std::int64_t;
using Matrix = py::array_t<int, py::array::c_style | py::array::forcecast>;
constexpr Int NEG = std::numeric_limits<Int>::min() / 4;

struct Unit { int cost, value, index; };
struct Edge { int row, num, den; Unit next; };

py::tuple allocate(const Matrix& values, const Matrix& charges, int quota, int mode) {
    if (values.ndim()!=2 || charges.ndim()!=2 || values.size()==0 ||
        values.shape(0)!=charges.shape(0) || values.shape(1)!=charges.shape(1) ||
        values.shape(0)>65536 || values.shape(1)>255 || quota<0 || quota>100000000 ||
        mode<0 || mode>2) throw std::invalid_argument("Check sizes, costs or mode");
    const int n=values.shape(0), m=values.shape(1);
    auto v=values.unchecked<2>(), c=charges.unchecked<2>();
    std::vector<std::vector<Unit>> options(n);
    std::vector<Edge> segments;
    std::vector<Unit> current(n);
    Int used=0, earned=0;
    for (int i=0;i<n;++i) {
        std::vector<Unit> list, hull;
        for (int j=0;j<m;++j) {
            if (c(i,j)<0 || c(i,j)>8192 || std::abs(Int(v(i,j)))>(1<<25))
                throw std::invalid_argument("Coefficient outside safe range");
            list.push_back({c(i,j),v(i,j),j});
        }
        std::sort(list.begin(),list.end(),[](Unit a, Unit b){
            if (a.cost!=b.cost) return a.cost<b.cost;
            if (a.value!=b.value) return a.value>b.value;
            return a.index<b.index;
        });
        auto& kept=options[i];
        for (Unit a:list) {
            if (!kept.empty() && kept.back().value>=a.value) continue;
            kept.push_back(a);
            while (hull.size()>1) {
                Unit b=hull.back(), first=hull[hull.size()-2];
                if (Int(b.value-first.value)*(a.cost-b.cost) >
                    Int(a.value-b.value)*(b.cost-first.cost)) break;
                hull.pop_back();
            }
            hull.push_back(a);
        }
        current[i]=hull.front();
        used+=current[i].cost;
        earned+=current[i].value;
        for (size_t j=1;j<hull.size();++j) {
            Unit a=hull[j-1], b=hull[j];
            segments.push_back({i,b.value-a.value,b.cost-a.cost,b});
        }
    }
    if (used>quota) throw std::invalid_argument("Minimum actions do not fit");
    std::sort(segments.begin(),segments.end(),[](const Edge& a,const Edge& b){
        Int delta=Int(a.num)*b.den - Int(b.num)*a.den;
        if (delta) return delta>0;
        if (a.row!=b.row) return a.row<b.row;
        return a.next.cost<b.next.cost;
    });
    Int num=0, den=1;
    for (const Edge& s:segments) {
        if (used+s.den>quota) {num=s.num; den=s.den; break;}
        used+=s.den;
        earned+=s.num;
        current[s.row]=s.next;
    }
    const Int upper=earned*den+num*(quota-used);
    std::vector<int> choice(n), rounded(n);
    int better=-1, improvement=0, option=0;
    for (int i=0;i<n;++i) {
        rounded[i]=current[i].index;
        for (Unit a:options[i]) {
            if (a.cost-current[i].cost>quota-used) break;
            if (a.value-current[i].value>improvement) {
                better=i; option=a.index; improvement=a.value-current[i].value;
            }
        }
    }
    if (better>=0) rounded[better]=option;
    const Int lb=earned+improvement;
    const Int gap=upper-lb*den;
    if (gap<0) throw std::logic_error("Negative dual gap");
    Int states=0;
    int remaining=quota, active=0, candidates=0;
    if (mode==0) choice=rounded;
    else {
        std::vector<int> rows;
        int maximum=0;
        for (int i=0;i<n;++i) {
            auto& list=options[i];
            Unit best=current[i];
            if (mode==1) {
                auto tail=std::remove_if(list.begin(),list.end(),[&](Unit a){
                    Int loss=Int(best.value-a.value)*den+num*(a.cost-best.cost);
                    if (loss<0) throw std::logic_error("Invalid price");
                    return loss>gap;
                });
                list.erase(tail,list.end());
            }
            remaining-=list.front().cost;
            maximum+=list.back().cost-list.front().cost;
            candidates+=list.size();
            choice[i]=list.front().index;
            if (list.size()>1) rows.push_back(i);
        }
        active=rows.size();
        remaining=std::min(maximum,remaining);
        if (remaining<0 || Int(remaining+1)*active>200000000 || remaining>5000000)
            throw std::invalid_argument("Residual DP exceeds memory limit");
        int width=remaining+1;
        std::vector<std::uint8_t> back(size_t(active)*width);
        std::vector<Int> prev(width,NEG),next(width,NEG);
        prev[0]=0;
        int high=0;
        for (int j=0;j<active;++j) {
            int i=rows[j];
            const auto& group=options[i];
            Unit first=group.front();
            int bound=std::min(remaining,high+group.back().cost-first.cost);
            std::fill(next.begin(),next.begin()+bound+1,NEG);
            auto* trace=back.data()+size_t(j)*width;
            for (Unit a:group) {
                int spent=a.cost-first.cost;
                if (spent>remaining) break;
                int cap=std::min(high,remaining-spent);
                states+=cap+1;
                for (int k=0;k<=cap;++k) {
                    if (prev[k]==NEG) continue;
                    Int score=prev[k]+a.value-first.value;
                    if (score>next[k+spent]) {
                        next[k+spent]=score;
                        trace[k+spent]=a.index;
                    }
                }
            }
            prev.swap(next);
            high=bound;
        }
        int spent=std::max_element(prev.begin(),prev.begin()+high+1)-prev.begin();
        for (int j=active-1;j>=0;--j) {
            int i=rows[j];
            int a=back[size_t(j)*width+spent];
            choice[i]=a;
            spent-=c(i,a)-options[i].front().cost;
            if (spent<0) throw std::logic_error("Invalid trace");
        }
        if (spent) throw std::logic_error("Invalid starting point");
    }
    Int total=0, cost=0;
    for (int i=0;i<n;++i) {total+=v(i,choice[i]);cost+=c(i,choice[i]);}
    if (total<lb || total*den>upper || cost>quota) throw std::logic_error("Infeasible solution");
    return py::make_tuple(choice,total,cost,upper,den,num,lb,active,candidates,remaining,states);
}
}
PYBIND11_MODULE(_allowance,m) {m.def("allocate",&allocate);}
