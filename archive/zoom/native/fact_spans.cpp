// Sum and maximum of valid same-sentence start/end pairs. No subtraction of close prefix sums.
#include <pybind11/numpy.h>
#include <limits>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace py = pybind11;
namespace {
using Scores = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Lines = py::array_t<int, py::array::c_style | py::array::forcecast>;
constexpr double missing=-std::numeric_limits<double>::infinity();

struct Sum {
    double high=missing;
    double mass=0.;
    int pos=-1;
    Sum()=default;
    Sum(double x, int i): high(x), mass(1.), pos(i) {}
    double total() const { return mass>0 ? high+std::log(mass) : missing; }
};
Sum joint(const Sum& a,const Sum& b) {
    if (a.pos==-1) return b;
    if (b.pos==-1) return a;
    if (a.high>b.high || (a.high==b.high && a.pos<=b.pos)) {
        Sum r=a;
        r.mass+=b.mass*std::exp(b.high-a.high);
        return r;
    }
    Sum r=b;
    r.mass+=a.mass*std::exp(a.high-b.high);
    return r;
}

struct Stack {
    struct Entry { double value; int index; Sum combined; };
    std::vector<Entry> values;
    Sum all() const { return values.empty() ? Sum() : values.back().combined; }
    void add(double x, int i) { values.push_back({x,i,joint(all(),Sum(x,i))}); }
};
struct Queue {
    Stack a,b;
    void push(double x,int j) { a.add(x,j); }
    void pop(){
        if(b.values.empty()){
            while(!a.values.empty()){
                const auto& t=a.values.back();
                b.add(t.value,t.index);
                a.values.pop_back();
            }
        }
        if(b.values.empty()) throw std::logic_error("Empty window");
        b.values.pop_back();
    }
    Sum current() const { return joint(a.all(),b.all()); }
};

Scores evaluate_spans(const Scores& scores, const Lines& lines, int count, int width, double temp, bool brute) {
    if(scores.ndim()!=2 || scores.shape(1)!=2 || lines.ndim()!=1 ||
       lines.size()!=scores.shape(0) || lines.size()>std::numeric_limits<int>::max() ||
       count<0 || width<=0 || !(temp>0 && std::isfinite(temp)))
        throw std::invalid_argument("Check article axes, width and temperature");
    auto z=scores.unchecked<2>();
    auto s=lines.unchecked<1>();
    Scores out({count,11});
    auto a=out.mutable_unchecked<2>();
    for(int k=0;k<count;k++){
        for(int p=0;p<11;p++) a(k,p)=(p==0)?0.:((p==3||p==4||p>=9)?-1.:missing);
    }
    int prev=-1;
    for(int i=0;i<lines.size();){
        int k=s(i);
        if(k==-1) { ++i; continue; }
        if(k<=prev || k<0 || k>=count) throw std::invalid_argument("Non-contiguous sentence");
        prev=k;
        int stop=i;
        while(stop<lines.size() && s(stop)==k) ++stop;
        Queue w;
        Sum full, start, end;
        double best=missing;
        int left=-1, right=-1;
        auto accept=[&](Sum value, int j){
            if (value.high>best || (value.high==best && value.pos<left)){
                best=value.high;
                left=value.pos;
                right=j;
            }
            full=joint(full,value);
        };
        for(int j=i;j<stop;j++){
            double x=z(j,0)/temp, y=z(j,1)/temp;
            if(!std::isfinite(x) || !std::isfinite(y) ||
               std::abs(x)>1e100 || std::abs(y)>1e100)
                throw std::invalid_argument("Invalid scaled score");
            start=joint(start,Sum(x,j));
            end=joint(end,Sum(y,j));
            if(!brute){
                w.push(x,j);
                if(j-i>=width) w.pop();
                Sum value=w.current();
                value.high+=y;
                accept(value,j);
            } else {
                for(int h=std::max(i,j-width+1);h<=j;h++){
                    accept(Sum(z(h,0)/temp+y,h),j);
                }
            }
        }
        a(k,0)=stop-i;
        a(k,1)=full.total();
        a(k,2)=best;
        a(k,3)=left;
        a(k,4)=right;
        a(k,5)=start.high;
        a(k,6)=end.high;
        a(k,7)=start.total();
        a(k,8)=end.total();
        a(k,9)=start.pos;
        a(k,10)=end.pos;
        i=stop;
    }
    return out;
}
}
PYBIND11_MODULE(_fact_spans,m){m.def("read",&evaluate_spans);}
