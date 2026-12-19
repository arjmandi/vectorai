// Paid integer-law experiments. Controls use the same normalized logits.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <chrono>
#include <string>
#include "holly_grid.hpp"

namespace py=pybind11;
namespace {
using namespace holly;
using Clock=std::chrono::steady_clock;
using Tick=Clock::time_point;
template<class T> using In=py::array_t<T,py::array::c_style | py::array::forcecast>;
double elapsed(Tick start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
py::tuple inspect_grid(In<Mass> p,int width,int step) {
    demand(p.ndim()==2 && p.shape(0)==p.shape(1) && p.shape(0)>0 && p.shape(0)<=512);
    demand(width>=1 && width<=1024);
    int n=int(p.shape(0));
    auto x=p.unchecked<2>();
    for (int i=0;i<n;i++) for (int j=0;j<n;j++)
        if (j<i || j-i>=width) demand(x(i,j)==0);
    Grid grid(n,width,step);
    grid.write([&](int i,int j) {return x(i,j-1);});
    std::vector<std::array<Mass,4>> values;
    for (int i=0;i<n;i++) for (int j=i+1;j<=n;j++) {
        auto [lo,hi]=grid.bounds(i,j,false);
        auto [a,b]=grid.bounds(i,j,true);
        values.push_back({lo,hi,a,b});
    }
    return py::make_tuple(grid.slots(),grid.entries,values);
}
struct Books {
    std::vector<Interval> intervals;
    Menu menu;
    Books(std::vector<Interval> runs,std::vector<List> members,List docs,const Masks& allowed,Masks sub)
        :intervals(std::move(runs)),menu(std::move(members),std::move(docs),allowed,std::move(sub)) {
        demand(int(intervals.size())==menu.r);
        for (int k=0;k<menu.r;k++) {
            demand(intervals[k][0]==menu.passage[k] && (!k || intervals[k-1]<intervals[k]));
        }
    }
    py::tuple measure(In<double> x, List ptr, In<double> bias,In<double> length,
                      double z, int mode,In<double> prob,List steps,int rotation) const {
        auto start=Clock::now();
        demand(x.ndim()==2 && x.shape(1)==4 && x.shape(0)>0 && x.shape(0)<=1000000);
        int m=int(bias.size()),w=int(length.size()),count=menu.r;
        demand(m>=1 && m<=8 && bias.ndim()==1 && length.ndim()==1 && rotation>=0);
        demand(int(ptr.size())==m+1 && ptr.front()==0 && ptr.back()==x.shape(0));
        demand(prob.ndim()==1 && prob.size()==m && !steps.empty());
        std::vector<Law> laws;
        List offsets(m+1);
        Mass possible=0;
        int offset=0;
        for (int i=0;i<m;i++) {
            demand(ptr[i]>=0 && ptr[i+1]<=ptr.back() && ptr[i+1]>ptr[i]);
            int n=ptr[i+1]-ptr[i];
            laws.emplace_back(x.data()+4*ptr[i],n,length.data(),w,bias.data()[i],z,mode);
            possible+=laws.back().possible();
            while (offset<count && intervals[offset][0]==i) {
                auto [j,l,r]=intervals[offset++];
                demand(0<=l && l<r && r<=n && r-l<=w);
            }
            offsets[i+1]=offset;
        }
        demand(offset==count);
        double prepare=elapsed(start);
        py::dict common;
        common["prepare"]=prepare;
        common["words"]=x.shape(0);
        common["coefficients"]=x.size()+length.size()+bias.size()+1;
        common["possible"]=possible;
        common["runs"]=count;
        common["views"]=menu.m;
        auto get=[&](int k) {
            auto [i,l,r]=intervals[k];
            return laws[i].exact(l,r);
        };
        auto price=[&](int k) {return triangle(intervals[k][2]-intervals[k][1]);};
        auto solve=[&](const Records& weights,const Records& caps) {
            Records values(menu.m);
            for (int i=0;i<menu.m;i++) values[i]=menu.units(i,weights,caps)/divisor;
            auto [best,gap]=menu.maximize(values,values,values);
            return std::make_tuple(values,best,gap);
        };
        Records unlimited(m,ceiling), scores, truth;
        Mass gap=0, visits=0;
        Path winner{};
        for (int k=0;k<2;k++) {
            bool sweep=(k+rotation)%2==0;
            auto begin=Clock::now();
            Records values(count);
            Mass calls=0;
            if (sweep) {
                for (int i=0;i<m;i++)
                    calls+=laws[i].sweep(intervals,offsets[i],offsets[i+1],values);
                visits=calls;
            } else {
                for (int j=0;j<count;j++) {
                    values[j]=get(j);
                    calls+=price(j);
                }
            }
            auto [credit,path,diff]=solve(values,unlimited);
            double dur=elapsed(begin);
            common[sweep?"sweep_sec":"separate_sec"]=dur;
            common[sweep?"sweep_atoms":"separate_atoms"]=calls;
            if (!k) {truth=std::move(values);scores=std::move(credit);winner=path;gap=diff;}
            else demand(truth==values && scores==credit && winner==path && gap==diff);
        }
        demand(visits<=possible);
        common["margin"]=gap;
        py::list readings;
        auto try_rule=[&](const std::string& rule,int step,const Records& caps,
                          const Records& lo,const Records& hi,bool shared,
                          Mass slots,Mass entries,double build,double bound) {
            auto begin=Clock::now();
            Mass charged=0;
            auto out=menu.search(caps,lo,hi,divisor,shared,[&](int k) {
                charged+=price(k);
                return get(k);
            });
            double dur=elapsed(begin);
            demand(out.path==winner);
            if (step==1) demand(!out.unresolved && out.purchased.empty());
            // These are audits, never inputs to search.
            for (int k=0;k<count;k++) demand(lo[k]<=truth[k] && truth[k]<=hi[k]);
            auto [low,lower,l_gap]=solve(lo,caps);
            auto [high,upper,u_gap]=solve(hi,caps);
            int uncertain=0;
            Mass span=0;
            for (int i=0;i<menu.m;i++) {
                demand(low[i]<=scores[i] && scores[i]<=high[i]);
                span+=high[i]-low[i];
                uncertain+=high[i]>low[i];
            }
            Mass loss=0,cost=0;
            for (int j=0;j<3;j++) {
                loss+=scores[winner[j]]-scores[lower[j]];
                cost+=scores[winner[j]]-scores[upper[j]];
            }
            demand(loss>=0 && cost>=0);
            py::dict row;
            row["rule"]=rule;row["step"]=step;row["slots"]=slots;row["entries"]=entries;
            row["unresolved"]=out.unresolved;row["uncertain"]=uncertain;row["spread"]=span;
            row["lower_same"]=int(lower==winner);row["upper_same"]=int(upper==winner);
            row["lower_loss"]=loss;row["upper_loss"]=cost;
            row["rounds"]=out.rounds;row["comparisons"]=out.tests;row["early"]=out.early;
            row["purchased"]=out.purchased.size();row["reused"]=out.reused;
            row["initial"]=int(out.purchased.empty());row["added_atoms"]=charged;
            row["total_atoms"]=charged+(step?possible:0);
            row["wrong"]=int(out.path!=winner);
            row["write_sec"]=build;row["bound_sec"]=bound;
            row["search_sec"]=dur;row["total_sec"]=build+bound+dur;
            readings.append(py::make_tuple(row,lower,upper,out.purchased));
        };
        auto empty_start=Clock::now();
        Records caps(m),low(count),high(count);
        for (int i=0;i<m;i++) {
            double q=prob.data()[i];
            demand(q>=0 && q<=1.000001);
            // The numerical passage probability is already available with normalization.
            // 2048 extra units exceed the largest tested discrepancy. Assert this below.
            caps[i]=Mass(std::ceil(q*scale))+2048;
        }
        for (int k=0;k<count;k++) high[k]=caps[menu.passage[k]];
        double no_grid=elapsed(empty_start);
        try_rule("empty",0,caps,low,high,false,0,0,0.,no_grid);
        for (int step:steps) {
            auto begin=Clock::now();
            std::vector<Grid> grids;
            grids.reserve(m);
            Mass slots=0,stored=0;
            Records totals(m);
            for (int i=0;i<m;i++) {
                const Law& law=laws[i];
                grids.emplace_back(law.n,law.w,step);
                auto& grid=grids.back();
                grid.write([&](int a,int b) {return law.atom(a,b);});
                slots+=grid.slots();
                stored+=grid.entries;
                totals[i]=grid.s.back();
                demand(totals[i]<=caps[i] && caps[i]-totals[i]<=law.possible()+4096);
            }
            double build=elapsed(begin);
            for (int u=0;u<2;u++) {
                bool ordered=(rotation+u)%2;
                auto estimate=Clock::now();
                Records left(count),right(count);
                for (int k=0;k<count;k++) {
                    auto [i,l,r]=intervals[k];
                    std::tie(left[k],right[k])=grids[i].bounds(l,r,ordered);
                }
                double read=elapsed(estimate);
                if (!ordered) try_rule("basic",step,totals,left,right,false,slots,stored,build,read);
                else for (int g=0;g<2;g++) {
                    bool shared=(rotation+g)%2;
                    try_rule(shared?"shared":"ordered",step,totals,left,right,shared,slots,stored,build,read);
                }
            }
        }
        return py::make_tuple(common,scores,winner,readings);
    }
};
}
PYBIND11_MODULE(_holly_books,m) {
    m.def("inspect_grid",&inspect_grid);
    py::class_<Books>(m,"Books")
        .def(py::init<std::vector<Interval>,std::vector<List>,List,const Masks&,Masks>())
        .def("measure",&Books::measure);
}
