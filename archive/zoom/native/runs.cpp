// Each target pays only at its final sentence if the whole interval was selected.
// The trailing selected run length, capped at five, is sufficient state.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
namespace py=pybind11;
namespace {
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Vec=std::array<double,6>;
constexpr double NEG=-std::numeric_limits<double>::infinity();

py::tuple collect(const I& centers,const I& book,const D& mass,const I& cost,const std::vector<int>& budgets,double price,int opening){
    if(centers.ndim()!=2||centers.size()==0||book.ndim()!=2||mass.ndim()!=3||cost.ndim()!=1||
        centers.shape(0)!=book.shape(0)||centers.shape(1)!=book.shape(1)||
        centers.shape(0)!=mass.shape(0)||centers.shape(1)!=mass.shape(1)||mass.shape(2)!=15||
        budgets.empty()||budgets[0]<0||!std::is_sorted(budgets.begin(),budgets.end())||
        budgets.back()>8192||price<0||!std::isfinite(price)||opening<0||opening>8192)
        throw std::invalid_argument("Check hypothesis dimensions and budget");
    auto x=centers.unchecked<2>(),b=book.unchecked<2>();
    auto v=mass.unchecked<3>();
    auto c=cost.unchecked<1>();
    const int n=int(centers.shape(0)),m=int(centers.shape(1)),q=int(budgets.size()),cap=budgets.back(),stride=cap+1;
    const int longest=std::min(cap,5*m);
    py::array_t<int> answer({n,q,longest}),spent({n,q}),sites(n);
    py::array_t<double> score({n,q});
    std::fill_n(answer.mutable_data(),answer.size(),-1);
    auto a=answer.mutable_unchecked<3>();
    auto z=score.mutable_unchecked<2>();
    auto u=spent.mutable_unchecked<2>();
    auto l=sites.mutable_unchecked<1>();
    std::vector<int> order(m),pos,id,page;
    std::iota(order.begin(),order.end(),0);
    std::vector<Vec> pay,prev(stride),curr(stride);
    std::vector<std::array<int8_t,6>> parent;
    for(int i=0;i<n;++i){
        std::sort(order.begin(),order.end(),[&](int a,int d){return x(i,a)<x(i,d);});
        pos.clear();id.clear();page.clear();pay.clear();
        for(int j:order){
            int center=x(i,j);
            if(center<2||center>=cost.size()-2||center>1000000000)throw std::invalid_argument("Invalid center");
            for(int t=center-2;t<=center+2;t++){
                if(c(t)<1||c(t)>1000000)throw std::invalid_argument("Cost must be positive");
                if(!pos.empty()&&t<=pos.back())continue;
                pos.push_back(t);page.push_back(b(i,j));pay.push_back(Vec{});
            }
            int base=int(pos.size())-5;
            if(base<0||pos[base]!=center-2||page[base]!=b(i,j))throw std::invalid_argument("Windows cross a boundary");
            int col=0;
            for(int len=1;len<=5;len++)for(int o=0;o<=5-len;o++){
                double p=v(i,j,col++);
                if(!std::isfinite(p)||p<0.)throw std::invalid_argument("Invalid target weight");
                pay[base+o+len-1][len]+=p;
            }
        }
        int count=int(pos.size());
        l(i)=count;
        parent.resize(size_t(count)*stride);
        Vec empty{};empty.fill(NEG);
        for(auto &v:prev)v=empty;
        prev[0][0]=0.;
        int attainable=0;
        for(int j=0;j<count;j++){
            bool continuous=j>0&&pos[j]==pos[j-1]+1&&page[j]==page[j-1];
            Vec reward=pay[j];
            for(int h=1;h<=5;h++)reward[h]+=reward[h-1];
            int unit=c(pos[j]);
            int old=attainable;
            attainable=std::min(cap,attainable+unit+opening);
            for(int g=0;g<=attainable;g++)curr[g]=empty;
            auto p=parent.data()+size_t(j)*stride;
            for(int g=0;g<=old;g++){
                auto &state=prev[g];
                int best=int(std::max_element(state.begin(),state.end())-state.begin());
                if(state[best]==NEG)continue;
                curr[g][0]=state[best];
                p[g][0]=int8_t(best);
                int from=continuous?0:best;
                if(g+unit+opening<=cap&&state[from]!=NEG){
                    int dest=g+unit+opening;
                    curr[dest][1]=state[from]+reward[1]-price;
                    p[dest][1]=int8_t(from);
                }
                if(continuous&&g+unit<=cap){
                    auto &next=curr[g+unit];
                    for(int t=1;t<=5;t++){
                        int e=std::min(t+1,5);
                        double value=state[t]+reward[e];
                        if(value>next[e]){next[e]=value;p[g+unit][e]=int8_t(t);}
                    }
                }
            }
            prev.swap(curr);
        }
        int take=0,best=0,from=0;
        double high=NEG;
        for(int h=0;h<q;h++){
            for(;from<=std::min(budgets[h],attainable);from++)for(int t=0;t<=5;t++){
                if(prev[from][t]>high){take=from;best=t;high=prev[from][t];}
            }
            int g=take,r=best;
            id.clear();
            for(int j=count-1;j>=0;j--){
                int t=parent[size_t(j)*stride+g][r];
                if(r){
                    id.push_back(pos[j]);
                    g-=c(pos[j])+(r==1?opening:0);
                }
                r=t;
            }
            if(r||g||int(id.size())>longest)throw std::logic_error("Invalid traceback");
            std::reverse(id.begin(),id.end());
            z(i,h)=high;u(i,h)=take;
            for(int j=0;j<int(id.size());j++)a(i,h,j)=id[j];
        }
    }
    return py::make_tuple(answer,score,spent,sites);
}
}
PYBIND11_MODULE(_runs,m){m.def("collect",&collect);}
