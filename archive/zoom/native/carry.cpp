// Exact three-test decision trees for a session of three nested displays.
// State encodes a partial assignment and the earlier display commitments.
// Input contains eight hypothetical lists, their prior and lengths only.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
template<class T> using M=py::array_t<T,py::array::c_style>;
using D=M<double>;
using I=M<int32_t>;
using U=M<uint8_t>;
using Show=std::bitset<512>;
constexpr int levels[3]={8,16,32};
constexpr int powers[3]={1,3,9};
constexpr int nodes=27, arms=6;
constexpr double discount[3]={1.,.5,.25};
constexpr int records=nodes+nodes*nodes+nodes*nodes*nodes;
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("Check CARRY inputs");
}
struct Cell {double value=0; int stamp=0, action=0;};

struct Route {
    int asked[3]{};
};
struct Solver {
    std::array<Route,nodes> structure{};
    int idx[8][8]{};
    Show bank[3][nodes];
    double mass[nodes]{}, price[3]{};
    int limit[3]{};
    std::vector<Cell> memo;
    int key=0, count=0;
    bool forget=false;

    Solver():memo(records) {
        for(int known=0;known<8;++known) {
            for(int m=0;m<8;++m) {
                int id=0;
                for(int j=0;j<3;++j) if(known&(1<<j)) id+=powers[j]*(1+((m>>j)&1));
                idx[known][m]=id;
                auto& node=structure[id];
                for(int j=0;j<3;++j) node.asked[j]=(known>>j)&1;
            }
        }
    }

    void reset(const int* sets, const int* costs, const int* slack) {
        for(int j=0;j<3;++j) {
            check(costs[j]>=1 && costs[j]<=100000);
            price[j]=costs[j];
            limit[j]=levels[j]+slack[j];
        }
        for(auto& row:bank) for(auto& x:row) x.reset();
        for(int m=0;m<8;++m) {
            Show members;
            int k=0;
            for(int stage=0;stage<3;++stage) {
                for(;k<levels[stage];++k) {
                    int i=sets[m*32+k];
                    check(i>=0 && i<512 && !members[i] && (k>=3 || i==k));
                    members.set(i);
                }
                for(int known=0;known<8;++known) bank[stage][idx[known][m]]|=members;
            }
        }
    }

    void belief(const double* prior, bool omit) {
        forget=omit;
        ++key;
        count=0;
        std::fill_n(mass, nodes, 0.);
        for(int m=0;m<8;++m) {
            double p=prior?prior[m]:.125;
            check(p>0. && std::isfinite(p));
            for(int known=0;known<8;++known) mass[idx[known][m]]+=p;
        }
        check(std::abs(mass[0]-1.)<1e-10);
    }

    int extent(int t,int a,int b,int c) const {
        auto view=bank[t][c];
        if (!forget && t>0) view|=bank[t-1][b];
        if (!forget && t>1) view|=bank[0][a];
        return int(view.count());
    }

    static int index(int t,int a,int b,int c) {
        return t==0?c:(t==1?nodes+nodes*b+c:nodes+nodes*nodes+(nodes*a+b)*nodes+c);
    }

    double value(int t,int a,int b,int c) {
        if(t==3) return 0.;
        auto& e=memo[index(t,a,b,c)];
        if(e.stamp==key) return e.value;
        ++count;
        double best=std::numeric_limits<double>::infinity();
        int action=-1;
        if(extent(t,a,b,c)<=limit[t]) {
            best=value(t+1,b,c,c);
        }
        for(int j=0;j<3;++j) if (!structure[c].asked[j]) {
            int x=c+powers[j], y=x+powers[j];
            double pay=discount[t]*mass[c]*price[j]+value(t,a,b,x)+value(t,a,b,y);
            if(pay<best) {
                best=pay;
                action=j;
            }
        }
        check(std::isfinite(best));
        e={best,key,action};
        return best;
    }

    int fixed() const {
        // Four deadlines per judgment, with 3 meaning "never".
        double best=std::numeric_limits<double>::infinity();
        int winner=-1;
        for(int k=0;k<64;++k) {
            int known[3]{};
            double payment=0;
            for(int j=0;j<3;++j) {
                int when=(k>>(2*j))&3;
                if(when<3) payment+=discount[when]*price[j];
                for(int i=when;i<3;++i) known[i]|=1<<j;
            }
            if(payment>=best) continue;
            bool good=true;
            for(int m=0;m<8 && good;++m) {
                int a=0,b=0;
                for(int t=0;t<3;++t) {
                    int c=idx[known[t]][m];
                    if(extent(t,a,b,c)>limit[t]) {good=false;break;}
                    a=b;
                    b=c;
                }
            }
            if(good) {best=payment;winner=k;}
        }
        check(winner>=0);
        return winner;
    }

    int simple(int mode,int t,int a,int b,int c) const {
        const int size=extent(t,a,b,c);
        if (size<=limit[t]) return -1;
        int which=-1;
        double best=-std::numeric_limits<double>::infinity();
        for(int j=0;j<3;++j) if(!structure[c].asked[j]) {
            int x=c+powers[j], y=x+powers[j];
            double p=mass[x]*(size-extent(t,a,b,x))+mass[y]*(size-extent(t,a,b,y));
            double gain=mode==3?-price[j]:p/price[j];
            if (gain>best || (gain==best && price[j]<price[which])) {
                best=gain;
                which=j;
            }
        }
        check(which>=0);
        return which;
    }

    void trace(uint8_t* result,int mode,int deadlines) {
        for(int m=0;m<8;++m) {
            int a=0,b=0,c=0;
            for(int t=0;t<3;++t) {
                auto route=result+(m*3+t)*3;
                int used=0;
                if(mode==0 || mode==1) {
                    for(int j=0;j<3;++j) if(((deadlines>>(2*j))&3)==t) {
                        route[used++]=j+1;
                        c+=powers[j]*(1+((m>>j)&1));
                    }
                } else {
                    for(;;) {
                        int action=-1;
                        if(mode==2 || mode==5) {
                            auto& e=memo[index(t,a,b,c)];
                            check(e.stamp==key);
                            action=e.action;
                        } else action=simple(mode,t,a,b,c);
                        if(action<0) break;
                        check(used<3 && !structure[c].asked[action]);
                        route[used++]=action+1;
                        c+=powers[action]*(1+((m>>action)&1));
                    }
                }
                check(extent(t,a,b,c)<=limit[t]);
                a=b;
                b=c;
            }
        }
    }
};

py::tuple plan(const I& lists,const D& beliefs,const I& cost,const I& slack) {
    check(lists.ndim()==3 && lists.shape(1)==8 && lists.shape(2)==32);
    check(lists.shape(0)>0 && lists.shape(0)<=100000);
    int q=lists.shape(0);
    check(beliefs.ndim()==2 && beliefs.shape(0)==q && beliefs.shape(1)==8);
    check(cost.ndim()==2 && cost.shape(0)==q && cost.shape(1)==3);
    check(slack.ndim()==1 && slack.shape(0)==3);
    for(int j=0;j<3;++j) check(slack.data()[j]>=0 && slack.data()[j]<=480 &&
                                        (j==0 || slack.data()[j]>=slack.data()[j-1]));
    U routes({q,arms,8,3,3});
    D audit({q,5});
    std::fill_n(routes.mutable_data(),routes.size(),0);
    Solver s;
    for(int row=0;row<q;++row) {
        s.reset(lists.data()+row*256,cost.data()+row*3,slack.data());
        auto r=routes.mutable_data()+row*arms*72;
        auto out=audit.mutable_data()+row*5;
        auto p=beliefs.data()+row*8;
        s.belief(p,false);
        out[0]=s.value(0,0,0,0);
        out[1]=s.count;
        s.trace(r,0,0);
        s.trace(r+72,1,s.fixed());
        for(int j=2;j<=4;++j) s.trace(r+72*j,j,0);
        s.belief(nullptr,false);
        out[2]=s.value(0,0,0,0);
        s.trace(r+72*5,5,0);
        s.belief(p,true);
        out[3]=s.value(0,0,0,0);
        out[4]=s.count;
    }
    return py::make_tuple(routes,audit);
}
}

PYBIND11_MODULE(_carry,m) {
    m.def("plan",&plan,py::arg("lists").noconvert(),py::arg("beliefs").noconvert(),
         py::arg("cost").noconvert(),py::arg("slack").noconvert());
}
