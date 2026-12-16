// Piecewise linear planning for a nested display at every nonnegative word price.
// Contracts in CARRY and TARIFF constrain visible paragraphs, not their order.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
template<class T> using M=py::array_t<T,py::array::c_style>;
using I=M<int32_t>;
using L=M<int64_t>;
using U=M<uint8_t>;
using Z=int64_t;
using Wide=__int128;
using Tape=std::array<uint8_t,24>;
constexpr int depth[3]={8,16,32}, cap[3]={9,18,36};
constexpr int test[3]={1,3,9}, reach[3]={4,2,1}, exit_weight[3]={2,1,1};
constexpr int Q=65536;
void check(bool valid) {
    if(!valid) throw std::invalid_argument("Check TARIFF inputs or schedule");
}

struct Deal {
    Z a=0, b=0;
    Tape tape{};
};
using Frontier=std::vector<Deal>;

// Input lines have smaller intercepts and larger slopes first along a frontier.
// Compare two nonnegative rational crossing prices exactly.
int cross(const Deal& x,const Deal& y,const Deal& u,const Deal& v) {
    Wide d=Wide(y.a-x.a)*(u.b-v.b)-Wide(v.a-u.a)*(x.b-y.b);
    return d<0?-1:d>0?1:0;
}

Frontier hull(Frontier& items) {
    std::stable_sort(items.begin(),items.end(),[](auto& x,auto& y){
        return x.a<y.a || (x.a==y.a && x.b<y.b);
    });
    Frontier out;
    for(const auto& item:items) {
        if(!out.empty() && item.b>=out.back().b) continue;
        while(out.size()>1 && cross(out[out.size()-2],out.back(),out.back(),item)>=0)
            out.pop_back();
        out.push_back(item);
    }
    check(!out.empty());
    return out;
}

void combine(Frontier& pool,const Frontier& no,const Frontier& yes,
             int t,int j,Z price,int compatible) {
    size_t i=0,k=0;
    while(true) {
        Deal candidate;
        candidate.a=price+no[i].a+yes[k].a;
        candidate.b=no[i].b+yes[k].b;
        for(int pos=0;pos<24;++pos) {
            candidate.tape[pos]=no[i].tape[pos]|yes[k].tape[pos];
        }
        for(int m=0;m<8;++m) if(compatible&(1<<m)) {
            auto& stage=candidate.tape[m*3+t];
            check(stage<16);
            stage=uint8_t((stage<<2)|(j+1));
        }
        pool.push_back(candidate);
        if(i+1==no.size() && k+1==yes.size()) break;
        if(i+1==no.size()) ++k;
        else if(k+1==yes.size()) ++i;
        else {
            int order=cross(no[i],no[i+1],yes[k],yes[k+1]);
            if(order<=0) ++i;
            if(order>=0) ++k;
        }
    }
}

struct Set {
    std::array<uint64_t,8> blocks{};
    void add(int v){blocks[v/64]|=uint64_t(1)<<(v%64);}
    void include(const Set& x){for(int i=0;i<8;++i) blocks[i]|=x.blocks[i];}
    int size() const {
        int n=0;
        for(auto v:blocks) n+=__builtin_popcountll(v);
        return n;
    }
    Z words(const int* length) const {
        Z sum=0;
        for(int i=0;i<8;++i) {
            for(uint64_t a=blocks[i];a;a&=a-1)
                sum+=length[64*i+__builtin_ctzll(a)];
        }
        return sum;
    }
};

struct Entry {
    int stamp=0;
    Frontier plans;
};
struct Solver {
    std::vector<Entry> memo;
    Frontier done{Deal{}};
    int stamp=0, visits=0, peak=0, segments=0;
    int pos[8][8]{}, known[27]{}, parts[27]{};
    Set union_at[3][27];
    Z mass[27]{}, base[3][27]{};
    const int *price=nullptr,*word=nullptr,*p=nullptr;

    Solver():memo(27+27*27+27*27*27) {
        for(int bits=0;bits<8;++bits) for(int m=0;m<8;++m) {
            int v=0;
            for(int j=0;j<3;++j) if(bits&(1<<j)) v+=test[j]*(1+((m>>j)&1));
            pos[bits][m]=v;
            known[v]=bits;
            parts[v]|=1<<m;
        }
    }

    void reset(const int* sets, const int* probability, const int* costs, const int* length) {
        p=probability;
        price=costs;
        word=length;
        ++stamp;
        visits=peak=segments=0;
        for(int t=0;t<3;++t) {
            check(costs[t]>=1 && costs[t]<=384);
            for(int c=0;c<27;++c) {
                union_at[t][c]={};
                mass[c]=base[t][c]=0;
            }
        }
        for(int i=0;i<512;++i) check(length[i]>=1 && length[i]<=1000000);
        for(int m=0;m<8;++m) {
            check(p[m]>0 && p[m]<=Q);
            Set set;
            int k=0;
            for(int t=0;t<3;++t) {
                for(;k<depth[t];++k) {
                    int i=sets[m*32+k];
                    check(i>=0 && i<512 && (k>=3 || i==k));
                    set.add(i);
                }
                check(set.size()==depth[t]);
                Z w=set.words(length);
                for(int bits=0;bits<8;++bits) {
                    int c=pos[bits][m];
                    union_at[t][c].include(set);
                    base[t][c]+=p[m]*w;
                    if(!t) mass[c]+=p[m];
                }
            }
        }
        check(mass[0]==Q);
    }

    const Frontier& solve(int t,int a,int b,int c) {
        if(t==3) return done;
        int idx=t==0?c:t==1?27+b*27+c:27+27*27+(a*27+b)*27+c;
        auto& e=memo[idx];
        if(e.stamp==stamp) return e.plans;
        ++visits;
        Frontier pool;
        auto show=union_at[t][c];
        if(t>0) show.include(union_at[t-1][b]);
        if(t>1) show.include(union_at[0][a]);
        if(show.size()<=cap[t]) {
            Z extra=(mass[c]*show.words(word)-base[t][c])*exit_weight[t];
            check(extra>=0);
            for(auto f:solve(t+1,b,c,c)) {
                f.b+=extra;
                pool.push_back(f);
            }
        }
        for(int j=0;j<3;++j) if(!(known[c]&(1<<j))) {
            int no=c+test[j],yes=no+test[j];
            const auto& left=solve(t,a,b,no);
            const auto& right=solve(t,a,b,yes);
            combine(pool,left,right,t,j,mass[c]*reach[t]*price[j],parts[c]);
        }
        e.plans=hull(pool);
        e.stamp=stamp;
        peak=std::max(peak,int(e.plans.size()));
        segments+=int(e.plans.size());
        return e.plans;
    }

    Frontier fixed() const {
        Frontier pool;
        for(int code=0;code<64;++code) {
            Deal x;
            int seen[3]{}, at[3]{};
            for(int j=0;j<3;++j) {
                int t=(code>>(2*j))&3;
                if(t==3) continue;
                x.a+=Z(Q)*reach[t]*price[j];
                for(int r=t;r<3;++r) seen[r]|=1<<j;
                int shift=2*at[t]++;
                for(int m=0;m<8;++m) x.tape[3*m+t]|=uint8_t((j+1)<<shift);
            }
            bool valid=true;
            for(int m=0;m<8 && valid;++m) {
                Set visible;
                for(int t=0;t<3;++t) {
                    visible.include(union_at[t][pos[seen[t]][m]]);
                    if(visible.size()>cap[t]) {valid=false;break;}
                    x.b+=exit_weight[t]*(p[m]*visible.words(word)-base[t][pos[7][m]]);
                }
            }
            if(valid) {check(x.b>=0); pool.push_back(x);}
        }
        return hull(pool);
    }
};

py::tuple plan(const I& menus,const I& probability,const I& cost,const I& words) {
    check(menus.ndim()==3 && menus.shape(0)>0 && menus.shape(0)<=4096 &&
          menus.shape(1)==8 && menus.shape(2)==32);
    int q=menus.shape(0);
    check(probability.ndim()==2 && probability.shape(0)==q && probability.shape(1)==8);
    check(cost.ndim()==2 && cost.shape(0)==q && cost.shape(1)==3);
    check(words.ndim()==2 && words.shape(0)==q && words.shape(1)==512);
    Solver s;
    I trace({q,5});
    std::vector<Deal> result;
    for(int row=0;row<q;++row) {
        s.reset(menus.data()+row*256,probability.data()+row*8,cost.data()+row*3,words.data()+row*512);
        const auto& all=s.solve(0,0,0,0);
        auto fix=s.fixed();
        auto a=trace.mutable_data()+5*row;
        a[0]=int(all.size());
        a[1]=int(fix.size());
        a[2]=s.visits;
        a[3]=s.peak;
        a[4]=s.segments;
        result.insert(result.end(),all.begin(),all.end());
        result.insert(result.end(),fix.begin(),fix.end());
    }
    int n=int(result.size());
    L line({n,2});
    U route({n,8,3});
    for(int i=0;i<n;++i) {
        line.mutable_data()[i*2]=result[i].a;
        line.mutable_data()[i*2+1]=result[i].b;
        std::copy_n(result[i].tape.data(),24,route.mutable_data()+24*i);
    }
    return py::make_tuple(trace,line,route);
}
}
PYBIND11_MODULE(_tariff,m) {
    m.def("plan",&plan,py::arg("menus").noconvert(),py::arg("probability").noconvert(),
         py::arg("cost").noconvert(),py::arg("words").noconvert());
}
