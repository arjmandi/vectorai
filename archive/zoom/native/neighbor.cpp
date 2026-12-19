// Offline measurement only. Compute all corrections, then ask what each rule
// would have opened. No live reader calls this code.
#include "neighbor.h"
#include <map>
#include <utility>

namespace {
using namespace nn;

struct Cell {
    int live,band;
    float high;
};

struct Path {
    int length=0;
    float base[R];
    std::vector<Cell> history;
    std::array<std::vector<int>,3> minimum;
    double bias=0,full=0;

    Path(const Inputs& q,int g) {
        int begin=q.data.end[g];
        length=q.data.end[g+1]-begin;
        bias=q.bias[g];
        check(std::isfinite(bias));
        history.resize(length*R);
        for(auto& row:minimum) row.assign(length,Infinity);
        int ids[MaxWidth];
        float c[MaxWidth];
        double sum=0;
        for(int j=0;j<R;++j) {
            float h=base[j]=q.start(g,j);
            for(int i=0;i<length;++i) {
                c[i]=q.cheap(begin+i,j);
                ids[i]=i;
            }
            std::sort(ids,ids+length,[&](int a,int b){return ahead(c[a],a,c[b],b);});
            float bound=length ? std::max(h,c[ids[0]]) : h;
            for(int i=0;i<length;++i) {
                int e=ids[i];
                auto& cell=history[j*length+i];
                cell.live=price(h,c[e]);
                cell.band=price(bound,c[e]);
                minimum[Live][e]=std::min(minimum[Live][e],cell.live);
                minimum[Band][e]=std::min(minimum[Band][e],cell.band);
                minimum[Rank][e]=std::min(minimum[Rank][e],i+1);
                h=std::max(h,q.detail(begin+e,j,c[e]));
                cell.high=h;
            }
            sum+=h;
        }
        for(auto& row:minimum) std::sort(row.begin(),row.end());
        full=sum/R+bias;
        check(std::isfinite(full));
    }
    int distinct(int mode,int t) const {
        auto& mask=minimum[mode];
        return int(std::upper_bound(mask.begin(),mask.end(),t)-mask.begin());
    }
    int limit(int mode,int j,int t) const {
        if(mode==Rank) return std::min(length,t);
        int a=0, b=length;
        while(a<b) {
            int m=(a+b)/2;
            auto& x=history[j*length+m];
            if((mode==Live ? x.live : x.band)<=t) a=m+1;
            else b=m;
        }
        return a;
    }
    double get(int mode,int t,int& pairs) const {
        double sum=0;
        pairs=0;
        for(int j=0;j<R;++j) {
            int k=limit(mode,j,t);
            pairs+=k;
            sum+=(k ? history[j*length+k-1].high : base[j]);
        }
        return sum/R+bias;
    }
    int need(int mode,int id,double other,int rival) const {
        check(ahead(full,id,other,rival));
        int lo=0,hi=0;
        if(length) {
            if(mode==Rank) hi=length;
            else for(int j=1;j<=R;++j) {
                auto& x=history[j*length-1];
                hi=std::max(hi,mode==Live ? x.live : x.band);
            }
        }
        while(lo<hi) {
            int m=(lo+hi)/2, unused=0;
            if(ahead(get(mode,m,unused),id,other,rival)) hi=m;
            else lo=m+1;
        }
        return lo;
    }
};

struct Batch {
    std::vector<double> value;
    std::vector<int> pairs,distinct;
    Batch(const std::vector<Path>& paths,int mode,int t) {
        for(auto& p:paths) {
            int k=0;
            value.push_back(p.get(mode,t,k));
            pairs.push_back(k);
            distinct.push_back(p.distinct(mode,t));
        }
    }
};

struct Trace {
    int groups;
    std::vector<int> ids,idx;
    std::vector<Path> paths;
    Trace(const Record& d,I which,F c,F a,F z,D b,F t) {
        Inputs q(d,c,a,z,b,t);
        groups=d.groups;
        check(which.ndim()==1 && which.size()>=1 && which.size()<=MaxMenu);
        idx.assign(groups,-1);
        for(int i=0;i<which.size();++i) {
            int g=which.data()[i];
            check(g>=0 && g<groups && idx[g]<0);
            ids.push_back(g);
            idx[g]=i;
            paths.emplace_back(q,g);
        }
    }
    py::tuple point(int mode,int t) const {
        check(mode>=0 && mode<3 && t>=0 && t<Infinity);
        Batch run(paths,mode,t);
        D value(paths.size()); I pairs(paths.size()),distinct(paths.size());
        std::copy(run.value.begin(),run.value.end(),value.mutable_data());
        std::copy(run.pairs.begin(),run.pairs.end(),pairs.mutable_data());
        std::copy(run.distinct.begin(),run.distinct.end(),distinct.mutable_data());
        return py::make_tuple(value,pairs,distinct);
    }
    I need(I winner,D full) const {
        check(ids.size()==MaxMenu && winner.ndim()==1 && winner.size()>=97 &&
              winner.size()<=groups && full.ndim()==1 && full.size()==groups);
        auto w=winner.data();
        auto f=full.data();
        std::vector<bool> used(groups);
        for(int i=0;i<winner.size();++i) {
            check(w[i]>=0 && w[i]<groups && !used[w[i]] && std::isfinite(f[w[i]]));
            used[w[i]]=true;
            if(i) check(ahead(f[w[i-1]],w[i-1],f[w[i]],w[i]));
        }
        for(int i=0;i<MaxMenu;++i) check(paths[i].full==f[ids[i]]);
        I out({3,4,3});
        for(int m=0;m<3;++m) {
            for(int cut=0;cut<3;++cut) {
                for(int s=0;s<4;++s) {
                    const int u[4]={0,3,4,6};
                    int t=0;
                    for(int i=0;i<K[cut];++i) {
                        int g=w[i],l=idx[g];
                        if(l<0 || l>=M[cut]) { t=Infinity; break; }
                        int other=w[s==0 ? i+1 : count(K[cut],u[s])];
                        t=std::max(t,paths[l].need(m,g,f[other],other));
                    }
                    out.mutable_data()[(m*4+s)*3+cut]=t;
                }
            }
        }
        return out;
    }
    py::tuple run(I menu) const {
        check(ids.size()==MaxMenu && menu.ndim()==2 && menu.shape(1)==4 &&
              menu.shape(0)>=1 && menu.shape(0)<=512);
        int n=menu.shape(0);
        I order({n,43}),stats({n,3,11});
        std::map<std::pair<int,int>,Batch> cache;
        auto at=[&](int mode,int t)->const Batch& {
            return cache.try_emplace(std::make_pair(mode,t),paths,mode,t).first->second;
        };
        for(int r=0;r<n;++r) {
            Plan plan(menu.data()+4*r);
            auto& first=at(plan.mode,plan.first);
            auto& last=at(plan.mode,plan.t);
            bool already[MaxMenu]={};
            int cursor=43*r;
            for(int s=0;s<3;++s) {
                int k=K[s],m=M[s],b=(plan.u ? count(k,plan.u) : m);
                int pool[MaxMenu];
                bool chosen[MaxMenu]={};
                std::iota(pool,pool+m,0);
                if(plan.u) {
                    std::nth_element(pool,pool+b,pool+m,[&](int a,int j) {
                        return ahead(first.value[a],ids[a],first.value[j],ids[j]);
                    });
                }
                std::partial_sort(pool,pool+k,pool+b,[&](int a,int j) {
                    return ahead(last.value[a],ids[a],last.value[j],ids[j]);
                });
                for(int i=0;i<b;++i) chosen[pool[i]]=true;
                int exact=0;
                for(int i=0;i<k;++i) {
                    int j=pool[i];
                    order.mutable_data()[cursor++]=ids[j];
                    exact+=int(last.value[j]==paths[j].full);
                }
                int* row=stats.mutable_data()+(3*r+s)*11;
                std::fill(row,row+11,0);
                for(int i=0;i<m;++i) {
                    auto& active=chosen[i] ? last : first;
                    already[i]|=chosen[i];
                    auto& total=already[i] ? last : first;
                    row[0]+=paths[i].length;
                    row[1]+=active.pairs[i];
                    row[2]+=active.distinct[i];
                    row[3]+=total.pairs[i];
                    row[4]+=total.distinct[i];
                    row[5]+=first.pairs[i];
                    row[6]+=first.distinct[i];
                    row[7]+=(active.distinct[i]>0);
                }
                row[8]=exact;
                row[9]=b;
                row[10]=plan.u && plan.first<plan.t ? 2 : 1;
            }
        }
        return py::make_tuple(order,stats);
    }
};
}

PYBIND11_MODULE(_neighbor,m) {
    py::class_<nn::Record>(m,"Record")
        .def(py::init<nn::I,nn::I,int,nn::B,nn::F,nn::F>())
        .def("size",&nn::Record::size);
    py::class_<Trace>(m,"Trace")
        .def(py::init<const nn::Record&,nn::I,nn::F,nn::F,nn::F,nn::D,nn::F>())
        .def("point",&Trace::point)
        .def("need",&Trace::need)
        .def("run",&Trace::run);
}
