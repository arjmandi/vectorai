// Coupled interval covers. Every charge is integral. No voter data is used.
#include "anise.cpp"
#include <cstdint>
#include <set>

namespace {
constexpr int scale=1<<24;
constexpr int penalty=3*scale+1;
using Tuple=std::array<int,3>;
using Quotes=std::vector<Pieces>;

int length(const Pieces& u) {
    int t=0;
    for (auto v:u) t+=v.second-v.first;
    return t;
}

int minimum_cost(Pieces u, const Pieces& pin, int limit) {
    u.insert(u.end(),pin.begin(),pin.end());
    if (u.empty()) return 0;
    std::sort(u.begin(),u.end());
    int begin=u[0].first, end=u[0].second;
    Seq gaps;
    for (auto z:u) {
        if (z.first>end) gaps.push_back(z.first-end);
        end=std::max(end,z.second);
    }
    std::sort(gaps.rbegin(),gaps.rend());
    int v=end-begin;
    for (int j=0;j<limit-1 && j<int(gaps.size());++j) v-=gaps[j];
    return v;
}

int total(Tuple x) {
    return x[0]+x[1]+x[2];
}

// Exhaustive over useful openings and closings, including the forced intervals.
// Within one room use only nonempty contiguous rewards, and at most 'limit' runs.
struct Oracle {
    int limit,calls=0;
    const Pieces& positions;
    const Seq& width;
    struct Offer {int a,b,weight;};
    Seq left,right,prior,reward,trace,previous,current;
    std::vector<Offer> active;

    Oracle(int k,const Pieces& pos,const Seq& budget):limit(k),positions(pos),width(budget){}

    Pieces solve(const Seq& score,int stage,const Pieces& fixed,const Pieces& room) {
        ++calls;
        const int W=width[stage];
        need(score.size()==positions.size() && inside(room,fixed) &&
             int(fixed.size())<=limit && length(fixed)<=W);
        active.clear(); left.clear();right.clear();
        auto add=[&](Piece p,int w) {
            if (p.second-p.first>W || w==0 || owner(room,p)<0) return;
            active.push_back({p.first,p.second,w});
            left.push_back(p.first);
            right.push_back(p.second);
        };
        for (size_t j=0;j<score.size();++j) {
            need(score[j]>=0 && score[j]<penalty);
            add(positions[j],score[j]);
        }
        for (auto p:fixed) add(p,penalty);
        if (active.empty()) return {};
        unique(left); unique(right);
        const int n=left.size(),m=right.size();
        need(n<=1700 && m<=1700);
        // F(j,i) = mass of intervals inside [left[i],right[j]).
        reward.assign(n*m,0);
        for (const Offer& t:active)
            reward[index(right,t.b)*n+index(left,t.a)]+=t.weight;
        prior.resize(n);
        for (int i=0;i<n;++i) prior[i]=index(right,left[i]);
        int stride=W+1,plane=(m+1)*stride;
        previous.assign(plane,0);
        current.assign(plane,0);
        trace.assign((limit+1)*plane,-1);
        for (int j=0;j<m;++j) {
            auto* r=reward.data()+j*n;
            int acc=0;
            for (int i=n-1;i>=0;--i) {
                acc+=r[i];
                r[i]=acc+(j?r[i-n]:0);
            }
        }
        for (int k=1;k<=limit;++k) {
            for (int j=0;j<m;++j) {
                auto* now=current.data()+(j+1)*stride;
                std::copy_n(now-stride,stride,now);
                auto* prev=trace.data()+k*plane+(j+1)*stride;
                int largest=0;
                for (int i=index(left,right[j])-1;i>=0;--i) {
                    const int cost=right[j]-left[i];
                    if (cost>W || owner(room,{left[i],right[j]})<0) break;
                    int value=reward[j*n+i];
                    if (value<=largest) continue;
                    largest=value;
                    auto* prior_score=previous.data()+stride*prior[i];
                    for (int b=cost;b<=W;++b) {
                        int z=value+prior_score[b-cost];
                        if (z>now[b]) {
                            now[b]=z;
                            prev[b]=i;
                        }
                    }
                }
            }
            previous.swap(current);
        }
        int j=m,k=limit,w=W;
        Pieces answer;
        while (k && j && w) {
            int idx=trace[k*plane+j*stride+w];
            if (idx<0) {--j;continue;}
            answer.emplace_back(left[idx],right[j-1]);
            w-=right[j-1]-left[idx];
            j=prior[idx];
            --k;
        }
        std::reverse(answer.begin(),answer.end());
        need(inside(room,answer) && inside(answer,fixed) && w>=0);
        int check_score=0;
        for (auto u:active) if (owner(answer,{u.a,u.b})>=0) check_score+=u.weight;
        need(check_score==previous[m*stride+W]);
        return answer;
    }
};

struct Payment {
    int source; // the width being credited
    int first;  // index into the array of component positions
    int count;
    Seq share; // rows of receivers, ordered by width, then component

    Payment(int j,int start,int k,int mass,bool coupled):
            source(j),first(start),count(k),share((coupled?3-j:1)*k,0) {
        need(k>0 && k<=12 && mass>=0 && mass<=scale);
        for (int i=0;i<k;++i) share[i]=mass/k+(i<mass%k);
    }

    int receiver(int i) const {return source+i/count;}
    int position(int i) const {return first+i%count;}

    void put(std::array<Seq,3>& fields) const {
        for (int i=0;i<int(share.size());++i) fields[receiver(i)][position(i)]+=share[i];
    }

    int change(const Decisions& u,const Pieces& positions,int div,bool cycle) {
        if (cycle) {
            std::rotate(share.rbegin(),share.rbegin()+1,share.rend());
            return 0;
        }
        const int n=share.size();
        int unavailable=0,visible=0;
        bool seen[36]={};
        for (int i=0;i<n;++i) {
            seen[i]=(owner(u[receiver(i)],positions[position(i)])>=0);
            if (!seen[i]) ++unavailable;
            else visible+=share[i];
        }
        if (!unavailable || !visible) return 0;
        int offset=0;
        for (int i=0;i<n;++i) if (seen[i]) {
            int d=(share[i]+div-1)/div;
            share[i]-=d;
            offset+=d;
        }
        int spare=offset%unavailable;
        for (int i=0;i<n;++i) if (!seen[i]) {
            share[i]+=offset/unavailable+(spare>0);
            if (spare>0) --spare;
        }
        return offset;
    }
};

struct Planner {
    Navigator nav;
    Quotes units;
    Seq price;
    Pieces lock;
    Seq width;
    int center,cap;

    Planner(const Seq& valid,Quotes answers,Pieces fixed,Seq budget,int anchor,int slots):
        nav(valid),units(std::move(answers)),lock(std::move(fixed)),width(std::move(budget)),
        center(anchor),cap(slots) {
        need(cap>0 && cap<=3 && width.size()==3 && width[0]>0 && width[2]<=256 &&
             std::is_sorted(width.begin(),width.end()) && units.size()<=352 &&
             center>=0 && center<valid.back() && int(lock.size())<=cap &&
             length(lock)<=width.front());
        auto inspect=[&](const Pieces& u) {
            int b=-1;
            for (auto p:u) {
                need(b<p.first && p.first<p.second &&
                     std::binary_search(valid.begin(),valid.end(),p.first) &&
                     std::binary_search(valid.begin(),valid.end(),p.second));
                b=p.second;
            }
        };
        inspect(lock);
        int n=0;
        for (const auto& a:units) {
            need(!a.empty() && a.size()<=6);
            inspect(a);
            price.push_back(minimum_cost(a,lock,cap));
            n+=int(a.size());
        }
        need(n<=832);
    }

    Tuple utility(const Decisions& d,const Seq& mass) const {
        Tuple result{};
        for (int j=0;j<3;++j) {
            for (size_t i=0;i<units.size();++i)
                if (inside(d[j],units[i])) result[j]+=mass[i];
        }
        return result;
    }

    py::tuple solve(const Seq& mass,const std::string& kind,int steps) const {
        bool cycle=kind=="cycle",coupled=cycle || kind=="cross";
        bool outer=kind=="outer",ends=kind=="ends";
        need(coupled || outer || ends || kind=="parts");
        need(steps>=1 && steps<=17 && (steps==1 || (!outer && !ends)));
        need(mass.size()==units.size() && std::all_of(mass.begin(),mass.end(),[](int a){return a>=0;}));
        need(std::accumulate(mass.begin(),mass.end(),int64_t(0))<=scale);
        std::vector<Payment> accounts;
        Pieces positions;
        const auto& cuts=nav.page.valid;
        int assigned=0;
        for (size_t i=0;i<units.size();++i) {
            if (!mass[i]) continue;
            const auto& a=units[i];
            int old=positions.size();
            if (ends) {
                for (auto p:a) {
                    int l=index(cuts,p.first),r=index(cuts,p.second);
                    positions.emplace_back(p.first,cuts[l+1]);
                    positions.emplace_back(cuts[r-1],p.second);
                }
            } else if (outer) {
                positions.emplace_back(a.front().first,a.back().second);
            } else {
                positions.insert(positions.end(),a.begin(),a.end());
            }
            for (int j=0;j<3;++j) if (price[i]<=width[j]) {
                accounts.emplace_back(j,old,int(positions.size())-old,mass[i],coupled);
                assigned+=mass[i];
            }
        }
        Oracle solver(cap,positions,width);
        auto& world=nav.full;
        Decisions incumbent;
        Tuple good{-1,-1,-1};
        int upper=assigned;
        int choice=-1;
        std::vector<Decisions> paths,free;
        std::vector<Seq> history;
        for (int t=0;t<steps;++t) {
            std::array<Seq,3> field;
            for (int j=0;j<3;++j) field[j].assign(positions.size(),0);
            for (auto& a:accounts) a.put(field);
            Decisions cores;
            Decisions unbound;
            int weight=0;
            Tuple relaxed{};
            for (int j=0;j<3;++j) {
                auto m=solver.solve(field[j],j,lock,world);
                for (size_t i=0;i<positions.size();++i) {
                    weight+=field[j][i];
                    if (owner(m,positions[i])>=0) relaxed[j]+=field[j][i];
                }
                cores.push_back(m);
                if (m.empty()) m=nav.nearest(world,center,width[j]);
                unbound.push_back(nav.page.fill(m,world,width[j]));
            }
            need(weight==assigned);
            free.push_back(unbound);
            if (!outer) upper=std::min(upper,total(relaxed));
            using Key=std::tuple<int,Pieces,Pieces>;
            std::map<Key,Pieces> cache;
            auto stage=[&](int j,const Pieces& lo,const Pieces& hi) {
                need(inside(hi,lo));
                if (inside(cores[j],lo)&&inside(hi,cores[j])&&!cores[j].empty()) return cores[j];
                Key key{j,lo,hi};
                auto f=cache.find(key);
                if (f!=cache.end()) return f->second;
                auto m=solver.solve(field[j],j,lo,hi);
                if (m.empty()) m=nav.nearest(hi,center,width[j]);
                cache.emplace(key,m);
                return m;
            };
            for (int h=0;h<5;++h) {
                bool pad=h==2 || h==4;
                Tuple order=h==0?Tuple{0,1,2}:h<=2?Tuple{2,1,0}:Tuple{1,0,2};
                bool active[3]={};
                Decisions d(3);
                for (int j:order) {
                    int lo=j-1,hi=j+1;
                    while (lo>=0 && !active[lo]) --lo;
                    while (hi<3 && !active[hi]) ++hi;
                    const auto& must=lo<0?lock:d[lo];
                    const auto& room=hi>2?world:d[hi];
                    d[j]=stage(j,must,room);
                    if (pad && j>0 && !active[j-1])
                        d[j]=nav.page.fill(d[j],room,width[j]);
                    active[j]=true;
                }
                for (int j=2;j>=0;--j) {
                    const auto& room=j==2?world:d[j+1];
                    d[j]=nav.page.fill(d[j],room,width[j]);
                    need(inside(d[j],lock) && inside(room,d[j]) &&
                         int(d[j].size())<=cap && length(d[j])<=width[j]);
                }
                Tuple val=utility(d,mass);
                if (std::make_tuple(total(val),val)>std::make_tuple(total(good),good)) {
                    good=val;
                    choice=t*5+h;
                    incumbent=d;
                }
                if (t==0) paths.push_back(d);
            }
            need(total(good)<=upper);
            int moved=0;
            if (t+1<steps) {
                for (auto& a:accounts)
                    moved+=a.change(cores,positions,t<4?2:t<8?4:8,cycle);
            }
            history.push_back({good[0],good[1],good[2],upper,choice,solver.calls,moved,
                               relaxed[0],relaxed[1],relaxed[2]});
            paths.push_back(incumbent);
        }
        return py::make_tuple(paths,free,history,price);
    }
};
}
PYBIND11_MODULE(_moringa,m) {
  // oregano_place registers a different Planner in the same interpreter.
  py::class_<Planner>(m,"Planner",py::module_local())
      .def(py::init<const Seq&,Quotes,Pieces,Seq,int,int>())
      .def("solve",&Planner::solve);
}
