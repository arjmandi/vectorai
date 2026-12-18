// Exact six-bit worlds after any signed multi-excerpt transcript.
// This module receives forecasts and observed bits, never the truth to be measured.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using Mask = std::uint64_t;
using Cost = std::int64_t;
using Run = std::pair<int, int>;
using Probe = std::vector<Run>;
using Set = std::vector<Probe>;
using Weights = std::array<Cost, 64>;
using Bill = std::array<Cost, 3>;
using Choice = std::array<int, 3>;
constexpr Mask all = ~Mask(0);

void require(bool v) {
    if (!v) throw std::invalid_argument("Invalid six-screen history or proposed action");
}

constexpr Mask bit(int i) { return Mask(1) << i; }

struct Bits {
    Mask on[6]{}, same[64]{};
    Bits() {
        for (int j = 0; j < 6; ++j)
            for (int s = 0; s < 64; ++s) if (s & (1 << j)) on[j] |= bit(s);
        auto key = [](int s) {
            int v = 0;
            for (int j = 0; j < 3; ++j)
                v = 3*v + 1 + ((s >> j) & 1) - ((s >> (j+3)) & 1);
            return v;
        };
        for (int s = 0; s < 64; ++s)
            for (int k = 0; k < 64; ++k)
                if (key(k) == key(s)) same[s] |= bit(k);
    }
};
const Bits bits{};

bool includes(const Probe& q, Run r) {
    for (auto v : q) {
        if (v.first > r.first) break;
        if (r.second <= v.second) return true;
    }
    return false;
}
int validate(const Probe& q, bool limited) {
    std::int64_t w = 0;
    int a = -1, b = 0;
    for (auto v : q) {
        require(a < v.first && b < v.second && v.first < v.second);
        w += v.second - std::max(b, v.first);
        a = v.first;
        b = v.second;
    }
    if (limited) require(w <= 224);
    return int(w);
}
int code(const Set& f, Run r) {
    int z = 0;
    for (int j=0; j<6; ++j)
        if (includes(f[j],r)) z |= 1 << j;
    return z;
}
Mask allow(const Set& f, Run r) {
    Mask m = all;
    for (int j=0; j<6; ++j)
        if (includes(f[j],r)) m &= bits.on[j];
    return m;
}

// A required disjunction is possible iff one entire piece survives every negative.
// Witnesses for distinct positive observations can coexist.
struct Piece { Run r; Mask ok; };
using Clause = std::vector<Piece>;
struct Problem {
    const Set& f;
    const Probe& denied;
    std::vector<Clause> groups;
    Problem(const Set& frames, const Set& yes, const Probe& no) : f(frames), denied(no) {
        require(f.size()==6);
        validate(no,false);
        for (auto& q : f) validate(q,true);
        for (auto& q : f) groups.push_back(make(q));
        for (auto& q : yes) {
            validate(q,true);
            groups.push_back(make(q));
        }
    }
    Clause make(const Probe& q) const {
        Clause c;
        for (auto r : q) if (!includes(denied,r)) c.push_back({r,allow(f,r)});
        return c;
    }
    static Mask permit(const Clause& g,const Probe& more) {
        Mask m = 0;
        for (auto& p : g) if (!includes(more,p.r)) m |= p.ok;
        return m;
    }
    Mask world(const Probe& more) const {
        Mask w = all;
        for (size_t j=0;j<groups.size();++j)
            w &= permit(groups[j],more) | (j<6 ? ~bits.on[j] : Mask(0));
        return w;
    }
    int size(int j, Mask s, const Probe& more) const {
        int n=0, b=0;
        for (auto& p : groups[j]) if ((s & p.ok) && !includes(more,p.r)) {
            n += p.r.second - std::max(p.r.first,b);
            b = p.r.second;
        }
        require(n>0 && n<=224);
        return n;
    }
};
struct Plan {
    Bill paid{}, ties{};
    Choice next{{-1,-1,-1}};
};
struct Tree {
    const Problem& p;
    const Weights& weights;
    const Probe& more;
    std::unordered_map<Mask,Plan> memo;
    Plan solve(Mask w) {
        require(w!=0);
        if (!(w & ~bits.same[__builtin_ctzll(w)])) return {};
        auto it=memo.find(w);
        if(it!=memo.end()) return it->second;
        Cost total=0;
        for (Mask k=w;k;k&=k-1) total+=weights[__builtin_ctzll(k)];
        Cost n=__builtin_popcountll(w);
        Plan best;
        best.paid.fill(std::numeric_limits<Cost>::max());
        for (int j=0;j<6;++j) {
            Mask a=w&bits.on[j], b=w^a;
            if (!a || !b) continue;
            int width=p.size(j,w,more);
            Plan left=solve(a), right=solve(b);
            Bill rates{{1,width,width+64}};
            for(int i=0;i<3;++i) {
                Cost pay=left.paid[i]+right.paid[i]+total*rates[i];
                Cost sec=left.ties[i]+right.ties[i]+n*rates[i];
                if(std::tie(pay,sec) < std::tie(best.paid[i],best.ties[i])) {
                    best.paid[i]=pay;
                    best.ties[i]=sec;
                    best.next[i]=j;
                }
            }
        }
        require(best.next[0]>=0);
        memo.emplace(w,best);
        return best;
    }
};

using Atom = std::tuple<int,int,Cost>;
using Line = std::tuple<Mask,Mask,Cost,Bill>;
py::tuple decisions(const Set& f,const Set& yes,const Probe& no,const Set& q,
                    const std::vector<Atom>& atoms) {
    Problem p(f,yes,no);
    const Probe empty;
    Mask w=p.world(empty);
    require(w!=0);
    Cost count=0;
    Weights weight{};
    std::vector<std::tuple<Run,int,Cost>> compatible;
    for (auto [a,b,x] : atoms) {
        require(a>=0 && a<b && x>0 && x<=(Cost(1)<<34));
        Run r{a,b};
        if(includes(no,r)) continue;
        if(!std::all_of(yes.begin(),yes.end(),[&](const Probe& c){return includes(c,r);}))
            continue;
        int z=code(f,r);
        require(w&bit(z));
        count+=x;
        require(count<=(Cost(1)<<34));
        weight[z]+=x;
        compatible.emplace_back(r,z,x);
    }
    Plan home=Tree{p,weight,empty,{}}.solve(w);
    std::vector<Line> lines;
    for(auto& action : q) {
        int width=validate(action,true);
        require(width>0);
        Mask l=w&Problem::permit(p.make(action),empty), r=p.world(action);
        require(l && r && (l|r)==w);
        Weights pos{}, neg=weight;
        Cost hit=0;
        for(auto [run,z,x] : compatible) if(includes(action,run)) {
            pos[z]+=x;
            neg[z]-=x;
            hit+=x;
        }
        Bill values{{count,count*width,count*(width+64)}};
        if(hit) {
            Plan a=Tree{p,pos,empty,{}}.solve(l);
            for (int i=0;i<3;++i) values[i]+=a.paid[i];
        }
        if(count>hit) {
            Plan b=Tree{p,neg,action,{}}.solve(r);
            for (int i=0;i<3;++i) values[i]+=b.paid[i];
        }
        lines.emplace_back(l,r,hit,values);
    }
    return py::make_tuple(w,count,home.paid,home.ties,home.next,lines);
}
} // namespace

PYBIND11_MODULE(_zinnia, m) {
    m.def("decisions",&decisions);
}
