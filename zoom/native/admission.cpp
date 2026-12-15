// Proof obligations for a greedy, append-only reading list. One row of
// the cover asks for enough earlier words or the revealed outside item.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Bits = std::uint64_t;
using Cost = std::int64_t;
using std::vector;
template <class T> using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
static inline Bits bit(int j){return Bits(1)<<j;}
static inline int first(Bits a){return __builtin_ctzll(a);}
static inline bool before(double a,int i,double b,int j){return a>b || (a==b && i<j);}

struct Rule {
    Bits items;   // Selecting i contributes words[i].
    Bits buy;     // One optional item whose own review discharges this row.
    Cost need;
};

struct Solver {
    const int *words, *fee;
    vector<Rule> rules;
    Bits involved=0, mandatory=0, first_guess=0, solution=0;
    Cost incumbent=0, nodes=0, limit=0;
    bool stopped=false;

    Solver(const int *w,const int *price,Cost bound):
      words(w),fee(price),limit(bound) {}

    Cost sum(Bits x,const int *a) const {
        Cost ans=0;
        for(;x;x&=x-1) ans+=a[first(x)];
        return ans;
    }

    void add(Bits items,Bits buy,Cost need) {
        if(need<=0) return;
        if(items&buy || (!buy && sum(items,words)<need))
            throw std::logic_error("The proposed scores must satisfy their own certificate");
        if(buy && sum(items,words)<need) { items=0;need=1; }
        involved |= items|buy;
        // Repeated rows need only their strongest threshold.
        for(auto &r:rules)
            if(r.items==items && r.buy==buy) {
                r.need=std::max(r.need,need);
                return;
            }
        rules.push_back({items,buy,need});
    }

    // Only rejections (forbidden items) can make a new variable mandatory.
    bool propagate(Bits &paid, Bits ban) const {
        for(const auto &r:rules) {
            if(r.buy & paid) continue;
            Bits a=r.items & ~ban;
            Cost all=sum(a,words);
            if(all<r.need) {
                if(!(r.buy & ~ban)) return false;
                paid |= r.buy;
            } else if(!(r.buy & ~ban)) {
                for(Bits t=a & ~paid;t;t&=t-1)
                    if(all-words[first(t)]<r.need) paid|=t & -t;
            }
        }
        return true;
    }

    // Return a branching variable. The lower bound adds only rows that
    // have disjoint residual supports. Every such row needs at least one
    // purchase, and at least its continuous cost-per-word relaxation.
    int action(Bits paid,Bits ban,Cost &lower) const {
        std::array<double,64> merit{};
        Bits used=0,eligible=0;
        lower=0;
        for(const auto &r:rules) {
            if(r.buy&paid) continue;
            Cost left=r.need-sum(r.items&paid,words);
            if(left<=0) continue;
            Bits mask=(r.items|r.buy)&~(paid|ban);
            if(!mask) throw std::logic_error("Empty unresolved obligation");
            eligible|=mask;
            Cost cheapest=INT64_MAX, fractional=INT64_MAX;
            const double priority=1.0/__builtin_popcountll(mask);
            for(Bits x=mask;x;x&=x-1) {
                int i=first(x);
                Cost gain=(bit(i)&r.buy)?left:std::min<Cost>(left,words[i]);
                merit[i]+=priority*double(gain)/double(left)/fee[i];
                cheapest=std::min<Cost>(cheapest,fee[i]);
                // Bound input ranges in the wrapper so multiplication fits.
                Cost cost=(left*fee[i]+gain-1)/gain;
                fractional=std::min(fractional,cost);
            }
            if(!(used&mask)) {
                used|=mask;
                lower+=std::max(cheapest,fractional);
            }
        }
        int k=-1;
        for(Bits x=eligible;x;x&=x-1) {
            int i=first(x);
            if(k<0 || merit[i]>merit[k]) k=i;
        }
        return k;
    }

    void search(Bits paid,Bits ban) {
        if(stopped || ++nodes>limit) { stopped=true;return; }
        if(!propagate(paid,ban)) return;
        Cost v=sum(paid,fee);
        if(v>=incumbent) return;
        Cost low=0;
        int j=action(paid,ban,low);
        if(j<0) {incumbent=v;solution=paid;return;}
        if(v+low>=incumbent) return;
        if(solution&bit(j)) {
            search(paid|bit(j),ban);
            search(paid,ban|bit(j));
        } else {
            search(paid,ban|bit(j));
            search(paid|bit(j),ban);
        }
    }

    void solve(bool exact) {
        if(!propagate(mandatory,0)) throw std::logic_error("Infeasible certificate");
        first_guess=mandatory;
        while(true){
            Cost bound=0;
            int k=action(first_guess,0,bound);
            if(k<0) break;
            first_guess|=bit(k);
        }
        incumbent=sum(first_guess,fee);
        solution=first_guess;
        if(exact && first_guess!=mandatory) search(mandatory,0);
    }
};

static void stage(Solver &solver, const int *cost, const double *lo,
                  const double *hi,const double *guess, int n,int width,
                  const vector<int> &entered, const vector<unsigned char> &chosen,
                  int budget) {
    // All non-admissions must be blocked before they are considered.
    // Test once with j at its optimistic endpoint and once at its revealed value.
    for(int j=0;j<n;++j) {
        if(chosen[j] || cost[j]>budget) continue;
        const bool uncertain=j<width && hi[j]!=lo[j];
        const Cost quota=1LL+budget-cost[j];
        for(int pass=0;pass<=int(uncertain);++pass) {
            double level=pass?guess[j]:hi[j];
            Cost need=quota;
            Bits items=0;
            for(int i:entered) {
                if(before(lo[i],i,level,j)) need-=cost[i];
                else if(before(guess[i],i,level,j)) {
                    if(i>=width) throw std::logic_error("An exact score cannot move");
                    items|=bit(i);
                }
                if(need<=0) break;
            }
            if(need>0) solver.add(items,(uncertain && !pass)?bit(j):0,need);
            else break; // The revealed outside position is no earlier.
        }
    }
}

static py::tuple run(Matrix<int> words, Matrix<int> fee,
                     Matrix<double> a,Matrix<double> b,Matrix<double> y,
                     Matrix<int> caps,bool nested,bool exact,Cost limit) {
    if(words.ndim()!=2 || words.size()==0 || words.shape(1)>100000 ||
       fee.ndim()!=2 || fee.shape(0)!=words.shape(0) || fee.shape(1)<1 ||
       fee.shape(1)>62 || fee.shape(1)>words.shape(1) ||
       caps.ndim()!=1 || !caps.size() || limit<1)
        throw std::invalid_argument("Check inputs to admissions");
    int n=int(words.shape(1)), m=int(fee.shape(1)), k=int(caps.size());
    const auto q=words.shape(0);
    for(auto *z:{&a,&b,&y})
        if(z->ndim()!=2 || z->shape(0)!=q || z->shape(1)!=n)
            throw std::invalid_argument("Shape mismatch");
    for(int j=0;j<k;++j)
        if(caps.data()[j]<1 || caps.data()[j]>100000000 ||
           (j && caps.data()[j]<=caps.data()[j-1]))
            throw std::invalid_argument("Budgets must increase");
    py::array_t<bool> display({q,py::ssize_t(k),py::ssize_t(n)});
    py::array_t<bool> flags({q,py::ssize_t(4),py::ssize_t(m)});
    py::array_t<Cost> details({q,py::ssize_t(4)});
    vector<int> order(n), entered;
    vector<unsigned char> used(n,0);
    for(py::ssize_t r=0;r<q;++r) {
        const int *c=words.data()+r*n, *p=fee.data()+r*m;
        const double *lo=a.data()+r*n, *hi=b.data()+r*n, *v=y.data()+r*n;
        for(int i=0;i<n;++i) {
            if(c[i]<1 || c[i]>100000000 || !std::isfinite(lo[i]) || !std::isfinite(hi[i]) ||
                !std::isfinite(v[i]) || v[i]<lo[i] || v[i]>hi[i] || (i>=m && lo[i]!=hi[i]))
                throw std::invalid_argument("Malformed prices or bounds");
            if(i<m && (p[i]<1 || p[i]>100000000))
                throw std::invalid_argument("Unexpected reviewer cost");
        }
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int i,int j){return before(v[i],i,v[j],j);});
        Solver solver(c,p,limit);
        int spent=0;
        std::fill(used.begin(),used.end(),0);
        for(int l=0;l<k;++l) {
            if(!nested) {std::fill(used.begin(),used.end(),0);spent=0;}
            int rest=caps.data()[l]-spent;
            if(rest<0) throw std::logic_error("Already over budget");
            entered.clear();
            for(int i:order) {
                if(!used[i] && c[i]<=caps.data()[l]-spent) {
                    used[i]=1;
                    entered.push_back(i);
                    spent+=c[i];
                    if(spent==caps.data()[l]) break;
                }
            }
            bool *pos=display.mutable_data()+(r*k+l)*n;
            std::copy(used.begin(),used.end(),pos);
            stage(solver,c,lo,hi,v,n,m,entered,used,rest);
        }
        solver.solve(exact);
        auto h=details.mutable_data()+4*r;
        h[0]=solver.incumbent;
        h[1]=solver.nodes;
        h[2]=solver.stopped;
        h[3]=solver.rules.size();
        int col=0;
        for(Bits row:{solver.solution,solver.first_guess,solver.mandatory,solver.involved}) {
            bool *t=flags.mutable_data()+(r*4+(col++))*m;
            for(int j=0;j<m;++j) t[j]=bool(row&bit(j));
        }
    }
    return py::make_tuple(display,flags,details);
}
PYBIND11_MODULE(_admission, m) {
    m.def("run",&run);
}
