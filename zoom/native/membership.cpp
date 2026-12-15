// Posterior membership of a DISTINCT normalized answer, including the empty string.
// The law contains every set of disjoint spans. A set of no answers is a separate event.
// All interval coordinates used internally here are inclusive.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using View = py::array_t<T, py::array::c_style>;
using Id = int32_t;
using U = uint64_t;
constexpr double NIL = -std::numeric_limits<double>::infinity();

void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid interval posterior input");
}
double plus(double x, double y) {
    if (x == NIL) return y;
    if (y == NIL) return x;
    if (x < y) std::swap(x, y);
    return x + std::log1p(std::exp(y - x));
}
double probability(double logp) {
    if (std::isnan(logp) || logp > 1e-5)
        throw std::runtime_error("Posterior outside probability range");
    return std::exp(std::min(logp, 0.0));
}

// A two-stack queue supports a sliding log-sum without subtracting nearly equal numbers.
struct Queue {
    std::vector<double> in, out;
    double sum = NIL;
    int left = 0;
    void push(double x) {
        in.push_back(x);
        sum = plus(sum, x);
    }
    void discard_before(int first) {
        while (left < first) {
            if (out.empty()) {
                for (auto it = in.rbegin(); it != in.rend(); ++it)
                    out.push_back(plus(out.empty() ? NIL : out.back(), *it));
                in.clear();
                sum = NIL;
            }
            if (out.empty()) throw std::logic_error("Unexpected forbidden range");
            out.pop_back();
            ++left;
        }
    }
    double weight() const { return plus(sum, out.empty() ? NIL : out.back()); }
};

struct Group { int first, last, lo, hi; }; // first..last for starts, lo..hi for ends
struct Segment { int first, last, best; double sum, maximum; };
struct Row {
    int a = -1, b = -1;
    size_t spans = 0;
    int groups = 0;
    double single = NIL, core = NIL, expectation = NIL, independent = 0, any = NIL;
    void append(double mass, double maximum, int i, int j, size_t count) {
        if (maximum > single ||
            (maximum == single && (a < 0 || i < a || (i == a && j < b)))) {
            single = maximum;
            a = i;
            b = j;
        }
        core = std::max(core, mass);
        expectation = plus(expectation, mass);
        independent += std::log1p(-probability(mass));
        ++groups;
        spans += count;
    }
};
Segment segment(const std::vector<double>& x, int a, int b) {
    Segment g{a,b,a,NIL,NIL};
    for (int k = a; k <= b; ++k) {
        g.sum = plus(g.sum, x[k]);
        if (x[k] > g.maximum) { g.best = k; g.maximum = x[k]; }
    }
    return g;
}

struct Law {
    const double* z;
    int n;
    double logZ, top = NIL;
    std::vector<double> start, end;
    Law(const double* weights, int count) : z(weights), n(count), start(n), end(n) {
        double f = 0.0, open = NIL;
        for (int i=0; i<n; ++i) {
            require(std::isfinite(z[2*i]) && std::isfinite(z[2*i+1]));
            start[i] = f + z[2*i];
            open = plus(open, start[i]);
            f = plus(f, open + z[2*i+1]);
        }
        logZ = f;
        f = 0.0;
        open = NIL;
        double max_end = NIL;
        for (int i=n-1; i>=0; --i) {
            const double last = z[2*i+1] + f;
            end[i] = last - logZ;
            max_end = std::max(max_end, end[i]);
            top = std::max(top, start[i] + max_end);
            open = plus(open, last);
            f = plus(f, z[2*i] + open);
        }
        if (!std::isfinite(f) || !std::isfinite(logZ) || !std::isfinite(top) ||
            std::abs(f-logZ) > 1e-6 * std::max(1.0,logZ) || top > 1e-5)
            throw std::runtime_error("Unstable partition");
    }

    // Only the first matching interval may be charged. Its suffix is then unconstrained.
    // The groups are ordered and disjoint in end position. In the nonblank case their
    // ranges of starts are disjoint too. A blank hit consumes no normalized atoms.
    double first_hit(const std::vector<Group>& groups, bool blank) const {
        double f=0, hit=NIL, excluded=NIL;
        const int stop = groups.back().hi;
        std::vector<double> saved(stop+1), prefix(stop+2, NIL);
        Queue q;
        size_t group=0;
        for (int j=0; j<=stop; ++j) {
            const auto& g = groups[group];
            saved[j] = f + z[2*j];
            prefix[j+1] = plus(prefix[j], saved[j]);
            if (!blank) q.push(saved[j]);
            double allowed = prefix[j+1];
            if (j >= g.lo) {
                if (blank) {
                    if (j == g.first) excluded = NIL;
                    excluded = plus(excluded, saved[j]);
                    allowed = prefix[g.first];
                } else {
                    if (j == g.lo) {
                        excluded = NIL;
                        for (int a=g.first; a<=g.last; ++a)
                            excluded = plus(excluded, saved[a]);
                        q.discard_before(g.last+1);
                    }
                    allowed = plus(prefix[g.first], q.weight());
                }
                hit = plus(hit, excluded + end[j]);
                if (j == g.hi) ++group;
            }
            f = plus(f, z[2*j+1] + allowed);
        }
        return hit;
    }
};

// The polynomial fingerprint is a filter, never the equality test.
struct Key { int offset, length; U hash; };
struct Hash { size_t operator()(const Key& k) const { return k.hash; } };
struct Equal {
    const Id* atom;
    bool operator()(const Key& a, const Key& b) const {
        return a.length == b.length && a.hash == b.hash &&
            std::equal(atom+a.offset, atom+a.offset+a.length, atom+b.offset);
    }
};
struct Vocabulary {
    const Id* ptr;
    const Id* atom;
    int total;
    std::vector<Segment> start, end;
    std::vector<int> boundary;
    std::vector<std::vector<int>> where;
    std::vector<U> rolling, scale;
    std::vector<Group> blank;
    Row empty;
    Vocabulary(const Law& law, const Id* pos, const Id* ids, int num)
        : ptr(pos), atom(ids), total(num), boundary(num+1,-1), where(num),
          rolling(num+1,0), scale(num+1,1) {
        constexpr U factor = 0x9e3779b185ebca87ULL;
        for (int i=0; i<num; ++i) {
            require(0 <= ids[i] && ids[i] < num);
            rolling[i+1] = rolling[i]*factor + static_cast<U>(ids[i])+1;
            scale[i+1] = scale[i]*factor;
        }
        int last = -1, best=-1;
        double row=NIL;
        for (int i=0; i<law.n; ++i) {
            if (ptr[i] == ptr[i+1]) {
                // All intervals of empty tokens with a given end are disjoint events.
                row = plus(row, law.start[i]);
                if (best < 0 || law.start[i] > law.start[best]) best = i;
                blank.push_back({last+1,i,i,i});
                empty.append(row+law.end[i], law.start[best]+law.end[i], best, i, i-last);
                continue;
            }
            if (last >= 0) end.push_back(segment(law.end, last, i-1));
            const int k = static_cast<int>(start.size());
            where[atom[ptr[i]]].push_back(k);
            boundary[ptr[i+1]] = k;
            start.push_back(segment(law.start, last+1, i));
            last = i;
            row = NIL;
            best = -1;
        }
        if (last >= 0) end.push_back(segment(law.end, last, law.n-1));
    }
    Key key(int a, int length) const {
        return {a, length, rolling[a+length] - rolling[a]*scale[length]};
    }
    Key name(int i, int j) const {
        int a = ptr[start[i].last];
        return key(a, ptr[end[j].first + 1]-a);
    }
    Row occurrences(Key needle, std::vector<Group>& group) const {
        Row r;
        group.clear();
        for (int i : where[atom[needle.offset]]) {
            const auto& x = start[i];
            int a = ptr[x.last], b = a + needle.length;
            if (b > total || boundary[b] < 0 || !Equal{atom}(needle,key(a,needle.length))) continue;
            const auto& y = end[boundary[b]];
            group.push_back({x.first,x.last,y.first,y.last});
            r.append(x.sum+y.sum,x.maximum+y.maximum,x.best,y.best,
                     size_t(x.last-x.first+1)*(y.last-y.first+1));
        }
        if (r.groups == 0) throw std::logic_error("No realized surface");
        return r;
    }
};

struct Scan {
    const Law& law;
    const Vocabulary& v;
    double cutoff;
    bool exact;
    std::vector<Row> keep;
    std::vector<Group> groups;
    std::unordered_set<Key,Hash,Equal> seen;
    size_t inspected=0, admitted=0, reruns=0, steps=0;
    Scan(const Law& p, const Vocabulary& words, double floor, double null_min, bool any)
        : law(p),v(words),exact(any),seen(0,Hash{},Equal{words.atom}) {
        // Keep a possible best singleton even when below the smallest allowed price.
        // Decreasing the null weight changes both the normalization and this fallback.
        const double den = null_min + (1-null_min)*(-std::expm1(-law.logZ));
        const double win = std::max(law.top, std::log(null_min)-law.logZ);
        cutoff = floor == 0 ? NIL : std::min(std::log(floor)+std::log(den), win) - 1e-8;
        if (v.empty.groups) save(v.empty,v.blank,true);
    }
    void save(Row r, const std::vector<Group>& g, bool blank) {
        if (r.expectation < cutoff) return;
        if (r.groups == 1) r.any = r.expectation;
        else if (exact) {
            r.any = law.first_hit(g,blank);
            ++reruns;
            steps += g.back().hi + 1;
            if (r.any+1e-6 < r.core || r.any-1e-6 > r.expectation)
                throw std::runtime_error("Probability outside occurrence bounds");
        }
        keep.push_back(r);
    }
    void emit(int i, int j) {
        ++admitted;
        const auto key = v.name(i,j);
        if (!seen.insert(key).second) return;
        Row row = v.occurrences(key, groups);
        save(row, groups, false);
    }
    // A decreasing Cartesian tree for each current suffix. Inserting a new left
    // endpoint needs only the left spine. Traverse at most two edges per hit.
    void run(bool dense) {
        int m = static_cast<int>(v.start.size());
        std::vector<int> spine,visit,left(m,-1),right(m,-1);
        for (int i=m-1; i>=0; --i) {
            const auto& x = v.start[i];
            const auto& occurrences = v.where[v.atom[v.ptr[x.last]]];
            const double need = cutoff - x.sum - std::log(double(occurrences.size()));
            if (dense) {
                for (int j=i; j<m; ++j) {
                    ++inspected;
                    if (v.end[j].sum >= need) emit(i,j);
                }
                continue;
            }
            int popped=-1;
            while (!spine.empty() && v.end[spine.back()].sum <= v.end[i].sum) {
                popped=spine.back(); spine.pop_back();
            }
            right[i]=popped;
            if (!spine.empty()) left[spine.back()]=i;
            spine.push_back(i);
            visit.push_back(spine.front());
            while (!visit.empty()) {
                int j = visit.back(); visit.pop_back();
                ++inspected;
                if (v.end[j].sum < need) continue;
                emit(i,j);
                if (left[j] >= 0) visit.push_back(left[j]);
                if (right[j] >= 0) visit.push_back(right[j]);
            }
        }
        std::sort(keep.begin(), keep.end(), [](const Row& x,const Row& y){
            return x.a < y.a || (x.a == y.a && x.b < y.b);
        });
    }
};

py::dict solve(View<double> scores, View<Id> ptr, View<Id> atoms,
               double floor, double null_min, bool dense, bool exact) {
    require(scores.ndim()==2 && scores.shape(0)>0 && scores.shape(0)<=10000000 &&
            scores.shape(1)==2 && ptr.ndim()==1 && ptr.size()==scores.shape(0)+1 &&
            atoms.ndim()==1 && atoms.size()<=10000000 && floor>=0 && floor<=1 &&
            null_min>0 && null_min<=1);
    int n=static_cast<int>(scores.shape(0));
    require(*ptr.data()==0 && ptr.data()[n]==atoms.size());
    for (int i=0; i<n; ++i) require(ptr.data()[i] <= ptr.data()[i+1]);
    Law law(scores.data(),n);
    Vocabulary v(law,ptr.data(),atoms.data(),static_cast<int>(atoms.size()));
    Scan scan(law,v,floor,null_min,exact);
    scan.run(dense);
    int count=static_cast<int>(scan.keep.size());
    if (static_cast<size_t>(count)!=scan.keep.size()) throw std::length_error("Too many strings");
    View<Id> spans({count,2});
    View<double> table({count,8});
    for (int i=0; i<count; ++i) {
        auto& r=scan.keep[i];
        auto* p=table.mutable_data()+size_t(8)*i;
        spans.mutable_data()[size_t(2)*i]=r.a;
        spans.mutable_data()[size_t(2)*i+1]=r.b+1;
        p[0]=exact ? probability(r.any) : std::numeric_limits<double>::quiet_NaN();
        p[1]=probability(r.core);
        p[2]=probability(r.single);
        p[3]=-std::expm1(r.independent);
        p[4]=std::exp(r.expectation);
        p[5]=r.groups;
        p[6]=r.spans;
        p[7]=r.expectation;
    }
    const size_t m=v.start.size();
    py::dict out;
    out["spans"]=spans;
    out["table"]=table;
    out["empty"]=std::exp(-law.logZ);
    out["logz"]=law.logZ;
    out["possible"]=m*(m+1)/2;
    out["inspected"]=scan.inspected;
    out["candidates"]=scan.admitted;
    out["distinct"]=scan.seen.size() + (v.empty.groups>0);
    out["repeat"]=scan.reruns;
    out["steps"]=scan.steps;
    return out;
}
}
PYBIND11_MODULE(_membership,m) {
    m.def("solve",&solve);
}
