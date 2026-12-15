// Optimize the entire reveal history of a chain with changes of semantic objective.
// No grid is required for the continuous solver. Floating point is not interval arithmetic.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
namespace {
using X = py::array_t<double, py::array::c_style>;
using Flag = py::array_t<bool, py::array::c_style>;
using std::vector;
constexpr double SAME = -1.;
struct Q {
    double a = 0, b = 0, c = 0;
    double eval(double x) const { return (a * x + b) * x + c; }
    Q operator+(Q f) const { return {a + f.a, b + f.b, c + f.c}; }
    Q operator-(Q f) const { return {a - f.a, b - f.b, c - f.c}; }
    bool operator==(Q f) const { return a == f.a && b == f.b && c == f.c; }
};
struct Piece {
    double lo, hi;
    Q f;
    double from;
};
using Curve = vector<Piece>;

void emit(Curve &y, double a, double b, Q f, double from = SAME) {
    if (a == b)
        return;
    if (!y.empty() && y.back().from == from && y.back().f == f) {
        y.back().lo = std::min(y.back().lo, std::min(a, b));
        y.back().hi = std::max(y.back().hi, std::max(a, b));
    } else
        y.push_back({std::min(a, b), std::max(a, b), f, from});
}

// Return banked utility from t until the end of the session, or current utility.
void law(Curve &y, const double *k, const double *v, int m, bool integral) {
    y.clear();
    double tail = 0;
    for (int j = m - 2; j >= 0; --j) {
        double a = k[j], b = k[j + 1];
        double u = (v[j + 1] - v[j]) / (b - a);
        double h = v[j] - u * a;
        Q f = integral ? Q{-0.5 * u, -h, tail + b * (0.5 * u * b + h)} : Q{0, u, h};
        emit(y, a, b, f);
        tail += (b - a) * (v[j] + v[j + 1]) * 0.5;
    }
    std::reverse(y.begin(), y.end());
}

// Intersection of two curve partitions. For maxima split at each real root.
enum Op { ADD, SUBTRACT, MAXIMUM };
void combine(const Curve &x, const Curve &y, Curve &out, Op op) {
    size_t i = 0, j = 0;
    out.clear();
    while (i < x.size() && j < y.size()) {
        auto &p = x[i];
        auto &r = y[j];
        const double a = std::max(p.lo, r.lo), b = std::min(p.hi, r.hi);
        if (a < b && op != MAXIMUM) {
            emit(out, a, b, op == ADD ? p.f + r.f : p.f - r.f, p.from);
        } else if (a < b) {
            Q d = p.f - r.f;
            double t1 = b, t2 = b;
            if (d.a == 0) {
                if (d.b != 0)
                    t1 = -d.c / d.b;
            } else {
                double disc = d.b * d.b - 4 * d.a * d.c;
                if (disc > 0) {
                    const double h = -0.5 * (d.b + std::copysign(std::sqrt(disc), d.b));
                    t1 = h / d.a;
                    t2 = d.c / h;
                    if (t2 < t1)
                        std::swap(t1, t2);
                }
            }
            double lo = a;
            auto split = [&](double hi) {
                if (lo < hi && hi <= b) {
                    const Piece &w = d.eval(lo + (hi - lo) * 0.5) >= 0 ? p : r;
                    emit(out, lo, hi, w.f, w.from);
                    lo = hi;
                }
            };
            split(t1);
            split(t2);
            split(b);
        }
        if (p.hi <= r.hi)
            ++i;
        if (r.hi <= p.hi)
            ++j;
    }
    if (out.empty() || out.front().lo != 0 || out.back().hi != 1)
        throw std::runtime_error("Incomplete curve partition");
}

// x(l)<=v<x(r), traversed along a monotone arc, possibly from right to left.
double crossing(Q x, double l, double r, double v) {
    double gap = v - x.eval(l);
    if (gap <= 0)
        return l;
    double direction = r > l ? 1. : -1.;
    double slope = (2 * x.a * l + x.b) * direction;
    double root = std::sqrt(std::max(0., slope * slope + 4 * x.a * gap));
    double width = 2 * gap / (slope + root);
    if (width >= 0 && width <= std::abs(r - l))
        return std::clamp(l + direction * width, std::min(l, r), std::max(l, r));
    for (int i = 0; i < 57; ++i) {
        double m = (l + r) * 0.5;
        if (x.eval(m) > v)
            r = m;
        else
            l = m;
    }
    return l;
}

// Prefix/suffix maxima, remembering whether the argmax is a fixed point or the moving endpoint.
void sweep(const Curve &input, Curve &out, bool backward) {
    out.clear();
    double best = -INFINITY, arg = backward ? 1. : 0.;
    auto arc = [&](Q f, double l, double r) {
        if (l == r)
            return;
        double first = f.eval(l), last = f.eval(r);
        if (first > best) {
            best = first;
            arg = l;
        }
        if (last > best) {
            double mid = crossing(f, l, r, best);
            emit(out, l, mid, Q{0, 0, best}, arg);
            emit(out, mid, r, f, SAME);
            best = last;
            arg = r;
        } else
            emit(out, l, r, Q{0, 0, best}, arg);
    };
    for (size_t i = 0; i < input.size(); ++i) {
        const auto &p = input[backward ? input.size() - 1 - i : i];
        double l = backward ? p.hi : p.lo, r = backward ? p.lo : p.hi;
        if (p.f.a != 0) {
            double c = -0.5 * p.f.b / p.f.a;
            if (p.lo < c && c < p.hi) {
                arc(p.f, l, c);
                l = c;
            }
        }
        arc(p.f, l, r);
    }
    if (backward)
        std::reverse(out.begin(), out.end());
}

std::pair<double, double> top(const Curve &x) {
    double val = -INFINITY, arg = 0;
    for (const auto &p : x) {
        auto test = [&](double t) {
            double v = p.f.eval(t);
            if (v > val) {
                val = v;
                arg = t;
            }
        };
        test(p.lo);
        if (p.f.a < 0) {
            double t = -0.5 * p.f.b / p.f.a;
            if (t > p.lo && t < p.hi)
                test(t);
        }
        test(p.hi);
    }
    return {val, arg};
}
double area(const Curve &y) {
    double ans = 0;
    for (const auto &p : y) {
        double a = p.lo, b = p.hi;
        ans += (b - a) * (p.f.a * (a * a + a * b + b * b) / 3 + p.f.b * (a + b) * 0.5 + p.f.c);
    }
    return ans;
}

struct Source {
    int n, m;
    const double *k, *u, *g;
    const bool *right, *left;
    Source(const X &nodes, const X &site, const X &pair, const Flag &r, const Flag &l) {
        if (nodes.ndim() != 1 || nodes.size() < 2 || nodes.size() > 100000 || site.ndim() != 2 ||
            site.shape(1) != nodes.size() || site.shape(0) < 1 || site.shape(0) > 10000000 ||
            pair.ndim() != 2 || pair.shape(1) != nodes.size() ||
            pair.shape(0) + 1 != site.shape(0) || l.ndim() != 1 || r.ndim() != 1 ||
            r.size() != l.size() || r.size() != pair.shape(0))
            throw std::invalid_argument("Check sizes of the reveal path");
        n = int(site.shape(0));
        m = int(nodes.size());
        k = nodes.data();
        u = site.data();
        g = pair.data();
        right = r.data();
        left = l.data();
        if (k[0] != 0. || k[m - 1] != 1.)
            throw std::invalid_argument("Expected the unit interval");
        for (int i = 1; i < m; ++i)
            if (!(k[i] - k[i - 1] >= 1e-10))
                throw std::invalid_argument("Knots must be separated");
        for (py::ssize_t i = 0; i < site.size(); ++i)
            if (!std::isfinite(u[i]))
                throw std::invalid_argument("Site value is not finite");
        for (py::ssize_t i = 0; i < pair.size(); ++i)
            if (!std::isfinite(g[i]))
                throw std::invalid_argument("Pair value is not finite");
    }
    void one(Curve &f, int i, bool integral = true) const {
        law(f, k, u + size_t(i) * m, m, integral);
    }
    void two(Curve &f, int i, bool integral = true) const {
        law(f, k, g + size_t(i) * m, m, integral);
    }
};

// Optimize among paths of visible sets. Store only a partition and two kinds of predecessor.
py::tuple continuous(X nodes, X site, X pair, Flag r, Flag l) {
    Source s(nodes, site, pair, r, l);
    struct Choice {
        double end, prev;
    };
    vector<Choice> history;
    history.reserve(size_t(s.n) * 5);
    vector<size_t> count(s.n);
    Curve d, a, b, pre, boundary, post, edge, both;
    size_t largest = 0, work = 0;
    X release(s.n);
    double val = 0;
    {
        py::gil_scoped_release lock;
        s.one(d, 0);
        for (int i = 1; i < s.n; ++i) {
            s.two(edge, i - 1);
            s.one(a, i);
            const bool right = s.right[i - 1], left = s.left[i - 1];
            if (!right) {
                sweep(d, pre, false);
                combine(pre, edge, boundary, ADD);
            }
            if (!left || right)
                combine(d, edge, b, ADD);
            if (!left)
                sweep(b, post, true);
            if (!left && !right)
                combine(boundary, post, both, MAXIMUM);
            const Curve &keep = left ? (right ? b : boundary) : (right ? post : both);
            // a has no predecessor attached. Keep the mapping separately from the value curve.
            for (auto &p : keep)
                history.push_back({p.hi, p.from});
            count[i] = history.size();
            largest = std::max(largest, keep.size());
            work += d.size();
            combine(a, keep, d, ADD);
        }
        double *t = release.mutable_data();
        auto answer = top(d);
        val = answer.first;
        t[s.n - 1] = answer.second;
        for (int i = s.n - 1; i >= 1; --i) {
            size_t j = count[i - 1];
            while (j + 1 < count[i] && t[i] > history[j].end)
                ++j;
            double prev = history[j].prev;
            t[i - 1] = prev == SAME ? t[i] : prev;
            if ((s.right[i - 1] && t[i - 1] < t[i]) || (s.left[i - 1] && t[i - 1] > t[i]))
                throw std::runtime_error("Inconsistent implication in traceback");
        }
    }
    return py::make_tuple(release, val, history.size(), largest, work + d.size());
}

// Independent optimum at each t. The two values need only be carried up to a common offset.
py::tuple unrestricted(X nodes, X site, X pair, Flag r, Flag l) {
    Source s(nodes, site, pair, r, l);
    const Curve zero = {{0, 1, Q{}, SAME}};
    Curve diff, edge, inc, gain, next, base, temp;
    double amount = 0;
    size_t work = 0;
    {
        py::gil_scoped_release lock;
        s.one(diff, 0, false);
        for (int i = 1; i < s.n; ++i) {
            s.two(edge, i - 1, false);
            if (s.right[i - 1])
                inc = zero;
            else
                combine(zero, diff, inc, MAXIMUM);
            amount += area(inc);
            combine(diff, edge, temp, ADD);
            if (s.left[i - 1])
                gain = temp;
            else
                combine(zero, temp, gain, MAXIMUM);
            combine(gain, inc, next, SUBTRACT);
            s.one(base, i, false);
            work += diff.size();
            combine(next, base, diff, ADD);
        }
        combine(zero, diff, inc, MAXIMUM);
        amount += area(inc);
    }
    return py::make_tuple(amount, work + diff.size());
}

// Dynamic programming over a supplied grid. Prefix and suffix scans avoid a quadratic label loop.
void sample(const Curve &c, const double *z, int m, vector<double> &out) {
    size_t i = 0;
    for (int j = 0; j < m; ++j) {
        while (i + 1 < c.size() && z[j] > c[i].hi)
            ++i;
        out[j] = c[i].f.eval(z[j]);
    }
}
py::tuple discrete(X nodes, X site, X pair, Flag r, Flag l, X grid) {
    Source s(nodes, site, pair, r, l);
    if (grid.ndim() != 1 || grid.size() < 2 || grid.size() > 10000000 || grid.data()[0] != 0.0 ||
        grid.data()[grid.size() - 1] != 1.0)
        throw std::invalid_argument("Check the grid endpoints");
    const double *z = grid.data();
    const int m = int(grid.size());
    for (int j = 1; j < m; ++j)
        if (!(z[j] > z[j - 1]))
            throw std::invalid_argument("Invalid grid");
    X release(s.n);
    double val = 0;
    {
        py::gil_scoped_release lock;
        Curve c;
        vector<double> dp(m), base(m), next(m), fee(m);
        // Use checkpoints instead of allocating n times m backpointers for a very long text.
        const bool blockwise = size_t(s.n) * m > 16000000;
        const int stride = blockwise ? int(std::ceil(std::sqrt(double(s.n)))) : s.n;
        vector<int> trace(size_t(stride) * m);
        vector<vector<double>> points;
        auto advance = [&](int i, int *prev) {
            s.one(c, i);
            sample(c, z, m, base);
            s.two(c, i - 1);
            sample(c, z, m, fee);
            double best = -INFINITY;
            int k = -1;
            // P(s<=t) + G(t), or just the equality case if the predecessor requires us.
            for (int j = 0; j < m; ++j) {
                if (s.right[i - 1] || dp[j] > best) {
                    best = dp[j];
                    k = j;
                }
                next[j] = best + fee[j];
                prev[j] = k;
            }
            if (!s.left[i - 1]) {
                best = -INFINITY;
                for (int j = m - 1; j >= 0; --j) {
                    const double h = dp[j] + fee[j];
                    if (h >= best) {
                        best = h;
                        k = j;
                    }
                    if (best > next[j]) {
                        next[j] = best;
                        prev[j] = k;
                    }
                }
            }
            for (int j = 0; j < m; ++j)
                dp[j] = next[j] + base[j];
        };
        s.one(c, 0);
        sample(c, z, m, dp);
        for (int i = 1; i < s.n; ++i) {
            if (blockwise && (i - 1) % stride == 0)
                points.push_back(dp);
            advance(i, trace.data() + size_t((i - 1) % stride) * m);
        }
        int best = int(std::max_element(dp.begin(), dp.end()) - dp.begin());
        val = dp[best];
        auto *times = release.mutable_data();
        times[s.n - 1] = z[best];
        for (int end = s.n - 1; end > 0;) {
            const int block = (end - 1) / stride;
            int a = block * stride + 1;
            if (blockwise && end != s.n - 1) {
                dp = points[block];
                for (int i = a; i <= end; ++i)
                    advance(i, trace.data() + size_t(i - a) * m);
            }
            for (int i = end; i >= a; --i) {
                best = trace[size_t(i - a) * m + best];
                times[i - 1] = z[best];
            }
            end = a - 1;
        }
    }
    return py::make_tuple(release, val);
}
} // namespace
PYBIND11_MODULE(_reveal, m) {
    m.def("continuous", &continuous);
    m.def("unrestricted", &unrestricted);
    m.def("grid", &discrete);
}
