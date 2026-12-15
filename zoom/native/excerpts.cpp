// An exact budgeted path solver for visible runs with an optional price certificate.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
using X = std::vector<double>;
using I = std::vector<int>;
constexpr double no = -std::numeric_limits<double>::infinity();
struct Line {
    double val = no;
    int count = 0;
    int action = 0;
};
struct Point {
    double raw;
    int count;
};
struct Path {
    int n, cap, runs, d, states, columns;
    double target, charge;
    X open, extend;
    std::vector<char> required;
    I picked;
    double ratio = 0.;
    std::vector<Line> table;
    int calls = 0;
    int64_t updates = 0, possible = 0;
    double certified = 0., before = 0.;
    bool resolved = false;

    Path(const X &u, const X &links, int budget, int maxruns, int minrun, double offset, double fee,
         const I &fixed)
        : n(int(u.size())), cap(std::min(n, budget)), runs(maxruns), d(minrun), target(offset),
          charge(fee), open(n), extend(n), required(n), picked(fixed) {
        if (!n || n > 250000 || links.size() + 1 != u.size() || cap < 0 || cap > 8192 || runs < 1 ||
            d < 1 || d > 8192 || fee < 0 || offset <= 0 || !std::isfinite(fee + offset))
            throw std::invalid_argument("Check sizes, charges and offset");
        runs = std::min(runs, 1 + cap / d);
        states = (runs + 1) * 2;
        columns = cap + 1;
        if (size_t(n + 1) * states * columns > 250000000ULL)
            throw std::invalid_argument("Too many budget states");
        double last = 0.;
        for (int i = 0; i < n; ++i) {
            extend[i] = u[i] + (i ? links[i - 1] : 0.);
            if (!std::isfinite(extend[i]) || !std::isfinite(u[i]))
                throw std::invalid_argument("Nonfinite coefficient");
            last += extend[i];
            if (i >= d)
                last -= extend[i - d];
            if (i + 1 >= d)
                open[i + 1 - d] = last - (i + 1 > d ? links[i - d] : 0.) - charge;
        }
        // The compulsory view itself is the feasible initial policy.
        int lastpos = -2, blocks = 0, run = 0;
        double score = 0.;
        for (int i : fixed) {
            if (i < 0 || i >= n || i <= lastpos)
                throw std::invalid_argument("Invalid required address");
            if (i == lastpos + 1) {
                score += extend[i];
                ++run;
            } else {
                if (run && run < d)
                    throw std::invalid_argument("Short required run");
                ++blocks;
                run = 1;
                score += u[i] - charge;
            }
            required[i] = true;
            lastpos = i;
        }
        if ((run && run < d) || blocks > runs || int(fixed.size()) > cap)
            throw std::invalid_argument("Initial view must be feasible");
        ratio = score / (target + fixed.size());
    }

    // State r is the number of openings remaining and the low bit permits extending a run.
    // Backward support at an arbitrary word price; no word budget dimension.
    Point support(double p) {
        ++calls;
        table.resize(size_t(n + 1) * states);
        const int base = n * states;
        std::fill_n(table.data() + base, states, Line{0., 0, 0});
        for (int i = n - 1; i >= 0; --i) {
            const int pos = i * states;
            for (int j = 0; j < states; j += 2) {
                Line omit = required[i] ? Line{} : table[pos + states + j];
                omit.action = 0;
                Line start = omit;
                if (j >= 2 && i + d <= n) {
                    const auto &c = table[(i + d) * states + j - 1];
                    double v = c.val + open[i] - p * d;
                    if (v > start.val || (v == start.val && c.count + d < start.count))
                        start = {v, c.count + d, d};
                }
                table[pos + j] = start;
                const auto &c = table[pos + states + j + 1];
                double v = c.val + extend[i] - p;
                if (v > omit.val || (v == omit.val && c.count + 1 < omit.count))
                    omit = {v, c.count + 1, 1};
                table[pos + j + 1] = omit;
            }
        }
        auto x = table[states - 2];
        if (!std::isfinite(x.val))
            throw std::logic_error("No feasible relaxation");
        return {x.val + p * x.count, x.count};
    }

    void update(Point z) {
        double got = z.raw / (z.count + target);
        if (z.count > cap || got <= ratio)
            return;
        ratio = got;
        picked.clear();
        int j = states - 2;
        for (int i = 0; i < n;) {
            int h = table[i * states + j].action;
            if (h == 0) {
                ++i;
                j &= ~1;
            } else {
                for (int l = 0; l < h; ++l)
                    picked.push_back(i + l);
                if (!(j & 1))
                    --j;
                i += h;
            }
        }
        if (int(picked.size()) != z.count)
            throw std::logic_error("Lost addresses");
    }

    double upper(double price, double score) const {
        // For price >= incumbent, every feasible ratio improvement times its
        // denominator is bounded by the supporting line evaluated at the cap.
        return std::max(0., score + (price - ratio) * cap - ratio * target);
    }

    double probe(int limit, double eps) {
        Point affordable = {ratio * (target + picked.size()), int(picked.size())};
        Point large = {0., -1};
        double p = ratio, bestp = ratio, bestgap = std::numeric_limits<double>::infinity();
        for (int it = 0; it < limit; ++it) {
            double at = p;
            Point z = support(p);
            if (z.count <= cap) {
                update(z);
                affordable = z;
            }
            if (p >= ratio) {
                double gap = upper(p, table[states - 2].val);
                if (gap <= eps * target) {
                    resolved = true;
                    certified = gap / target;
                    return p;
                }
                if (gap < bestgap) {
                    bestp = p;
                    bestgap = gap;
                }
            }
            if (z.count > cap)
                large = z;
            if (large.count < 0 || ratio > p) {
                p = ratio;
                large = {0., -1};
            } else {
                p = (large.raw - affordable.raw) / (large.count - affordable.count);
                if (p < ratio) {
                    p = ratio;
                    large = {0., -1};
                }
            }
            if (std::abs(p - at) < 1.e-13)
                break;
        }
        bestp = std::max(bestp, ratio);
        // Recreate the suffix table used for admissible pruning.
        support(bestp);
        before = upper(bestp, table[states - 2].val) / target;
        if (before <= eps) {
            resolved = true;
            certified = before;
        }
        return bestp;
    }

    void exact(bool prune, double price) {
        // Sparse lists of reachable (remaining runs, previous state, length)
        // in a ring. A state can have incoming edges only one or d words earlier.
        const int ring = std::min(n, d) + 1;
        const int stride = states * columns;
        std::vector<X> scores(ring, X(stride, no));
        std::vector<I> active(ring);
        std::unique_ptr<uint8_t[]> parent(new uint8_t[size_t(n + 1) * stride]);
        const int init = (states - 2) * columns;
        scores[0][init] = 0.;
        active[0].push_back(init);
        for (int i = 0; i < n; ++i) {
            auto &current = active[i % ring];
            auto &val = scores[i % ring];
            auto send = [&](int pos, int state, int length, double raw, int previous) {
                const int address = state * columns + length;
                auto &cell = scores[pos % ring][address];
                if (raw <= cell)
                    return;
                if (prune) {
                    double optimistic = raw - price * length + table[pos * states + state].val +
                                        (price - ratio) * cap - ratio * target;
                    if (optimistic < -1.e-9)
                        return;
                }
                if (cell == no)
                    active[pos % ring].push_back(address);
                cell = raw;
                parent[size_t(pos) * stride + address] = uint8_t(previous & 1);
            };
            for (int key : current) {
                ++updates;
                int j = key / columns, count = key - j * columns;
                double raw = val[key];
                val[key] = no;
                if (!required[i])
                    send(i + 1, j & ~1, count, raw, j);
                if (j & 1) {
                    if (count < cap)
                        send(i + 1, j, count + 1, raw + extend[i], j);
                } else if (j >= 2 && i + d <= n && count + d <= cap)
                    send(i + d, j - 1, count + d, raw + open[i], j);
            }
            current.clear();
        }
        int best = -1;
        for (int key : active[n % ring]) {
            double got = scores[n % ring][key] / (target + key % columns);
            if (got > ratio) {
                ratio = got;
                best = key;
            }
        }
        if (best < 0)
            return;
        picked.clear();
        int i = n, j = best / columns, count = best % columns;
        while (i > 0) {
            int prev = parent[size_t(i) * stride + j * columns + count];
            if (j & 1) {
                int delta = prev ? 1 : d;
                for (int h = 1; h <= delta; ++h)
                    picked.push_back(i - h);
                i -= delta;
                count -= delta;
                if (!prev)
                    ++j;
            } else {
                --i;
                j += prev;
            }
        }
        if (i || count || j != states - 2)
            throw std::logic_error("Broken budget traceback");
        std::reverse(picked.begin(), picked.end());
    }
};

auto optimize(const X &u, const X &g, int cap, int runs, int minrun, double offset, double fee,
              const I &required, int method, int proposals, double eps) {
    if (method < 0 || method > 2 || proposals < 1 || proposals > 256 || eps < 0 ||
        !std::isfinite(eps))
        throw std::invalid_argument("Bad algorithm option");
    Path p(u, g, cap, runs, minrun, offset, fee, required);
    double price = method ? p.probe(proposals, eps) : 0.;
    if (!p.resolved)
        p.exact(method == 2, price);
    return std::make_tuple(p.picked, p.ratio, p.calls, p.updates, p.resolved, p.certified,
                           p.before);
}
} // namespace
PYBIND11_MODULE(_excerpts, m) {
    m.def("optimize", &optimize, py::arg("unary"), py::arg("links"), py::arg("cap"),
          py::arg("runs"), py::arg("minimum"), py::arg("offset"), py::arg("fee"),
          py::arg("required") = I(), py::arg("method") = 2, py::arg("proposals") = 8,
          py::arg("eps") = 1.e-11, py::call_guard<py::gil_scoped_release>());
}
