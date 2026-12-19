// Form a certificate about all screens of every high-scoring reading plan.
// This includes the exact and residual-checked transitions of the two prior experiments.
#include "reveal_bounds.cpp"

namespace {
struct State {
    Curve d;
    double upper = 0., lower = 0.;
    size_t records = 0, times = 0;
};

struct Workspace {
    Curve a, b, pre, boundary, post, edge, both, tmp;

    // h is the step in the chosen reading direction. All input arrays retain their true indices.
    template<bool record>
    void forward(const Source &s, State &row, int h, bool reverse, size_t limit,
                 double tolerance, vector<Trace> *history = nullptr) {
        const int i = reverse ? s.n - 1 - h : h;
        if (h == 0) {
            s.one(row.d, i);
        } else {
            const int j = reverse ? i : i - 1;
            const bool right = reverse ? s.left[j] : s.right[j];
            const bool left = reverse ? s.right[j] : s.left[j];
            s.two(edge, j);
            s.one(a, i);
            if (!right) {
                sweep(row.d, pre, false);
                combine(pre, edge, boundary, ADD);
            }
            if (!left || right)
                combine(row.d, edge, b, ADD);
            if (!left)
                sweep(b, post, true);
            if (!left && !right)
                combine(boundary, post, both, MAXIMUM);
            const Curve &keep = left ? (right ? b : boundary) : (right ? post : both);
            if constexpr (record) {
                for (auto &p : keep)
                    history->push_back({p.hi, p.from});
            }
            combine(a, keep, row.d, ADD);
        }
        if (row.d.size() > limit && tolerance > 0 && h + 1 < s.n)
            compact(row, tolerance);
    }

    void compact(State &row, double tolerance) {
        tmp.clear();
        Error e;
        simplify(row.d, tmp, 0, row.d.size(), tolerance * .5, e);
        row.records += row.d.size() - tmp.size();
        row.times++;
        row.lower += e.lo;
        row.upper += e.hi;
        row.d.swap(tmp);
    }
};

py::tuple fast_path(X nodes, X site, X pair, Flag r, Flag l, double tolerance, int trigger) {
    Source s(nodes, site, pair, r, l);
    if (!std::isfinite(tolerance) || tolerance < 0 || trigger < 1)
        throw std::invalid_argument("Check precision");
    X release(s.n);
    double *t = release.mutable_data();
    State x;
    size_t work = 0, peak = 0, cells = 0;
    double value = 0;
    {
        py::gil_scoped_release lock;
        vector<Trace> history;
        history.reserve(size_t(s.n) * 5);
        vector<size_t> count(s.n);
        Workspace w;
        for (int i = 0; i < s.n; ++i) {
            w.forward<true>(s, x, i, false, trigger, tolerance, &history);
            count[i] = history.size();
            work += x.d.size();
            peak = std::max(peak, x.d.size());
        }
        cells = history.size();
        auto last = top(x.d);
        t[s.n-1] = last.second;
        value = last.first;
        for (int i = s.n-1; i > 0; --i) {
            size_t j = count[i-1];
            while (j + 1 < count[i] && t[i] > history[j].end)
                ++j;
            double f = history[j].prev;
            t[i-1] = f == SAME ? t[i] : f;
            if ((s.right[i-1] && t[i-1] < t[i]) || (s.left[i-1] && t[i-1] > t[i]))
                throw std::runtime_error("Invalid traceback");
        }
    }
    return py::make_tuple(release, value, cells, peak, work, x.lower, x.upper, x.records, x.times);
}

// Extremes of a superlevel set on a monotone piece. Closed outer endpoints are conservative.
void segment(Q f, double l, double r, double cut, double &lo, double &hi) {
    double a = f.eval(l), b = f.eval(r);
    if (std::max(a, b) < cut)
        return;
    if (a < cut)
        l = crossing(f, l, r, cut);
    else if (b < cut)
        r = crossing(f, r, l, cut);
    lo = std::min(lo, l);
    hi = std::max(hi, r);
}

void extremes(const Curve &x, double cut, double &lo, double &hi) {
    lo = 1.;
    hi = 0.;
    for (auto &p : x) {
        if (p.f.a != 0) {
            double mid = -0.5 * p.f.b / p.f.a;
            if (p.lo < mid && mid < p.hi) {
                segment(p.f, p.lo, mid, cut, lo, hi);
                segment(p.f, mid, p.hi, cut, lo, hi);
                continue;
            }
        }
        segment(p.f, p.lo, p.hi, cut, lo, hi);
    }
    if (lo > hi)
        throw std::runtime_error("Empty release range. Check attained lower bound and numerical padding.");
}

py::tuple ranges(X nodes, X site, X pair, Flag r, Flag l, X cuts, double tolerance, int trigger,
                 int stride) {
    Source s(nodes, site, pair, r, l);
    if (!std::isfinite(tolerance) || tolerance < 0 || trigger < 1 ||
        cuts.ndim() != 1 || cuts.size() < 1 || cuts.size() > 256 || stride < 1 || stride > s.n)
        throw std::invalid_argument("Check accuracy, level count and block size");
    const double *target = cuts.data();
    int bands = int(cuts.size());
    for (int j=0; j<bands; ++j)
        if (!std::isfinite(target[j]))
            throw std::invalid_argument("Nonfinite target");
    X left({bands, s.n}), right({bands, s.n}), opt(s.n);
    double *lo = left.mutable_data(), *hi = right.mutable_data(), *best = opt.mutable_data();
    size_t saved = 0, peak = 0, steps = 0, work = 0;
    double worst = 0;
    {
        py::gil_scoped_release lock;
        Workspace a, b;
        State x, y;
        vector<State> checkpoints;
        // The last incomplete block can be constructed without an extra pass.
        int last = ((s.n - 1) / stride) * stride;
        for (int i = 0; i < last; ++i) {
            if (i % stride == 0) {
                checkpoints.push_back(x);
                saved += x.d.size();
            }
            a.forward<false>(s, x, i, false, trigger, tolerance);
            work += x.d.size();
            ++steps;
        }
        vector<State> strip(stride);
        Curve combined, unary, marginal;
        for (int start = last; start >= 0; start -= stride) {
            int stop = std::min(start + stride, s.n);
            if (start != last) {
                x = std::move(checkpoints.back());
                checkpoints.pop_back();
                saved -= x.d.size();
            }
            size_t active = saved;
            for (int i = start; i < stop; ++i) {
                a.forward<false>(s, x, i, false, trigger, tolerance);
                work += x.d.size();
                ++steps;
                strip[i-start] = x;
                active += x.d.size();
            }
            peak = std::max(peak, active);
            for (int i = stop-1; i >= start; --i) {
                b.forward<false>(s, y, s.n-1-i, true, trigger, tolerance);
                work += y.d.size();
                ++steps;
                auto &z = strip[i-start];
                s.one(unary, i);
                combine(z.d, y.d, combined, ADD);
                combine(combined, unary, marginal, SUBTRACT);
                double extra = z.upper + y.upper;
                worst = std::max(worst, extra - z.lower - y.lower);
                best[i] = top(marginal).first + extra;
                for (int j = 0; j < bands; ++j) {
                    size_t id = size_t(s.n) * j + i;
                    extremes(marginal, target[j] - extra, lo[id], hi[id]);
                }
            }
        }
    }
    return py::make_tuple(left, right, opt, worst, peak * sizeof(Piece), steps, work);
}
} // namespace
PYBIND11_MODULE(_reveal_audit, m) {
    m.def("schedule", &fast_path);
    m.def("ranges", &ranges);
}
