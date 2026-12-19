// Both modules deliberately share the frozen reference arithmetic.
#include "reveal.cpp"
namespace {
struct Trace {
    double end, prev;
};
// For a coarse cell choose lower or upper constant rewards. A release always occurs on a boundary.
vector<double> outside(const Source &s, int per, int sign) {
    const int m = per * (s.m - 1) + 1;
    if (m > 65535 || size_t(s.n) * m > 200000000)
        throw std::invalid_argument("Use fewer enclosure subdivisions");
    vector<double> knots(m), dp(m), other(m), a(m), g(m);
    for (int j = 0; j < s.m - 1; ++j)
        for (int h = 0; h < per; ++h)
            knots[j * per + h] = s.k[j] + (s.k[j + 1] - s.k[j]) * h / per;
    knots.back() = 1.0;
    vector<uint16_t> trace(size_t(s.n - 1) * m);
    auto cumulative = [&](vector<double> &y, const double *v, bool unary) {
        y[m - 1] = 0;
        for (int j = s.m - 2; j >= 0; --j) {
            double width = (s.k[j + 1] - s.k[j]) / per;
            double offset = (v[j + 1] - v[j]) / per;
            bool greater = offset >= 0;
            int side = (greater == (sign > 0)) ? 1 : 0;
            for (int h = per - 1; h >= 0; --h) {
                int i = j * per + h;
                double level = v[j] + offset * (h + side);
                if (unary)
                    level += sign * 1e-8 * (1. + std::abs(level));
                else
                    level = std::max(0., level);
                y[i] = y[i + 1] + width * level;
            }
        }
    };
    cumulative(dp, s.u, true);
    for (int i = 1; i < s.n; ++i) {
        cumulative(a, s.u + size_t(i) * s.m, true);
        cumulative(g, s.g + size_t(i - 1) * s.m, false);
        uint16_t *old = trace.data() + size_t(i - 1) * m;
        double best = -INFINITY;
        int k = -1;
        for (int j = 0; j < m; ++j) {
            if (s.right[i - 1] || dp[j] > best) {
                best = dp[j];
                k = j;
            }
            other[j] = best + g[j];
            old[j] = (uint16_t)k;
        }
        if (!s.left[i - 1]) {
            best = -INFINITY;
            for (int j = m - 1; j >= 0; --j) {
                double d = dp[j] + g[j];
                if (d > best) {
                    best = d;
                    k = j;
                }
                if (best > other[j]) {
                    other[j] = best;
                    old[j] = (uint16_t)k;
                }
            }
        }
        double center = other[0] + a[0];
        for (int j = 0; j < m; ++j)
            dp[j] = (other[j] + a[j]) - center;
    }
    int index = int(std::max_element(dp.begin(), dp.end()) - dp.begin());
    vector<double> at(s.n);
    at.back() = knots[index];
    for (int i = s.n - 1; i > 0; --i) {
        index = trace[size_t(i - 1) * m + index];
        at[i - 1] = knots[index];
    }
    return at;
}

struct Enclosure {
    vector<double> lo, hi;
    explicit Enclosure(const Source &s, int per) {
        if (per <= 0 || per > 32767 || size_t(per) * (s.m - 1) >= 65535)
            throw std::invalid_argument("Bad bracket grid");
        for (size_t j = 0; j < size_t(s.n - 1) * s.m; ++j)
            if (s.g[j] < 0)
                throw std::invalid_argument("Bracketing requires nonnegative links");
        lo = outside(s, per, 1);
        hi = outside(s, per, -1);
        for (int i = 0; i < s.n; ++i)
            if (lo[i] > hi[i])
                throw std::runtime_error("Enclosure arithmetic failed");
    }
};

py::tuple bounds(X nodes, X site, X pair, Flag r, Flag l, int per) {
    Source s(nodes, site, pair, r, l);
    Enclosure box(s, per);
    X lo(s.n), hi(s.n);
    std::copy(box.lo.begin(), box.lo.end(), lo.mutable_data());
    std::copy(box.hi.begin(), box.hi.end(), hi.mutable_data());
    return py::make_tuple(lo, hi);
}

double at(const Curve &curve, double t) {
    auto it = std::lower_bound(curve.begin(), curve.end(), t,
                               [](const Piece &p, double x) { return p.hi < x; });
    if (it == curve.end())
        return curve.back().f.eval(t);
    return it->f.eval(t);
}
void trim(const Curve &input, Curve &out, double lo, double hi, double slope) {
    out.clear();
    if (lo > 0)
        emit(out, 0, lo, Q{0, slope, at(input, lo) - slope * lo});
    for (auto &p : input) {
        double left = std::max(lo, p.lo), right = std::min(hi, p.hi);
        if (left < right)
            emit(out, left, right, p.f);
    }
    if (hi < 1)
        emit(out, hi, 1, Q{0, -slope, at(input, hi) + slope * hi});
}

// Residual between the exact optimal one-step update and a compressed polynomial.
struct Error {
    double lo = 0.0, hi = 0.0;
    void see(double y) {
        lo = std::min(lo, y);
        hi = std::max(hi, y);
    }
    void add(Q f, double left, double right) {
        see(f.eval(left));
        see(f.eval(right));
        if (f.a != 0) {
            double t = -0.5 * f.b / f.a;
            if (left < t && t < right)
                see(f.eval(t));
        }
    }
};

// Test an endpoint-preserving quadratic interpolant. Every accepted arc is audited.
void simplify(const Curve &x, Curve &out, size_t start, size_t stop, double tol, Error &combined) {
    if (stop == start + 1) {
        emit(out, x[start].lo, x[start].hi, x[start].f);
        return;
    }
    double a = x[start].lo, b = x[stop - 1].hi;
    if (b - a > 1e-12) {
        double ya = x[start].f.eval(a), yb = x[stop - 1].f.eval(b);
        double ym = at(x, 0.5 * (a + b));
        double second = 2 * (ya + yb - 2 * ym) / ((b - a) * (b - a));
        double first = (yb - ya) / (b - a) - second * (a + b);
        Q p = {second, first, ya - a * (second * a + first)};
        Error delta;
        for (size_t i = start; i < stop; ++i) {
            delta.add(x[i].f - p, x[i].lo, x[i].hi);
            if (delta.hi > tol || delta.lo < -tol)
                break;
        }
        // Avoid ill-conditioned extrapolation of very high curvature to the origin.
        if (delta.hi <= tol && delta.lo >= -tol && std::abs(second) < 1e7 &&
            std::abs(first) < 1e8) {
            emit(out, a, b, p);
            combined.see(delta.lo);
            combined.see(delta.hi);
            return;
        }
    }
    size_t mid = start + (stop - start) / 2;
    simplify(x, out, start, mid, tol, combined);
    simplify(x, out, mid, stop, tol, combined);
}

py::tuple solve(X nodes, X site, X pair, Flag r, Flag l, int per, double tolerance, int trigger,
                bool center) {
    Source s(nodes, site, pair, r, l);
    if (per < 0 || !std::isfinite(tolerance) || tolerance < 0 || trigger < 1)
        throw std::invalid_argument("Invalid precision");
    X release(s.n);
    size_t work = 0, peak = 0, cells = 0, changes = 0, compress_count = 0, narrow = 0;
    double val = 0, lower = 0, upper = 0;
    double *t = release.mutable_data();
    {
        py::gil_scoped_release lock;
        vector<double> lo, hi;
        if (per) {
            Enclosure e(s, per);
            lo.swap(e.lo);
            hi.swap(e.hi);
        }
        vector<Trace> path;
        path.reserve(size_t(s.n) * 3);
        vector<size_t> count(s.n);
        Curve d, a, b, pre, boundary, post, edge, both, tmp;
        long double bias = 0;
        auto compact = [&](int i) {
            if (center) {
                const double amount = d[0].f.c;
                bias += amount;
                for (auto &p : d)
                    p.f.c -= amount;
            }
            if (tolerance > 0 && d.size() > size_t(trigger) && i + 1 < s.n) {
                tmp.clear();
                Error err;
                simplify(d, tmp, 0, d.size(), tolerance * 0.5, err);
                lower += err.lo;
                upper += err.hi;
                changes += (d.size() - tmp.size());
                ++compress_count;
                d.swap(tmp);
            }
            if (per && (lo[i] > 0 || hi[i] < 1)) {
                double slope = 2;
                if (i + 1 < s.n)
                    for (int j = 0; j < s.m; ++j)
                        slope = std::max(slope, 2. + 2 * std::abs(s.g[size_t(i) * s.m + j]));
                trim(d, tmp, lo[i], hi[i], slope);
                d.swap(tmp);
                narrow += lo[i] == hi[i];
            }
            work += d.size();
            peak = std::max(peak, d.size());
        };
        s.one(d, 0);
        compact(0);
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
            // Coalesce identical predecessors even across a change of polynomial.
            for (auto &p : keep) {
                if (per && (p.hi < lo[i] || p.lo > hi[i]))
                    continue;
                if (path.size() > count[i - 1] && p.from == path.back().prev)
                    path.back().end = p.hi;
                else
                    path.push_back({p.hi, p.from});
            }
            if (path.size() == count[i - 1])
                throw std::runtime_error("Missing continuation");
            count[i] = path.size();
            combine(a, keep, d, ADD);
            compact(i);
        }
        cells = path.size();
        auto best = top(d);
        val = double(bias + best.first);
        t[s.n - 1] = best.second;
        if (per)
            t[s.n - 1] = std::clamp(t[s.n - 1], lo.back(), hi.back());
        for (int i = s.n - 1; i > 0; --i) {
            size_t j = count[i - 1];
            while (j + 1 < count[i] && t[i] > path[j].end)
                ++j;
            double prev = path[j].prev;
            double x = prev == SAME ? t[i] : prev;
            if (per)
                x = std::clamp(x, lo[i - 1], hi[i - 1]);
            if ((s.right[i - 1] && x < t[i]) || (s.left[i - 1] && x > t[i]))
                throw std::runtime_error("Invalid traceback");
            t[i - 1] = x;
        }
    }
    return py::make_tuple(release, val, lower, upper, work, peak, cells, changes, compress_count,
                          narrow);
}
} // namespace
PYBIND11_MODULE(_reveal_bounds, m) {
    m.def("bounds", &bounds);
    m.def("solve", &solve);
}
