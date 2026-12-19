// Joint constrained maximization of two relevance ratios, with a bound on unvisited weights.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
namespace {
using X = std::vector<double>;
using I = std::vector<int>;
using Back = std::array<int8_t, 2>;
constexpr double missing = -std::numeric_limits<double>::infinity();

void check(const I &cost, const X &u, const X &g, int cap, double r) {
    if (cost.empty() || cost.size() != u.size() || cost.size() != g.size() + 1 || cap < 0 ||
        cap > 4096 || !(r > 0.) || !std::isfinite(r) || cost.size() > 100000 ||
        (1 + cap) * cost.size() > 50000000)
        throw std::invalid_argument("Check dimensions, cap and denominator");
    for (int c : cost)
        if (c <= 0 || c > 1000000)
            throw std::invalid_argument("Invalid price");
    for (double v : u)
        if (!std::isfinite(v))
            throw std::invalid_argument("Invalid unary");
    for (double v : g)
        if (!std::isfinite(v))
            throw std::invalid_argument("Invalid pair");
}

struct Single {
    I path;
    double best = missing;
    X scores;
    int index = 0;
    Single(const I &cost, const X &u, const X &g, int cap, double offset, const I &fixed) {
        check(cost, u, g, cap, offset);
        int n = int(u.size()), width = cap + 1;
        std::vector<char> req(n);
        int available = cap;
        for (int i : fixed) {
            if (i < 0 || i >= n || req[i] || cost[i] > available)
                throw std::invalid_argument("Invalid anchors");
            req[i] = true;
            available -= cost[i];
        }
        std::vector<Back> prev(size_t(width) * n);
        using Pair = std::array<double, 2>;
        const Pair empty{missing, missing};
        std::vector<Pair> a(width, empty), b(width);
        a[0][0] = 0.;
        for (int i = 0; i < n; ++i) {
            double bonus = i ? g[i - 1] : 0.;
            for (int j = 0; j <= cap; ++j) {
                b[j] = empty;
                auto &row = prev[size_t(i) * width + j];
                if (!req[i]) {
                    row[0] = int8_t(a[j][1] > a[j][0]);
                    b[j][0] = a[j][row[0]];
                }
                if (j >= cost[i]) {
                    const Pair &old = a[j - cost[i]];
                    row[1] = int8_t(old[1] + bonus > old[0]);
                    b[j][1] = u[i] + std::max(old[0], old[1] + bonus);
                }
            }
            a.swap(b);
        }
        scores.resize(width);
        int end = 0;
        for (int j = 0; j <= cap; ++j) {
            double score = scores[j] = std::max(a[j][0], a[j][1]);
            if (score / (offset + j) > best) {
                best = score / (offset + j);
                index = j;
                end = int(a[j][1] > a[j][0]);
            }
        }
        int j = index;
        for (int i = n - 1; i >= 0; --i) {
            int from = prev[size_t(i) * width + j][end];
            if (end) {
                path.push_back(i);
                j -= cost[i];
            }
            end = from;
        }
        if (j || end)
            throw std::logic_error("Invalid traceback");
        std::reverse(path.begin(), path.end());
    }
};

auto one(const I &cost, const X &u, const X &g, int cap, double offset, const I &fixed) {
    Single p(cost, u, g, cap, offset, fixed);
    return std::make_tuple(p.path, p.best);
}

struct Score {
    double t = 0., s = 0., v = missing;
};
struct Bound {
    double x, y, p, q, scale, target;
    int id;
    double upper() const {
        if (p == missing || q == missing)
            return missing;
        if (x == y)
            return scale * std::max(p, q);
        const double z = (target - x) / (y - x);
        return scale * ((1. - z) * p + z * q);
    }
    void add(double w, double value) {
        if (w >= x && w <= target) {
            x = w;
            p = value;
        }
        if (w <= y && w >= target) {
            y = w;
            q = value;
        }
    }
};

auto joint(const I &c, const X &u, const X &v, const X &g, const X &h, int tiny, int shortcap,
           double r, double s, int limit, double tolerance, double first_weight) {
    Single a(c, u, g, tiny, r, {});
    Single b(c, v, h, shortcap, s, {});
    if (tiny > shortcap || limit < 0 || tolerance < 0. || !std::isfinite(tolerance) ||
        !(first_weight > 0.) || !std::isfinite(first_weight))
        throw std::invalid_argument("Bad joint budget");
    const int stride = 1 + shortcap, cells = (1 + tiny) * stride, n = int(c.size());
    if (cells > 500000 || size_t(n) * cells > 30000000)
        throw std::invalid_argument("Too many states");
    const double independent = first_weight * a.best + b.best;
    std::vector<Bound> bounds;
    for (int t = 0; t <= tiny; ++t)
        if (std::isfinite(a.scores[t]))
            for (int d = t; d <= shortcap; ++d)
                if (std::isfinite(b.scores[d])) {
                    const double st = first_weight / (r + t), sd = 1. / (s + d);
                    bounds.push_back({0., 1., a.scores[t], b.scores[d], st + sd, sd / (st + sd),
                                      t * stride + d});
                }
    if (std::includes(b.path.begin(), b.path.end(), a.path.begin(), a.path.end()))
        return std::make_tuple(a.path, b.path, independent, independent, 0, independent, int64_t(0));
    using State = std::array<Score, 3>;
    std::vector<State> prev(cells), next(cells);
    std::vector<std::array<int8_t, 3>> parent(size_t(n) * cells);
    I front, up;
    I tpath, spath;
    double best = 0., bound = independent;
    int rounds = 0;
    int64_t steps = 0;
    for (;;) {
        double priority = missing, w = 0.;
        for (const auto &z : bounds) {
            double val = z.upper();
            if (val > priority) {
                priority = val;
                w = z.target;
            }
        }
        bound = std::max(best, priority);
        if (bound - best <= tolerance || (limit && rounds == limit))
            break;
        if (++rounds > cells)
            throw std::logic_error("Numerical convergence failed");
        std::fill(prev.begin(), prev.end(), State{});
        prev[0][0].v = 0.;
        front.assign(1, 0);
        const auto compute = [&](Score &x, double add_t, double add_s) {
            x.t += add_t;
            x.s += add_s;
            x.v = (1. - w) * x.t + w * x.s;
        };
        for (int i = 0; i < n; ++i) {
            up.clear();
            std::fill(next.begin(), next.end(), State{});
            const double tbonus = i ? g[i - 1] : 0., sbonus = i ? h[i - 1] : 0.;
            auto point = parent.data() + size_t(i) * cells;
            for (int k : front) {
                const auto &src = prev[k];
                const int t = k / stride, d = k - t * stride;
                const int which = (src[1].v > src[0].v) ? 1 : 0;
                int pick = (src[2].v > src[which].v) ? 2 : which;
                auto set = [&](int pos, int y, int x, Score z) {
                    State &dest = next[pos];
                    if (dest[0].v == missing && dest[1].v == missing && dest[2].v == missing)
                        up.push_back(pos);
                    dest[y] = z;
                    point[pos][y] = int8_t(x);
                };
                set(k, 0, pick, src[pick]);
                if (d + c[i] > shortcap)
                    continue;
                int used = src[2].v > src[1].v ? 2 : 1;
                pick = src[used].v + w * sbonus > src[0].v ? used : 0;
                auto out = src[pick];
                compute(out, 0., v[i] + (pick ? sbonus : 0.));
                set(k + c[i], 1, pick, out);
                if (t + c[i] > tiny)
                    continue;
                used = src[2].v + (1. - w) * tbonus > src[1].v ? 2 : 1;
                pick = src[used].v + w * sbonus + (used == 2 ? (1. - w) * tbonus : 0.) > src[0].v
                           ? used
                           : 0;
                out = src[pick];
                compute(out, u[i] + (pick == 2 ? tbonus : 0.), v[i] + (pick ? sbonus : 0.));
                set(k + (stride + 1) * c[i], 2, pick, out);
            }
            prev.swap(next);
            front.swap(up);
            steps += int(front.size());
        }
        int trace = -1, last = 0;
        for (auto &z : bounds) {
            if (z.p == missing || z.q == missing)
                continue;
            const auto &col = prev[z.id];
            int h1 = col[1].v > col[0].v ? 1 : 0;
            int k = col[2].v > col[h1].v ? 2 : h1;
            if (col[k].v == missing) {
                z.p = z.q = missing;
                continue;
            }
            for (int j = 0; j <= 2; ++j)
                if (col[j].v != missing) {
                    double got = first_weight * col[j].t / (r + z.id / stride) +
                                 col[j].s / (s + z.id % stride);
                    if (got > best) {
                        trace = z.id;
                        last = j;
                        best = got;
                    }
                }
            z.add(w, col[k].v);
            if (z.x == z.y)
                z.p = z.q = missing;
        }
        if (trace >= 0) {
            tpath.clear();
            spath.clear();
            for (int i = n - 1; i >= 0; --i) {
                int from = parent[size_t(i) * cells + trace][last];
                if (last) {
                    spath.push_back(i);
                    trace -= c[i];
                }
                if (last == 2) {
                    tpath.push_back(i);
                    trace -= stride * c[i];
                }
                last = from;
            }
            if (trace || last)
                throw std::logic_error("Invalid joint traceback");
            std::reverse(tpath.begin(), tpath.end());
            std::reverse(spath.begin(), spath.end());
        }
    }
    return std::make_tuple(tpath, spath, best, bound, rounds, independent, steps);
}
} // namespace
PYBIND11_MODULE(_accounts, m) {
    m.def("one", &one, py::arg("words"), py::arg("u"), py::arg("links"), py::arg("cap"),
          py::arg("offset"), py::arg("required") = I(), py::call_guard<py::gil_scoped_release>());
    m.def("joint", &joint, py::arg("words"), py::arg("tiny_u"), py::arg("short_u"),
          py::arg("tiny_links"), py::arg("short_links"), py::arg("cap1"), py::arg("cap2"),
          py::arg("target1"), py::arg("target2"), py::arg("limit") = 0,
          py::arg("tolerance") = 1.e-11, py::arg("first_weight") = 1.,
          py::call_guard<py::gil_scoped_release>());
}
