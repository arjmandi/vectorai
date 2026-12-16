// Upper and lower Bellman solves for a scalar likelihood field. THEORY §§659-661.
// A response is supplied only after the user has received the next paid action.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int M = 8, ROOT = 255, END = 8;
constexpr double NEG = -std::numeric_limits<double>::infinity();
static void check(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid field, mesh or continuation");
}
static int bit(int b) { return __builtin_ctz(unsigned(b)); }

struct Node {
    double lo = 0, hi = 0, cost = 0, count = 0;
    int action = END;
};
struct Cell {
    int left = -1;
    double frac = 0, dl = 0, dr = 0;
};
struct Follow {
    double value, cost, count;
    int knot;
};

class Plan {
    int n, h, stride;
    bool curved;
    double price, edge, margin;
    std::array<int, 256> width{};
    std::vector<double> x;
    std::vector<Node> policy;
    std::vector<Cell> shifts;
    int knots, actions, lookups;
    bool valid = false;

    const Cell* row(int j, int k) const {
        return shifts.data() + (j * stride + k) * h;
    }

    // Shifted points increase with k, even when the response is uninformative.
    void prepare(int j, int y, double shift) {
        int left = 0;
        for (int k = 0; k < n; ++k) {
            double t = x[k] + shift;
            Cell& e = shifts[(j * stride + k) * h + y];
            if (t >= edge) e.left = -1;
            else {
                while (left + 1 < n && x[left + 1] <= t) ++left;
                e.left = left;
                e.dl = t - x[left];
                e.dr = t - x[left + 1];
                e.frac = e.dl / (x[left + 1] - x[left]);
            }
        }
    }

    // Return the chosen strategy at one of the two neighboring knots. A stop
    // wins ties with either purchase. The left knot wins ties with the right.
    Follow follow(int child, const Cell& e, double& hi) const {
        int a = e.left;
        if (a < 0 || a >= width[child]) {
            hi = 0;
            return {0, 0, 0, -1};
        }
        const Node& l = policy[child * stride + a];
        const Node zero{};
        const Node& r = a + 1 < width[child] ? policy[child * stride + a + 1] : zero;
        hi = l.hi + e.frac * (r.hi - l.hi);
        double v = l.lo - price * l.count * e.dl;
        double w = r.lo - price * r.count * e.dr;
        if (w > v && w > 0) return {w, r.cost + r.count * e.dr, r.count, a + 1};
        if (v > 0) return {v, l.cost + l.count * e.dl, l.count, a};
        return {0, 0, 0, -1};
    }

public:
    Plan(int intervals, int symbols, bool quadratic, double fee)
        : n(intervals), h(symbols), stride(0), curved(quadratic), price(fee) {
        check(n >= 1 && n <= 4096 && (h == 2 || h == 5 || h == 15));
        check(std::isfinite(price) && price >= 1e-12 && price <= 1e12);
        stride = n + 1;
        x.resize(stride);
        shifts.resize(M * stride * h);
        policy.resize(256 * stride);
    }

    py::tuple fit(Vec priors, Vec rewards, double base, Vec yes, Vec no) {
        valid = false;
        check(priors.ndim() == 1 && priors.size() == M && rewards.ndim() == 1 &&
              rewards.size() == M && yes.ndim() == 2 && yes.shape(0) == M && yes.shape(1) == h &&
              no.ndim() == 2 && no.shape(0) == M && no.shape(1) == h);
        const double* p = priors.data();
        const double* w = rewards.data();
        const double* a = yes.data();
        const double* b = no.data();
        check(std::isfinite(base) && base >= 0 && base <= 1e12);
        double p0 = 1, tv[M] = {}, bound[M];
        for (int j = 0; j < M; ++j) {
            check(p[j] >= 0 && p[j] <= 1 + 1e-12 && w[j] >= 0 && w[j] <= 1e12 &&
                  (p[j] > 0 || w[j] == 0));
            p0 -= p[j];
            double sy = 0, sn = 0;
            for (int t = j * h; t < (j + 1) * h; ++t) {
                check(a[t] >= 0 && b[t] > 0 && std::isfinite(p[j] * a[t] / b[t]));
                sy += a[t]; sn += b[t];
                tv[j] += std::max(0., b[t] - a[t]);
            }
            check(std::abs(sy - 1) <= 1e-11 && std::abs(sn - 1) <= 1e-11);
            tv[j] *= p[j];
        }
        check(p0 >= -1e-11);
        p0 = std::max(0., p0);
        edge = 0;
        for (int j = 0; j < M; ++j) {
            bound[j] = w[j] / price - p[j] - p0;
            edge = std::max(edge, bound[j]);
        }
        for (int k = 0; k <= n; ++k) {
            double u = double(k) / n;
            x[k] = edge * (curved ? u * u : u);
            check(edge == 0 || k == 0 || x[k] > x[k - 1]);
        }
        for (int j = 0; j < M; ++j) for (int y = 0; y < h; ++y) {
            int t = j * h + y;
            prepare(j, y, p[j] * a[t] / b[t]);
        }
        knots = actions = lookups = 0;
        double root[M + 1] = {};
        root[END] = base;
        // The root needs only the initial x=0. Internal states have no
        // access to the free fallback. No entries outside width are read.
        for (int set = 1; set <= ROOT; ++set) {
            const bool start = set == ROOT;
            double r = p0, ceiling = 0, cutoff[M];
            const int others = __builtin_popcount(unsigned(set)) - 1;
            for (int t = set; t; t &= t - 1) {
                int j = bit(t);
                r += p[j];
                ceiling = std::max(ceiling, bound[j]);
                cutoff[j] = w[j] / price + others * tv[j];
            }
            if (start) r = 1;
            int k = 0;
            int viable = set;
            for (; start ? k == 0 : (k < n && x[k] < ceiling); ++k) {
                const double z = r + x[k];
                if (!start) {
                    for (int t = viable; t; t &= t - 1) {
                        int j = bit(t);
                        if (cutoff[j] + 1e-13 < z) viable ^= 1 << j;
                    }
                    if (!viable) break;
                }
                Node best;
                if (start) best.hi = best.lo = base;
                ++knots;
                for (int t = viable; t; t &= t - 1) {
                    ++actions;
                    const int j = bit(t), child = set ^ (1 << j);
                    const Cell* targets = row(j, k);
                    Node v;
                    v.action = j;
                    v.lo = v.hi = w[j] - price * z;
                    v.count = 1;
                    v.cost = z;
                    if (width[child] > 0) {
                        const double* weight = b + j * h;
                        lookups += h;
                        for (int y = 0; y < h; ++y) {
                            double high;
                            Follow q = follow(child, targets[y], high);
                            v.lo += weight[y] * q.value;
                            v.hi += weight[y] * high;
                            v.count += weight[y] * q.count;
                            v.cost += weight[y] * q.cost;
                        }
                    }
                    if (start) root[j] = v.hi;
                    double top = std::max(v.hi, best.hi);
                    if (v.lo > best.lo) best = v;
                    best.hi = top;
                }
                policy[set * stride + k] = best;
            }
            width[set] = k;
        }
        const Node& answer = policy[ROOT * stride];
        double other = NEG;
        for (int j = 0; j <= END; ++j)
            if (j != answer.action) other = std::max(other, root[j]);
        margin = answer.lo - other;
        check(std::isfinite(answer.lo) && std::isfinite(answer.hi) && std::isfinite(margin) &&
              answer.hi + 1e-9 >= answer.lo && answer.cost >= -1e-9 && answer.cost <= M + 1e-9 &&
              answer.count >= -1e-9 && answer.count <= M + 1e-9);
        valid = true;
        size_t bytes = sizeof(*this) + x.size() * sizeof(double) + shifts.size() * sizeof(Cell)
            + policy.size() * sizeof(Node);
        return py::make_tuple(answer.lo, answer.hi, answer.cost, answer.count, margin,
            answer.action, edge, knots, actions, lookups, bytes);
    }

    py::tuple reply(int set, int k, int y) const {
        check(valid && set > 0 && set <= ROOT && k >= 0 && k < width[set] && y >= 0 && y < h);
        int j = policy[set * stride + k].action;
        check(j < END && (set & (1 << j)));
        int child = set ^ (1 << j);
        double high;
        int next = follow(child, row(j, k)[y], high).knot;
        int action = next == -1 ? END : policy[child * stride + next].action;
        check(action == END || (child & (1 << action)));
        return py::make_tuple(child, next, action);
    }
};
PYBIND11_MODULE(_prism, m) {
    py::class_<Plan>(m, "Plan")
        .def(py::init<int, int, bool, double>())
        .def("fit", &Plan::fit)
        .def("reply", &Plan::reply);
}
