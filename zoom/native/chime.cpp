// Bellman upper envelope for continuous exponential clocks. THEORY §§662-663.
// Line value = intercept - w * exp(-mass * best_time). Charge is the
// negative price derivative in scaled units, where the derivative exists.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Byte = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>;
using UInt = py::array_t<unsigned>;
using Id = py::ssize_t;
constexpr int FULL = 0, BENEFIT = 1, PRIOR = 2, NOW = 3, ROOT = 255, END = 8;
constexpr double INF = std::numeric_limits<double>::infinity();

static void check(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid clock law or envelope");
}
static int bit(int b) { return __builtin_ctz(unsigned(b)); }

struct Line {
    double w = 0, intercept = 0, charge = 0, left = 0;
    int group = 0, first = END;
    bool operator<(const Line& x) const {
        if (w != x.w) return w > x.w;
        if (intercept != x.intercept) return intercept > x.intercept;
        return first < x.first;
    }
};
using Hull = std::vector<Line>;

struct Cell {
    Hull pieces;
    unsigned stamp = 0;
};

struct Decision {
    double value, cost, slope;
    int first;
};

struct Solver {
    Cell cache[256];
    double p[8], w[8], mass[256]{}, benefit[256]{};
    unsigned id = 0, cells, lines, pieces, largest;
    int mode;
    double price, fallback;
    Line opening;

    void load(const double* rate, const double* gain, double free_value, int method) {
        mode = method;
        fallback = free_value;
        check(fallback >= 0 && fallback <= 1e9);
        for (int j = 0; j < 8; ++j) {
            p[j] = rate[j]; w[j] = gain[j];
            check(p[j] > 0 && p[j] <= 1. + 1e-12 && w[j] > 0 && w[j] <= 1e9);
        }
        for (int s = 1; s <= ROOT; ++s) {
            int j = bit(s), tail = s & (s - 1);
            mass[s] = mass[tail] + p[j];
            benefit[s] = benefit[tail] + w[j];
        }
        check(std::abs(mass[ROOT] - 1) <= 1e-11);
    }

    int largest_index(int set, const double* v) const {
        int j = bit(set);
        for (int s = set & (set - 1); s; s &= s - 1) if (v[bit(s)] > v[j]) j = bit(s);
        return j;
    }

    void reset(double fee) {
        check(std::isfinite(fee) && fee >= 0 && fee <= 1e9);
        price = fee;
        ++id;
        cells = lines = pieces = largest = 0;
        opening = {};
        opening.intercept = -INF;
    }

    const Hull& make(int set) {
        auto& state = cache[set];
        if (state.stamp == id) return state.pieces;
        state.stamp = id;
        ++cells;
        const double total = mass[set];
        int options = mode == FULL ? set : 1 << largest_index(set, mode == PRIOR ? p : w);
        Hull& envelope = state.pieces;
        envelope.clear();
        // One contiguous run per possible first choice, including the last
        // line (its value at u=0). Storage is recycled between solves.
        for (int s = options; s; s &= s - 1) {
            const int j = bit(s), who = 1 << j, child = set ^ who;
            double offset = w[j] - price * total, cost = total;
            Line top{w[j], offset, cost, 0., who, j};
            envelope.push_back(top);
            if (child) {
                const auto& tails = make(child);
                const double a = total / mass[child];
                for (int k = int(tails.size()) - 1; k > 0; --k) {
                    const Line& r = tails[k];
                    const Line& l = tails[k - 1];
                    double c = r.left;
                    // Child hinge abscissa c maps to c^a. Use the same
                    // power for its value and the price derivative.
                    double factor = std::pow(c, a - 1.);
                    offset += (l.w - r.w) * (factor * c);
                    cost += (l.charge - r.charge) * a * factor;
                    top = Line{benefit[who | l.group], offset, cost, 0., who | l.group, j};
                    envelope.push_back(top);
                }
            }
            if (set == ROOT && top.intercept > opening.intercept) opening = top;
        }
        lines += unsigned(envelope.size());
        envelope.push_back(Line{});
        std::sort(envelope.begin(), envelope.end());
        int out = 0;
        double last = INF;
        for (size_t t = 0; t < envelope.size(); ++t) {
            Line L = envelope[t];
            if (L.w == last) continue;
            last = L.w;
            while (out) {
                const Line& prev = envelope[out - 1];
                L.left = (prev.intercept - L.intercept) / (prev.w - L.w);
                if (L.left > prev.left) break;
                --out;
            }
            if (!out) L.left = 0;
            // A positive price makes the zero line best near u=1.
            // At zero price keep that line at the right boundary.
            if (L.left >= 1 && L.w > 0) continue;
            if (L.w == 0) L.left = std::min(1., L.left);
            envelope[out++] = L;
        }
        check(out > 0 && out <= (1 << __builtin_popcount(unsigned(set))) && envelope[out-1].w == 0);
        envelope.resize(out);
        pieces += out;
        largest = std::max(largest, unsigned(out));
        return envelope;
    }

    Decision ask(int set, double time, bool force) {
        check(set > 0 && set <= ROOT && time >= 0 && (set != ROOT || time == INF));
        const double total = mass[set];
        const double u = std::exp(-total * time);
        const bool start = set == ROOT;
        const double outside = !start ? 0. : force ? -INF : fallback;
        if (mode == NOW) {
            ++cells;
            ++lines;
            int j = largest_index(set, w);
            double best = w[j] * (1. - u) / total - price;
            return best > outside ? Decision{best, 1., -w[j], j} : Decision{outside, 0., 0., END};
        }
        const Hull& policy = make(set);
        if (start) {
            return opening.intercept > outside * total
                ? Decision{opening.intercept / total, opening.charge / total, -opening.w, opening.first}
                : Decision{outside, 0., 0., END};
        }
        const auto mark = std::upper_bound(policy.begin(), policy.end(), u,
            [](double v, const Line& line){ return v < line.left; });
        const Line& best = *(mark - 1);
        return {(best.intercept - best.w * u) / total, best.charge / total, -best.w, best.first};
    }
};

static py::tuple run(Vec p, Vec weight, Vec base, Vec fees, int method, bool force,
                     Byte remaining, Vec best_time, Vec replay) {
    check(p.ndim() == 2 && p.shape(1) == 8 && weight.ndim() == 2 && weight.shape(1) == 8 &&
          base.ndim() == 1 && fees.ndim() == 1 && remaining.ndim() == 1 &&
          best_time.ndim() == 1 && replay.ndim() == 2 && method >= FULL && method <= NOW);
    Id n = p.shape(0), levels = fees.shape(0);
    check(n > 0 && levels >= 1 && levels <= 128 && n <= 2000000 && n * levels <= 3000000 &&
          weight.shape(0) == n && base.shape(0) == n && remaining.shape(0) == n &&
          best_time.shape(0) == n);
    const bool simulate = replay.size() != 0;
    check(!simulate || (replay.shape(0) == n && replay.shape(1) == 8));
    Vec values({levels,n}), costs({levels,n}), slopes({levels,n});
    Byte first({levels,n}), bought({levels,n});
    UInt trace({levels,n}), cells({levels,n}), lines({levels,n}), pieces({levels,n}), largest({levels,n});
    Solver planner;
    {
        py::gil_scoped_release release;
        for (Id i = 0; i < n; ++i) {
            planner.load(p.data() + i * 8, weight.data() + i * 8, base.data()[i], method);
            for (Id level = 0; level < levels; ++level) {
                planner.reset(fees.data()[level]);
                int set = remaining.data()[i];
                double t = best_time.data()[i];
                Decision d = planner.ask(set, t, force);
                check(std::isfinite(d.value) && std::isfinite(d.cost) &&
                      d.cost >= -1e-7 && d.cost <= 8. + 1e-7);
                Id x = level * n + i;
                values.mutable_data()[x] = d.value;
                costs.mutable_data()[x] = d.cost;
                slopes.mutable_data()[x] = d.slope;
                first.mutable_data()[x] = (unsigned char)d.first;
                unsigned history = 0, mask = 0;
                if (simulate) {
                    for (int step = 0; step < 8 && d.first != END; ++step) {
                        int j = d.first;
                        check(set & (1 << j));
                        mask |= 1U << j;
                        set ^= 1 << j;
                        history |= unsigned(j + 1) << (4 * step);
                        // Only the just purchased address can be disclosed.
                        double read = replay.data()[8 * i + j];
                        check(std::isfinite(read) && read >= 0);
                        t = std::min(t, read);
                        if (!set) break;
                        d = planner.ask(set, t, force);
                    }
                }
                cells.mutable_data()[x] = planner.cells;
                lines.mutable_data()[x] = planner.lines;
                pieces.mutable_data()[x] = planner.pieces;
                largest.mutable_data()[x] = planner.largest;
                bought.mutable_data()[x] = (unsigned char)mask;
                trace.mutable_data()[x] = history;
            }
        }
    }
    return py::make_tuple(values,costs,slopes,first,cells,lines,pieces,largest,bought,trace);
}
PYBIND11_MODULE(_chime, m) {
    m.def("run", &run);
}
