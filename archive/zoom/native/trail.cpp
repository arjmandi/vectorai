// An exact finite decision tree for two-state replies and up to eight passages.
// Only the optional design replay contains real responses. solve() cannot see them.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Byte = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>;
using UInt = py::array_t<unsigned>;
using Id = py::ssize_t;
constexpr int END = 8;
constexpr double NEG = -std::numeric_limits<double>::infinity();
constexpr int POW[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
enum Method { EXACT, PRIOR, WEIGHT, IMMEDIATE, ALWAYS, PERFECT };

static void check(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid sequential calculation");
}

static int low(int bits) { return __builtin_ctz(unsigned(bits)); }

struct Point {
    double value = 0.;
    double work = 0.;   // actual expected reads multiplied by current density
    double count = 0.;  // expected reads under the reference process
    int next = END;
};

struct Cache {
    unsigned used = 0;
    Point item;
};

struct Solver {
    std::vector<Cache> memory = std::vector<Cache>(6561);
    unsigned stamp = 0, states = 0;
    int mode, h;
    double price, base;
    double w[8], p[8], shift[8][15], no[8][15], down[8], peak[8];
    int order[8];

    void init(const double* prior, const double* weights, double outside, const double* yes,
              const double* other, int size, int method) {
        h = size;
        mode = method;
        base = outside;
        check(std::isfinite(base) && base >= 0);
        double total = 0;
        for (int i = 0; i < 8; ++i) {
            p[i] = prior[i];
            w[i] = weights[i];
            order[i] = i;
            check(p[i] >= 0 && p[i] <= 1 && std::isfinite(w[i]) && w[i] >= 0 &&
                  (p[i] > 0 || w[i] == 0));
            total += p[i];
            double sy = 0., sn = 0.;
            peak[i] = down[i] = 0.;
            for (int y = 0; y < h; ++y) {
                double a = yes[i * h + y], b = other[i * h + y];
                check(a >= 0 && b > 0 && std::isfinite(a / b));
                sy += a;
                sn += b;
                no[i][y] = b;
                shift[i][y] = p[i] * (a / b - 1.);
                peak[i] = std::max(peak[i], shift[i][y]);
                down[i] += p[i] * std::max(0., b - a);
            }
            check(std::abs(sy - 1.) < 1e-12 && std::abs(sn - 1.) < 1e-12);
        }
        check(total <= 1. + 1e-12);
        if (mode == PERFECT) {
            std::sort(order, order + 8, [&](int i, int j) {
                return p[i] == p[j] ? i > j : p[i] < p[j];
            });
        }
    }

    int largest(int set, const double* key) const {
        int best = low(set);
        for (int z = set & (set - 1); z; z &= z - 1) {
            int i = low(z);
            if (key[i] > key[best]) best = i;
        }
        return best;
    }

    // Exact intercept for each possible list length with a truthful win bit.
    Point oracle(int set, double z, double outside, bool force) {
        ++states;
        double intercept[9] = {0, NEG, NEG, NEG, NEG, NEG, NEG, NEG, NEG};
        double rebate[9] = {};
        int leader[9] = {};
        int seen = 0;
        for (int item : order) {
            if (!(set & (1 << item))) continue;
            for (int k = ++seen; k > 0; --k) {
                double candidate = intercept[k - 1] + w[item] + price * (k - 1) * p[item];
                if (candidate > intercept[k]) {
                    intercept[k] = candidate;
                    rebate[k] = rebate[k - 1] + (k - 1) * p[item];
                    leader[k] = item;
                }
            }
        }
        Point best{force ? NEG : outside};
        for (int k = 1; k <= seen; ++k) {
            double gain = intercept[k] - price * k * z;
            if (gain > best.value) best = Point{gain, z * k - rebate[k], double(k), leader[k]};
        }
        return best;
    }

    Point future(int set, double z, int code, bool force = false) {
        if (!set) return {};
        Cache& slot = memory[code];
        if (slot.used == stamp) return slot.item;
        ++states;
        slot.used = stamp;
        Point& best = slot.item;
        best = Point{force ? NEG : 0.};
        double sum = 0., minimum = INFINITY, high = z;
        for (int remaining = set; remaining; remaining &= remaining - 1) {
            const int i = low(remaining);
            sum += w[i];
            minimum = std::min(minimum, w[i]);
            high += peak[i];
        }
        const double cost = price * z;
        if (!force && sum <= cost) return best;
        const int n = __builtin_popcount(unsigned(set));
        const int only = mode == PRIOR ? largest(set, p) : mode == WEIGHT ? largest(set, w) : END;
        if (minimum > price * high) {
            best = Point{sum - n * cost, n * z, double(n), only == END ? low(set) : only};
            return best;
        }
        for (int consider = only == END ? set : 1 << only; consider; consider &= consider - 1) {
            const int j = low(consider);
            // Ignoring this item cannot invalidate any strategy over other items
            // in the unrestricted problem. It is not necessarily a legal prefix.
            if (mode == EXACT && !force && w[j] + (n - 1) * price * down[j] < cost) continue;
            const int rest = set ^ (1 << j);
            Point trial{w[j] - cost, z, 1., j};
            for (int y = 0; y < 2; ++y) {
                const double t = z + shift[j][y];
                check(t >= -2e-12);
                Point child = future(rest, std::max(t, 0.), code + (y + 1) * POW[j]);
                trial.value += no[j][y] * child.value;
                trial.work += no[j][y] * child.work;
                trial.count += no[j][y] * child.count;
            }
            if (trial.value > best.value) best = trial;
        }
        return best;
    }

    Point solve(int set, double z, bool mandatory) {
        check(set > 0 && set <= 255 && std::isfinite(z) && z >= -2e-12);
        z = std::max(0., z);
        const bool start = set == 255;
        const bool force = mandatory && start;
        const double outside = start ? base : 0.;
        ++stamp;
        if (mode == PERFECT) return oracle(set, z, outside, force);
        if (mode == IMMEDIATE || mode == ALWAYS) {
            ++states;
            int id = largest(set, mode == ALWAYS && start ? p : w);
            double gain = w[id] - price * z;
            if (!force && gain <= outside) return Point{outside};
            // For a myopic decision only the current gain is evaluated.
            return Point{gain, z, 1., id};
        }
        Point result = future(set, z, 0, force);
        if (!force && start && result.value <= outside) return Point{outside};
        return result;
    }
};

static py::tuple run(Vec p, Vec weight, Vec base, Vec yes, Vec no, Vec fee, int mode, bool force,
                     Byte remaining, Vec density, Byte replay) {
    check(p.ndim() == 2 && p.shape(1) == 8 && fee.ndim() == 1 && yes.ndim() == 3 &&
          no.ndim() == 3 && base.ndim() == 1 && weight.ndim() == 2 && weight.shape(1) == 8 &&
          density.ndim() == 1 && remaining.ndim() == 1 && replay.ndim() == 2);
    Id n = p.shape(0), h = yes.shape(2), levels = fee.shape(0);
    check(mode >= EXACT && mode <= PERFECT && n > 0 && n <= 2000000 && levels >= 1 &&
          levels <= 128 && n * levels <= 5000000 && h >= 2 && h <= 15 && (mode >= IMMEDIATE || h == 2) &&
          weight.shape(0) == n && yes.shape(0) == n && yes.shape(1) == 8 &&
          no.shape(0) == n && no.shape(1) == 8 && no.shape(2) == h &&
          base.shape(0) == n && remaining.shape(0) == n && density.shape(0) == n);
    const bool simulate = replay.size() != 0;
    check(!simulate || (replay.shape(0) == n && replay.shape(1) == 8));
    for (Id k = 0; k < levels; ++k) check(fee.data()[k] >= 0 && std::isfinite(fee.data()[k]));
    Vec value({levels,n}), work({levels,n}), count({levels,n});
    Byte first({levels,n}), bought({levels,n});
    UInt trace({levels,n}), visited({levels,n});
    Solver policy;
    {
        py::gil_scoped_release release;
        for (Id i = 0; i < n; ++i) {
            policy.init(p.data()+8*i, weight.data()+8*i, base.data()[i], yes.data()+8*i*h,
                        no.data()+8*i*h, int(h), mode);
            for (Id k = 0; k < levels; ++k) {
                policy.price = fee.data()[k];
                policy.states = 0;
                const Id t = k * n + i;
                int set = remaining.data()[i];
                double z = density.data()[i];
                Point current = policy.solve(set, z, force);
                first.mutable_data()[t] = (unsigned char)current.next;
                value.mutable_data()[t] = current.value;
                work.mutable_data()[t] = current.work;
                count.mutable_data()[t] = current.count;
                unsigned history = 0, mask = 0;
                if (simulate) {
                    for (int step = 0; step < 8 && current.next != END; ++step) {
                        const int j = current.next;
                        check(set & (1 << j));
                        mask |= 1U << j;
                        set ^= 1 << j;
                        history |= unsigned(j + 1) << (4 * step);
                        if (!set) break;
                        // This position is touched only after paying for j.
                        int response = replay.data()[8*i+j];
                        if (mode == PERFECT) {
                            check(response <= 1);
                            if (response) break;
                            z -= policy.p[j];
                        } else {
                            check(response < h);
                            z += policy.shift[j][response];
                        }
                        current = policy.solve(set, z, force);
                    }
                }
                visited.mutable_data()[t] = policy.states;
                trace.mutable_data()[t] = history;
                bought.mutable_data()[t] = (unsigned char)mask;
            }
        }
    }
    return py::make_tuple(value, work, count, first, visited, bought, trace);
}

PYBIND11_MODULE(_trail, m) {
    m.def("run", &run);
}
