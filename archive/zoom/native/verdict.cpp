// Break-even prices for the final-answer model in THEORY §676.
// At most eight possible sources. No realized replies enter this extension.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <stdexcept>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Byte = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>;
using Id = py::ssize_t;
constexpr int K = 8, M = 15, SUB = 1 << K;

static void check(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid price history or moment table");
}
static int bit(int b) { return __builtin_ctz(unsigned(b)); }

struct Atom {
    double y, mass, delta;
};
struct Option {
    double gain, weight, ratio;
};
struct Support {
    double t, value, slope;
    double eval(double x) const { return value + (x - t) * slope; }
};

struct Prices {
    double a[K], d[K], z, b, price[4]{}, slack = 0;
    int m, left, one = -1, two = -1, probes = 0;
    Atom law[K][M];
    double inv[SUB], x[K], dx[K], total[SUB];

    void init(int rem, double density, double best, int states, const double *before,
              const double *n, const double *y, const double *delta) {
        left = rem;
        b = best;
        z = density;
        m = states;
        check(z > 0 && b >= 0 && std::isfinite(z + b) && left > 0);
        double loss = 0;
        for (int s = left; s; s &= s - 1) {
            int i = bit(s);
            a[i] = before[i];
            d[i] = 0;
            double sum = 0, mean = 0, gain = 0;
            for (int j = 0; j < m; ++j) {
                int k = i * m + j;
                law[i][j] = {y[k], n[k], delta[k]};
                d[i] = std::max(d[i], -delta[k]);
                sum += n[k];
                mean += n[k] * delta[k];
                gain += n[k] * y[k];
                check(n[k] > 0 && y[k] >= 0 && std::isfinite(y[k] + delta[k]));
            }
            check(a[i] >= 0 && std::abs(sum - 1) < 1e-10 && std::abs(mean) < 1e-10 &&
                  gain + 1e-10 >= a[i] && std::isfinite(gain));
            loss += d[i];
            // Decreasing payoffs permit early exit from the excess calculation.
            std::sort(law[i], law[i] + m, [](const Atom &u, const Atom &v) { return u.y > v.y; });
        }
        check(loss <= z + 1e-11);
    }

    double excess(int i, double t) const {
        double g = 0;
        for (int j = 0; j < m && law[i][j].y > t; ++j)
            g += law[i][j].mass * (law[i][j].y - t);
        return g;
    }

    // Best and best alternative to an uninspected leader.
    int top(int mask, double paid, double &best, double &next) const {
        int leader = -1;
        best = next = paid;
        for (int s = mask; s; s &= s - 1) {
            int i = bit(s);
            if (a[i] > best) {
                next = best;
                best = a[i];
                leader = i;
            } else
                next = std::max(next, a[i]);
        }
        return leader;
    }

    double improvement(int i, int leader, double best, double next) const {
        if (i != leader)
            return excess(i, best);
        return std::max(0., excess(i, next) - (best - next));
    }

    double future(int rem, double paid) const {
        double best, next, g = 0;
        int leader = top(rem, paid, best, next);
        for (int s = rem; s; s &= s - 1)
            g = std::max(g, improvement(bit(s), leader, best, next));
        return g;
    }

    void lower(int leader, double best, double next, bool second) {
        for (int s = left; s; s &= s - 1) {
            int i = bit(s);
            int rem = left ^ (1 << i);
            double g = improvement(i, leader, best, next);
            double r = g / z;
            if (one < 0 || r > price[0]) {
                price[0] = r;
                one = i;
            }
            if (second && rem) {
                Option offers[M];
                int size = 0;
                for (int j = 0; j < m; ++j) {
                    const Atom &e = law[i][j];
                    double mass = z + e.delta;
                    if (mass <= 0)
                        continue;
                    double more = future(rem, std::max(b, e.y));
                    if (more > r * mass)
                        offers[size++] = {e.mass * more, e.mass * mass, more / mass};
                }
                std::sort(offers, offers + size,
                          [](const Option &u, const Option &v) { return u.ratio > v.ratio; });
                double denom = z;
                for (int j = 0; j < size && offers[j].ratio > r; ++j) {
                    g += offers[j].gain;
                    denom += offers[j].weight;
                    r = std::max(r, g / denom);
                }
            }
            if (two < 0 || r > price[1]) {
                price[1] = r;
                two = i;
            }
        }
    }

    void costs() {
        // Enumerate submasks in ascending order, adding one site to an earlier set.
        total[0] = 0;
        for (int s = (-left) & left; s; s = (s - left) & left) {
            int i = bit(s), rest = s & (s - 1);
            double increment = z;
            for (int j = rest; j; j &= j - 1)
                increment -= std::max(d[i], d[bit(j)]);
            total[s] = total[rest] + increment;
            check(total[s] >= z - 1e-10 && total[s] > 0);
            inv[s] = 1 / total[s];
        }
    }

    Support support(double t, int leader, double best) {
        ++probes;
        for (int s = left; s; s &= s - 1) {
            int i = bit(s);
            x[i] = dx[i] = 0;
            for (int j = 0; j < m && law[i][j].y > t; ++j) {
                x[i] += law[i][j].mass * (law[i][j].y - t);
                dx[i] -= law[i][j].mass;
            }
            if (i == leader) {
                x[i] = std::max(0., x[i] - (best - t));
                dx[i] += 1;
            }
        }
        int active = 0;
        double value = -1, slope = 0;
        for (int s = (-left) & left; s; s = (s - left) & left) {
            total[s] = total[s & (s - 1)] + x[bit(s)];
            double candidate = total[s] * inv[s];
            if (candidate > value) {
                value = candidate;
                active = s;
            }
        }
        for (int s = active; s; s &= s - 1)
            slope += dx[bit(s)];
        return {t, value, slope * inv[active]};
    }

    void upper(int leader, double best, double next) {
        costs();
        Support hi = support(best, leader, best);
        price[2] = price[3] = hi.value;
        if (best == next || hi.slope <= 0)
            return;
        Support lo = support(next, leader, best);
        price[2] = std::min(price[2], lo.value);
        if (lo.slope >= 0)
            return;
        // Intersect two lower supports of the convex objective. The best
        // evaluated value is always an upper estimate, even on early exit.
        while (probes < 128) {
            double u = lo.t + (lo.value - hi.eval(lo.t)) / (hi.slope - lo.slope);
            u = std::clamp(u, lo.t, hi.t);
            slack = std::max(0., price[2] - std::max(lo.eval(u), hi.eval(u)));
            if (slack <= 5e-13 * (1 + price[2]) || u <= lo.t || u >= hi.t)
                break;
            Support v = support(u, leader, best);
            price[2] = std::min(price[2], v.value);
            if (v.slope == 0) {
                slack = 0;
                break;
            }
            if (v.slope < 0)
                lo = v;
            else
                hi = v;
        }
        check(slack < 2e-10 * (1 + price[2]));
    }
};

static py::tuple quote(Vec before, Vec n, Vec y, Vec delta, Byte mask, Vec density, Vec best,
                       py::array_t<Id, py::array::c_style | py::array::forcecast> rows, int level) {
    check(before.ndim() == 2 && before.shape(1) == K && n.ndim() == 3 &&
          n.shape(0) == before.shape(0) && n.shape(1) == K && n.shape(2) > 0 && n.shape(2) <= M &&
          y.ndim() == 3 && delta.ndim() == 3);
    for (int i = 0; i < 3; ++i)
        check(n.shape(i) == y.shape(i) && n.shape(i) == delta.shape(i));
    check(mask.ndim() == 1 && density.ndim() == 1 && best.ndim() == 1 && rows.ndim() == 1 &&
          mask.size() == before.shape(0) && density.size() == mask.size() &&
          best.size() == mask.size() && level >= 1 && level <= 3);
    Id count = rows.size();
    Vec prices({count, Id(4)}), gaps(count);
    Byte orders({count, Id(2)}), visits(count);
    for (Id h = 0; h < count; ++h) {
        Id i = rows.data()[h];
        check(i >= 0 && i < mask.size());
        Prices s;
        s.init(mask.data()[i], density.data()[i], best.data()[i], int(n.shape(2)),
               before.data(i, 0), n.data(i, 0, 0), y.data(i, 0, 0), delta.data(i, 0, 0));
        double first, second;
        int leader = s.top(s.left, s.b, first, second);
        s.lower(leader, first, second, level >= 2);
        if (level == 3) {
            s.upper(leader, first, second);
            check(s.price[1] <= s.price[2] + 1e-10 * (1 + s.price[2]));
        }
        for (int j = 0; j < 4; ++j)
            prices.mutable_data(h, 0)[j] = j < (level == 3 ? 4 : level) ? s.price[j] : NAN;
        orders.mutable_data(h, 0)[0] = s.one;
        orders.mutable_data(h, 0)[1] = level >= 2 ? s.two : K;
        gaps.mutable_data()[h] = s.slack;
        visits.mutable_data()[h] = s.probes;
    }
    return py::make_tuple(prices, orders, gaps, visits);
}

PYBIND11_MODULE(_verdict, m) { m.def("quote", &quote); }
