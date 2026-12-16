// Training-side pricing. The ordinary reader only receives one requested observation at a time.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
namespace py = pybind11;
template <class T> using In = py::array_t<T, py::array::c_style | py::array::forcecast>;
using A = In<double>;
constexpr int K = 8;
static void check(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid reply distribution or profile");
}

struct Law {
    const double *x;
    int64_t n;
    explicit Law(const A &v) : x(v.data()), n(v.size()) {
        check(v.ndim() == 1 && n > 0);
        for (int64_t i = 0; i < n; ++i)
            check(std::isfinite(x[i]) && (i == 0 || x[i - 1] <= x[i]));
    }
    double beat(double base, double bonus, double mark, bool earlier) const {
        int64_t l = 0, r = n;
        while (l < r) {
            int64_t k = l + (r - l) / 2;
            const double score = base + 1.5 * x[k] + bonus;
            if (score > mark || (earlier && score == mark))
                r = k;
            else
                l = k + 1;
        }
        return double(n - l) / double(n);
    }
};

static py::tuple run(A prob, A empty, A weight, A prior, A extra, A measured, A posterior,
                     A positive, A negative, int mode) {
    check(prob.ndim() == 2 && prob.shape(1) == K && prob.shape(0) > 0 && mode >= 0 && mode < 4);
    int64_t n = prob.shape(0);
    check(empty.ndim() == 1 && empty.size() == n);
    for (const A &x : {weight, prior, extra, measured, posterior}) {
        check(x.ndim() == 2 && x.shape(0) == n && x.shape(1) == K);
    }
    Law yes(positive), no(negative);
    py::array_t<uint8_t> sequence({n, int64_t(K)}), choice({n, int64_t(K)});
    py::array_t<double> bids({n, int64_t(K)});
    auto order = sequence.mutable_unchecked<2>();
    auto reply = choice.mutable_unchecked<2>();
    auto prices = bids.mutable_unchecked<2>();
    auto p = prob.unchecked<2>(), w = weight.unchecked<2>(), prior_score = prior.unchecked<2>();
    auto bonus = extra.unchecked<2>(), raw = measured.unchecked<2>(), q = posterior.unchecked<2>();
    const double neg = -std::numeric_limits<double>::infinity(), inf = -neg;
    for (int64_t i = 0; i < n; i++) {
        const double missing = empty.data()[i];
        check(missing >= 0. && missing < 1.);
        double total = missing;
        for (int j = 0; j < K; ++j) {
            check(p(i, j) > 0. && p(i, j) < 1. && q(i, j) > 0. && q(i, j) < 1. && w(i, j) >= 1. &&
                  std::isfinite(w(i, j)) && std::isfinite(prior_score(i, j)) &&
                  std::isfinite(bonus(i, j)) && std::isfinite(raw(i, j)));
            total += p(i, j);
        }
        check(std::abs(total - 1.) < 1e-10);
        std::array<double, K> bought{};
        double mark = neg, tau = inf;
        int incumbent = K;
        for (int k = 0; k < K; ++k) {
            double r = 0., e = 0.;
            for (int j = 0; j < K; ++j)
                if (bought[j] > 0.)
                    e += bought[j];
                else
                    r += p(i, j);
            r += missing;
            double best = neg;
            int selected = -1;
            const double time = mode == 3 && k ? (-std::expm1(-r * tau)) / r : 0.;
            for (int j = 0; j < K; ++j) {
                if (bought[j] > 0.)
                    continue;
                double amount = p(i, j) * w(i, j);
                if (k) {
                    if (mode < 2) {
                        amount *= yes.beat(prior_score(i, j), bonus(i, j), mark, j < incumbent);
                        if (mode == 0)
                            amount -= w(i, incumbent) * bought[incumbent] *
                                      no.beat(prior_score(i, j), bonus(i, j), mark, j < incumbent);
                    }
                    if (mode == 3)
                        amount *= time;
                    else
                        amount /= (r + e);
                }
                if (amount > best) {
                    selected = j;
                    best = amount;
                }
            }
            check(selected >= 0 && std::isfinite(best));
            const int j = selected;
            prices(i, k) = best;
            order(i, k) = uint8_t(j);
            const double score = prior_score(i, j) + 1.5 * raw(i, j) + bonus(i, j);
            if (score > mark || (score == mark && j < incumbent)) {
                mark = score;
                incumbent = j;
            }
            reply(i, k) = uint8_t(incumbent);
            bought[j] = (1. - p(i, j)) * q(i, j) / (1. - q(i, j));
            tau = std::min(tau, -std::log(q(i, j)) / (1. - p(i, j)));
            check(bought[j] > 0. && std::isfinite(bought[j]) && std::isfinite(mark));
        }
    }
    return py::make_tuple(sequence, choice, bids);
}

PYBIND11_MODULE(_overtake, m) { m.def("run", &run); }
