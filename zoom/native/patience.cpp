// Relative-accuracy evaluation of exp(-words/b) at the last required clock.
// All sites have a score derivative. Normalized by obligatory reading cost.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <utility>
#include <vector>
namespace py = pybind11;
using Vec = std::vector<double>;
constexpr int M = 8, K = 10, cache = 2048;
using Poly = std::array<double, K + 1>;
inline void compensated(double &total, double &correction, double term) {
  double rest = term - correction, next = total + rest;
  correction = (next - total) - rest;
  total = next;
}
template <class T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Discount {
  double a = 0, q = 0;
  Poly c{};
  int computed = 0;
  void set(double price) {
    a = std::exp(-price);
    q = -std::expm1(-price);
    computed = 0;
    c[1] = -q;
  }
  void prepare(int k) {
    if (computed >= k)
      return;
    // g'=q (-exp(-y)) / (1-q+q exp(-y)), g(0)=0.
    // Match powers in (1-q+q exp(-y)) g'(y) = -q exp(-y).
    Poly p{};
    p[0] = 1;
    p[1] = -q;
    for (int j = 2; j <= k; j++) {
      p[j] = -p[j - 1] / j;
      double v = 0;
      for (int i = 1; i < j; i++)
        v += i * c[i] * p[j - i];
      c[j] = p[j] - v / j;
    }
    computed = k;
  }
};

struct Bank {
  std::vector<Discount> table, spill;
  std::array<int, cache> known{};
  double budget;
  explicit Bank(double b) : table(cache), budget(b) {}
  Discount *get(int cost) {
    if (cost >= cache) {
      spill.emplace_back();
      spill.back().set(cost / budget);
      return &spill.back();
    }
    if (!known[cost]) {
      table[cost].set(cost / budget);
      known[cost] = 1;
    }
    return &table[cost];
  }
};

struct BankItem {
  int id;
  double rate, der = 0;
  Discount *discount;
};
struct Cluster {
  double sum = 0., correction = 0., largest = 0., r = 0.;
  std::vector<BankItem> sites;
  void add(BankItem it) {
    sites.push_back(it);
    double h = it.rate * it.discount->q;
    compensated(sum, correction, h);
    largest = std::max(largest, h);
    r = std::max(r, it.rate);
  }
  double stop(double price) const {
    // Drop the strongest site from this bound to cover derivatives too.
    double den = sum - largest - price * r;
    return den > 0 ? price / den : std::numeric_limits<double>::infinity();
  }
};

inline double spacing(int m, double eps) {
  double best = 0;
  for (int j = 35; j <= 76; j++) {
    double d = j / 50., c = 1. / std::cos(d);
    double h = 2 * std::acos(-1.) * d /
               std::log1p(12 * std::pow(c, m) * (1 + m * c) / eps);
    best = std::max(h, best);
  }
  return best;
}
inline double right_end(int m, double logtol) {
  // Solve log(m(y+2))-y <= logtol with an upper bound and bisection.
  double lo = 2, hi = 4;
  auto f = [&](double y) { return std::log(m * (y + 2)) - y; };
  while (f(hi) > logtol)
    hi *= 2;
  for (int i = 0; i < 48; i++) {
    double mid = (lo + hi) * 0.5;
    if (f(mid) > logtol)
      lo = mid;
    else
      hi = mid;
  }
  return hi;
}
inline double remainder(double y, int k, int n) {
  if (y >= 1)
    return std::numeric_limits<double>::infinity();
  double main = 2 * std::pow(y, k + 1) / (1 - y);
  return main * std::max(double(n), (k + 1 - k * y) / (1 - y));
}

struct Problem {
  int m, n;
  const double *z;
  const int *cost;
  double *grad, *info;
  Bank &bank;
  double eps, step;
  int mode;
  double discount(int i) const { return cost[i] / bank.budget; }
  double evaluate() {
    double smallest = z[0], largest = z[0];
    int spills = 0;
    for (int i = 0; i < n; i++) {
      if (!std::isfinite(z[i]) || cost[i] < 1)
        throw std::invalid_argument("Check inputs");
      smallest = std::min(smallest, z[i]);
      largest = std::max(largest, z[i]);
      spills += cost[i] >= cache && i >= m;
    }
    if (largest - smallest > 120)
      throw std::invalid_argument("Very large log rate range");
    bank.spill.clear();
    bank.spill.reserve(spills);
    std::fill(grad, grad + n, 0.);
    std::array<double, M> rate{}, y{}, d{};
    double min_p = 1., max_p = 0., sum_log = 0.;
    for (int i = 0; i < m; i++) {
      rate[i] = std::exp(z[i] - largest);
      min_p = std::min(min_p, rate[i]);
      max_p = std::max(max_p, rate[i]);
      sum_log += z[i] - largest;
    }
    Vec r(n - m);
    double sum = 0., max_neg = 0.;
    for (int i = m; i < n; i++) {
      double w = r[i - m] = std::exp(z[i] - largest);
      sum += w;
      max_neg = std::max(max_neg, w);
    }
    const double cut =
        mode >= 2 ? std::min(max_neg, 16. * sum / std::max(1, n - m)) : max_neg;
    Cluster head, bulk;
    head.sites.reserve((n - m) / 16);
    bulk.sites.reserve(n - m);
    for (int i = m; i < n; ++i) {
      BankItem it{i, r[i - m], 0, bank.get(cost[i])};
      (it.rate <= cut ? bulk : head).add(it);
    }
    double mu = head.sum + bulk.sum;
    // For all sites abstaining until 1/(mu+max_p), Jensen gives a
    // lower bound on survival of the negatives. Require positives by then.
    double t0 = 1. / (mu + max_p), lb = -mu * t0;
    for (int i = 0; i < m; i++)
      lb += std::log(-std::expm1(-rate[i] * t0));
    if (lb < -580)
      throw std::invalid_argument(
          "Probability below certified numerical range");
    double lt = lb + std::log(eps / 6);
    double left = std::min(0., (lt - sum_log) / m);
    double right = std::log(right_end(m, lt) / min_p);
    // The envelope endpoints for the plain integral. Leave the left
    // endpoint fixed so the stopped and full grids share all earlier sites.
    int plain = 1 + int(std::ceil((right - left) / step));
    if (mode >= 1) {
      double target = std::log(2. * (m + 1)) - lt;
      double top = std::max(bulk.r, head.r);
      double den = mu - std::max(bulk.largest, head.largest) - target * top;
      double b =
          den > 0 ? target / den : std::numeric_limits<double>::infinity();
      right = std::min(
          right, std::log(std::min({b, bulk.stop(target), head.stop(target)})));
    }
    int count = 1 + std::max(0, int(std::ceil((right - left) / step)));
    if (count > 200000)
      throw std::invalid_argument("Too many field points");
    int compressed = 0, degree = 0;
    double delta = eps / (15 * (m + 1));
    if (mode >= 2 && !bulk.sites.empty()) {
      for (; compressed < count; compressed++) {
        double v = bulk.r * std::exp(left + compressed * step);
        if (remainder(v, K, bulk.sites.size()) > delta)
          break;
      }
      if (compressed) {
        double v = bulk.r * std::exp(left + (compressed - 1) * step);
        degree = 1;
        while (degree < K && remainder(v, degree, bulk.sites.size()) > delta)
          degree++;
      }
    }
    Poly coeff{}, correction{}, integrated{};
    if (degree) {
      for (auto &it : bulk.sites) {
        it.discount->prepare(degree);
        double mult = it.rate / bulk.r, p = mult;
        for (int j = 1; j <= degree; j++) {
          compensated(coeff[j], correction[j], p * it.discount->c[j]);
          p *= mult;
        }
      }
    }
    auto explicit_product = [this](Cluster &group, double t) {
      // Repeated products of factors close to one lose relative accuracy.
      // Sum the actual log changes when a long bank or tight tolerance
      // calls for the more expensive numerical path.
      if (group.sites.size() > 1024 && eps < 1e-10) {
        double logmass = 0., fix = 0.;
        for (auto &site : group.sites) {
          double y = site.rate * t;
          auto &e = *site.discount;
          double change = e.q * std::exp(-y);
          double dv = e.q * std::expm1(-y);
          double term = dv > -.5 ? 1. + dv : e.a + change;
          site.der = term == 0. ? 0. : y * change / term;
          double w =
              dv > -.5 ? std::log1p(dv) : std::log(std::max(term, 1.e-310));
          compensated(logmass, fix, w);
        }
        return std::exp(logmass);
      }
      double v = 1.;
      for (auto &site : group.sites) {
        double y = site.rate * t;
        auto &e = *site.discount;
        double change = e.q * std::exp(-y);
        double term = y < 0.125 ? 1 + e.q * std::expm1(-y) : e.a + change;
        site.der = (term == 0 ? 0 : y * change / term);
        v *= term;
      }
      return v;
    };
    auto add = [&](Cluster &group, double weight) {
      for (auto &site : group.sites)
        grad[site.id] -= weight * site.der;
    };
    double result = 0;
    for (int k = 0; k < count; k++) {
      double t = std::exp(left + step * k), H = 1., S = 0.;
      for (int i = 0; i < m; i++) {
        double a = y[i] = t * rate[i];
        double u = -std::expm1(-a);
        H *= u;
        S += d[i] = a * std::exp(-a) / u;
      }
      if (S == 0 || H == 0)
        continue;
      double scale = t * bulk.r;
      H *= step * explicit_product(head, t);
      if (k < compressed) {
        double value = 0;
        for (int j = degree; j >= 1; j--)
          value = (value + coeff[j]) * scale;
        H *= std::exp(value);
      } else
        H *= explicit_product(bulk, t);
      double weight = H * S;
      result += weight;
      for (int i = 0; i < m; i++)
        grad[i] += H * d[i] * (1. - y[i] + S - d[i]);
      add(head, weight);
      if (k < compressed) {
        double p = scale;
        for (int j = 1; j <= degree; j++) {
          integrated[j] += weight * p;
          p *= scale;
        }
      } else
        add(bulk, weight);
    }
    if (degree) {
      for (auto &it : bulk.sites) {
        double mult = it.rate / bulk.r, p = mult, v = 0.;
        for (int j = 1; j <= degree; j++) {
          v += j * integrated[j] * it.discount->c[j] * p;
          p *= mult;
        }
        grad[it.id] += v;
      }
    }
    if (!(result > 0.) || !std::isfinite(result))
      throw std::runtime_error("Invalid result");
    for (int i = 0; i < n; i++)
      grad[i] /= result;
    info[0] = left;
    info[1] = left + (count - 1) * step;
    info[2] = step;
    info[3] = plain;
    info[4] = count;
    info[5] = compressed;
    info[6] = degree;
    info[7] = bulk.sites.size();
    info[8] = head.sites.size();
    info[9] = lb;
    return result;
  }
};
static py::tuple run(Matrix<double> z, Matrix<int> cost, int m, double b,
                     double tol, int mode, double h) {
  if (z.ndim() != 2 || cost.ndim() != 2 || cost.shape(0) != z.shape(0) ||
      cost.shape(1) != z.shape(1) || z.shape(0) < 1 || z.shape(1) > 5000000 ||
      m < 1 || m > M || z.shape(1) < m || !(b >= 1e-4 && b <= 1e9) ||
      !(tol >= 1e-13 && tol <= 0.25) || mode < 0 || mode > 3 ||
      !(h >= 0 && h <= 2.))
    throw std::invalid_argument(
        "Invalid field shape, patience, tolerance or mode");
  const int rows = z.shape(0), n = z.shape(1);
  double eps = tol / (2 * (m + 1));
  double step = h == 0 ? spacing(m, eps) : h;
  py::array_t<double> prob(rows), grad({rows, n}), info({rows, 10});
  {
    py::gil_scoped_release release;
    Bank bank(b);
    for (int j = 0; j < rows; j++) {
      Problem p{m,
                n,
                z.data(j, 0),
                cost.data(j, 0),
                grad.mutable_data(j, 0),
                info.mutable_data(j, 0),
                bank,
                eps,
                step,
                mode};
      prob.mutable_data()[j] = p.evaluate();
    }
  }
  return py::make_tuple(prob, grad, info);
}
PYBIND11_MODULE(_patience, m) { m.def("run", &run); }
