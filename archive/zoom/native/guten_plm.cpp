// Word-coordinate adaptation of Lv and Zhai's Gaussian positional language model.
// The source order of contributions is fixed even at passage boundaries.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using I = py::array_t<int, py::array::c_style>;
using D = py::array_t<double, py::array::c_style>;
void check(bool good) {
  if (!good)
    throw std::invalid_argument("Check word counts, query rows, postings and bandwidth");
}

D positional(I counts, I right, I qptr, I tptr, I loc, int width, double mu) {
  check(counts.ndim() == 1 && right.ndim() == 1 && qptr.ndim() == 1 &&
        tptr.ndim() == 1 && loc.ndim() == 1);
  check(counts.size() > 0 && counts.size() <= 10000000 && right.size() > 0 &&
        right.size() <= counts.size() && qptr.size() > 1 && tptr.size() > 0 &&
        loc.size() <= 100000000 && qptr.size() * right.size() < 20000000 &&
        tptr.size() <= loc.size() + 1);
  check(width > 0 && width <= 10000 && mu > 0 && std::isfinite(mu));
  int n = int(counts.size()), regions = int(right.size()), queries = int(qptr.size()) - 1;
  int width9 = width * 9;
  const int *c = counts.data(), *r = right.data(), *p = qptr.data(),
            *t = tptr.data(), *where = loc.data();
  check(p[0] == 0 && p[queries] == tptr.size() - 1 && t[0] == 0 &&
        t[p[queries]] == loc.size() && r[regions - 1] == n);
  for (int j = 0; j < queries; ++j)
    check(p[j] <= p[j + 1]);
  for (int j = 0; j < p[queries]; ++j)
    check(t[j] < t[j + 1]);
  for (int i = 0; i < regions; ++i)
    check(r[i] > (i == 0 ? 0 : r[i - 1]));
  for (int i = 0; i < loc.size(); ++i)
    check(where[i] >= 0 && where[i] < n);

  std::vector<double> kernel(2 * width9 + 1);
  for (int j = -width9; j <= width9; ++j) {
    double y = double(j) / width;
    kernel[j + width9] = std::exp(-0.5 * y * y);
  }
  auto add = [&](double *dst, int i, double value) {
    int a = std::max(0, i - width9), b = std::min(n, i + width9 + 1);
    auto src = kernel.data() + (a - i + width9);
    for (int j = a; j < b; ++j)
      dst[j] += value * src[j - a];
  };
  std::vector<double> density(n), propagated(n), sum(n);
  double tokens = 0;
  for (int i = 0; i < n; ++i) {
    check(c[i] >= 0);
    tokens += c[i];
    if (c[i])
      add(density.data(), i, c[i]);
  }
  check(tokens > 0);
  for (auto &v : density)
    v = std::log(mu + v);
  D out({queries, regions});
  for (int j = 0; j < queries; ++j) {
    const int terms = p[j + 1] - p[j];
    for (int i = 0; i < n; ++i)
      sum[i] = -terms * density[i];
    for (int k = p[j]; k < p[j + 1]; ++k) {
      std::fill(propagated.begin(), propagated.end(), 0.0);
      for (int u = t[k]; u < t[k + 1]; ++u)
        add(propagated.data(), where[u], 1.0);
      double base = mu * (t[k + 1] - t[k]) / tokens;
      for (int i = 0; i < n; ++i)
        sum[i] += std::log(base + propagated[i]);
    }
    for (int i = 0, a = 0; i < regions; ++i) {
      out.mutable_data(j)[i] = *std::max_element(sum.begin() + a, sum.begin() + r[i]);
      a = r[i];
    }
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_guten_plm, m) { m.def("positional", &positional); }
