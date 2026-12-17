// Integrate a field of independent hypothetical outcomes under the null.
// Once a real outcome is paid for it is excluded from all later event lists.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using D = py::array_t<double, py::array::c_style>;
struct Event {
  double score;
  int row;
  int bin;
};

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument(
        "Check posterior, null probabilities and credit");
}

D values(const D &pending, const D &known, const D &law, double credit) {
  // The final column is the highest probability outside the permitted batch.
  require(pending.ndim() == 2 && known.ndim() == 1 && law.ndim() == 1);
  require(known.size() == pending.shape(0) && pending.shape(0) > 0 &&
          pending.shape(0) <= 10000000 && pending.shape(1) >= 2 &&
          pending.shape(1) <= 33 && law.size() >= 1 && law.size() <= 4096);
  require(0. <= credit && credit <= 1.);
  const int m = int(law.size()), n = int(pending.shape(1)) - 1;
  const auto q = law.data();
  std::vector<double> cdf(m + 1, 0.), ratio(m);
  for (int j = 0; j < m; ++j) {
    require(q[j] > 0.);
    cdf[j + 1] = cdf[j] + q[j];
  }
  require(std::abs(cdf[m] - 1.) <= 1e-12);
  for (int j = 0; j < m; ++j) {
    ratio[j] = q[m - j - 1] / q[j];
    require(std::isfinite(ratio[j]) && (!j || ratio[j - 1] <= ratio[j]));
  }

  D out({pending.shape(0), pending.shape(1)});
  std::vector<double> h(n), rival(n + 1);
  std::vector<Event> events(n * m);
  for (py::ssize_t a = 0; a < known.size(); ++a) {
    const auto p = pending.data(a);
    const double b = known.data()[a];
    double *v = out.mutable_data() + a * (n + 1);
    require(b >= 0. && b <= 1.);
    double total = b;
    for (int i = 0; i <= n; ++i) {
      require(p[i] >= 0. && p[i] <= 1. && (!i || p[i - 1] >= p[i]));
      total += p[i];
      v[i] = rival[i] = std::max(b, p[i] * credit);
      if (i == n)
        break;
      h[i] = 1.;
      for (int j = 0; j < m; ++j)
        events[i * m + j] = {p[i] * ratio[j], i, j};
    }
    require(total <= 1. + 1e-10);
    std::sort(events.begin(), events.end(), [](const auto &x, const auto &y) {
      if (x.score != y.score)
        return x.score > y.score;
      if (x.row != y.row)
        return x.row < y.row;
      return x.bin > y.bin;
    });
    for (const Event &ev : events) {
      double z = q[ev.bin];
      for (int i = 0; i < ev.row; ++i)
        z *= h[i];
      for (int k = ev.row + 1; k <= n; ++k) {
        v[k] += z * std::max(0., ev.score - rival[k]);
        if (k < n)
          z *= h[k];
      }
      h[ev.row] = cdf[ev.bin];
    }
    for (int i = 0; i <= n; ++i)
      require(v[i] >= 0. && v[i] <= 1. + 1e-10 &&
              (!i || v[i] + 1e-10 >= v[i - 1]));
  }
  return out;
}
} // namespace

PYBIND11_MODULE(_cedar, m) {
  m.def("values", &values, py::arg("pending").noconvert(),
        py::arg("known").noconvert(), py::arg("law").noconvert(),
        py::arg("credit"));
}
