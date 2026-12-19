// Support for sequence positions via the nearest evidence on either side of an
// anchor.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Vec = py::array_t<int, py::array::c_style | py::array::forcecast>;

// gap[d] gives the smallest nonzero separation at d source terms on the desired
// side.
static std::pair<int, int> closest(const std::vector<int> &postings, int x) {
  constexpr int absent = 1000000000;
  int before = absent, after = absent;
  auto p = std::lower_bound(postings.begin(), postings.end(), x);
  if (p != postings.begin())
    before = x - *(p - 1);
  if (p != postings.end() && *p == x)
    ++p;
  if (p != postings.end())
    after = *p - x;
  return {before, after};
}

static py::array_t<float> profile(const Vec &origin, const Vec &summary,
                                  int width) {
  auto src = origin.unchecked<1>();
  auto sub = summary.unchecked<1>();
  if (width < 1 || width > 12 || src.size() > 5000000 || sub.size() > 100000)
    throw std::invalid_argument("Check profile size");
  int n = src.size(), m = sub.size();
  std::vector<std::vector<int>> where(n + m + 1);
  for (int i = 0; i < n; ++i) {
    if (src(i) < 0 || src(i) >= static_cast<int>(where.size()))
      throw std::invalid_argument("Invalid document ID");
    where[src(i)].push_back(i);
  }
  std::vector<double> rarity(m);
  for (int j = 0; j < m; ++j) {
    if (sub(j) < 0 || sub(j) >= static_cast<int>(where.size()))
      throw std::invalid_argument("Invalid summary ID");
    auto count = where[sub(j)].size();
    if (count)
      rarity[j] = std::min(5., std::max(.1, std::log((1. + n) / count) - 3.));
  }
  constexpr int num = 22;
  py::array_t<float> ans({m, num});
  auto h = ans.mutable_unchecked<2>();
  for (int j = 0; j < m; ++j) {
    for (int k = 0; k < num; ++k)
      h(j, k) = 0.f;
    const auto &base = where[sub(j)];
    if (base.empty())
      continue;
    h(j, 0) = 1.;
    h(j, 1) = std::log1p(base.size());
    h(j, 2) = rarity[j] / 5.;
    h(j, 3) = static_cast<float>(base.back() - base.front()) / std::max(1, n);
    int right = std::min(m, j + width + 1), left = std::max(0, j - width);
    double total = 0., full = 0.;
    for (int b = left; b < right; ++b) {
      if (j == b)
        continue;
      double a = 1. / (1 + std::abs(j - b) * .15);
      total += a * rarity[b];
      full += a * (rarity[b] > 0 ? rarity[b] : 4.);
    }
    // Every statistic maximizes over one *common* source position at a time.
    for (int p : base) {
      double local = 0., ordered = 0., broad = 0., close = 0., forward = 0.,
             far = 0., backwards = 0.;
      double ahead = 0., behind = 0.;
      int links = 0, all = 0, near2 = 0, literal = 0;
      for (int b = left; b < right; ++b) {
        if (b == j || rarity[b] == 0)
          continue;
        auto [minus, plus] = closest(where[sub(b)], p);
        int f = b > j ? plus : minus;
        int r = b > j ? minus : plus;
        int z = std::min(f, r), gap = std::abs(b - j);
        double w = rarity[b] / (1. + gap * .15);
        // Rational kernels remain finite for absent terms.
        close += w / (1. + z / 4.);
        local += w / (1. + z / 32.);
        broad += w / (1. + z / 256.);
        far += w / (1. + z / 2048.);
        ordered += w / (1. + f / 32.);
        forward += w / (1. + f / 4.);
        backwards += w / (1. + r / 4.);
        (b > j ? ahead : behind) += w / (1. + z / 24.);
        links += z <= 32;
        all += z <= 256;
        if (gap == 1)
          near2 += f <= 2;
        if (f == gap)
          literal++;
      }
      int streak = 1;
      for (int i = 1;
           i <= 16 && j + i < m && p + i < n && sub(j + i) == src(p + i); ++i)
        streak++;
      for (int i = 1; i <= 16 && j >= i && p >= i && sub(j - i) == src(p - i);
           ++i)
        streak++;
      double a = std::max(total, 1.e-10), b = std::max(full, 1.e-10);
      const std::array<double, 18> values = {close / a,
                                             local / a,
                                             broad / a,
                                             far / a,
                                             ordered / a,
                                             forward / a,
                                             backwards / a,
                                             close / b,
                                             local / b,
                                             broad / b,
                                             far / b,
                                             std::min(ahead, behind) / b,
                                             close,
                                             static_cast<double>(links),
                                             static_cast<double>(all),
                                             static_cast<double>(near2),
                                             static_cast<double>(literal),
                                             static_cast<double>(streak)};
      for (int k = 0; k < 18; ++k)
        h(j, k + 4) = std::max(h(j, k + 4), static_cast<float>(values[k]));
    }
  }
  return ans;
}

PYBIND11_MODULE(_supports, m) { m.def("profile", &profile); }
