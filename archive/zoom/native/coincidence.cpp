// Distinct query types co-occurring in the same latent segment of a passage.
// Evaluate the expectations from actual hits, without sampling any
// segmentation.
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T>
using A = py::array_t<T, py::array::c_style | py::array::forcecast>;
using I = A<int>;
using D = A<double>;

static constexpr int limit = 80;
static constexpr int bands = 3;
static constexpr int global = 10;
static constexpr int local = 10;
static constexpr int width = global + local * bands;
using Levels = std::array<double, bands>;

static void check(const I &ptr, const I &idx, int m) {
  if (ptr.ndim() != 1 || ptr.size() < 2 || idx.ndim() != 1 ||
      ptr.data()[0] != 0 || ptr.data()[ptr.size() - 1] != idx.size())
    throw std::invalid_argument("Check token spans");
  for (int i = 1; i < ptr.size(); ++i)
    if (ptr.data()[i] < ptr.data()[i - 1])
      throw std::invalid_argument("Nonmonotone token spans");
  for (int i = 0; i < idx.size(); ++i)
    if (idx.data()[i] < -1 || idx.data()[i] >= m)
      throw std::invalid_argument("Unknown word type");
}

struct Intervals {
  I dp, idx;
  D weight;
  int types, books;
  std::vector<Levels> prob;
  Intervals(I p, I ids, D w, D rates) : dp(p), idx(ids), weight(w) {
    if (w.ndim() != 1 || !w.size() || rates.ndim() != 1 ||
        rates.size() != bands)
      throw std::invalid_argument(
          "Expected three inverse lengths and a vocabulary");
    types = w.size();
    for (int i = 0; i < types; ++i)
      if (!std::isfinite(w.data()[i]) || w.data()[i] < 0 || w.data()[i] > 1.5)
        throw std::invalid_argument("Invalid type weights");
    check(p, ids, types);
    books = p.size() - 1;
    int length = 1;
    for (int i = 0; i < books; ++i)
      length = std::max(length, p.data()[i + 1] - p.data()[i]);
    prob.resize(length + 1);
    for (int b = 0; b < bands; ++b) {
      double rate = rates.data()[b];
      if (!(rate >= 0 && std::isfinite(rate)))
        throw std::invalid_argument("Invalid decay");
      for (int j = 0; j <= length; ++j)
        prob[j][b] = std::exp(-rate * j);
    }
  }

  A<float> read(I ptr, I token, I chosen, int mode = 4) const {
    check(ptr, token, types);
    int n = ptr.size() - 1;
    if (chosen.ndim() != 2 || chosen.shape(0) != n || chosen.shape(1) < 1 ||
        mode < 0 || mode > 4)
      throw std::invalid_argument("Invalid assignment");
    int k = chosen.shape(1);
    A<float> output({width, n * k});
    std::vector<int> active(types, -1);
    std::array<int, limit> ids, qpos, last, newest;
    std::array<double, limit> w;
    std::array<Levels, limit> past;
    std::array<std::array<double, limit>, limit> bias;
    for (int a = 0; a < n; ++a) {
      int m = 0;
      double capacity = 0.;
      for (int t = ptr.data()[a]; t < ptr.data()[a + 1] && m < limit; ++t) {
        int i = token.data()[t];
        if (i < 0 || weight.data()[i] == 0. || active[i] >= 0)
          continue;
        qpos[m] = t;
        w[m] = weight.data()[i];
        ids[m] = i;
        capacity += w[m];
        for (int l = 0; l < m; ++l)
          bias[m][l] = bias[l][m] = std::exp(-.25 * (t - qpos[l]));
        active[i] = m++;
      }
      for (int r = 0; r < k; ++r) {
        int j = chosen.data()[a * k + r];
        if (j < 0 || j >= books)
          throw std::invalid_argument("Unknown source address");
        int begin = dp.data()[j], end = dp.data()[j + 1];
        std::array<double, width> score{};
        score[0] = m;
        score[1] = capacity;
        std::fill_n(last.data(), m, -1);
        int seen = 0;
        for (int h = begin; h < end; ++h) {
          int id = idx.data()[h];
          if (id < 0)
            continue;
          int u = active[id];
          if (u < 0)
            continue;
          int previous = last[u];
          score[2] += 1.;
          score[3] += w[u];
          if (previous < 0) {
            score[7] += w[u] * score[4];
            score[4] += w[u];
            score[5] += w[u] * w[u];
            score[8] = std::max(score[8], w[u]);
          }
          if (mode == 0) {
            if (previous < 0)
              ++seen;
            last[u] = h;
            continue;
          }
          Levels base{}, current{};
          if (previous >= 0)
            base = prob[h - previous];
          if (mode != 1) {
            for (int b = 0; b < bands; ++b)
              score[global + b * local + 4] += w[u] * (1. - base[b]);
          }
          if (mode != 3) {
            for (int b = 0; b < bands; ++b)
              current[b] = 1. + (previous >= 0 ? base[b] * past[u][b] : 0.);
          }
          // Types are ordered by last occurrence, from nearest to oldest.
          // A completion can use a type only until the previous u is reached.
          double product = 1., sum = 0.;
          int old = seen;
          for (int l = 0; l < seen; ++l) {
            int v = newest[l];
            if (v == u) {
              old = l;
              if (mode == 3)
                break;
              continue;
            }
            auto &survival = prob[h - last[v]];
            double joint = w[u] * w[v], order = bias[u][v];
            for (int b = 0; b < bands; ++b) {
              auto z = score.data() + global + b * local;
              if (mode != 3) {
                double distance = joint * survival[b];
                double value = distance * past[v][b];
                z[0] += value;
                z[v < u ? 1 : 2] += value * order;
                z[3] = std::max(z[3], distance);
              }
              if (mode != 1 && last[v] > previous) {
                double cover = joint * (survival[b] - base[b]);
                z[5] += cover;
                z[v < u ? 6 : 7] += cover * order;
                if (mode >= 3) {
                  z[8] += cover * sum;
                  z[9] += cover * (product - 1.);
                }
              }
            }
            if (mode >= 3 && last[v] > previous) {
              sum += w[v];
              product *= 1. + w[v];
            }
          }
          for (int l = old; l > 0; --l)
            newest[l] = newest[l - 1];
          newest[0] = u;
          if (previous < 0)
            ++seen;
          past[u] = current;
          last[u] = h;
        }
        score[6] = seen;
        score[9] = capacity > 0 ? score[4] / capacity : 0.;
        for (int col = 0; col < width; ++col) {
          double value = score[col];
          if (col >= global && (col - global) % local == 9)
            value = std::log1p(value);
          output.mutable_data()[col * n * k + a * k + r] =
              static_cast<float>(value);
        }
      }
      for (int i = 0; i < m; ++i)
        active[ids[i]] = -1;
    }
    return output;
  }
};

PYBIND11_MODULE(_coincidence, m) {
  py::class_<Intervals>(m, "Intervals")
      .def(py::init<I, I, D, D>())
      .def("read", &Intervals::read, py::arg("ptr"), py::arg("tokens"),
           py::arg("chosen"), py::arg("mode") = 4);
}
