// Batched, single-threaded numerical decision kernels. No label, token or text
// access. Python builds and validates the input ranges before calling this
// private interface.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int K = 8;
constexpr double guard = 2.e-11;
struct Problem {
  const int *offset, *id;
  const double *p, *mix, *norm, *z;
  int n, k, first, last;
  void sample(const double *nodes, double *value) const {
    int count = int(*nodes++);
    std::fill(value, value + n * K, 0.);
    for (int j = 0; j < count; j++, nodes += K + 1) {
      double x = nodes[0];
      for (int h = first; h < last; h++) {
        double prod[2], nonempty[2];
        for (int s = 0; s < 2; s++) {
          int t = 2 * h + s;
          double a = 1.;
          for (int i = offset[t]; i < offset[t + 1]; i++)
            a *= (1. - p[i]) + p[i] * x;
          prod[s] = a / norm[t];
          nonempty[s] = (a - z[t]) / norm[t];
        }
        for (int s = 0; s < 2; s++) {
          int t = 2 * h + s;
          double c = mix[h] * prod[s] * nonempty[1 - s];
          for (int i = offset[t]; i < offset[t + 1]; i++) {
            double u = p[i] * x;
            double m = u / ((1. - p[i]) + u) * c;
            double *dest = value + id[i] * K;
            for (int a = 0; a < K; a++)
              dest[a] += m * nodes[1 + a];
          }
        }
      }
    }
  }
  void coefficients(double *poly, const double *kernel, double *value) const {
    std::fill(value, value + n * K, 0.);
    for (int h = first; h < last; h++)
      for (int s = 0; s < 2; s++) {
        // Multiply Bernoulli factors, removing the empty event of the other
        // title.
        int t = 2 * h + s, degree = 0;
        poly[0] = 1.;
        for (int b = 0; b < 2; b++) {
          int title = b ? t : 2 * h + (1 - s);
          for (int i = offset[title]; i < offset[title + 1]; i++) {
            double a = p[i], z0 = 1. - a;
            poly[degree + 1] = a * poly[degree];
            for (int d = degree; d >= 1; d--)
              poly[d] = z0 * poly[d] + a * poly[d - 1];
            poly[0] *= z0;
            degree++;
          }
          if (!b)
            poly[0] = 0.;
        }
        double factor = mix[h] / (norm[2 * h] * norm[2 * h + 1]);
        for (int i = offset[t]; i < offset[t + 1]; i++) {
          // Divide once per address, starting at the better-conditioned end.
          double a = p[i], b = 1. - a, c = a * factor, prev = 0.;
          double *dest = value + id[i] * K;
          if (a <= b) {
            double inv = 1. / b;
            for (int m = 1; m <= degree; m++) {
              prev = (poly[m - 1] - a * prev) * inv;
              double w = c * prev;
              for (int j = 0; j < K; j++)
                dest[j] += w * kernel[m * K + j];
            }
          } else {
            double inv = 1. / a;
            for (int m = degree; m >= 1; m--) {
              prev = (poly[m] - b * prev) * inv;
              double w = c * prev;
              for (int j = 0; j < K; j++)
                dest[j] += w * kernel[m * K + j];
            }
          }
        }
      }
  }
  void marginal(double *v, int *out) const {
    std::fill(v, v + n, 0.);
    for (int h = first; h < last; h++)
      for (int t = 2 * h; t < 2 * h + 2; t++) {
        double c = mix[h] / norm[t];
        for (int i = offset[t]; i < offset[t + 1]; i++)
          v[id[i]] += p[i] * c;
      }
    double total = 0., mass = 0., best = -1.;
    for (int i = 0; i < n; i++)
      total += v[i];
    for (int j = 0; j < k; j++) {
      int next = 0;
      for (int i = 1; i < n; i++)
        if (v[i] > v[next])
          next = i;
      out[j] = next;
      mass += v[next];
      v[next] = -1.;
      double score = 2. * mass / (total + j + 1.);
      if (score > best) {
        best = score;
        out[K] = j + 1;
      }
    }
  }
  bool certify(const double *v, const double *lo, const double *hi, int *out,
               unsigned char *seen) const {
    std::fill(seen, seen + n, 0);
    double lower[K], upper[K];
    int top = 0;
    for (int j = 0; j < k; j++) {
      double firstVal = -1., second = -1.;
      int winner = -1;
      for (int i = 0; i < n; i++)
        if (!seen[i]) {
          double a = v[i * K + j];
          if (a > firstVal) {
            second = firstVal;
            firstVal = a;
            winner = i;
          } else if (a > second)
            second = a;
        }
      double minimum = firstVal, sum = firstVal;
      for (int b = 0; b < j; b++) {
        double a = v[out[b] * K + j];
        minimum = std::min(minimum, a);
        sum += a;
      }
      if (j + 1 < n && minimum / hi[j] <= second / lo[j] + guard)
        return false;
      out[j] = winner;
      seen[winner] = 1;
      lower[j] = sum / hi[j];
      upper[j] = sum / lo[j];
      if (lower[j] > lower[top])
        top = j;
    }
    for (int j = 0; j < k; j++)
      if (j != top && lower[top] <= upper[j] + guard * k)
        return false;
    out[K] = top + 1;
    return true;
  }
};
} // namespace

extern "C" void moments(int method, int n, int maxlen, const int *meta,
                        const int *offset, const int *id, const double *p,
                        const double *mix, const double *norm,
                        const double *zero, const double *tables,
                        const double *kernel, int *out) {
  std::vector<double> v(maxlen * K), poly(maxlen + 1);
  std::vector<unsigned char> used(maxlen);
  const double identity[K] = {1., 1., 1., 1., 1., 1., 1., 1.};
  for (int r = 0; r < n; r++, meta += 7, out += 12) {
    const Problem q{offset, id,      p,       mix,     norm,
                    zero,   meta[0], meta[1], meta[2], meta[3]};
    const double *low = tables + meta[4], *exact = tables + meta[5],
                 *base = tables + meta[6];
    std::fill(out, out + 12, -1);
    out[9] = out[10] = out[11] =
        0; // nodes, successful early exit, Python reference required
    if (method == 4) {
      q.marginal(v.data(), out);
      continue;
    }
    if (method == 1 || method == 2) {
      if (method == 2 || *low < *exact) {
        q.sample(low, v.data());
        out[9] = int(*low);
        const double *bnd = low + 1 + int(*low) * (K + 1);
        const double *lo = method == 2 ? identity : bnd;
        const double *hi = method == 2 ? identity : bnd + K;
        if (q.certify(v.data(), lo, hi, out, used.data())) {
          out[10] = method == 1;
          continue;
        }
        if (method == 2) {
          out[11] = 1;
          continue;
        }
      }
    }
    if (method == 3)
      q.coefficients(poly.data(), kernel, v.data());
    else {
      const double *rule = method == 5 ? base : exact;
      q.sample(rule, v.data());
      out[9] += int(*rule);
    }
    if (!q.certify(v.data(), identity, identity, out, used.data()))
      out[11] = 1;
  }
}
