// Two-title writer and reader. Each law has its own probabilities for this
// query. All serialized fields are double, including integer addresses exactly
// below 2^31.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int K = 8, H = K + 1, B = H * 2 + 2, M = 64;
constexpr double guard = 2e-11;
struct Page {
  double *h;
  int count() const { return int(h[0]); }
  double maximum() const { return h[1]; }
  double p(int i) const { return h[2 + i]; }
  int id(int i) const { return int(h[2 + H + i]); }
  double *tail() const { return h + B; }
  void insert(int idx, double v) {
    int n = count(), j = std::min(n, H - 1);
    while (j > 0 && v > p(j - 1)) {
      h[2 + j] = p(j - 1);
      h[2 + H + j] = id(j - 1);
      --j;
    }
    h[2 + j] = v;
    h[2 + H + j] = idx;
    h[0] = std::min(n + 1, H);
  }
  void select(int start, int end, const double *prob) {
    h[0] = h[1] = 0.;
    for (int i = start; i < end; i++)
      if (count() < H || prob[i] > p(H - 1))
        insert(i, prob[i]);
  }
  void quick_select(int start, int end, const double *prob) {
    h[0] = h[1] = 0.;
    int i = start;
    for (; i < end && count() < H; i++)
      insert(i, prob[i]);
    if (i == end)
      return;
    double threshold = p(H - 1);
    for (; i + 8 <= end; i += 8) {
      bool need = false;
      for (int r = 0; r < 8; r++)
        need |= prob[i + r] > threshold;
      if (need) {
        for (int r = 0; r < 8; r++)
          if (prob[i + r] > p(H - 1))
            insert(i + r, prob[i + r]);
        threshold = p(H - 1);
      }
    }
    for (; i < end; i++)
      if (prob[i] > p(H - 1))
        insert(i, prob[i]);
  }
  // Four simultaneous count recurrences. Their truncated convolution is exact
  // through degree D because every input polynomial has nonnegative degree.
  template <int D, int Mode>
  void lane_counts(int a, int b, const double *prob) {
    quick_select(a, b, prob);
    int skip[H + 1];
    for (int i = 0; i < count(); i++)
      skip[i] = id(i);
    std::sort(skip, skip + count());
    skip[count()] = b;
    constexpr int L = 4;
    double dp[D + 1][L] = {};
    double sum[L] = {};
    for (int i = 0; i < L; i++)
      dp[0][i] = 1.;
    for (int j = 0; j <= count(); j++) {
      int end = skip[j], i = a;
      for (; i + L <= end; i += L) {
        for (int t = D; t > 0; --t)
          for (int r = 0; r < L; r++)
            dp[t][r] =
                (1. - prob[i + r]) * dp[t][r] + prob[i + r] * dp[t - 1][r];
        for (int r = 0; r < L; r++) {
          dp[0][r] *= 1. - prob[i + r];
          if (Mode == 5)
            sum[r] += prob[i + r];
        }
      }
      for (; i < end; i++) {
        for (int t = D; t > 0; t--)
          dp[t][0] = (1. - prob[i]) * dp[t][0] + prob[i] * dp[t - 1][0];
        dp[0][0] *= 1. - prob[i];
        if (Mode == 5)
          sum[0] += prob[i];
      }
      a = end + 1;
    }
    for (int j = 0; j <= D; j++)
      tail()[j] = dp[j][0];
    for (int r = 1; r < L; r++)
      for (int j = D; j >= 0; j--) {
        double v = 0.;
        for (int l = 0; l <= j; l++)
          v += tail()[j - l] * dp[l][r];
        tail()[j] = v;
      }
    if (Mode == 5)
      for (int i = 0; i < L; i++)
        h[1] += sum[i];
  }
  template <int D, int Mode> void fast_write(int a, int b, const double *prob) {
    quick_select(a, b, prob);
    int skip[H + 1];
    for (int i = 0; i < count(); i++)
      skip[i] = id(i);
    std::sort(skip, skip + count());
    skip[count()] = b;
    double stats[D + 1][8] = {};
    double maxp[8] = {};
    double dp[D + 1] = {1.};
    double sum = 0.;
    if (Mode == 2)
      for (int r = 0; r < 8; r++)
        stats[1][r] = 1.;
    for (int j = 0; j <= count(); j++) {
      int end = skip[j], i = a;
      if (Mode == 1 || Mode == 5) {
        for (; i < end; i++) {
          double x = prob[i];
          for (int t = D; t > 0; --t)
            dp[t] = (1. - x) * dp[t] + x * dp[t - 1];
          dp[0] *= 1. - x;
          if (Mode == 5)
            sum += x;
        }
      } else {
        for (; i + 8 <= end; i += 8) {
          for (int r = 0; r < 8; r++) {
            double x = prob[i + r];
            if (Mode == 2) {
              stats[0][r] += x;
              stats[1][r] *= 1. - x;
            } else if (Mode == 3) {
              stats[0][r] += x;
            } else {
              maxp[r] = std::max(maxp[r], x);
              double v = x;
              for (int l = 0; l <= D; l++) {
                stats[l][r] += v;
                v *= x;
              }
            }
          }
        }
        for (; i < end; i++) {
          double x = prob[i];
          if (Mode == 2) {
            stats[0][0] += x;
            stats[1][0] *= 1. - x;
          } else if (Mode == 3)
            stats[0][0] += x;
          else {
            maxp[0] = std::max(maxp[0], x);
            double v = x;
            for (int l = 0; l <= D; l++) {
              stats[l][0] += v;
              v *= x;
            }
          }
        }
      }
      a = end + 1;
    }
    if (Mode == 1 || Mode == 5) {
      std::copy_n(dp, D + 1, tail());
      if (Mode == 5)
        h[1] = sum;
      return;
    }
    h[1] = *std::max_element(maxp, maxp + 8);
    for (int l = 0; l <= D; l++) {
      double v = 0.;
      for (int r = 0; r < 8; r++)
        v += stats[l][r];
      tail()[l] = v / (l + 1);
    }
    if (Mode == 2) {
      tail()[1] = 1.;
      for (int r = 0; r < 8; r++)
        tail()[1] *= stats[1][r];
    }
  }
  // A fixed sorted list of the addresses that need to be skipped.
  template <int D, int Mode>
  void write(int a, int b, const double *prob, bool fast) {
    if (fast) {
      fast_write<D, Mode>(a, b, prob);
      return;
    }
    select(a, b, prob);
    double *t = tail();
    int skip[H + 1];
    for (int i = 0; i < count(); i++)
      skip[i] = id(i);
    std::sort(skip, skip + count());
    skip[count()] = b;
    std::fill(t, t + D + 1, 0.);
    if (Mode == 1)
      t[0] = 1.;
    if (Mode == 2) {
      t[1] = 1.;
    }
    for (int i = a, j = 0; i < b; i++) {
      if (i == skip[j]) {
        ++j;
        continue;
      }
      double x = prob[i];
      if (Mode == 0) {
        h[1] = std::max(h[1], x);
        double prod = x;
        for (int l = 0; l <= D; l++) {
          t[l] += prod;
          prod *= x;
        }
      } else if (Mode == 1) {
        for (int l = D; l > 0; l--)
          t[l] = (1. - x) * t[l] + x * t[l - 1];
        t[0] *= (1. - x);
      } else {
        t[0] += x;
        t[1] *= 1. - x;
      }
    }
    if (Mode == 0)
      for (int l = 0; l <= D; l++)
        t[l] /= (l + 1);
  }
  void generate(double x, int d, double &low, double &high) const {
    double y = 1. - x, a = 1.;
    for (int i = 0; i < count(); i++)
      a *= (1. - p(i)) + p(i) * x;
    if (!maximum()) {
      low = high = a;
      return;
    }
    double e = 0., pow = y;
    for (int i = 0; i < d; i++) {
      e += tail()[i] * pow;
      pow *= y;
    }
    double remainder = tail()[d] * pow / (1. - maximum() * y);
    high = a * std::exp(-e);
    low = a * std::exp(-e - remainder);
  }
};
struct Query {
  Page page[2];
  int n[2], d, k;
  int offsets[2];
  int excess[2] = {-1, -1};
  double low[2 * H][K] = {}, high[2 * H][K] = {};
  void setup(double *t, int width, int total) {
    page[0] = {t};
    page[1] = {t + width};
    n[0] = page[0].count();
    n[1] = page[1].count();
    d = total;
    k = std::min(K, total);
    offsets[0] = 0;
    offsets[1] = n[0];
  }
  void field(int power, const double *table) {
    const int q = int(*table++);
    double zlo[2], zhi[2], alo[2], ahi[2];
    for (int a = 0; a < 2; a++)
      page[a].generate(0., power, zlo[a], zhi[a]);
    for (int j = 0; j < q; j++, table += K + 1) {
      double x = table[0];
      for (int a = 0; a < 2; a++)
        page[a].generate(x, power, alo[a], ahi[a]);
      for (int a = 0; a < 2; a++) {
        int b = 1 - a;
        double bot = std::max(0., alo[b] - zhi[b]) / (1. - zhi[b]);
        double top =
            std::min(1., std::max(0., ahi[b] - zlo[b]) / (1. - zlo[b]));
        double l = bot * alo[a] / (1. - zlo[a]);
        double h = top * ahi[a] / (1. - zhi[a]);
        for (int i = 0; i < n[a]; i++) {
          double p = page[a].p(i), e = p * x / ((1. - p) + p * x);
          double lower = e * l, upper = e * h;
          int u = i + offsets[a];
          for (int t = 0; t < K; t++) {
            low[u][t] += lower * table[t + 1];
            high[u][t] += upper * table[t + 1];
          }
        }
      }
    }
    for (int i = 0; i < n[0] + n[1]; i++)
      for (int j = 0; j < k; j++) {
        low[i][j] /= table[K + j];
        high[i][j] /= table[j];
      }
  }
  void counts(int cutoff, const double *kernel) {
    double title[2][M + 1] = {};
    int lengths[2];
    for (int a = 0; a < 2; a++) {
      double *v = title[a];
      int deg = cutoff;
      std::copy_n(page[a].tail(), cutoff + 1, v);
      for (int i = 0; i < n[a]; i++) {
        double p = page[a].p(i);
        for (int j = ++deg; j > 0; j--)
          v[j] = (1. - p) * v[j] + p * v[j - 1];
        v[0] *= 1. - p;
      }
      lengths[a] = deg;
    }
    int end = lengths[0] + lengths[1];
    double factor = 1. / ((1. - title[0][0]) * (1. - title[1][0]));
    for (int a = 0; a < 2; a++) {
      double joint[2 * M + 1] = {};
      for (int i = 0; i <= lengths[a]; i++)
        for (int j = 1; j <= lengths[1 - a]; j++)
          joint[i + j] += title[a][i] * title[1 - a][j];
      for (int i = 0; i < n[a]; i++) {
        double p = page[a].p(i), prev = 0., mass = 0.;
        int u = offsets[a] + i;
        auto add = [&](int m) {
          double w = p * factor * prev;
          mass += w;
          for (int j = 0; j < K; j++)
            low[u][j] += w * kernel[m * K + j];
        };
        if (p <= .5) {
          double inv = 1. / (1. - p);
          for (int m = 1; m <= end; m++) {
            prev = (joint[m - 1] - p * prev) * inv;
            add(m);
          }
        } else {
          double inv = 1. / p;
          for (int m = end; m >= 1; m--) {
            prev = (joint[m] - (1. - p) * prev) * inv;
            add(m);
          }
        }
        double tail = std::max(0., p / (1. - title[a][0]) - mass);
        for (int j = 0; j < k; j++) {
          high[u][j] =
              low[u][j] + 2. * tail / (std::min(d, cutoff + 2) + j + 1.);
          low[u][j] += 2. * tail / (d + j + 1.);
        }
      }
    }
  }
  int id(int a) const {
    return a < n[0] ? page[0].id(a) : page[1].id(a - n[0]);
  }
  void marginal(int *out) {
    double total = 0., p[2 * H];
    for (int a = 0; a < 2; a++) {
      double z = page[a].tail()[1], sum = page[a].tail()[0];
      for (int i = 0; i < n[a]; i++) {
        sum += page[a].p(i);
        z *= 1. - page[a].p(i);
      }
      total += sum / (1. - z);
      for (int i = 0; i < n[a]; i++)
        p[offsets[a] + i] = page[a].p(i) / (1. - z);
    }
    double sum = 0., best = -1.;
    for (int j = 0; j < k; j++) {
      int top = std::max_element(p, p + n[0] + n[1]) - p;
      out[j] = id(top);
      sum += p[top];
      p[top] = -1.;
      double score = 2. * sum / (total + j + 1.);
      if (score > best) {
        out[K] = j + 1;
        best = score;
      }
    }
    out[K + 1] = 2;
  }
  bool dense(int *out, bool counts) const {
    // Lower bound on each unconditioned expected count, with an arithmetic
    // guard.
    double mean[2];
    for (int a = 0; a < 2; a++) {
      mean[a] = counts ? page[a].maximum() : page[a].tail()[0];
      for (int i = 0; i < n[a]; i++)
        mean[a] += page[a].p(i);
      mean[a] *= 1. - 1.e-9;
    }
    double mu = mean[0] + mean[1];
    if (mu < 16. || std::min(mean[0], mean[1]) < 2.)
      return false;
    double mass = std::exp(-std::min(mean[0], mean[1]));
    double miss = std::exp(-mu / 8.) / ((1. - mass) * (1. - mass));
    int pos[2] = {}, threshold = int(mu / 2);
    auto peek = [&](int a) { return pos[a] < n[a] ? page[a].p(pos[a]) : -1.; };
    for (int j = 1; j <= k; j++) {
      int a = peek(1) > peek(0);
      double p = peek(a);
      out[j - 1] = page[a].id(pos[a]++);
      double rest = std::max(peek(0), peek(1));
      if (j < d &&
          p - rest <= mass * ((d + j) / (j + 1.)) * (1. + 1.e-9) + 1.e-14)
        return false;
      if (j > 1) {
        double b = j - 1.;
        double loss = b * (1. / ((threshold + b) * (threshold + b + 1.)) +
                           miss / ((2. + b) * (3. + b)));
        if (p / (d + j) <= loss * (1. + 1.e-9))
          return false;
      }
    }
    out[K] = k;
    out[K + 1] = 1;
    return true;
  }
  bool aligned_wins(int side, int i, int j) const {
    int other = 1 - side;
    if (excess[0] < 0 || d < 4)
      return false;
    if (page[side].id(i) - side * (d / 2) !=
        page[other].id(j) - other * (d / 2))
      return false;
    double a = page[side].p(i), b = page[other].p(j);
    return (a > b && excess[side] == 1) ||
           (a == b && excess[side] == 0 && excess[other] > 0);
  }
  void merge(int *out, double margin = guard) const {
    int pos[2] = {}, best = 0;
    double a[K] = {}, b[K] = {};
    for (int j = 0; j < k; j++) {
      auto peek = [&](int side) {
        return pos[side] == n[side] ? -1. : low[offsets[side] + pos[side]][j];
      };
      int w = peek(1) > peek(0);
      if (pos[0] < n[0] && pos[1] < n[1] &&
          aligned_wins(1 - w, pos[1 - w], pos[w]))
        w = 1 - w;
      out[j] = id(offsets[w] + pos[w]++);
      for (int s = 0; s < 2; s++) {
        if (!pos[s])
          continue;
        if (pos[s] < n[s] && page[s].p(pos[s] - 1) <= page[s].p(pos[s]))
          return;
        if (pos[1 - s] < n[1 - s] && !aligned_wins(s, pos[s] - 1, pos[1 - s]) &&
            low[offsets[s] + pos[s] - 1][j] <=
                high[offsets[1 - s] + pos[1 - s]][j] + margin)
          return;
        for (int i = 0; i < pos[s]; i++) {
          a[j] += low[offsets[s] + i][j];
          b[j] += high[offsets[s] + i][j];
        }
      }
      if (a[j] > a[best])
        best = j;
    }
    for (int j = 0; j < k; j++)
      if (j != best && a[best] <= b[j] + margin * k)
        return;
    out[K] = best + 1;
    out[K + 1] = 1;
  }
  void decide(int *out) const {
    int ranks[K], best = 0;
    bool seen[H * 2] = {};
    double a[K] = {}, b[K] = {};
    for (int j = 0; j < k; j++) {
      int next = -1;
      for (int i = 0; i < n[0] + n[1]; i++)
        if (!seen[i] && (next < 0 || low[i][j] > low[next][j]))
          next = i;
      ranks[j] = next;
      seen[next] = true;
      out[j] = id(next);
      double min = low[next][j];
      for (int t = 0; t <= j; t++) {
        int u = ranks[t];
        min = std::min(min, low[u][j]);
        a[j] += low[u][j];
        b[j] += high[u][j];
      }
      for (int i = 0; i < n[0] + n[1]; i++)
        if (!seen[i] && min <= high[i][j] + guard)
          return;
      if (a[j] > a[best])
        best = j;
    }
    for (int j = 0; j < k; j++)
      if (j != best && a[best] <= b[j] + guard * k)
        return;
    out[K] = best + 1;
    out[K + 1] = 1;
  }
};
} // namespace
extern "C" void summarize(int mode, int order, int cases, const int *bounds,
                          const double *p, double *code) {
  bool align = mode >= 30;
  bool advanced = mode >= 20;
  bool fast = mode >= 10;
  mode %= 10;
  const int width = B + order + 1 + int(align);
  for (int q = 0; q < cases; q++, bounds += 3, code += width * 2)
    for (int a = 0; a < 2; a++) {
      Page page{code + a * width};
      int start = a ? bounds[1] : 0, end = bounds[a + 1];
      auto v = p + bounds[0];
      if (align && a == 0) {
        int left = -1, right = -1;
        int mid = bounds[1];
        if (bounds[2] == 2 * mid && mid > 1) {
          left = right = 0;
          for (int j = 0; j < mid; j++) {
            left += v[j] > v[mid + j];
            right += v[j] < v[mid + j];
          }
        }
        code[width - 1] = left;
        code[width * 2 - 1] = right;
      }
      if (mode == 6)
        page.fast_write<2, 0>(start, end, v);
      else if (mode == 7) {
        if (order == 4)
          page.lane_counts<4, 5>(start, end, v);
        else if (order == 8)
          page.lane_counts<8, 5>(start, end, v);
        else if (order == 16)
          page.fast_write<16, 5>(start, end, v);
        else
          page.fast_write<32, 5>(start, end, v);
      } else if (advanced && (mode == 1 || mode == 5) && end - start >= 256) {
        if (mode == 5)
          page.lane_counts<8, 5>(start, end, v);
        else if (order == 4)
          page.lane_counts<4, 1>(start, end, v);
        else if (order == 8)
          page.lane_counts<8, 1>(start, end, v);
        else if (order == 12)
          page.lane_counts<12, 1>(start, end, v);
        else if (order == 16)
          page.lane_counts<16, 1>(start, end, v);
        else
          page.lane_counts<32, 1>(start, end, v);
      } else if (mode == 3)
        page.fast_write<1, 3>(start, end, v);
      else if (mode == 4)
        page.fast_write<4, 0>(start, end, v);
      else if (mode == 5)
        page.fast_write<8, 5>(start, end, v);
      else if (mode == 0) {
        if (order == 1)
          page.write<1, 0>(start, end, v, fast);
        else if (order == 2)
          page.write<2, 0>(start, end, v, fast);
        else if (order == 4)
          page.write<4, 0>(start, end, v, fast);
        else if (order == 8)
          page.write<8, 0>(start, end, v, fast);
        else
          page.write<16, 0>(start, end, v, fast);
      } else if (mode == 1) {
        if (order == 4)
          page.write<4, 1>(start, end, v, fast);
        else if (order == 8)
          page.write<8, 1>(start, end, v, fast);
        else if (order == 12)
          page.write<12, 1>(start, end, v, fast);
        else if (order == 16)
          page.write<16, 1>(start, end, v, fast);
        else
          page.write<32, 1>(start, end, v, fast);
      } else
        page.write<1, 2>(start, end, v, fast);
    }
}
extern "C" void solve_summary(int mode, int order, int cases, const int *meta,
                              const double *tab, double *code,
                              const double *kernel, int *out,
                              double *intervals) {
  bool align = mode >= 30;
  bool advanced = mode >= 20;
  mode %= 10;
  int width = B + order + 1 + int(align);
  for (int i = 0; i < cases; i++, meta += 2, code += 2 * width, out += 10) {
    Query q;
    q.setup(code, width, meta[0]);
    if (align) {
      q.excess[0] = int(code[width - 1]);
      q.excess[1] = int(code[2 * width - 1]);
    }
    std::fill(out, out + 10, -1);
    if (mode >= 3 && (q.dense(out, mode == 5 || mode == 7) || mode == 3))
      continue;
    if (mode == 0 || mode == 4 || mode == 6)
      q.field(order, tab + meta[1]);
    else if (mode == 1 || mode == 5 || mode == 7)
      q.counts(order, kernel);
    else {
      q.marginal(out);
      continue;
    }
    if (advanced)
      q.merge(out);
    else
      q.decide(out);
    if (intervals) {
      int t = i * 4 * H * K;
      for (int row = 0; row < 2 * H; row++) {
        std::copy_n(q.low[row], K, intervals + t + row * K);
        std::copy_n(q.high[row], K, intervals + t + (row + 2 * H) * K);
      }
    }
  }
}

// Full-data high-resolution reference. The non-empty mass uses a positive
// recurrence instead of subtracting nearly equal products. Assumes k=8.
extern "C" void integrate(int length, int mid, const double *prob, int nodes,
                          const double *tab, int *out, double *audit) {
  std::fill(out, out + 10, -1);
  double heads[2 * B] = {};
  Page p[2] = {{heads}, {heads + B}};
  p[0].quick_select(0, mid, prob);
  p[1].quick_select(mid, length, prob);
  Query q;
  q.setup(heads, B, length);
  std::vector<double> x(nodes + 1);
  for (int j = 0; j < nodes; j++)
    x[j] = tab[j * (K + 1)];
  x[nodes] = 1.;
  std::vector<double> hit[2] = {std::vector<double>(nodes + 1, 0.),
                                std::vector<double>(nodes + 1, 0.)};
  double empty[2] = {1., 1.};
  for (int a = 0; a < 2; a++) {
    double *mass = hit[a].data();
    double z = 1.;
    for (int i = a ? mid : 0; i < (a ? length : mid); i++) {
      double t = prob[i];
      for (int j = 0; j <= nodes; j++)
        mass[j] = mass[j] * ((1. - t) + t * x[j]) + (z * t) * x[j];
      z *= 1. - t;
    }
    empty[a] = z;
  }
  const double *bounds = tab + (K + 1) * nodes;
  for (int a = 0; a < 2; a++)
    for (int i = 0; i < q.n[a]; i++) {
      double v[K] = {}, pi = p[a].p(i);
      for (int j = 0; j < nodes; j++) {
        double prob_i = pi * x[j] / ((1. - pi) + pi * x[j]) *
                        (hit[a][j] + empty[a]) / hit[a][nodes];
        double val = prob_i * (hit[1 - a][j] / hit[1 - a][nodes]);
        for (int l = 0; l < K; l++)
          v[l] += val * tab[j * (K + 1) + 1 + l];
      }
      for (int l = 0; l < K; l++) {
        q.low[q.offsets[a] + i][l] = v[l] / bounds[K + l] * (1. - 5.e-9);
        q.high[q.offsets[a] + i][l] = v[l] / bounds[l] * (1. + 5.e-9);
      }
    }
  q.merge(out, 0.);
  if (audit) {
    for (int u = 0; u < q.n[0] + q.n[1]; u++, audit += 2 * K + 1) {
      audit[0] = q.id(u);
      std::copy_n(q.low[u], K, audit + 1);
      std::copy_n(q.high[u], K, audit + K + 1);
    }
  }
}
