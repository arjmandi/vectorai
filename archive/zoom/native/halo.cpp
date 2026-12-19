// Moments of legal spans. No query labels or paid-reader scores.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T> using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace {
constexpr int MARKS = 8, RAW = 5, OUT = RAW + MARKS * 2, HEADS = 3, CHANNEL = 8;
using Index = int64_t;
struct Mass {
    double z = 0, y = 0, yy = 0, j = 0;
    Mass operator+(const Mass &v) const {
        return {z + v.z, y + v.y, yy + v.yy, j + v.j};
    }
};
struct Sums {
    double z = 0, mean = 0, second = 0, length = 0;
    std::array<double, MARKS> s{}, ds{};
    void overlap(int i, int j, int a, int b, double weight, double score) {
        // j inclusive, b exclusive. Calls with no shared positions have zero credit.
        const int intersection = std::min(b, j + 1) - std::max(i, a);
        if (intersection <= 0) return;
        const double dice = 2. * intersection / (b - a + j - i + 1);
        std::array<double, MARKS> values{
            double(i == a && j + 1 == b), 1., dice, dice * dice, double(i == a),
            double(j + 1 == b), double(i <= a && j + 1 >= b), double(i >= a && j + 1 <= b)};
        for (int k = 0; k < MARKS; ++k) {
            double value = weight * values[k];
            s[k] += value;
            ds[k] += value * score;
        }
    }
    void write(double *out, double t) const {
        out[0] = std::log(z);
        out[1] = mean / z;
        out[2] = second / z - out[1] * out[1];
        out[3] = out[0] - t * out[1];
        out[4] = length / z;
        for (int k = 0; k < MARKS; ++k) {
            out[RAW + k] = s[k] / z;
            out[RAW + MARKS + k] = ds[k] / z - out[RAW + k] * out[1];
        }
    }
};
void check(bool value) {
    if (!value) throw std::invalid_argument("Invalid logits, time, length or target interval");
}

void head(const double *x, int n, int a, int b, int r, double *out) {
    double sum = 0., expected = 0., left = 0., inside = 0., right = 0., dist = 0., high = 0.;
    const int h = r == 0 ? a : r == 1 ? b - 1 : (a + b - 1) / 2;
    for (int i = 0; i < n; ++i) {
        double g = x[3 * i + r], w = std::exp(g);
        sum += w;
        expected += w * g;
        high = std::max(high, w);
        if (i < a) left += w;
        else if (i < b) inside += w;
        else right += w;
        dist += w * std::abs(i - h);
    }
    out[0] = std::log(sum);
    out[1] = out[0] - expected / sum;
    out[2] = high / sum;
    out[3] = std::exp(x[3 * h + r]) / sum;
    out[4] = left / sum;
    out[5] = inside / sum;
    out[6] = right / sum;
    out[7] = dist / sum;
}

py::tuple features(In<double> x, In<Index> ptr, In<Index> spans, In<double> temps, int cap,
                   bool compact) {
    check(x.ndim() == 2 && x.shape(1) == 3 && ptr.ndim() == 1 && ptr.size() > 1 &&
          ptr.data()[0] == 0 && ptr.data()[ptr.size() - 1] == x.shape(0));
    const Index rows = ptr.size() - 1;
    check(spans.ndim() == 2 && spans.shape(0) == rows && spans.shape(1) == 2 && temps.ndim() == 1 &&
          temps.size() > 0 && temps.size() <= 32 && cap >= 1 && cap <= 4096);
    for (int k = 0; k < temps.size(); ++k) check(temps.data()[k] >= 0. && temps.data()[k] <= 2.);
    for (Index k = 0; k < x.size(); ++k) check(std::abs(x.data()[k]) <= 128.);
    py::array_t<double> result({py::ssize_t(rows), temps.size(), py::ssize_t(OUT)});
    py::array_t<double> separate({py::ssize_t(rows), py::ssize_t(HEADS * CHANNEL)});
    std::vector<Mass> raw, pref, suff;
    std::vector<double> start;
    for (Index r = 0; r < rows; ++r) {
        Index lo = ptr.data()[r], hi = ptr.data()[r + 1];
        check(0 <= lo && lo < hi && hi <= x.shape(0) && hi - lo <= 16777216);
        const int n = int(hi - lo);
        Index l = spans.data()[2*r], h = spans.data()[2*r+1];
        check(0 <= l && l < h && h <= n && h-l <= cap);
        const int a = int(l), b = int(h);
        const double *u = x.data() + lo * 3;
        for (int c = 0; c < HEADS; ++c)
            head(u, n, a, b, c, separate.mutable_data() + (3 * r + c) * CHANNEL);
        start.resize(n);
        raw.resize(n);
        if (compact) { pref.resize(n); suff.resize(n); }
        for (int z = 0; z < temps.size(); ++z) {
            const double t = temps.data()[z];
            for (int k = 0; k < n; ++k) {
                double y = u[3*k+1], w = std::exp(t*y);
                start[k] = std::exp(t*u[3*k]);
                raw[k] = {w, w*y, w*y*y, w*k};
            }
            Sums total;
            if (compact) {
                // Add disjoint positive ranges. No subtraction of two nearly equal prefixes.
                for (int k = 0; k < n; ++k)
                    pref[k] = (k % cap == 0) ? raw[k] : pref[k-1] + raw[k];
                for (int k = n-1; k >= 0; --k)
                    suff[k] = (k+1 == n || (k+1)%cap == 0) ? raw[k] : suff[k+1] + raw[k];
                for (int i = 0; i < n; ++i) {
                    const int end = std::min(n, i + cap) - 1;
                    Mass block = suff[i];
                    if (end / cap != i / cap) block = block + pref[end];
                    const double s = u[3*i], f = start[i];
                    total.z += f * block.z;
                    total.mean += f * (block.y + s * block.z);
                    total.second += f * (block.yy + 2*s*block.y + s*s*block.z);
                    total.length += f * (block.j + (1.-i)*block.z);
                }
                for (int i = std::max(0, a - cap + 1); i < b; ++i)
                    for (int j = std::max(i, a); j < std::min(n, i+cap); ++j)
                        total.overlap(i, j, a, b, start[i]*raw[j].z, u[3*i]+u[3*j+1]);
            } else {
                for (int i = 0; i < n; ++i)
                    for (int j = i; j < std::min(n, i + cap); ++j) {
                        double g = u[3*i]+u[3*j+1], v = start[i]*raw[j].z;
                        total.z += v;
                        total.mean += v*g;
                        total.second += v*g*g;
                        total.length += (j+1-i)*v;
                        total.overlap(i, j, a, b, v, g);
                    }
            }
            total.write(result.mutable_data() + (r * temps.size() + z)*OUT, t);
        }
    }
    return py::make_tuple(result, separate);
}
}
PYBIND11_MODULE(_halo, m) { m.def("features", &features); }
