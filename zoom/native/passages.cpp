// Positive segment matrices and prefix probabilities for a latent source path.
// The book's addresses are rows of prior, never target labels. Matrix (s,t)
// explains query indices [s,t). The compact rows store strictly upper triangles.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style>;
using Ids = py::array_t<int, py::array::c_style>;
using V = std::vector<double>;

struct Law {
    int n, t, k, length, shape;
    V part, full, mass, prior, norms, coeff, adjoint, share;
    static void check(bool passed) {
        if (!passed)
            throw std::invalid_argument("Check inputs to passage path");
    }

    // Dot products with [A^h]_(0,t) for 1<=h<=k. Only the final column
    // of the last power is needed. No exponentials inside the pricing loop.
    double evaluate(const double *a, double *components = nullptr) const {
        double left[65], right[65];
        left[0] = 0;
        std::copy_n(a, t, left + 1);
        double total = coeff[0] * left[t];
        if (components)
            components[0] = left[t];
        for (int h = 2; h <= k; ++h) {
            double last = 0;
            if (h == k) {
                for (int i = h - 1; i < t; ++i)
                    last += left[i] * a[(i + 1) * t - i * (i + 1) / 2 - 1];
            } else {
                std::fill(right + h, right + t + 1, 0.0);
                for (int i = h - 1; i < t; ++i) {
                    const double scale = left[i];
                    const double *row = a + i * t - i * (i - 1) / 2;
                    for (int j = i + 1; j <= t; ++j)
                        right[j] += scale * row[j - i - 1];
                }
                std::copy(right + h, right + t + 1, left + h);
                last = left[t];
            }
            if (components)
                components[h - 1] = last;
            total += coeff[h - 1] * last;
        }
        return total;
    }

    Law(Vec start, Vec responses, Vec probabilities) {
        check(start.ndim() == 1 && responses.ndim() == 2 && probabilities.ndim() == 1);
        check(start.size() > 0 && start.size() == responses.shape(0));
        check(responses.shape(1) >= 1 && responses.shape(1) <= 64);
        check(probabilities.size() >= 1 && probabilities.size() <= responses.shape(1) &&
              probabilities.size() <= 8 && start.size() <= 100000);
        n = start.size();
        t = responses.shape(1);
        k = probabilities.size();
        length = t + 1;
        shape = t * (t + 1) / 2;
        check(static_cast<long long>(shape) * n <= 64000000);
        for (const Vec *v : {&start, &probabilities}) {
            double sum = 0;
            for (int i = 0; i < v->size(); ++i) {
                const double value = v->data()[i];
                check(std::isfinite(value) && value >= 0);
                sum += value;
            }
            check(std::abs(sum - 1) < 1e-9);
        }
        prior.assign(start.data(), start.data() + n);
        mass.assign(probabilities.data(), probabilities.data() + k);
        part.resize(n * shape);
        full.assign(shape, 0);
        for (int i = 0; i < n; ++i) {
            double response[64];
            for (int j = 0; j < t; ++j) {
                const double a = responses.data()[i * t + j];
                check(std::isfinite(a) && std::abs(a) <= 4.0);
                response[j] = std::exp(a);
            }
            int u = 0;
            for (int s = 0; s < t; ++s) {
                double weight = prior[i];
                for (int j = s; j < t; ++j) {
                    weight *= response[j];
                    part[i * shape + u] = weight;
                    full[u++] += weight;
                }
            }
        }
        coeff.assign(k, 0);
        norms.resize(k);
        evaluate(full.data(), norms.data());
        for (int h = 0; h < k; ++h) {
            check(norms[h] > 0 && std::isfinite(norms[h]));
            coeff[h] = mass[h] / norms[h];
        }
        // The derivative of Z_h with respect to the interval matrix is
        // a sum over possible positions of one distinguished segment.
        V forward(k * length), reverse(k * length);
        forward[0] = reverse[t] = 1;
        for (int h = 1; h < k; ++h) {
            int u = 0;
            for (int s = 0; s < t; ++s)
                for (int j = s + 1; j <= t; ++j) {
                    forward[h * length + j] += full[u] * forward[(h - 1) * length + s];
                    reverse[h * length + s] += full[u] * reverse[(h - 1) * length + j];
                    ++u;
                }
        }
        adjoint.assign(shape, 0);
        for (int h = 0; h < k; ++h)
            for (int l = 0; l <= h; ++l) {
                int u = 0;
                for (int s = 0; s < t; ++s)
                    for (int j = s + 1; j <= t; ++j)
                        adjoint[u++] += forward[l * length + s] * reverse[(h - l) * length + j] *
                                        coeff[h] / (h + 1);
            }
        share.resize(n);
        for (int i = 0; i < n; ++i)
            share[i] =
                std::inner_product(adjoint.begin(), adjoint.end(), part.data() + i * shape, 0.0);
        check(std::abs(std::accumulate(share.begin(), share.end(), 0.0) - 1) < 1e-8);
    }

    Vec credit() const {
        Vec res(n);
        std::copy_n(share.data(), n, res.mutable_data());
        return res;
    }
    Vec normalizers() const {
        Vec res(k);
        std::copy_n(norms.data(), k, res.mutable_data());
        return res;
    }
    Vec inclusion() const {
        // Form complements from nonnegative left and right running sums.
        // This avoids cancellation in the interval matrix when one item
        // dominates a channel. Roundoff in a final probability below
        // machine precision can still produce a zero.
        Vec res(n);
        V suffix((n + 1) * shape, 0), work(shape), head(shape);
        for (int i = n - 1; i >= 0; --i)
            for (int j = 0; j < shape; ++j)
                suffix[i * shape + j] = suffix[(i + 1) * shape + j] + part[i * shape + j];
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < shape; ++j) {
                work[j] = head[j] + suffix[(i + 1) * shape + j];
                head[j] += part[i * shape + j];
            }
            double p = 1 - evaluate(work.data());
            check(p >= -1e-8 && p <= 1.00000001);
            res.mutable_data()[i] = std::clamp(p, 0., 1.);
        }
        return res;
    }
    Vec prefix(Ids permutation) const {
        check(permutation.ndim() == 1 && permutation.size() <= n);
        V cur(shape);
        std::vector<bool> used(n, false);
        Vec result(permutation.size());
        for (int i = 0; i < permutation.size(); ++i) {
            int id = permutation.data()[i];
            check(0 <= id && id < n && !used[id]);
            used[id] = true;
            const double *v = part.data() + id * shape;
            for (int j = 0; j < shape; ++j)
                cur[j] += v[j];
            result.mutable_data()[i] = evaluate(cur.data());
        }
        return result;
    }
};

PYBIND11_MODULE(_passages, m) {
    py::class_<Law>(m, "Law")
        .def(py::init<Vec, Vec, Vec>())
        .def("normalizers", &Law::normalizers)
        .def("credit", &Law::credit)
        .def("inclusion", &Law::inclusion)
        .def("prefix", &Law::prefix);
}
