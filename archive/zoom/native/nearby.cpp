// Word coverage and the exact boundary values of two one-dimensional flows.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
template <class T> using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

static void check(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid token stream or quotation");
}

constexpr int VOCAB = 65536, CAP = 384, K = 8, BASE = 16, GROUP = 6, SCALES = 3;
constexpr int FEATS = BASE + GROUP * SCALES;
constexpr std::array<int, SCALES> LENGTH{4, 16, 64};

struct Word {
    int left = CAP + 1, right = CAP + 1, inside = 0, count = 0;
};

static void check_stream(const In<int> &w, const In<int64_t> &ptr) {
    check(w.ndim() == 1 && ptr.ndim() == 1 && ptr.size() > 1);
    const auto *p = ptr.data();
    check(p[0] == 0 && p[ptr.size() - 1] == w.size());
    for (int64_t j = 1; j < ptr.size(); ++j)
        check(p[j] > p[j - 1] && p[j] <= w.size() && p[j] - p[j - 1] <= CAP);
    for (auto v = w.data(); v < w.data() + w.size(); ++v)
        check(*v >= 0 && *v < VOCAB);
}

// kind = 0 counts only, 1 rectangular cut, 2 constant decay between reset points.
static py::array_t<double> features(In<int> question, In<int64_t> qp, In<int> document,
                                    In<int64_t> dp, In<int64_t> address, In<int> spans, int kind) {
    check_stream(question, qp);
    check_stream(document, dp);
    const int64_t n = qp.size() - 1;
    check(kind >= 0 && kind <= 2 && address.ndim() == 2 && address.shape(0) == n &&
          address.shape(1) == K);
    check(spans.ndim() == 3 && spans.shape(0) == n && spans.shape(1) == K && spans.shape(2) == 2);
    const int m = kind ? FEATS : BASE;
    py::array_t<double> out(std::vector<py::ssize_t>{n, K, m});
    const auto q = qp.unchecked<1>(), d = dp.unchecked<1>();
    const auto a = address.unchecked<2>();
    const auto s = spans.unchecked<3>();
    auto result = out.mutable_unchecked<3>();
    std::array<std::array<double, CAP + 2>, SCALES> shape{};
    for (int z = 0; z < SCALES; ++z)
        for (int p = 1; p <= CAP; ++p)
            shape[z][p] = kind == 2 ? std::exp(-double(p) / LENGTH[z]) : double(p <= LENGTH[z]);
    std::array<int, VOCAB> slot;
    slot.fill(-1);
    std::vector<int> keys;
    std::vector<Word> words;
    std::vector<double> wt;
    for (int64_t i = 0; i < n; ++i) {
        keys.clear();
        // Use the same ID cutoff as the earlier lexical control for the frozen WordPiece
        // vocabulary.
        for (int64_t u = q(i); u < q(i + 1); ++u) {
            const int v = question.data()[u];
            if (v > 1037 && slot[v] < 0) {
                slot[v] = int(keys.size());
                keys.push_back(v);
            }
        }
        const int size = int(keys.size());
        words.assign(K * size, Word{});
        wt.assign(size, 0.);
        std::array<int, K> overlap{}, content{}, chains{}, longest{};
        for (int j = 0; j < K; ++j) {
            const int64_t h = a(i, j);
            check(h >= 0 && h < dp.size() - 1);
            const int first = s(i, j, 0), last = s(i, j, 1), length = int(d(h + 1) - d(h));
            check(0 <= first && first < last && last <= length);
            const int *text = document.data() + d(h);
            int run = 0, previous = -2;
            for (int p = 0; p < length; ++p) {
                const int v = slot[text[p]];
                if (text[p] > 1037)
                    ++content[j];
                if (v < 0) {
                    previous = -2;
                    run = 0;
                    continue;
                }
                auto &w = words[j * size + v];
                if (!w.count)
                    ++wt[v];
                ++w.count;
                run = previous + 1 == v ? run + 1 : 1;
                if (run >= 2)
                    ++chains[j];
                longest[j] = std::max(longest[j], run);
                previous = v;
                if (p < first)
                    w.left = first - p;
                else if (p >= last)
                    w.right = std::min(w.right, p - last + 1);
                else {
                    ++w.inside;
                    ++overlap[j];
                }
            }
        }
        double norm = 0., uncommon = 0.;
        for (int v = 0; v < size; v++) {
            wt[v] = std::log(10. / (1. + wt[v]));
            norm += wt[v];
            if (keys[v] >= 2400)
                ++uncommon;
        }
        for (int j = 0; j < K; ++j) {
            double *r = &result(i, j, 0);
            std::fill(r, r + m, 0.);
            r[0] = size;
            r[1] = norm;
            r[2] = uncommon;
            r[3] = content[j];
            r[4] = double(overlap[j]) / (s(i, j, 1) - s(i, j, 0));
            r[5] = chains[j];
            r[6] = longest[j];
            for (int v = 0; v < size; v++) {
                const auto &w = words[j * size + v];
                if (!w.count)
                    continue;
                const double mass = wt[v] / norm;
                r[7] += 1;
                r[8] += mass;
                r[9] += w.count;
                r[10] += mass * w.count;
                r[11] += w.inside > 0;
                r[12] += mass * (w.inside > 0);
                r[13] += keys[v] >= 2400;
                r[14] = std::max(r[14], wt[v]);
                r[15] = std::max(r[15], double(w.count));
                if (!kind)
                    continue;
                for (int z = 0; z < SCALES; ++z) {
                    const double left = shape[z][w.left], right = shape[z][w.right];
                    double *g = r + BASE + z * GROUP;
                    g[0] += mass * left;
                    g[1] += mass * right;
                    g[2] += mass * std::max(left, right);
                    g[3] += mass * std::min(left, right);
                    g[4] += std::max(left, right);
                    g[5] += mass * std::max(left, right) * (w.inside == 0);
                }
            }
        }
        for (const int v : keys)
            slot[v] = -1;
    }
    return out;
}

PYBIND11_MODULE(_nearby, m) { m.def("features", &features); }
