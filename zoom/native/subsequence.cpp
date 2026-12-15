// Exact ROUGE-L F1 upper bound for ordered complete-sentence extraction.
// Reference-only diagnostic. No reference is available to the model.
#include <algorithm>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>
namespace py = pybind11;
using Number = std::int64_t;
using Buffer = std::vector<int>;

static std::tuple<int, int, int> optimum(const std::vector<Buffer> &pieces, const Buffer &costs,
                                         const Buffer &reference, int budget,
                                         const Buffer &locked) {
    const int n = int(pieces.size());
    if (budget < 0 || costs.size() != pieces.size() || reference.size() > 500000)
        throw std::invalid_argument("Invalid cap, lengths or reference");
    std::vector<char> fixed(n);
    for (int i : locked) {
        if (i < 0 || i >= n || fixed[i])
            throw std::invalid_argument("Invalid required address");
        fixed[i] = 1;
    }
    Number space = budget, total = 0, M = 1;
    for (int i = 0; i < n; ++i) {
        if (costs[i] <= 0)
            throw std::invalid_argument("Invalid sentence cost");
        if (fixed[i])
            space -= costs[i];
        else
            total += costs[i];
        M += pieces[i].size();
        if (M > 500001)
            throw std::invalid_argument("Source exceeds arithmetic limit");
    }
    if (space < 0)
        throw std::invalid_argument("Required text over budget");
    const int r = int(reference.size());
    if (!r || !n)
        return {0, 0, 0};
    const int cols = 1 + r, cap = int(std::min(space, total));
    if (Number(cols) * (cap + 1LL) > 40000000)
        throw std::invalid_argument("Bound table too large");
    std::unordered_set<int> known(reference.begin(), reference.end());
    std::vector<Number> dp(size_t(cols) * (cap + 1)), row(cols);
    Number p = 0, q = r;
    for (int round = 1;; ++round) {
        const Number gain = q * M, penalty = p * M + 1;
        std::fill(dp.begin(), dp.end(), 0);
        for (int i = 0; i < n; ++i) {
            const int w = fixed[i] ? 0 : costs[i];
            const Number price = penalty * Number(pieces[i].size());
            for (int c = cap; c >= w; --c) {
                auto source = dp.data() + size_t(c - w) * cols;
                auto dest = dp.data() + size_t(c) * cols;
                for (int j = 0; j < cols; ++j)
                    row[j] = source[j] - price;
                for (int x : pieces[i]) {
                    if (!known.count(x))
                        continue;
                    Number last = row[0];
                    for (int j = 1; j <= r; ++j) {
                        const Number old = row[j];
                        row[j] = std::max(std::max(old, row[j - 1]),
                                          last + (x == reference[j - 1] ? gain : 0));
                        last = old;
                    }
                }
                if (fixed[i])
                    std::copy(row.begin(), row.end(), dest);
                else
                    for (int j = 0; j < cols; ++j)
                        dest[j] = std::max(dest[j], row[j]);
            }
        }
        const Number value = dp.back(), length = ((-value % M) + M) % M;
        const Number lcs = (value + penalty * length) / gain;
        if (lcs * gain - penalty * length != value || lcs < 0 ||
            lcs > std::min<Number>(length, r) || lcs * q < p * (r + length))
            throw std::logic_error("Ratio iteration lost its invariant");
        if (lcs * q == p * (r + length))
            return {int(lcs), int(length), round};
        p = lcs;
        q = r + length;
    }
}

PYBIND11_MODULE(_subsequence, module) {
    module.def("optimum", &optimum, py::arg("sentences"), py::arg("costs"), py::arg("reference"),
               py::arg("cap"), py::arg("locked") = Buffer(),
               py::call_guard<py::gil_scoped_release>());
}
