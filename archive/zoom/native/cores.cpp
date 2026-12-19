// Choose an excerpt retaining as many designated phrases as possible.
// An indicator at position i is earned when the current run is long enough.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::vector<int>;
using B = std::vector<bool>;
using X = std::vector<double>;
struct Value {
    int phrases = -1;
    double raw = 0.;
};

auto optimize(const X &site, const X &pair, const I &at, const B &fixed,
              const B &right, const B &left, int cap, int runs, int d,
              double fee, double ref, bool ratio) {
    const int n = int(site.size());
    if (n < 1 || n > 250000 || at.size() != site.size() || fixed.size() != site.size() ||
        pair.size() + 1 != site.size() || right.size() != pair.size() ||
        left.size() != right.size() || cap < 0 || cap > 8192 || runs < 1 || d < 1 ||
        fee < 0 || ref <= 0 || !std::isfinite(fee + ref))
        throw std::invalid_argument("Invalid budget, transitions or reward");
    int threshold = d;
    for (int i = 0; i < n; ++i) {
        if (at[i] < 0 || at[i] > i+1 || !std::isfinite(site[i]) ||
            (i > 0 && !std::isfinite(pair[i-1])))
            throw std::invalid_argument("Invalid anchor or score");
        threshold = std::max(threshold, at[i]);
    }
    if (threshold > 254)
        throw std::invalid_argument("Longest required run exceeds a byte");
    cap = std::min(cap, n);
    runs = std::min(runs, 1 + cap / d);
    const int wide = cap + 1, states = threshold + 1;
    const size_t size = size_t(runs + 1) * states * wide;
    if (size * n > 250000000ULL || size > 10000000ULL)
        throw std::invalid_argument("Too many traceback states");
    std::vector<Value> current(size), next(size);
    I active{0}, other;
    current[0] = {0, 0.};
    std::vector<uint8_t> parent(size * n);
    int64_t visits = 0;
    for (int i = 0; i < n; ++i) {
        const bool forbid_start = i && left[i - 1];
        const bool forbid_end = i && right[i - 1];
        const int length = at[i];
        const double open = site[i] - fee, extend = site[i] + (i ? pair[i - 1] : 0.);
        auto put = [&](int id, int count, double score, int prev) {
            Value &q = next[id];
            if (q.phrases > count || (q.phrases == count && q.raw >= score))
                return;
            if (q.phrases < 0)
                other.push_back(id);
            q = {count, score};
            parent[i * size + id] = uint8_t(prev);
        };
        for (int id : active) {
            ++visits;
            const Value v = current[id];
            const int k = id % wide, state = id / wide;
            const int r = state / states, h = state % states;
            current[id].phrases = -1;
            if (!fixed[i] && (h == 0 || (h >= d && !forbid_end)))
                put(r * states * wide + k, v.phrases, v.raw, h);
            if (k == cap || (h == 0 && (r == runs || forbid_start)))
                continue;
            const int newrun = r + int(h == 0);
            const int height = std::min(threshold, h + 1);
            const int rewarded = int(length > 0 && length <= height);
            put((newrun * states + height) * wide + k + 1, v.phrases + rewarded,
                v.raw + (h ? extend : open), h);
        }
        active.clear();
        current.swap(next);
        active.swap(other);
    }
    int best = -1, phrases = -1, length = wide;
    double score = -std::numeric_limits<double>::infinity();
    for (int id : active) {
        int h = id / wide % states, b = id % wide;
        if (h && h < d)
            continue;
        const int count = current[id].phrases;
        double v = current[id].raw / (ratio ? ref + b : 1.);
        if (count > phrases || (count == phrases &&
            (v > score || (v == score && b < length)))) {
            score = v;
            phrases = count;
            best = id;
            length = b;
        }
    }
    if (best < 0)
        throw std::invalid_argument("Infeasible compulsory view");
    I selected;
    for (int i = n - 1; i >= 0; --i) {
        const int prev = parent[size * i + best];
        const int state = best / wide;
        const bool take = (state % states) > 0;
        const int r = state / states - int(take && prev == 0);
        if (take)
            selected.push_back(i);
        best = (r * states + prev) * wide + best % wide - int(take);
    }
    if (best != 0 || int(selected.size()) != length)
        throw std::logic_error("Lost original addresses");
    std::reverse(selected.begin(), selected.end());
    return std::make_tuple(selected, phrases, score, visits);
}
}

PYBIND11_MODULE(_cores, m) {
    m.def("optimize", &optimize, py::call_guard<py::gil_scoped_release>());
}
