// Preserve original sentence witnesses, then original words, then brevity.
// A single bit tells whether the current sentence already has an original witness.
#include <algorithm>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
using I = std::vector<int>;
using B = std::vector<bool>;

auto choose(const B &old, const B &fixed, const B &right, const B &left,
            const B &last, int cap, int runs, int d) {
    const int n = int(old.size());
    if (!n || n > 250000 || fixed.size() != old.size() || last.size() != old.size() ||
        right.size() + 1 != old.size() || left.size() != right.size() ||
        cap < 0 || cap > 8192 || runs < 1 || d < 1 || d > 126 || !last[n-1])
        throw std::invalid_argument("Check masks and budgets");
    cap = std::min(cap, n);
    runs = std::min(runs, 1 + cap / d);
    const int wide = cap + 1, states = (d + 1) * 2;
    const size_t size = size_t(runs + 1) * states * wide;
    if (size * n > 250000000ULL)
        throw std::invalid_argument("Too many reconstruction states");
    I current(size, -1), next(size, -1), active{0}, other;
    current[0] = 0;
    std::vector<uint8_t> parent(size * n);
    int64_t visits = 0;
    for (int i = 0; i < n; ++i) {
        const bool forbid_start = i && left[i - 1];
        const bool forbid_end = i && right[i - 1];
        const int boundary = last[i] ? 0 : 1;
        auto put = [&](int id, int value, int prev) {
            if (next[id] >= value)
                return;
            if (next[id] < 0)
                other.push_back(id);
            next[id] = value;
            parent[size * i + id] = uint8_t(prev);
        };
        for (int id : active) {
            ++visits;
            const int v = current[id], k = id % wide, state = id / wide;
            const int r = state / states, prev = state % states;
            const int h = prev / 2, flag = prev % 2;
            current[id] = -1;
            if (!fixed[i] && (h == 0 || (h == d && !forbid_end))) {
                put((r * states + flag * boundary) * wide + k, v, prev);
            }
            if (k == cap || (h == 0 && (r == runs || forbid_start)))
                continue;
            const int newrun = r + int(h == 0);
            const int newstate = 2 * std::min(d, h + 1) + (flag || old[i]) * boundary;
            const int value = v + int(old[i]) + (old[i] && !flag) * wide;
            put((newrun * states + newstate) * wide + k + 1, value, prev);
        }
        active.clear();
        current.swap(next);
        active.swap(other);
    }
    int best = -1, score = -1, length = wide;
    for (int id : active) {
        int h = (id / wide % states) / 2;
        if (h && h < d)
            continue;
        if (current[id] > score || (current[id] == score && id % wide < length)) {
            score = current[id];
            best = id;
            length = id % wide;
        }
    }
    if (best < 0)
        throw std::invalid_argument("Infeasible compulsory view");
    I selected;
    for (int i = n - 1; i >= 0; --i) {
        const int prev = parent[size * i + best];
        const int state = best / wide;
        const bool take = (state % states) >= 2;
        const int r = state / states - int(take && prev < 2);
        if (take)
            selected.push_back(i);
        best = (r * states + prev) * wide + best % wide - int(take);
    }
    if (best != 0 || int(selected.size()) != length)
        throw std::logic_error("Lost original addresses");
    std::reverse(selected.begin(), selected.end());
    return std::make_tuple(selected, score / wide, score % wide, visits);
}
}

PYBIND11_MODULE(_witness, m) {
    m.def("choose", &choose, py::call_guard<py::gil_scoped_release>());
}
