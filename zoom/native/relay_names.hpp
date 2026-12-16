// Deterministic all-core grouping. Names never need to be copied or compared
// one word at a time (THEORY §586). The selective path still uses Vocabulary.
#pragma once
#include "relay_ranges.hpp"
#include <numeric>

namespace relay {
template <class T, class KeyFn> void stable_pass(std::vector<T> &items, int size, KeyFn key) {
    std::vector<size_t> first(size + 1, 0);
    for (const auto &item : items)
        ++first[key(item) + 1];
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<T> buffer(items.size());
    for (const auto &item : items)
        buffer[first[key(item)]++] = item;
    items.swap(buffer);
}

struct Core {
    int i, j, length, u, v;
    bool same(const Core &b) const { return length == b.length && u == b.u && v == b.v; }
};

inline std::vector<Core> collect(const Vocabulary &vocab) {
    std::vector<Core> cores;
    const int m = int(vocab.start.size()), n = vocab.total;
    if (!m)
        return cores;
    const size_t pairs = size_t(m) * (m + 1) / 2;
    if (pairs > 4000000)
        throw std::length_error("All-name mode allows at most 4000000 cores");
    std::vector<std::vector<int>> ranks;
    ranks.emplace_back(vocab.atom, vocab.atom + n);
    for (int half = 1; 2 * half <= n; half *= 2) {
        const auto &prev = ranks.back();
        std::vector<int> order(n - 2 * half + 1), rank(order.size());
        std::iota(order.begin(), order.end(), 0);
        stable_pass(order, n, [&](int i) { return prev[i + half]; });
        stable_pass(order, n, [&](int i) { return prev[i]; });
        int top = -1, last = -1;
        for (int i : order) {
            if (last < 0 || prev[last] != prev[i] || prev[last + half] != prev[i + half])
                ++top;
            rank[i] = top;
            last = i;
        }
        ranks.push_back(std::move(rank));
    }
    cores.reserve(pairs);
    for (int i = 0; i < m; ++i)
        for (int j = i; j < m; ++j) {
            const int start = vocab.ptr[vocab.start[i].last];
            const int end = vocab.ptr[vocab.end[j].first + 1];
            const int length = end - start, k = level(length);
            cores.push_back({i, j, length, ranks[k][start], ranks[k][end - (1 << k)]});
        }
    stable_pass(cores, n, [](const Core &c) { return c.v; });
    stable_pass(cores, n, [](const Core &c) { return c.u; });
    stable_pass(cores, n, [](const Core &c) { return c.length - 1; });
    return cores;
}

template <class Accept> void each_name(const Vocabulary &vocab, Accept accept) {
    const auto cores = collect(vocab);
    std::vector<Group> groups;
    for (size_t p = 0; p < cores.size();) {
        Row row;
        groups.clear();
        const Core &name = cores[p];
        do {
            const Core &c = cores[p++];
            const auto &a = vocab.start[c.i];
            const auto &b = vocab.end[c.j];
            groups.push_back({a.first, a.last, b.first, b.last});
            row.append(a.sum + b.sum, a.maximum + b.maximum, a.best, b.best,
                       size_t(a.last - a.first + 1) * (b.last - b.first + 1));
        } while (p < cores.size() && name.same(cores[p]));
        accept(row, groups);
    }
}
} // namespace relay
