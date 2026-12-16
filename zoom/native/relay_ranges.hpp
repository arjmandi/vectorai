// Range programs for first-occurrence membership. Each coefficient lives in the
// nonnegative count algebra with z^4 = z^3, stored in logarithms (THEORY §§584–585).
#pragma once
#include "census.cpp"

namespace relay {
using namespace census;

inline void multiply_into(Four &out, const Four &a, const Four &b) {
    for (int i = 0; i != 4; ++i)
        if (a[i] != NIL) {
            for (int j = 0; j != 4; ++j)
                if (b[j] != NIL) {
                    const int c = std::min(3, i + j);
                    out[c] = plus(out[c], a[i] + b[j]);
                }
        }
}

struct Program {
    // Closed mass afterwards and the new open mass, both as functions of (F,O).
    Four a = origin, b = none, c = none, d = none;

    void append(int event, double weight) {
        if (event & 1) {
            close(a, c, weight);
            close(b, d, weight);
            b[1] = plus(b[1], weight);
        } else {
            add(c, shifted(a, weight));
            add(d, shifted(b, weight));
        }
    }
    void prepend(int event, double weight) {
        if (event & 1) {
            close(b, a, weight);
            close(d, c, weight);
        } else {
            add(a, shifted(b, weight));
            add(c, shifted(d, weight));
            c[0] = plus(c[0], weight);
        }
    }
    void apply(Four &f, Four &available, Four &fresh) const {
        Four result = none, extra = none;
        multiply_into(result, a, f);
        multiply_into(result, b, available);
        multiply_into(extra, c, f);
        multiply_into(extra, d, available);
        add(fresh, extra);
        add(available, extra);
        f = result;
    }
};

inline int level(unsigned n) {
    if (!n)
        throw std::logic_error("Invalid range level");
    return std::numeric_limits<unsigned>::digits - 1 - __builtin_clz(n);
}

struct Ranges {
    const Model &model;
    const int size;
    size_t cells = 0, pieces = 0, direct = 0, lookups = 0, groups = 0;
    std::vector<std::vector<Program>> programs;
    explicit Ranges(const Model &m) : model(m), size(2 * m.n) {}

    void prepare() {
        if (!programs.empty())
            return;
        const double *z = model.base.z;
        const int depth = level(size - 1) + 1;
        programs.resize(depth);
        // Ranges of <=8 events are evaluated directly. A longer range always
        // differs in at least the fourth least significant bit.
        for (int bit = 3; bit < depth; ++bit) {
            const int step = 1 << bit;
            auto &stage = programs[bit];
            stage.resize(size);
            cells += stage.size();
            for (int start = 0; start + step < size; start += 2 * step) {
                const int mid = start + step;
                Program left, right;
                for (int i = mid - 1; i >= start; --i) {
                    left.prepend(i, z[i]);
                    stage[i] = left;
                }
                for (int i = mid; i < std::min(mid + step, size); ++i) {
                    right.append(i, z[i]);
                    stage[i] = right;
                }
            }
        }
    }

    Four apply(int begin, int end, Four &f, Four available) {
        require(0 <= begin && begin < end && end <= size);
        ++pieces;
        Four fresh = none;
        if (end - begin <= 8) {
            direct += end - begin;
            const double *z = model.base.z;
            for (int i = begin; i < end; ++i) {
                if (i & 1)
                    close(f, available, z[i]);
                else {
                    const auto u = shifted(f, z[i]);
                    add(fresh, u);
                    add(available, u);
                }
            }
        } else {
            prepare();
            ++lookups;
            auto &row = programs[level(unsigned(begin ^ (end - 1)))];
            row[begin].apply(f, available, fresh);
            row[end - 1].apply(f, available, fresh);
        }
        return fresh;
    }
};

struct Sweep {
    Ranges ranges;
    const Vocabulary &v;
    std::vector<Four> L, R;
    // The last word in each start group and first word of each end group
    // are both the atom-bearing word that identifies the core boundary.
    std::vector<int> index;
    std::vector<Four> openings;
    explicit Sweep(const Model &m, const Vocabulary &vocab) : ranges(m), v(vocab), index(m.n, -1) {
        for (int i = 0; i < int(v.start.size()); ++i) {
            const auto &a = v.start[i];
            const auto &b = v.end[i];
            require(a.last == b.first);
            index[a.last] = i;
            L.push_back(sum(m.L, a.first, a.last));
            R.push_back(sum(m.R, b.first, b.last));
        }
    }

    Four first(const std::vector<Group> &matches) {
        if (matches.empty())
            throw std::logic_error("Missing nonempty occurrence");
        ranges.groups += matches.size();
        Four hit = none;
        if (matches.size() == 1) {
            const auto &g = matches[0];
            join(hit, L[index[g.last]], R[index[g.lo]]);
            return hit;
        }
        const int count = static_cast<int>(matches.size());
        openings.clear();
        std::array<Queue, 4> queue;
        Four f = origin, permanent = none, collecting = none;
        int pos = 0, i = 0, j = 0;
        while (i < count) {
            // All event ranges are half open. Word k opens at 2k and closes at 2k+1.
            const int a = 2 * matches[i].first, b = 2 * matches[i].last + 1;
            const int c = 2 * matches[j].lo + 1, d = 2 * matches[j].hi + 2;
            if (pos == c) {
                if (i <= j)
                    throw std::logic_error("Pending group has not finished opening");
                for (auto &q : queue)
                    q.discard_before(j + 1);
            }
            const int stop = std::min(pos < a ? a : b, pos < c ? c : d);
            Four available = permanent;
            add(available, collecting);
            for (int k = 0; k < 4; ++k)
                available[k] = plus(available[k], queue[k].weight());
            auto fresh = ranges.apply(pos, stop, f, available);
            if (pos >= a)
                add(collecting, fresh);
            else
                add(permanent, fresh);
            if (stop == b) {
                join(hit, collecting, R[index[matches[i].lo]]);
                openings.push_back(collecting);
                for (int k = 0; k < 4; ++k)
                    queue[k].push(collecting[k]);
                collecting = none;
                ++i;
            }
            if (stop == d) {
                add(permanent, openings.at(j));
                ++j;
            }
            pos = stop;
        }
        return hit;
    }
};
} // namespace relay
