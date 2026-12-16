// CEILING-PROOF §5. Exact signed integer arithmetic for one threshold.
// The checker only reverses insertions on the supplied permutation.
// It does not call the optimizer or use an AVL tree.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using Val = std::int64_t;
using Wide = __int128;
using Index = std::int32_t;
using Vec = py::array_t<Val, py::array::c_style>;
using Ids = py::array_t<Index, py::array::c_style>;
constexpr int LIMIT = 1 << 26;
constexpr Val CEILING_MAGNITUDE = Val(1) << 62;

static void require(bool test, const char* why) {
    if (!test)
        throw std::invalid_argument(why);
}

struct Data {
    int n;
    const Val *v, *w;
    std::vector<Index> order;
    Data(const Vec& values, const Vec& drops) {
        require(values.ndim() == 1 && drops.ndim() == 1 && values.size() == drops.size() &&
                    values.size() > 0 && values.size() <= LIMIT,
                "Incompatible input arrays");
        n = int(values.size());
        v = values.data();
        w = drops.data();
        Wide budget = 0;
        for (int i = 0; i < n; ++i) {
            require(w[i] >= 0, "Expected a nonnegative interaction");
            budget += (v[i] < 0 ? -Wide(v[i]) : Wide(v[i])) + Wide(n) * w[i];
            require(budget <= CEILING_MAGNITUDE, "Need a smaller integer scale");
        }
        order.resize(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int i, int j) { return w[i] < w[j] || (w[i] == w[j] && i < j); });
    }
};

struct Node {
    Val diff = 0, lazy = 0;
    Index left = -1, right = -1, count = 1, height = 1;
};

struct Solver {
    std::vector<Node> tree;
    Val visits = 0, turns = 0;
    explicit Solver(int n) : tree(n) {}
    int count(int k) const { return k < 0 ? 0 : tree[k].count; }
    int height(int k) const { return k < 0 ? 0 : tree[k].height; }
    void update(int k) {
        Node& a = tree[k];
        a.count = 1 + count(a.left) + count(a.right);
        a.height = 1 + std::max(height(a.left), height(a.right));
    }
    void add(int k, Val w) {
        if (k < 0)
            return;
        tree[k].diff += w;
        tree[k].lazy += w;
    }
    void push(int k) {
        auto& a = tree[k];
        if (a.lazy != 0) {
            add(a.left, a.lazy);
            add(a.right, a.lazy);
            a.lazy = 0;
        }
    }
    int rotate(int k, bool to_left) {
        ++turns;
        push(k);
        int& child = to_left ? tree[k].right : tree[k].left;
        int other = child;
        push(other);
        int& branch = to_left ? tree[other].left : tree[other].right;
        child = branch;
        branch = k;
        update(k);
        update(other);
        return other;
    }
    int balance(int k) {
        update(k);
        int gap = height(tree[k].left) - height(tree[k].right);
        if (gap > 1) {
            int i = tree[k].left;
            if (height(tree[i].right) > height(tree[i].left))
                tree[k].left = rotate(i, true);
            return rotate(k, false);
        }
        if (gap < -1) {
            int i = tree[k].right;
            if (height(tree[i].left) > height(tree[i].right))
                tree[k].right = rotate(i, false);
            return rotate(k, true);
        }
        return k;
    }
    int insert(int k, int offset, int id, Val v, Val w) {
        if (k < 0) {
            tree[id].diff = v + Val(offset) * w;
            return id;
        }
        ++visits;
        push(k);
        auto& a = tree[k];
        int rank = offset + count(a.left);
        if (a.diff - Val(rank) * w < v) {
            // The old pivot and the right subtree are in the suffix.
            a.diff += w;
            add(a.right, w);
            a.left = insert(a.left, offset, id, v, w);
        } else {
            a.right = insert(a.right, rank + 1, id, v, w);
        }
        return balance(k);
    }
    int emit(int k, int rank, Index* order, Val* diff) {
        if (k < 0)
            return rank;
        push(k);
        const auto& a = tree[k];
        require(a.count == 1 + count(a.left) + count(a.right) &&
                    a.height == 1 + std::max(height(a.left), height(a.right)) &&
                    std::abs(height(a.left) - height(a.right)) <= 1,
                "Unbalanced output tree");
        rank = emit(a.left, rank, order, diff);
        diff[rank] = a.diff;
        order[rank] = k;
        return emit(a.right, rank + 1, order, diff);
    }
};

static py::tuple solve(const Vec& v, const Vec& w) {
    Data input(v, w);
    int n = input.n;
    Ids order(n);
    Vec diff(n);
    Solver s(n);
    int root = -1;
    for (int id : input.order)
        root = s.insert(root, 0, id, input.v[id], input.w[id]);
    require(s.emit(root, 0, order.mutable_data(), diff.mutable_data()) == n, "Missing output");
    py::dict details;
    details["comparisons"] = s.visits;
    details["rotations"] = s.turns;
    details["height"] = s.height(root);
    details["payload"] = std::uint64_t(n) * (sizeof(Node) + 2 * sizeof(Index) + 3 * sizeof(Val));
    return py::make_tuple(order, diff, details);
}

// Two literal implementations used only to compare small and medium sizes.
static Vec quadratic(const Vec& v, const Vec& w) {
    Data a(v, w);
    require(a.n <= 65536, "Reference limited to 65536");
    Vec out(a.n + 1);
    auto* f = out.mutable_data();
    f[0] = 0;
    int seen = 0;
    for (int i : a.order) {
        f[seen + 1] = f[seen] + a.v[i] + Val(seen) * a.w[i];
        for (int k = seen; k > 0; --k)
            f[k] = std::max(f[k], f[k - 1] + a.v[i] + Val(k - 1) * a.w[i]);
        ++seen;
    }
    return out;
}

static py::tuple greedy(const Vec& v, const Vec& w) {
    Data a(v, w);
    require(a.n <= 8192, "Greedy check limited to 8192");
    Ids order(a.n);
    Vec diff(a.n);
    std::vector<int> left(a.order);
    std::vector<Val> gains(a.v, a.v + a.n);
    int k = 0;
    while (!left.empty()) {
        auto top = std::max_element(left.begin(), left.end(),
                                    [&](int i, int j) { return gains[i] < gains[j]; });
        int i = *top;
        order.mutable_data()[k] = i;
        diff.mutable_data()[k] = gains[i];
        left.erase(top);
        for (int j : left)
            gains[j] += std::max(a.w[i], a.w[j]);
        ++k;
    }
    return py::make_tuple(order, diff);
}

struct Removed {
    struct Total {
        Val sum = 0;
        Index count = 0;
    };
    std::vector<Total> array;
    explicit Removed(int n) : array(n + 1) {}
    void mark(int r, Val w) {
        for (int k = r + 1; k < int(array.size()); k += k & -k) {
            array[k].sum += w;
            ++array[k].count;
        }
    }
    Total before(int r) const {
        Total value;
        for (int k = r; k > 0; k -= k & -k) {
            value.sum += array[k].sum;
            value.count += array[k].count;
        }
        return value;
    }
};

static py::dict verify(const Vec& v, const Vec& w, const Ids& order, const Vec& diff, Val penalty) {
    Data a(v, w);
    int n = a.n;
    require(order.ndim() == 1 && diff.ndim() == 1 && order.size() == n && diff.size() == n &&
                penalty >= 0,
            "Bad certificate shape");
    std::vector<int> prev(n), next(n), where(n, -1);
    for (int i = 0; i < n; ++i) {
        int item = order.data()[i];
        require(item >= 0 && item < n && where[item] < 0, "Bad position");
        where[item] = i;
        prev[i] = i - 1;
        next[i] = (i + 1 < n ? i + 1 : -1);
    }
    Removed removed(n);
    Val checks = 0;
    for (auto it = a.order.rbegin(); it != a.order.rend(); ++it) {
        int item = *it, p = where[item], l = prev[p], r = next[p];
        Val w0 = a.w[item], v0 = a.v[item];
        auto info = removed.before(p);
        int rank = p - info.count;
        Wide base = Wide(v0) + Wide(rank) * w0;
        require(Wide(diff.data()[p]) - info.sum == base, "Wrong slope");
        if (l >= 0) {
            require(Wide(diff.data()[l]) - removed.before(l).sum >= base - w0, "Wrong predecessor");
            next[l] = r;
            ++checks;
        }
        if (r >= 0) {
            require(Wide(diff.data()[r]) - removed.before(r).sum < base + w0,
                    "Wrong successor or tie");
            prev[r] = l;
            ++checks;
        }
        removed.mark(p, w0);
    }
    // With all differences validated the common scale guard applies to every prefix.
    Val biggest = 0, value = 0, restriction = 0;
    int best_k = 0, threshold = 0;
    for (int k = 1; k <= n; ++k) {
        value += diff.data()[k - 1];
        if (threshold == 0 || Wide(value) * threshold > Wide(restriction) * k) {
            threshold = k;
            restriction = value;
        }
        Wide excess = Wide(value) - Wide(k) * penalty;
        if (excess >= biggest) {
            biggest = Val(excess);
            best_k = k;
        }
    }
    py::dict detail;
    detail["checks"] = checks;
    detail["excess"] = biggest;
    detail["best_count"] = best_k;
    detail["critical_sum"] = restriction;
    detail["critical_count"] = threshold;
    detail["payload"] =
        std::uint64_t(n) * (5 * sizeof(Index) + 3 * sizeof(Val) + sizeof(Removed::Total)) +
        sizeof(Removed::Total);
    return detail;
}

static std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static py::tuple inputs(int n) {
    require(n > 0 && n <= 1 << 22, "Scale outside stress design");
    Vec v(n), w(n);
    for (int i = 0; i < n; ++i) {
        std::uint64_t key = 104729ULL + std::uint64_t(i) * 17;
        int code = int(mix(key) % 65);
        int h = 0;
        for (int j = 0; j < 16; ++j) {
            int y = int(mix(key + 1 + j) % 33);
            int factor = j < 8 ? 64 - code : 64 + code;
            h += std::max(0, factor * y - 64 * 12);
        }
        v.mutable_data()[i] = Val(2) * n * h;
        w.mutable_data()[i] = 8 * 16 * code;
    }
    return py::make_tuple(v, w, Val(8) * 2 * n * 64 * 16);
}

PYBIND11_MODULE(_ceiling, m) {
    m.def("inputs", &inputs);
    m.def("solve", &solve, py::arg("v").noconvert(), py::arg("w").noconvert());
    m.def("quadratic", &quadratic, py::arg("v").noconvert(), py::arg("w").noconvert());
    m.def("greedy", &greedy, py::arg("v").noconvert(), py::arg("w").noconvert());
    m.def("verify", &verify, py::arg("v").noconvert(), py::arg("w").noconvert(),
          py::arg("order").noconvert(), py::arg("diff").noconvert(), py::arg("penalty"));
}
