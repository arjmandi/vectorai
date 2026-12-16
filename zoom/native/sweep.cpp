// Floating-point search only. The certificate replay uses independent integer operations.
#include <algorithm>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

template <class T> using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

static void check(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid price search data");
}

struct Node {
    double total = 0., low = std::numeric_limits<double>::infinity();
    int at = -1;
};

struct Sweep {
    int width, size = 1;
    std::vector<Node> nodes;
    explicit Sweep(int w) : width(w) {
        while (size < width)
            size *= 2;
        nodes.resize(2 * size);
        for (int j = 0; j < w; ++j)
            nodes[size + j] = {0., 0., j};
        for (int j = size - 1; j; --j)
            refresh(j);
    }
    void refresh(int h) {
        const auto &l = nodes[h * 2];
        const auto &r = nodes[h * 2 + 1];
        // Nonempty suffix with leftmost minimizing index.
        const bool left = l.low + r.total <= r.low;
        nodes[h] = {l.total + r.total, left ? l.low + r.total : r.low, left ? l.at : r.at};
    }
    void add(int end, double step) {
        if (end <= 0 || step == 0.)
            return;
        int j = size + end - 1;
        nodes[j].total += step;
        nodes[j].low = nodes[j].total;
        for (j >>= 1; j; j >>= 1)
            refresh(j);
    }
};

static py::tuple find(In<double> rewards, In<int> cut, In<int> start, In<int> order,
                      In<unsigned short> options) {
    check(rewards.ndim() == 2 && rewards.shape(0) > 0 && rewards.shape(0) <= 8192 &&
          rewards.shape(1) == 9 && cut.ndim() == 2 && start.ndim() == 2 && order.ndim() == 2 &&
          options.ndim() == 2 && start.shape(1) > 0 && start.shape(1) <= 32);
    int n = int(rewards.shape(0)), m = int(start.shape(1)), w = int(cut.size() ? cut.data()[0] : 0);
    check(cut.shape(0) == n && cut.shape(1) == 8 && start.shape(0) == n && order.shape(0) == m &&
          order.shape(1) == n && options.shape(0) == n && options.shape(1) == 8 && w >= 1 &&
          w <= 7 * n + 1);
    auto table = rewards.unchecked<2>();
    auto legal = options.unchecked<2>();
    auto ends = cut.unchecked<2>();
    auto priority = start.unchecked<2>();
    auto perm = order.unchecked<2>();
    py::array_t<double> result({m, 3});
    py::array_t<unsigned char> choice({n, 9});
    auto pick = choice.mutable_unchecked<2>();
    auto out = result.mutable_unchecked<2>();
    std::vector<double> cost(n * 9);
    double base = 0;
    for (int i = 0; i < n; ++i) {
        check(ends(i, 0) == w && std::isfinite(table(i, 0)));
        pick(i, 0) = 0;
        cost[9 * i] = -table(i, 0);
        base += cost[9 * i];
        for (int k = 1; k <= 8; ++k) {
            int x = legal(i, k - 1);
            check(x > 0 && x < (2 << k) && ends(i, k - 1) >= 0 &&
                  (k == 1 || ends(i, k - 1) <= ends(i, k - 2)) && std::isfinite(table(i, k)));
            int j = __builtin_ctz(unsigned(x));
            for (x &= x - 1; x; x &= x - 1) {
                int a = __builtin_ctz(unsigned(x));
                if (table(i, a) > table(i, j))
                    j = a;
            }
            pick(i, k) = j;
            cost[9 * i + k] = k - table(i, j);
        }
    }
    Sweep empty(w), live(w);
    std::vector<int> seen(n, -1);
    for (int g = 0; g < m; ++g) {
        live.nodes = empty.nodes;
        double best = base;
        int opening = 0, fee = 0;
        for (int r = 0; r < n;) {
            int head = perm(g, r);
            check(head >= 0 && head < n);
            int key = priority(head, g);
            check(key >= 0 && key < n);
            while (r < n) {
                int i = perm(g, r);
                check(i >= 0 && i < n && priority(i, g) >= key);
                if (priority(i, g) > key)
                    break;
                check(seen[i] != g);
                seen[i] = g;
                ++r;
                for (int a = 0, b = 1; b <= 8; ++b) {
                    int end = ends(i, b - 1);
                    if (!end)
                        break;
                    if (b < 8 && end == ends(i, b))
                        continue;
                    live.add(end, cost[9 * i + b] - cost[9 * i + a]);
                    a = b;
                }
            }
            const auto &root = live.nodes[1];
            if (base + root.low < best) {
                best = base + root.low;
                opening = key + 1;
                fee = root.at;
            }
        }
        check(fee >= 0 && fee < w && std::isfinite(best));
        out(g, 0) = best;
        out(g, 1) = opening;
        out(g, 2) = fee;
    }
    return py::make_tuple(result, choice);
}

PYBIND11_MODULE(_sweep, m) { m.def("find", &find); }
