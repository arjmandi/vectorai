// Four full gradients at distinct ternary sites. Integer rank and a
// componentwise dual error test, with no floating-point tolerance.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using I = std::int64_t;
using Wide = __int128;
using Point = std::array<int, 4>;
using Row = std::array<I, 31>;
using System = std::array<Row, 15>;

static Point unpack(int k) {
    if (k < 0 || k >= 81) throw std::invalid_argument("Invalid site");
    Point p{};
    for (int &v : p) {
        v = k % 3;
        k /= 3;
    }
    return p;
}

static int pack(const Point &p) {
    return p[0] + 3 * p[1] + 9 * p[2] + 27 * p[3];
}

static bool chain(const Point &ids) {
    for (int i = 1; i < 4; ++i) {
        auto a = unpack(ids[i-1]), b = unpack(ids[i]);
        for (int k = 0; k < 4; ++k)
            if (a[k] > b[k]) return false;
    }
    return true;
}

static System equations(const Point &ids) {
    System a{};
    for (int r = 0; r < 4; ++r) {
        auto p = unpack(ids[r]);
        for (int d = 0; d < 4; ++d) {
            for (int s = 1; s <= 15; ++s) {
                int x = (s >> d) & 1 ? 1 : -1;
                for (int k = 0; k < 4; ++k)
                    if (d != k) x *= (s >> k) & 1 ? p[k] : 2-p[k];
                a[s-1][4*r+d] = x;
            }
        }
    }
    for (int i = 0; i < 15; ++i) a[i][16+i] = 1;
    return a;
}

// The augmented matrix represents [8 A^T | I] for the gradient map A.
// Every minor is bounded by (8 sqrt(2))^15 < 2^53 by column norms.
static int reduce(System &a) {
    constexpr Wide limit = Wide(1) << 53;
    I previous = 1;
    for (int h = 0; h < 15; ++h) {
        int i = h, j = h;
        while (i < 15) {
            for (j = h; j < 16 && !a[i][j]; ++j) {}
            if (j != 16) break;
            ++i;
        }
        if (i == 15) return h;
        if (i != h) std::swap(a[i], a[h]);
        if (j != h) for (auto &row : a) std::swap(row[j], row[h]);
        const I pivot = a[h][h];
        for (int r = 0; r < 15; ++r) {
            if (r == h) continue;
            const I scale = a[r][h];
            for (int c = h+1; c < 31; ++c) {
                const Wide n = Wide(pivot)*a[r][c] - Wide(scale)*a[h][c];
                const Wide v = n/previous;
                if (v*previous != n || v <= -limit || v >= limit)
                    throw std::logic_error("Invalid fraction-free entry");
                a[r][c] = static_cast<I>(v);
            }
            a[r][h] = 0;
            if (r < h) a[r][r] = pivot;
        }
        previous = pivot;
    }
    return 15;
}

static Wide absw(Wide x) { return x < 0 ? -x : x; }

// For each scalar output the linear unbiased inverses have weights
// (8 B_j - u t)/det plus the last weight t. A minimum of their l1 norm
// occurs at 0 or a zero of a nonconstant affine term. Test every break.
static int compare(const System &a, int threshold) {
    if (threshold < 0 || threshold > 1024) throw std::invalid_argument("Bad threshold");
    const I det = a[14][14];
    bool exact = false;
    for (int j = 16; j < 31; ++j) {
        bool under = false, on = false;
        for (int l = 15; l >= 0; --l) {
            const I q = l == 15 ? 1 : a[l][15];
            if (!q) continue;
            const I p = l == 15 ? 0 : 8*a[l][j];
            Wide cost = absw(Wide(p)*det);
            const Wide cap = threshold*absw(Wide(det)*q);
            for (int k = 0; k < 15 && cost <= cap; ++k)
                cost += absw(8*Wide(a[k][j])*q - Wide(a[k][15])*p);
            if (cost < cap) {
                under = true;
                break;
            }
            on |= cost == cap;
        }
        if (!under && !on) return 1;
        if (!under) exact = true;
    }
    return exact ? 0 : -1;
}

static std::array<int, 3> status(Point ids, int threshold) {
    std::sort(ids.begin(), ids.end());
    auto a = equations(ids);
    int h = reduce(a);
    return {h, h == 15 ? compare(a, threshold) : 2, int(chain(ids))};
}

static std::vector<std::array<int, 81>> symmetries() {
    Point perm{0, 1, 2, 3};
    std::vector<std::array<int, 81>> maps;
    do {
        std::array<int, 81> table{};
        for (int i = 0; i < 81; ++i) {
            auto a = unpack(i);
            Point b{};
            for (int k = 0; k < 4; ++k) b[k] = a[perm[k]];
            table[i] = pack(b);
        }
        maps.push_back(table);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return maps;
}

static int weight(const Point &p, const std::vector<std::array<int, 81>> &maps) {
    int same = 0;
    for (const auto &row : maps) {
        Point q{row[p[0]], row[p[1]], row[p[2]], row[p[3]]};
        std::sort(q.begin(), q.end());
        if (q < p) return 0;
        same += p == q;
    }
    if (!same || 24 % same) throw std::logic_error("Bad orbit");
    return 24/same;
}

struct Counts {
    int total = 0, distinct = 0;
    std::array<int, 16> ranks{};
    std::array<int, 3> radius{};
    Point equality{-1, -1, -1, -1};

    void add(const Point &p, const System &m, int h, int n, int bound) {
        ++distinct;
        total += n;
        ranks[h] += n;
        if (h == 15) {
            int side = compare(m, bound);
            radius[side+1] += n;
            if (side == 0 && equality[0] == -1) equality = p;
        }
    }

    py::dict describe() const {
        py::dict d;
        d["total"] = total;
        d["orbits"] = distinct;
        d["ranks"] = ranks;
        d["relative"] = radius;
        d["equality"] = equality;
        return d;
    }
};

static py::tuple sweep() {
    auto maps = symmetries();
    Counts all, ordered;
    for (int a = 0; a < 78; ++a)
    for (int b = a+1; b < 79; ++b)
    for (int c = b+1; c < 80; ++c)
    for (int d = c+1; d < 81; ++d) {
        Point p{a,b,c,d};
        int w = weight(p, maps);
        if (!w) continue;
        auto m = equations(p);
        int h = reduce(m);
        all.add(p, m, h, w, 8);
        if (chain(p)) ordered.add(p, m, h, w, 10);
    }
    return py::make_tuple(all.describe(), ordered.describe());
}

PYBIND11_MODULE(_probes, m) {
    m.def("status", &status);
    m.def("sweep", &sweep);
}
