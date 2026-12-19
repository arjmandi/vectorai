// Refine each connected component of a common grid time at linear cost in input size.
#include "reveal.cpp"
namespace {
py::tuple refine(X nodes, X site, X pair, Flag r, Flag l, X grid) {
    Source s(nodes, site, pair, r, l);
    py::tuple initial = discrete(nodes, site, pair, r, l, grid);
    X times = initial[0].cast<X>();
    const double *old = times.data(), *z = grid.data();
    X out(s.n);
    double *t = out.mutable_data();
    double gain = 0.;
    size_t groups = 0;
    {
        py::gil_scoped_release lock;
        vector<double> v(s.m);
        Curve curve;
        for (int i = 0; i < s.n;) {
            int k = i + 1;
            while (k < s.n && old[k] == old[i])
                ++k;
            const double level = old[i];
            const int j = int(std::lower_bound(z, z + grid.size(), level) - z);
            double a = j == 0 ? 0. : 0.5 * (level + z[j - 1]);
            double b = j + 1 == grid.size() ? 1. : 0.5 * (level + z[j + 1]);
            std::fill(v.begin(), v.end(), 0.);
            auto add = [&](const double *p) {
                for (int q = 0; q < s.m; ++q)
                    v[q] += p[q];
            };
            for (int q = i; q < k; ++q)
                add(s.u + size_t(q) * s.m);
            const int first = i - (i > 0 && old[i - 1] < level);
            const int stop = k - 1 + (k < s.n && old[k] < level);
            for (int q = first; q < stop; ++q)
                add(s.g + size_t(q) * s.m);
            law(curve, s.k, v.data(), s.m, true);
            double target = level, value = -INFINITY, start = -INFINITY;
            for (auto &p : curve) {
                double x = std::max(a, p.lo), y = std::min(b, p.hi);
                if (y < x)
                    continue;
                if (x <= level && level <= y)
                    start = std::max(start, p.f.eval(level));
                auto offer = [&](double u) {
                    const double z0 = p.f.eval(u);
                    if (z0 > value) {
                        target = u;
                        value = z0;
                    }
                };
                offer(x);
                if (p.f.a < 0)
                    offer(std::clamp(-0.5 * p.f.b / p.f.a, x, y));
                offer(y);
            }
            if (!std::isfinite(start) || !std::isfinite(value))
                throw std::runtime_error("Missing or invalid grid value");
            if (value <= start)
                target = level;
            gain += std::max(0., value - start);
            std::fill(t + i, t + k, target);
            ++groups;
            i = k;
        }
    }
    const double score = initial[1].cast<double>();
    return py::make_tuple(out, score + gain, groups, score);
}
} // namespace
PYBIND11_MODULE(_reveal_grid, m) { m.def("refine", &refine); }
