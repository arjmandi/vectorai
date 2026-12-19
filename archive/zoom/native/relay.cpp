// Distinct names and canonical intervals for the saturated count law.
// All naming and membership calculations refer to inclusive intervals here.
#include "relay_names.hpp"

namespace relay {
enum class Route { all, index, screen, hybrid };

Route check_route(const std::string &route) {
    if (route == "all")
        return Route::all;
    if (route == "index")
        return Route::index;
    if (route == "screen")
        return Route::screen;
    if (route == "hybrid")
        return Route::hybrid;
    throw std::invalid_argument("Check name search route");
}

struct Search {
    const Model &model;
    const Vocabulary &v;
    const Route route;
    Sweep sweep;
    double cutoff;
    bool fixed;
    Four weight = origin;
    std::vector<Candidate> keep;
    std::vector<Group> groups;
    std::unordered_set<Key, Hash, Equal> seen;
    size_t inspected = 0, passed = 0, repeat = 0, steps = 0, distinct = 0, evaluated = 0, scans = 0,
           avoided = 0;

    Search(const Model &p, const Vocabulary &vocab, double floor, Route method, const Four *prior)
        : model(p), v(vocab), route(method), sweep(p, vocab), fixed(prior != nullptr),
          seen(0, Hash{}, Equal{vocab.atom}) {
        double lower = model.bound;
        if (fixed) {
            double total = 0.;
            for (int c = 0; c < 4; ++c) {
                const double u = (*prior)[c];
                require(0 <= u && u <= 1 && (model.z[c] != NIL || u == 0));
                total += u;
                weight[c] = u == 0 ? NIL : std::log(u);
                lower = std::max(lower, c == 0 ? weight[0] : weight[c] + model.lower[c]);
            }
            require(std::abs(total - 1.) < 1e-12);
        } else
            weight.fill(0.);
        cutoff = floor > 0 ? std::min(std::log(floor), lower) - 1e-8 : NIL;
    }

    // Without a forecast, use the largest of the four conditional probabilities.
    // With a forecast, the only relevant probability is the selected mixture.
    double value(const Four &hit) const {
        double best = NIL;
        for (int c = 1; c < 4; ++c)
            if (model.z[c] != NIL) {
                const double x = hit[c] - model.z[c];
                best = fixed ? plus(best, x + weight[c]) : std::max(best, x);
            }
        return best;
    }
    void save(const Row &r, const std::vector<Group> &g, bool blank) {
        ++distinct;
        if (g.size() > 1) {
            ++repeat;
            steps += g.back().hi + 1;
            if (!blank && cutoff != NIL) {
                Four upper = none;
                for (const auto &item : g) {
                    const auto &left = sweep.L[sweep.index[item.last]];
                    const auto &right = sweep.R[sweep.index[item.lo]];
                    join(upper, left, right);
                }
                if (value(upper) < cutoff - 1e-8) {
                    ++avoided;
                    return;
                }
            }
        }
        ++evaluated;
        const bool direct =
            blank || (g.size() > 1 && (route == Route::screen ||
                                       (route == Route::hybrid && scans < 12 * size_t(model.n))));
        if (direct)
            scans += g.size() == 1 ? 0 : g.back().hi + 1;
        Four hit = direct ? model.first(g, blank) : sweep.first(g);
        if (value(hit) < cutoff)
            return;
        hit[0] = 0.;
        for (int c = 1; c < 4; ++c) {
            if (model.z[c] != NIL)
                hit[c] -= model.z[c];
            else
                require(hit[c] == NIL);
            hit[c] = probability(hit[c]);
        }
        keep.push_back({r.a, r.b, hit});
    }
    void emit(int i, int j) {
        ++passed;
        auto name = v.name(i, j);
        if (!seen.insert(name).second)
            return;
        auto row = v.occurrences(name, groups);
        save(row, groups, false);
    }

    void run() {
        if (v.empty.groups)
            save(v.empty, v.blank, true);
        const int m = int(sweep.L.size());
        if (route == Route::all) {
            inspected = passed = size_t(m) * (m + 1) / 2;
            each_name(v, [&](const Row &row, const std::vector<Group> &g) { save(row, g, false); });
            stable_pass(keep, model.n, [](const Candidate &c) { return c.b; });
            stable_pass(keep, model.n, [](const Candidate &c) { return c.a; });
            return;
        }
        // Per suffix class, report large products in the same Cartesian tree
        // as CENSUS. Incorporate the forecast before the range query if known.
        for (int b = 0; b < 4; ++b) {
            std::vector<int> spine, visit, left(m, -1), right(m, -1);
            for (int i = m - 1; i >= 0; --i) {
                int popped = -1;
                while (!spine.empty() && sweep.R[spine.back()][b] <= sweep.R[i][b]) {
                    popped = spine.back();
                    spine.pop_back();
                }
                right[i] = popped;
                if (!spine.empty())
                    left[spine.back()] = i;
                spine.push_back(i);
                double mult = NIL;
                for (int a = 0; a < 4; ++a) {
                    const int c = category(a, b);
                    if (model.z[c] != NIL)
                        mult = plus(mult, sweep.L[i][a] + weight[c] - model.z[c]);
                }
                if (mult == NIL && cutoff != NIL)
                    continue;
                const auto &where = v.where[v.atom[v.ptr[v.start[i].last]]];
                const double need =
                    cutoff == NIL ? NIL : cutoff - std::log(4. * where.size()) - mult - 1e-8;
                visit.push_back(spine.front());
                while (!visit.empty()) {
                    int j = visit.back();
                    visit.pop_back();
                    ++inspected;
                    if (sweep.R[j][b] == NIL || sweep.R[j][b] < need)
                        continue;
                    emit(i, j);
                    if (left[j] >= 0)
                        visit.push_back(left[j]);
                    if (right[j] >= 0)
                        visit.push_back(right[j]);
                }
            }
        }
        std::sort(keep.begin(), keep.end(), [](const Candidate &a, const Candidate &b) {
            return std::pair<int, int>(a.a, a.b) < std::pair<int, int>(b.a, b.b);
        });
    }
};

py::dict table(View<double> scores, View<Id> ptr, View<Id> atoms, double floor,
               const std::string &route, py::object forecast) {
    require(scores.ndim() == 2 && scores.shape(0) > 0 && scores.shape(0) <= 1000000 &&
            scores.shape(1) == 2 && ptr.ndim() == 1 && ptr.size() == scores.shape(0) + 1 &&
            atoms.ndim() == 1 && atoms.size() <= 10000000 && floor >= 0 && floor <= 1);
    const int n = int(scores.shape(0));
    require(*ptr.data() == 0 && ptr.data()[n] == atoms.size());
    for (int i = 0; i < n; ++i)
        require(ptr.data()[i] <= ptr.data()[i + 1]);
    Law base(scores.data(), n);
    Vocabulary v(base, ptr.data(), atoms.data(), int(atoms.size()));
    Model law(base);
    View<double> z(4);
    std::copy(law.z.begin(), law.z.end(), z.mutable_data());
    Four prior = none;
    const bool fixed = !forecast.is_none();
    if (fixed) {
        const auto weights = forecast(z).cast<View<double>>();
        require(weights.ndim() == 1 && weights.size() == 4);
        std::copy_n(weights.data(), 4, prior.begin());
    }
    Search search(law, v, floor, check_route(route), fixed ? &prior : nullptr);
    {
        py::gil_scoped_release release;
        search.run();
    }
    if (search.keep.size() > size_t(std::numeric_limits<int>::max()))
        throw std::length_error("Too many names");
    int count = int(search.keep.size());
    View<Id> spans({count, 2});
    View<double> cond({count, 4});
    for (int i = 0; i < count; ++i) {
        const Candidate &row = search.keep[i];
        spans.mutable_data()[size_t(i) * 2] = row.a;
        spans.mutable_data()[size_t(i) * 2 + 1] = row.b + 1;
        std::copy(row.conditional.begin(), row.conditional.end(),
                  cond.mutable_data() + size_t(i) * 4);
    }
    const size_t m = v.start.size();
    py::dict out;
    out["spans"] = spans;
    out["conditional"] = cond;
    out["logz"] = z;
    out["bound"] = std::exp(law.bound);
    out["cutoff"] = std::exp(search.cutoff);
    out["possible"] = m * (m + 1) / 2;
    out["inspected"] = search.inspected;
    out["passed"] = search.passed;
    out["distinct"] = search.distinct;
    out["repeat"] = search.repeat;
    out["steps"] = search.steps;
    out["scans"] = search.scans;
    out["evaluated"] = search.evaluated;
    out["avoided"] = search.avoided;
    const auto &work = search.sweep.ranges;
    out["cells"] = work.cells;
    out["pieces"] = work.pieces;
    out["direct"] = work.direct;
    out["lookups"] = work.lookups;
    out["groups"] = work.groups;
    return out;
}
} // namespace relay
PYBIND11_MODULE(_relay, m) {
    m.def("table", &relay::table);
}
