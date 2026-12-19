// An early read can omit common terms. The fallback processes all paid
// term IDs in their original order. No unrequested suffix is stemmed.
#include "glide_fast.cpp"

namespace {
using Mask = Buf<unsigned char>;

struct Cascade {
  Fast reserve, pilot;
  std::vector<unsigned char> keep;
  std::vector<int> paid, filtered;

  Cascade(const I &len, const I &ix, const I &ids, const D &prior,
          const F &data, int mode, py::dict lexicon, py::function stem,
          const D &base, const D &early, const Mask &visible)
      : reserve(len, ix, ids, prior, data, W, lexicon, stem, base),
        pilot(len, ix, ids, prior, data, mode, lexicon, stem, early) {
    require(visible.ndim() == 1 && visible.size() == reserve.reader.keys);
    keep.assign(visible.data(), visible.data() + visible.size());
    for (auto v : keep)
      require(v <= 1);
    require(!pilot.start);
    paid.reserve(1024);
    filtered.reserve(256);
  }

  template <int Kind>
  py::tuple compute(const void *p, Py_ssize_t n, const double *gates) {
    constexpr int stops[] = {24, 48, 96, 192, 0};
    paid.clear();
    pilot.reader.begin();
    Py_ssize_t pos = 0;
    int checks = 0, last = 0;
    for (int j = 0; j <= 4; ++j) {
      if (j < 4 && !std::isfinite(gates[j]))
        continue;
      const int cap = j == 4 ? -1 : stops[j] - last;
      pos = reserve.scan<Kind>(p, n, pos, cap);
      auto &b = reserve.terms;
      require(paid.size() + b.size() < 10000000);
      paid.insert(paid.end(), b.begin(), b.end());
      if (pos == n) {
        reserve.reader.begin();
        reserve.reader.consume(paid.data(), int(paid.size()));
        auto ans = reserve.score<W>(4);
        return py::make_tuple(ans.first, ans.second, 4, pos,
                              pilot.reader.visits, checks,
                              reserve.reader.visits);
      }
      require(j < 4);
      filtered.clear();
      for (int k : b)
        if (keep[k])
          filtered.push_back(k);
      pilot.reader.consume(filtered.data(), int(filtered.size()));
      auto ans = pilot.cols == W   ? pilot.score<W>(j)
                 : pilot.cols == P ? pilot.score<P>(j)
                 : pilot.cols == C ? pilot.score<C>(j)
                                   : pilot.score<1>(j);
      ++checks;
      if (ans.second >= gates[j])
        return py::make_tuple(ans.first, ans.second, j, pos,
                              pilot.reader.visits, checks, 0LL);
      last = stops[j];
    }
    throw std::logic_error("Missing terminal signal");
  }

  py::tuple serve(const py::str &s, const D &gates) {
    require(gates.ndim() == 1 && gates.size() == 4);
    for (int h = 0; h < 4; ++h)
      require(gates.data()[h] >= 0.);
    auto *obj = s.ptr();
    auto n = PyUnicode_GET_LENGTH(obj);
    require(n < std::numeric_limits<int>::max());
    const void *p = PyUnicode_DATA(obj);
    switch (PyUnicode_KIND(obj)) {
    case PyUnicode_1BYTE_KIND:
      return compute<PyUnicode_1BYTE_KIND>(p, n, gates.data());
    case PyUnicode_2BYTE_KIND:
      return compute<PyUnicode_2BYTE_KIND>(p, n, gates.data());
    default:
      return compute<PyUnicode_4BYTE_KIND>(p, n, gates.data());
    }
  }
  long long source_bytes() const {
    return pilot.reader.bytes() + reserve.reader.bytes() + keep.size();
  }
};
} // namespace
PYBIND11_MODULE(_glint, m) {
  py::class_<Cascade>(m, "Cascade")
      .def(py::init<const I &, const I &, const I &, const D &, const F &, int,
                    py::dict, py::function, const D &, const D &,
                    const Mask &>())
      .def("serve", &Cascade::serve)
      .def("source_bytes", &Cascade::source_bytes);
}
