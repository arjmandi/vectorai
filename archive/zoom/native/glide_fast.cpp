// A fused request. Reuse the sealed sparse update and do not materialize
// a query's suffix, list of intervals or a Python object per matched term.
#include "glimpse.cpp"
#include <chrono>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

namespace {
using Tick = std::chrono::steady_clock;
using Vec = std::array<double, W>;
using Answer = std::tuple<int, double, int, Py_ssize_t, long long, int>;

struct Spelling {
  std::string word;
  int term = -1;
};

// One slot per hash bucket. A collision simply evicts the old spelling.
struct Fast {
  Reader reader;
  py::dict lexicon;
  py::function stem;
  std::vector<Spelling> memo;
  std::vector<int> terms;
  std::vector<double> design, weights;
  int cols, start;
  std::array<long long, 4> timing{};
  long long hits = 0, misses = 0;

  Fast(const I &len, const I &ix, const I &ids, const D &prior, const F &data,
       int mode, py::dict index, py::function stemmer, const D &coef)
      : reader(len, ix, ids, prior, data, mode, false),
        lexicon(std::move(index)), stem(std::move(stemmer)), memo(16384),
        cols(mode <= 3 ? 1 : mode), start(0) {
    require(int(lexicon.size()) == reader.keys);
    if (cols == 1) {
      require(coef.size() == 0);
    } else {
      require(coef.ndim() == 3 && coef.shape(0) == 5 && coef.shape(1) == 2);
      require(coef.shape(2) == cols || (cols == C && coef.shape(2) == C - 1));
      start = cols - int(coef.shape(2));
      weights.assign(coef.data(), coef.data() + coef.size());
      for (double t : weights)
        require(std::isfinite(t));
    }
    design.resize(cols * reader.n);
    terms.reserve(512);
  }

  void forget() {
    for (auto &s : memo)
      s.word.clear();
    hits = misses = 0;
  }
  void counters() {
    timing.fill(0);
    hits = misses = 0;
  }

  // The text of a word is compared in full. No cache hit relies on the hash.
  void take(const std::string &word, std::uint32_t code) {
    if (word.size() < 2)
      return;
    auto &entry = memo[code & (memo.size() - 1)];
    int k;
    if (word == entry.word) {
      k = entry.term;
      ++hits;
    } else {
      ++misses;
      py::object name = stem(py::str(word));
      PyObject *value = PyDict_GetItemWithError(lexicon.ptr(), name.ptr());
      if (!value && PyErr_Occurred())
        throw py::error_already_set();
      k = value ? py::cast<int>(py::handle(value)) : -1;
      require(!value || (k >= 0 && k < reader.keys));
      if (word.size() <= 64) {
        entry.word = word;
        entry.term = k;
      }
    }
    if (k >= 0) {
      require(terms.size() < 9999999);
      terms.push_back(k);
    }
  }

  // Word count uses Unicode whitespace. A single word may produce several
  // alphanumeric runs. All leading and trailing spaces belong to this cut.
  template <int Kind>
  Py_ssize_t scan(const void *p, Py_ssize_t len, Py_ssize_t i, int limit) {
    terms.clear();
    std::string word;
    std::uint32_t code = 0;
    int count = 0;
    while (i < len) {
      while (i < len && Py_UNICODE_ISSPACE(PyUnicode_READ(Kind, p, i)))
        ++i;
      if (i == len || count == limit)
        break;
      ++count;
      while (i < len) {
        auto c = PyUnicode_READ(Kind, p, i);
        if (Py_UNICODE_ISSPACE(c))
          break;
        if (c >= 'A' && c <= 'Z')
          c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
          word.push_back(char(c));
          code = code * 16777619u ^ std::uint32_t(c);
        } else if (!word.empty()) {
          take(word, code);
          word.clear();
          code = 0;
        }
        ++i;
      }
      if (!word.empty()) {
        take(word, code);
        word.clear();
        code = 0;
      }
    }
    return i;
  }

  template <int Width, int A = 0> std::pair<int, double> score(int level) {
    reader.finish(design.data());
    Vec mean{}, variance{}, w{};
    const int n = reader.n;
    for (int j = 0; j < n; ++j) {
      auto x = design.data() + Width * j;
      for (int i = A; i < Width; ++i)
        mean[i] += x[i];
    }
    for (int i = A; i < Width; ++i)
      mean[i] /= n;
    for (int j = 0; j < n; ++j) {
      auto x = design.data() + Width * j;
      for (int i = A; i < Width; ++i) {
        const double a = x[i] - mean[i];
        variance[i] += a * a;
      }
    }
    for (int i = A; i < Width; ++i) {
      variance[i] = std::max(1.e-6, std::sqrt(variance[i] / n));
      if constexpr (Width > 1) {
        const double *v = weights.data() + 2 * level * (Width - A);
        w[i] = v[i - A] + v[Width - A + i - A] / variance[i];
      }
    }

    int first = -1;
    double best = -INFINITY, next = -INFINITY;
    auto record = [&](double value, int j) {
      require(std::isfinite(value));
      if (value > best) {
        next = best;
        best = value;
        first = j;
      } else if (value > next)
        next = value;
    };

    // Interleave distinct chapters. Preserve the original feature order
    // inside each sum, including ties and the order of the top two scores.
    int j = 0;
    if constexpr (Width > 1) {
      for (; j + 4 <= n; j += 4) {
        const auto *x = design.data() + j * Width;
        double v[4] = {};
        for (int i = A; i < Width; ++i) {
          for (int h = 0; h < 4; ++h)
            v[h] += (x[i + h * Width] - mean[i]) * w[i];
        }
        for (int h = 0; h < 4; ++h)
          record(v[h], j + h);
      }
    }
    for (; j < n; ++j) {
      const auto *x = design.data() + j * Width;
      double v = 0.;
      if constexpr (Width == 1)
        v = x[0];
      else
        for (int i = A; i < Width; ++i)
          v += (x[i] - mean[i]) * w[i];
      record(v, j);
    }
    return {first + 1, (best - next) / (Width == 1 ? variance[0] : 1.)};
  }

  template <bool Profile> Answer serve(const py::str &s, const D &gates) {
    constexpr int stops[] = {24, 48, 96, 192, 0};
    require(gates.ndim() == 1 && gates.size() == 4);
    for (int j = 0; j < 4; ++j)
      require(gates.data()[j] >= 0.);
    PyObject *obj = s.ptr();
    const auto len = PyUnicode_GET_LENGTH(obj);
    require(len < std::numeric_limits<int>::max());
    const int kind = PyUnicode_KIND(obj);
    const void *p = PyUnicode_DATA(obj);
    Tick::time_point mark;
    if constexpr (Profile)
      mark = Tick::now();
    auto split = [&](int k) {
      if constexpr (Profile) {
        auto now = Tick::now();
        timing[k] +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - mark)
                .count();
        mark = now;
      }
    };
    reader.begin();
    split(0);
    Py_ssize_t pos = 0;
    int last = 0, checks = 0;
    for (int level = 0; level <= 4; ++level) {
      if (level != 4 && !std::isfinite(gates.data()[level]))
        continue;
      const int cap = level == 4 ? -1 : stops[level] - last;
      if (kind == PyUnicode_1BYTE_KIND)
        pos = scan<PyUnicode_1BYTE_KIND>(p, len, pos, cap);
      else if (kind == PyUnicode_2BYTE_KIND)
        pos = scan<PyUnicode_2BYTE_KIND>(p, len, pos, cap);
      else
        pos = scan<PyUnicode_4BYTE_KIND>(p, len, pos, cap);
      split(1);
      reader.consume(terms.data(), int(terms.size()));
      split(2);
      const int slot = pos == len ? 4 : level;
      std::pair<int, double> r;
      if (cols == 1)
        r = score<1>(slot);
      else if (cols == W)
        r = score<W>(slot);
      else if (cols == P)
        r = score<P>(slot);
      else if (start)
        r = score<C, 1>(slot);
      else
        r = score<C>(slot);
      split(3);
      if (slot != 4)
        ++checks;
      if (slot == 4 || r.second >= gates.data()[level])
        return {r.first, r.second, slot, pos, reader.visits, checks};
      last = stops[level];
    }
    throw std::logic_error("The final service stage must be terminal");
  }
  py::tuple costs() const {
    return py::make_tuple(timing[0], timing[1], timing[2], timing[3], hits,
                          misses);
  }
};
} // namespace

PYBIND11_MODULE(_glide_fast, m) {
  py::class_<Fast>(m, "Service")
      .def(py::init<const I &, const I &, const I &, const D &, const F &, int,
                    py::dict, py::function, const D &>())
      .def("forget", &Fast::forget)
      .def("counters", &Fast::counters)
      .def("costs", &Fast::costs)
      .def("serve", &Fast::serve<false>)
      .def("profile", &Fast::serve<true>);
}
