// An independent direct bit-parallel comparator paid only for text it inspects.
// The book lives in a compact immutable vector shared across consecutive
// requests.
#include "window_events.hpp"
#include <memory>

namespace on_demand {
using win::Ints;
using win::invalid_argument;
using win::vector;
using Word = std::uint64_t;
struct Source {
  vector<int> text;
  int symbols;
  explicit Source(const Ints &words) : symbols(0) {
    win::checkseq(words);
    text.resize(words.size());
    for (int j = 0; j < (int)words.size(); ++j) {
      int c = words.data()[j];
      if (c < 0 || c >= 10000000)
        throw invalid_argument("Source IDs must be dense and nonnegative");
      text[j] = c;
      symbols = std::max(symbols, c + 1);
    }
  }
  std::size_t bytes() const { return text.capacity() * sizeof(int); }
};

struct Match {
  std::shared_ptr<const Source> book;
  int blocks;
  vector<Word> pattern;
  Match(const std::shared_ptr<Source> &source, const Ints &request)
      : book(source) {
    if (!book)
      throw invalid_argument("Provide a source");
    win::checkseq(request);
    blocks = ((int)request.size() + 63) / 64;
    if ((std::int64_t)blocks * book->symbols > 45000000)
      throw invalid_argument("Mask size limit");
    pattern.assign((std::size_t)blocks * book->symbols, 0);
    for (int j = 0; j < (int)request.size(); ++j) {
      int c = request.data()[j];
      if (c >= 0 && c < book->symbols)
        pattern[c * blocks + j / 64] |= Word(1) << (j % 64);
    }
  }
  std::size_t bytes() const { return pattern.capacity() * sizeof(Word); }
  Ints lookup(const Ints &ranges) const {
    win::check_queries(ranges, (int)book->text.size());
    int n = (int)ranges.shape(0);
    Ints result(n);
    auto *out = result.mutable_data();
    auto *text = book->text.data();
    auto *m = pattern.data();
    const int *s = ranges.data();
    vector<Word> state(blocks, 0);
    for (int i = 0; i < n; ++i) {
      int l = s[2 * i], r = s[2 * i + 1];
      if (blocks == 1) {
        Word v = 0;
        for (int j = l; j < r; ++j) {
          Word a = v | m[text[j]];
          v = a & ~(a - ((v << 1) | 1));
        }
        out[i] = __builtin_popcountll(v);
      } else if (!blocks) {
        out[i] = 0;
      } else {
        std::fill(state.begin(), state.end(), 0);
        for (int j = l; j < r; ++j) {
          const Word *mask = m + blocks * text[j];
          Word carry = 1, borrow = 0;
          for (int k = 0; k < blocks; ++k) {
            Word v = state[k], a = v | mask[k], b = (v << 1) | carry;
            Word delta = a - b - borrow;
            carry = v >> 63;
            borrow = (a < b) || ((a == b) && borrow);
            state[k] = a & ~delta;
          }
        }
        int count = 0;
        for (Word v : state)
          count += __builtin_popcountll(v);
        out[i] = count;
      }
    }
    return result;
  }
};
} // namespace on_demand

PYBIND11_MODULE(_window_direct, m) {
  using namespace on_demand;
  namespace py = pybind11;
  py::class_<Source, std::shared_ptr<Source>>(m, "Source")
      .def(py::init<const Ints &>())
      .def_property_readonly("bytes", &Source::bytes);
  py::class_<Match>(m, "Match")
      .def(py::init<const std::shared_ptr<Source> &, const Ints &>())
      .def_property_readonly("bytes", &Match::bytes)
      .def("lookup", &Match::lookup);
}
