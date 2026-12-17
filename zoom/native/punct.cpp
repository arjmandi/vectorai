// An implicit phrase library. Scan word endings once, then decode only those
// endpoint pairs whose integer midpoint is in the requested book region.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Buf = py::array_t<T, py::array::c_style>;
using I = Buf<int32_t>;
using B = Buf<int8_t>;
using U = Buf<uint64_t>;
using L = Buf<int64_t>;

void check(bool valid) {
  if (!valid)
    throw std::invalid_argument("Invalid punctuation or region coordinates");
}

inline bool trailing(Py_UCS4 c) {
  switch (c) {
  case '"':
  case '\'':
  case ')':
  case ']':
  case '}':
  case 0x2019:
  case 0x201d:
  case 0xbb:
    return true;
  default:
    return false;
  }
}
inline int kind(Py_UCS4 c) {
  switch (c) {
  case '.':
  case '!':
  case '?':
  case 0x2026:
    return 3;
  case ':':
  case ';':
  case 0x2014:
  case 0x2013:
    return 2;
  case ',':
    return 1;
  default:
    return 0;
  }
}

B levels(const py::list &text, const I &ptr, const I &begin, const I &end) {
  check(ptr.ndim() == 1 && ptr.size() > 1 &&
        ptr.size() == py::ssize_t(text.size()) + 1);
  check(begin.ndim() == 1 && end.ndim() == 1 && begin.size() == end.size() &&
        begin.size() > 0 && begin.size() < INT32_MAX - 256);
  const int n = int(begin.size());
  check(ptr.data()[0] == 0 && ptr.data()[ptr.size() - 1] == n);
  B output(n + 1);
  int8_t *v = output.mutable_data();
  v[0] = 4;
  for (int j = 0; j < ptr.size() - 1; ++j) {
    int a = ptr.data()[j], b = ptr.data()[j + 1];
    check(0 <= a && a < b && b <= n);
    py::object item = text[j];
    PyObject *s = item.ptr();
    check(PyUnicode_Check(s));
    const auto len = PyUnicode_GET_LENGTH(s);
    const int k = PyUnicode_KIND(s);
    const void *p = PyUnicode_DATA(s);
    for (int i = a; i < b; ++i) {
      auto x = begin.data()[i], y = end.data()[i];
      check(0 <= x && x < y && y <= len);
      int r = y - 1;
      while (r > x && trailing(PyUnicode_READ(k, p, r)))
        --r;
      v[i + 1] = int8_t(kind(PyUnicode_READ(k, p, r)));
    }
    v[b] = 4;
  }
  return output;
}

// q=0 and q=n are actual positions. Code 3 means a sentence boundary
// or a passage break, which can be disambiguated using the shared offsets.
U pack(const B &level) {
  check(level.ndim() == 1 && level.size() > 1 &&
        level.size() < INT32_MAX - 128);
  U raw({int((level.size() + 63) / 64), 2});
  std::fill_n(raw.mutable_data(), raw.size(), uint64_t(0));
  for (int i = 0; i < level.size(); ++i) {
    int code = level.data()[i];
    check(code >= 0 && code <= 4);
    if (code == 4)
      code = 3;
    const auto flag = uint64_t(1) << (i & 63);
    auto slot = raw.mutable_data() + 2 * (i >> 6);
    if (code & 1)
      slot[0] |= flag;
    if (code & 2)
      slot[1] |= flag;
  }
  return raw;
}

int units(const U &raw) {
  check(raw.ndim() == 2 && raw.shape(1) == 2 && raw.shape(0) > 0 &&
        raw.shape(0) < (INT32_MAX - 256) / 64);
  return int(raw.shape(0));
}

inline uint64_t bits(const uint64_t *z, bool hard) {
  return hard ? (z[0] & z[1]) : (z[0] | z[1]);
}
inline int code_at(const uint64_t *z, int k) {
  auto p = z + 2 * (k >> 6);
  return int((p[0] >> (k & 63)) & 1) + 2 * int((p[1] >> (k & 63)) & 1);
}

I ranks(const U &raw) {
  int n = units(raw);
  I result({(n + 3) / 4, 2});
  int count[2] = {0, 0};
  for (int i = 0; i < n; ++i) {
    if (i % 4 == 0)
      std::copy_n(count, 2, result.mutable_data(i / 4, 0));
    for (int k = 0; k < 2; ++k)
      count[k] += __builtin_popcountll(bits(raw.data() + 2 * i, k));
  }
  return result;
}

void bounds(const I &ptr, int n) {
  check(ptr.ndim() == 1 && ptr.size() > 1 && ptr.size() <= n + 1 &&
        ptr.data()[0] == 0 && ptr.data()[ptr.size() - 1] == n);
  for (int j = 1; j < ptr.size(); ++j)
    check(ptr.data()[j - 1] < ptr.data()[j]);
}

B peek(const U &raw, const I &ptr, const I &idx) {
  const int size = units(raw);
  check(ptr.ndim() == 1 && ptr.size() > 1);
  const int n = ptr.data()[ptr.size() - 1];
  check(n > 0 && n / 64 + 1 == size && idx.ndim() == 1);
  bounds(ptr, n);
  B out(idx.size());
  for (py::ssize_t j = 0; j < idx.size(); ++j) {
    int i = idx.data()[j];
    check(i >= 0 && i <= n);
    int val = code_at(raw.data(), i);
    if (val == 3 && std::binary_search(ptr.data(), ptr.data() + ptr.size(), i))
      val = 4;
    out.mutable_data()[j] = int8_t(val);
  }
  return out;
}

I counts(const U &raw, const I &prefix, const I &idx, int n, bool hard) {
  int size = units(raw);
  check(n > 0 && n / 64 + 1 == size && prefix.ndim() == 2 &&
        prefix.shape(0) == (size + 3) / 4 && prefix.shape(1) == 2 &&
        idx.ndim() == 1);
  I out(idx.size());
  int which = hard ? 1 : 0;
  for (py::ssize_t j = 0; j < idx.size(); ++j) {
    int i = idx.data()[j];
    check(i >= 0 && i <= n);
    const int wide = i >> 8;
    int64_t number = prefix.data()[2 * wide + which];
    for (int a = wide * 4; a < (i >> 6); ++a)
      number += __builtin_popcountll(bits(raw.data() + 2 * a, hard));
    uint64_t mask = ~uint64_t(0) >> (63 - (i & 63));
    number +=
        __builtin_popcountll(bits(raw.data() + 2 * (i >> 6), hard) & mask);
    check(number >= 0 && number <= int64_t(i) + 1);
    out.mutable_data()[j] = int32_t(number);
  }
  return out;
}

struct Dense {
  const int8_t *v;
  template <class Fn> void any(int a, int b, Fn select) const {
    for (int x = a; x <= b; ++x)
      if (v[x])
        select(x);
  }
};
struct Planes {
  const uint64_t *z;
  template <class Fn> void any(int a, int b, Fn select) const {
    if (a > b)
      return;
    const int lower = a >> 6, upper = b >> 6;
    for (int j = lower; j <= upper; ++j) {
      uint64_t v = bits(z + 2 * j, false);
      if (j == lower)
        v &= ~uint64_t(0) << (a & 63);
      if (j == upper)
        v &= ~uint64_t(0) >> (63 - (b & 63));
      while (v) {
        select(64 * j + __builtin_ctzll(v));
        v &= v - 1;
      }
    }
  }
};

template <class Source>
py::tuple intervals(const Source &source, int n, const I &left, const I &right,
                    const I &parents, const I &ptr, const I &requests,
                    int limit) {
  check(n > 0 && n < INT32_MAX / 2 && limit > 0 && limit < INT32_MAX / 2);
  bounds(ptr, n);
  check(left.ndim() == 1 && right.ndim() == 1 && parents.ndim() == 1 &&
        requests.ndim() == 1);
  check(left.size() == right.size() && left.size() == parents.size() &&
        requests.size() < INT32_MAX);
  std::vector<int> pairs;
  L sizes(requests.size());
  for (int k = 0; k < requests.size(); ++k) {
    int c = requests.data()[k];
    check(c >= 0 && c < left.size());
    int l = left.data()[c], r = right.data()[c], p = parents.data()[c];
    check(p >= 0 && p < ptr.size() - 1);
    int a = ptr.data()[p], b = ptr.data()[p + 1];
    check(a <= l && l < r && r <= b && r - l <= limit);
    size_t before = pairs.size();
    bool fallback = true;
    auto put = [&](int i, int j) {
      pairs.push_back(i);
      pairs.push_back(j);
    };
    source.any(std::max(a, l - (limit - 1) / 2), r - 1, [&](int i) {
      int lo = std::max(i + 1, 2 * l + 1 - i);
      int hi = std::min({b, i + limit, 2 * r - i});
      source.any(lo, hi, [&](int j) {
        if (fallback && (i > l || (i == l && j >= r))) {
          if (i != l || j != r)
            put(l, r);
          fallback = false;
        }
        put(i, j);
      });
    });
    if (fallback)
      put(l, r);
    sizes.mutable_data()[k] = int64_t((pairs.size() - before) / 2);
  }
  check(pairs.size() / 2 <= size_t(INT32_MAX));
  I spans({int(pairs.size() / 2), 2});
  std::copy(pairs.begin(), pairs.end(), spans.mutable_data());
  L group(py::ssize_t(pairs.size() / 2));
  size_t used = 0;
  for (int k = 0; k < requests.size(); ++k) {
    auto m = sizes.data()[k];
    std::fill_n(group.mutable_data() + used, m, k);
    used += size_t(m);
  }
  return py::make_tuple(group, spans, sizes);
}

py::tuple dense(const B &v, const I &l, const I &r, const I &parents,
                const I &ptr, const I &req, int cap) {
  check(v.ndim() == 1 && v.size() > 1 && v.size() < INT32_MAX / 2);
  return intervals(Dense{v.data()}, int(v.size()) - 1, l, r, parents, ptr, req,
                   cap);
}
py::tuple packed(const U &z, const I &l, const I &r, const I &parents,
                 const I &ptr, const I &req, int cap) {
  int size = units(z);
  check(ptr.ndim() == 1 && ptr.size() > 1);
  int n = ptr.data()[ptr.size() - 1];
  check(n > 0 && n / 64 + 1 == size);
  return intervals(Planes{z.data()}, n, l, r, parents, ptr, req, cap);
}
} // namespace

PYBIND11_MODULE(_punct, m) {
  m.def("levels", &levels);
  m.def("pack", &pack);
  m.def("rank", &ranks);
  m.def("peek", &peek);
  m.def("counts", &counts);
  m.def("dense", &dense);
  m.def("packed", &packed);
}
