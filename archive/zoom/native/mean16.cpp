// Read a public fp16 word table in place. Accumulate in fp32 in original token order.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using I = py::array_t<int, py::array::c_style | py::array::forcecast>;

static inline float value(uint16_t bits) {
#if defined(__FLT16_MANT_DIG__) && __FLT16_MANT_DIG__ == 11
  _Float16 x;
  std::memcpy(&x, &bits, 2);
  return x;
#else
  // Portable fallback for machines without a native half type.
  unsigned exp = (bits >> 10) & 31u, frac = bits & 1023u;
  if (exp == 31u) return NAN;
  float x = exp == 0 ? std::ldexp(float(frac), -24)
                     : std::ldexp(float(1024u + frac), int(exp) - 25);
  return (bits >> 15) ? -x : x;
#endif
}

py::array_t<float> mean(const py::array &weight, const I &ptr, const I &ids, int width) {
  if (weight.ndim() != 2 || weight.shape(1) < width || width <= 0 ||
      !(weight.flags() & py::array::c_style) ||
      !weight.dtype().is(py::dtype::of<std::uint16_t>()) ||
      ids.ndim() != 1 || ptr.ndim() != 1 || !ptr.size() || ptr.data()[0] ||
      ptr.data()[ptr.size()-1] != ids.size()) throw std::invalid_argument("Check token matrix");
  int n = int(ptr.size()-1);
  py::array_t<float> out({n, width});
  auto table = static_cast<const std::uint16_t *>(weight.data());
  for (int i = 0; i < n; ++i) {
    auto x = out.mutable_data() + i * width;
    int a = ptr.data()[i], b = ptr.data()[i+1];
    if (b < a || b > ids.size()) throw std::invalid_argument("Bad offset");
    std::fill_n(x, width, 0.f);
    for (int t = a; t < b; ++t) {
      auto r = ids.data()[t];
      if (r < 0 || r >= weight.shape(0)) throw std::invalid_argument("Bad table row");
      const auto w = table + weight.shape(1)*r;
      for (int j = 0; j < width; ++j) x[j] += value(w[j]);
    }
    const float reciprocal = 1.f/std::max(1,b-a);
    for (int j = 0; j < width; ++j) x[j] *= reciprocal;
  }
  return out;
}
PYBIND11_MODULE(_mean16, m) { m.def("mean", &mean); }
