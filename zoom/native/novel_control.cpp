// Fit a nested set of complete paragraphs to an increasing sequence of budgets.
// A code records (question, paragraph, first visible level) in source order.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
template <class T> using buf = py::array_t<T, py::array::c_style | py::array::forcecast>;
using i32 = int32_t;

py::tuple place(buf<i32> ids, buf<double> priority, buf<i32> price,
                buf<i32> limits) {
    auto keys = ids.unchecked<2>();
    auto s = priority.unchecked<2>();
    auto cost = price.unchecked<1>();
    auto budget = limits.unchecked<2>();
    const auto n = keys.shape(0), k = keys.shape(1);
    const auto docs = cost.shape(0), levels = budget.shape(1);
    if (!n || !k || !docs || k > docs || !levels || levels > 7 ||
        n != s.shape(0) || k != s.shape(1) || n != budget.shape(0) ||
        uint64_t(n)*uint64_t(docs) >= (uint64_t(1)<<29))
        throw std::invalid_argument("Check sizes");
    i32 minimum=std::numeric_limits<i32>::max();
    for (i32 i=0; i<docs; ++i) {
        if (cost(i)<=0) throw std::invalid_argument("Empty paragraph");
        minimum=std::min(minimum,cost(i));
    }
    std::vector<uint32_t> codes;
    std::vector<i32> ranked(k), seen(docs,-1), present;
    std::vector<uint8_t> level(docs,0);
    py::array_t<i32> bill({n, levels});
    auto charged=bill.mutable_unchecked<2>();
    for (i32 q=0; q<n; ++q) {
        present.clear();
        for (i32 j=0; j<k; ++j) {
            i32 key=keys(q,j);
            if (key<0 || key>=docs || seen[key]==q || !std::isfinite(s(q,j)))
                throw std::invalid_argument("Invalid proposal");
            seen[key]=q;
        }
        std::iota(ranked.begin(),ranked.end(),0);
        std::sort(ranked.begin(), ranked.end(), [&](i32 u,i32 v) {
            if (s(q,u)!=s(q,v)) return s(q,u)>s(q,v);
            return keys(q,u)<keys(q,v);
        });
        i32 paid=0;
        for (i32 t=0; t<levels; ++t) {
            if (budget(q,t)<=0 || (t>0 && budget(q,t)<=budget(q,t-1)))
                throw std::invalid_argument("Invalid display width");
            for (i32 j:ranked) {
                i32 free=budget(q,t)-paid;
                if (free<minimum) break;
                i32 key=keys(q,j);
                if (level[key]==0 && cost(key)<=free) {
                    level[key]=uint8_t(t+1);
                    paid+=cost(key);
                    present.push_back(key);
                }
            }
            charged(q,t)=paid;
        }
        std::sort(present.begin(),present.end());
        for (i32 key:present) {
            codes.push_back((uint32_t(q*docs+key)<<3)|uint32_t(level[key]));
            level[key]=0;
        }
    }
    py::array_t<uint32_t> packed(codes.size());
    std::copy(codes.begin(),codes.end(),packed.mutable_data());
    return py::make_tuple(packed,bill);
}

PYBIND11_MODULE(_novel_control, m) {
    m.def("place", &place);
}
