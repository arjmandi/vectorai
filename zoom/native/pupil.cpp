// Endpoint expectations given capped count. Each occurrence contributes to
// exactly one sum of openings and one sum of closings.
#include "census.cpp"
namespace pupil {
using namespace census;
py::tuple moments(View<double> scores) {
    require(scores.ndim()==2 && scores.shape(1)==2 && scores.shape(0)>0 &&
            scores.shape(0)<100000000);
    const int n=static_cast<int>(scores.shape(0));
    Law base(scores.data(),n);
    Model m(base);
    py::array_t<double> z(4);
    py::array_t<double> result({n,4,2});
    double* out=result.mutable_data();
    for (int c=0;c<4;++c) z.mutable_data()[c]=m.z[c];
    for (int side=0;side<2;++side) {
        Four prefix=none;
        for(int p=0;p<n;++p) {
            const int i=side ? p : n-1-p;
            add(prefix,side ? m.L[i] : m.R[i]);
            Four v=none;
            join(v,side ? m.R[i] : m.L[i],prefix);
            for (int c=0;c<4;++c) {
                out[(4*i+c)*2+side]=m.z[c]==NIL ? 0. : probability(v[c]-m.z[c]);
            }
        }
    }
    return py::make_tuple(z,result);
}
}
PYBIND11_MODULE(_pupil,m) {m.def("moments",&pupil::moments);}
