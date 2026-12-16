// Packed depth-four threshold model. Each numeric split uses two successive children.
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
namespace py = pybind11;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Matrix = py::array_t<float, py::array::c_style | py::array::forcecast>;

static Vec predict(Matrix inputs, Vec table) {
    if (inputs.ndim()!=2 || table.ndim()!=3 || table.shape(0)<1 || table.shape(0)>48 ||
        table.shape(1)!=31 || table.shape(2)!=2)
        throw std::invalid_argument("Wrong tree or feature matrix dimensions");
    auto x = inputs.unchecked<2>();
    auto t = table.unchecked<3>();
    Vec result(inputs.shape(0));
    auto out=result.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i=0;i<x.shape(0);++i) {
            double acc=0;
            for (py::ssize_t b=0;b<t.shape(0);++b) {
                int location=0;
                for (;;) {
                    double index=t(b,location,0), value=t(b,location,1);
                    if (index==-1) {acc+=value;break;}
                    if (location>=15 || !(0<=index && index<x.shape(1)) || std::floor(index)!=index)
                        throw std::invalid_argument("Invalid tree address");
                    float obs=x(i,static_cast<py::ssize_t>(index));
                    if (!std::isfinite(obs)) throw std::invalid_argument("Expected a visible observation");
                    location=2*location+(obs<=value?1:2);
                }
            }
            out(i)=acc;
        }
    }
    return result;
}

PYBIND11_MODULE(_snell,m) {
    m.def("predict",&predict);
}
