#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "holly_path.hpp"

namespace py=pybind11;
using namespace holly;

PYBIND11_MODULE(_holly_path,m) {
    py::class_<Menu>(m,"Menu")
        .def(py::init<std::vector<List>,List,const Masks&,Masks>())
        .def("best",[](const Menu& a,const Scores& z) {
            for (auto &row:z) {
                demand(int(row.size())==a.m);
                for (Mass t:row) demand(t>=-ceiling && t<=ceiling);
            }
            auto top=a.maximize(z[0],z[1],z[2]);
            return py::make_tuple(top.winner,top.gap);
        })
        .def("search",[](const Menu& a,const Records& caps,const Records& lo,
                         const Records& hi,Mass d,bool cancel,py::function f) {
            auto out=a.search(caps,lo,hi,d,cancel,[&](int k) {return f(k).cast<Mass>();},true);
            return py::make_tuple(out.path,out.rounds,out.tests,out.early,out.unresolved,
                                  out.used,out.reused,out.purchased,out.route);
        });
}
