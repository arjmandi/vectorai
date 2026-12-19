#include "window_index.hpp"
#include "window_track.hpp"

PYBIND11_MODULE(_window_match, m) {
  using namespace win;
  m.def("scan", &scan);
  py::class_<Posts>(m, "Postings")
      .def(py::init<const Ints &>())
      .def("emit", &Posts::field)
      .def_property_readonly("position_bytes", &Posts::position_bytes)
      .def_property_readonly("vocabulary", &Posts::vocabulary);
  py::class_<Flow>(m, "Field")
      .def(py::init<int, const Ints &>())
      .def("minima", &Flow::minima)
      .def_readonly("paths", &Flow::paths)
      .def_readonly("n", &Flow::n)
      .def_readonly("active", &Flow::p)
      .def_property_readonly("bytes", &Flow::bytes)
      .def("score", &Flow::score)
      .def("valid", &valid)
      .def("nest",
           [](const Flow &f, bool trim) { return Track(f).solve(trim); });
  py::class_<Snapshot>(m, "Snapshot")
      .def(py::init<const Flow &, int>())
      .def("lookup", &Snapshot::lookup)
      .def_property_readonly("bytes", &Snapshot::bytes);
  py::class_<Wave>(m, "Wave")
      .def(py::init<const Flow &>())
      .def("lookup", &Wave::lookup)
      .def_property_readonly("bytes", &Wave::bytes);
  py::class_<Direct>(m, "Direct")
      .def(py::init<const Ints &, const Ints &, bool>())
      .def("lookup", &Direct::lookup)
      .def_property_readonly("bytes", &Direct::bytes);
}
