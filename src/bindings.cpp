#include "mandelbrot.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(mandelbrot, m) {
  m.doc() = "Mandelbrot escape iterations and area estimation with CPU and CUDA";

  m.def("iters_until_escape", &iters_until_escape,
        py::arg("num_iters"), py::arg("divergence_threshold_squared"),
        py::arg("x"), py::arg("y"),
        "Return the escape iteration, or num_iters if the point does not escape.");

  m.def("area_serial", &mandelbrot_area_serial,
        py::arg("num_iters"), py::arg("divergence_threshold"),
        py::arg("samples_per_axis"),
        "Estimate the Mandelbrot set area using the serial CPU implementation.");

  m.def("area_gpu", &mandelbrot_area_gpu,
        py::arg("num_iters"), py::arg("divergence_threshold"),
        py::arg("samples_per_axis"),
        "Estimate the Mandelbrot set area using the CUDA implementation.");
}
