cmake_minimum_required(VERSION 3.18...4.4)
project(Minuit2SimpleExample LANGUAGES CXX CUDA)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Match the serial code's separate multiply/add rounding at boundary samples.
set_source_files_properties(src/mandelbrot_area.cu PROPERTIES
  COMPILE_OPTIONS "--fmad=false"
)

add_executable(mandelbrot_area_serial src/serial.cpp src/mandelbrot_area.cpp)
add_executable(mandelbrot_area_gpu src/gpu.cu src/mandelbrot_area.cu)

if(DEFINED SKBUILD)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)

  pybind11_add_module(mandelbrot
    src/bindings.cpp
    src/mandelbrot_area.cpp
    src/mandelbrot_area.cu
  )

  install(TARGETS mandelbrot LIBRARY DESTINATION .)
endif()
