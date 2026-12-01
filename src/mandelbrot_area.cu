// Based on Tim Mattson's code for
// https://github.com/tgmattso/OpenMP_intro_tutorial
#include "mandelbrot.hpp"
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

__global__ void count_inside(const int num_iters,
                             const double divergence_threshold_squared,
                             const int samples_per_axis,
                             const int total_samples, const double dx,
                             int *cells_inside) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_samples) {
    return;
  }

  const int ix = i / samples_per_axis;
  const int iy = i % samples_per_axis;
  const double x = -2 + (0.5 + ix) * dx;
  const double y = -1.5 + (0.5 + iy) * dx;

  if (iters_until_escape(num_iters, divergence_threshold_squared, x, y) ==
      num_iters) {
    atomicAdd(cells_inside, 1);
  }
}

} // namespace

double mandelbrot_area_gpu(const int num_iters,
                           const double divergence_threshold,
                           const int samples_per_axis) {
  if (samples_per_axis <= 0 ||
      samples_per_axis > std::numeric_limits<int>::max() / samples_per_axis) {
    throw std::invalid_argument(
        "samples_per_axis must be positive and its square must fit in an int");
  }

  const int total_samples = samples_per_axis * samples_per_axis;
  const double dx = 3.0 / samples_per_axis;
  const double divergence_threshold_squared =
      divergence_threshold * divergence_threshold;
  constexpr int threads_per_block = 256;
  const int num_blocks = (total_samples - 1) / threads_per_block + 1;

  int cells_inside = 0;
  int *device_cells_inside = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_cells_inside),
                        sizeof(int)),
             "cudaMalloc");

  try {
    check_cuda(cudaMemset(device_cells_inside, 0, sizeof(int)), "cudaMemset");

    // Each thread tests one sample; atomicAdd safely combines the counts.
    count_inside<<<num_blocks, threads_per_block>>>(
        num_iters, divergence_threshold_squared, samples_per_axis, total_samples,
        dx, device_cells_inside);
    check_cuda(cudaGetLastError(), "count_inside kernel launch");

    // This blocking copy also waits for the kernel to finish.
    check_cuda(cudaMemcpy(&cells_inside, device_cells_inside, sizeof(int),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy");
  } catch (...) {
    cudaFree(device_cells_inside);
    throw;
  }

  check_cuda(cudaFree(device_cells_inside), "cudaFree");
  return cells_inside * (dx * dx);
}
