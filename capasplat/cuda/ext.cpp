// Python bindings. The unmodified 3DGS rasterizer forward (MonoGS version) is compiled into this module, so the
// kernels read buffers whose layout this module itself produced.
#include <torch/extension.h>
#include "rasterize_points.h"

using T = const torch::Tensor&;

std::vector<torch::Tensor> removal_loss(T, T, T, int, int, int, int, T, T, T, T, double, T, double);
std::vector<torch::Tensor> value_error(T, T, T, int, int, int, int, T, T, T, T, double, T, double);
std::vector<torch::Tensor> view_stats(T, T, T, int, int, int, int, T);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("removal_loss", &removal_loss);
  m.def("value_error", &value_error);
  m.def("view_stats", &view_stats);
}
