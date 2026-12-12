#pragma once

#include "detr3d/detr3d_pipeline.h"
#include <simaai/kernels/host_services.h>

namespace detr3d::math {
struct Geometry {
  FloatTensor grid;    // [6,1,900,2]
  FloatTensor mask;    // [6,1,900,1], 0 or 1
  FloatTensor logits;  // [1,900,3]
};
Geometry project(const FloatTensor& references, const FloatTensor& lidar2img, const FloatTensor& image_hw);
FloatTensor reduce(const std::array<const FloatTensor*, 4>& samples, const FloatTensor& weights,
                   const FloatTensor& mask, const simaai::kernels::HostServices& services = {});
FloatTensor refine(const FloatTensor& regression, const FloatTensor& logits);
FloatTensor assemble(const FloatTensor& regression, const FloatTensor& references);
std::vector<Detection> decode(const FloatTensor& logits, const FloatTensor& boxes, const DecodeOptions& options);
} // namespace detr3d::math
