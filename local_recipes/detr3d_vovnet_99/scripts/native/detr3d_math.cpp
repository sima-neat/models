#include "detr3d_math.h"
#include "detr3d_cpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace detr3d {
void FloatTensor::validate(const std::string& name, bool require_finite) const {
  std::size_t elements = 1;
  if (shape.empty()) throw std::invalid_argument(name + ": scalar/empty shape is unsupported");
  for (auto dimension : shape) {
    if (dimension <= 0 || static_cast<std::uint64_t>(dimension) >
        std::numeric_limits<std::size_t>::max() / sizeof(float) / elements)
      throw std::invalid_argument(name + ": invalid or overflowing dimensions");
    elements *= static_cast<std::size_t>(dimension);
  }
  if (elements != values.size()) throw std::invalid_argument(name + ": element count mismatch");
  if (require_finite && !cpu::finite(values.data(), values.size()))
    throw std::invalid_argument(name + ": nonfinite values");
}

namespace math {
namespace {
constexpr int queries = 900, channels = 256, cameras = 6, levels = 4;
void require(const FloatTensor& t, const std::vector<std::int64_t>& shape, const char* name,
             bool finite = true) {
  t.validate(name, finite);
  if (t.shape != shape) throw std::invalid_argument(std::string(name) + ": unexpected shape");
}
float sigmoid(float x) {
  if (x >= 0) return 1.f / (1.f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.f + e);
}
float sanitize(float value) {
  if (std::isnan(value)) return 0.f;
  if (std::isinf(value)) return std::copysign(std::numeric_limits<float>::max(), value);
  return value;
}
} // namespace

Geometry project(const FloatTensor& references, const FloatTensor& matrices, const FloatTensor& hw) {
  require(references, {1, queries, 3}, "references");
  require(matrices, {1, cameras, 4, 4}, "lidar2img");
  require(hw, {2}, "image_hw");
  if (hw.values[0] <= 0 || hw.values[1] <= 0) throw std::invalid_argument("image_hw must be positive");
  Geometry result{{{cameras,1,queries,2}, std::vector<float>(cameras*queries*2)},
                  {{cameras,1,queries,1}, std::vector<float>(cameras*queries)},
                  {{1,queries,3}, std::vector<float>(queries*3)}};
  for (int q = 0; q < queries; ++q) {
    const float point[4]{references.values[q*3]*102.4f-51.2f,
                         references.values[q*3+1]*102.4f-51.2f,
                         references.values[q*3+2]*8.f-5.f, 1.f};
    for (int d = 0; d < 3; ++d) {
      const float r = std::clamp(references.values[q*3+d], 0.f, 1.f);
      result.logits.values[q*3+d] = std::log(std::max(r, 1e-5f) / std::max(1.f-r, 1e-5f));
    }
    for (int camera = 0; camera < cameras; ++camera) {
      float projected[3]{};
      for (int row = 0; row < 3; ++row)
        for (int d = 0; d < 4; ++d)
          projected[row] += matrices.values[camera*16+row*4+d] * point[d];
      const float depth = std::max(projected[2], 1e-5f);
      const float x = (projected[0] / depth / hw.values[1] - .5f) * 2.f;
      const float y = (projected[1] / depth / hw.values[0] - .5f) * 2.f;
      const auto index = camera*queries+q;
      result.grid.values[index*2] = x;
      result.grid.values[index*2+1] = y;
      result.mask.values[index] = projected[2] > 1e-5f && x > -1 && x < 1 && y > -1 && y < 1;
    }
  }
  result.grid.validate("projected grid");
  return result;
}

FloatTensor reduce(const std::array<const FloatTensor*, 4>& samples, const FloatTensor& weights,
                   const FloatTensor& mask, const simaai::kernels::HostServices& services) {
  require(weights, {1,queries,cameras*levels}, "weights");
  require(mask, {cameras,1,queries,1}, "mask");
  for (const auto* sample : samples) require(*sample, {cameras,1,queries,channels}, "sample", false);
  FloatTensor result{{1,queries,channels}, std::vector<float>(queries*channels)};
  const auto rows = [&](int begin,int end) {
  for (int camera = 0; camera < cameras; ++camera)
    for (int q = begin; q < end; ++q) {
      float w[levels];
      for (int l = 0; l < levels; ++l)
        w[l] = weights.values[(q*cameras+camera)*levels+l] * mask.values[camera*queries+q];
      int c = 0;
#if defined(__aarch64__)
      const auto clean = [](float32x4_t value) {
        const auto bits = vreinterpretq_u32_f32(value);
        const auto magnitude = vandq_u32(bits, vdupq_n_u32(0x7fffffffu));
        const auto infinity = vceqq_u32(magnitude, vdupq_n_u32(0x7f800000u));
        const auto nan = vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000u));
        const auto largest = vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x80000000u)),
                                       vdupq_n_u32(0x7f7fffffu));
        return vreinterpretq_f32_u32(vbslq_u32(nan, vdupq_n_u32(0),
                                              vbslq_u32(infinity, largest, bits)));
      };
      for (; c+4 <= channels; c += 4) {
        const auto offset = (camera*queries+q)*channels+c;
        auto sum = vmulq_n_f32(clean(vld1q_f32(samples[0]->values.data()+offset)), w[0]);
        for (int l = 1; l < levels; ++l)
          sum = vaddq_f32(sum, vmulq_n_f32(clean(vld1q_f32(samples[l]->values.data()+offset)), w[l]));
        auto* destination = result.values.data()+q*channels+c;
        vst1q_f32(destination, vaddq_f32(vld1q_f32(destination), sum));
      }
#endif
      for (; c < channels; ++c) {
        const auto offset = (camera*queries+q)*channels+c;
        float sum = sanitize(samples[0]->values[offset])*w[0];
        for (int l = 1; l < levels; ++l) sum += sanitize(samples[l]->values[offset])*w[l];
        result.values[q*channels+c] += sum;
      }
    }
  };
  if (services.parallel_for) {
    auto invoke = [&](std::size_t task) { rows(int(task*queries/4),int((task+1)*queries/4)); };
    const simaai::kernels::HostTaskSet tasks{4,2,[](void* context,std::size_t task) {
      (*static_cast<decltype(invoke)*>(context))(task);
      return simaai::kernels::HostTaskResult::Continue;
    },&invoke};
    if (const auto error=services.parallel_for(services.context,tasks))
      throw std::runtime_error(std::string("Attention reduction: ")+error->message);
  } else rows(0,queries);
  result.validate("aggregated features");
  return result;
}

FloatTensor refine(const FloatTensor& regression, const FloatTensor& logits) {
  require(regression, {1,queries,10}, "regression");
  require(logits, {1,queries,3}, "reference_logits");
  FloatTensor result{{1,queries,3}, std::vector<float>(queries*3)};
  constexpr int selected[]{0,1,4};
  for (int q = 0; q < queries; ++q)
    for (int d = 0; d < 3; ++d)
      result.values[q*3+d] = sigmoid(regression.values[q*10+selected[d]] + logits.values[q*3+d]);
  return result;
}

FloatTensor assemble(const FloatTensor& regression, const FloatTensor& references) {
  require(regression, {1,queries,10}, "regression");
  require(references, {1,queries,3}, "references");
  FloatTensor result = regression;
  for (int q = 0; q < queries; ++q) {
    result.values[q*10] = references.values[q*3]*102.4f-51.2f;
    result.values[q*10+1] = references.values[q*3+1]*102.4f-51.2f;
    result.values[q*10+4] = references.values[q*3+2]*8.f-5.f;
  }
  return result;
}

std::vector<Detection> decode(const FloatTensor& logits, const FloatTensor& boxes, const DecodeOptions& options) {
  require(logits, {1,queries,10}, "class_logits");
  require(boxes, {1,queries,10}, "box_predictions");
  if (options.top_k == 0 || options.top_k > logits.values.size() ||
      !std::isfinite(options.score_threshold) || options.score_threshold < 0 || options.score_threshold > 1)
    throw std::invalid_argument("Invalid detection top_k or score threshold");
  for (int d = 0; d < 3; ++d)
    if (!std::isfinite(options.post_center_range[d]) || !std::isfinite(options.post_center_range[d+3]) ||
        options.post_center_range[d] > options.post_center_range[d+3])
      throw std::invalid_argument("Invalid detection post_center_range");
  std::vector<float> scores(logits.values.size());
  std::transform(logits.values.begin(), logits.values.end(), scores.begin(), sigmoid);
  std::vector<int> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin()+options.top_k, order.end(), [&](int a, int b) {
    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
  });
  std::vector<Detection> result;
  for (std::size_t i = 0; i < options.top_k; ++i) {
    const int index = order[i], q = index/10;
    const float* b = boxes.values.data()+q*10;
    if ((options.score_threshold > 0 && scores[index] <= options.score_threshold) || b[0] < options.post_center_range[0] ||
        b[0] > options.post_center_range[3] || b[1] < options.post_center_range[1] ||
        b[1] > options.post_center_range[4] || b[4] < options.post_center_range[2] ||
        b[4] > options.post_center_range[5]) continue;
    Detection detection{{b[0],b[1],b[4],std::exp(b[2]),std::exp(b[3]),std::exp(b[5]),
                         std::atan2(b[6],b[7]),b[8],b[9]}, scores[index], index%10, q};
    if (!std::all_of(detection.box.begin(), detection.box.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("Nonfinite decoded box");
    if (options.bottom_center) detection.box[2] -= detection.box[5]*.5f;
    result.push_back(detection);
  }
  return result;
}
} // namespace math
} // namespace detr3d
