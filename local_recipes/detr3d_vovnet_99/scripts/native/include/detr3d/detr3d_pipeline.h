#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace detr3d {

// Dense, row-major FP32. The public application interface does not expose MLA storage.
struct FloatTensor {
  std::vector<std::int64_t> shape;
  std::vector<float> values;
  void validate(const std::string& name, bool require_finite = true) const;
};

struct StageTiming {
  std::string name;
  double milliseconds = 0;
};

struct DecodeOptions {
  std::size_t top_k = 300;
  float score_threshold = 0; // Zero disables score filtering, matching the original coder.
  std::array<float, 6> post_center_range{-61.2f, -61.2f, -10.f, 61.2f, 61.2f, 10.f};
  bool bottom_center = true;
};

struct PipelineConfig {
  std::filesystem::path backbone;
  std::array<std::filesystem::path, 6> pre;
  std::array<std::filesystem::path, 6> post;
  std::int64_t image_height = 256;
  std::int64_t image_width = 448;
  std::array<std::array<std::int64_t, 2>, 4> feature_hw{{{64,112}, {32,56}, {16,28}, {8,14}}};
  FloatTensor initial_query;       // [1,900,256]
  FloatTensor initial_references;  // [1,900,3]
  int timeout_ms = 30000;
  bool zero_copy_outputs = true; // Each producer loan is released before its next invocation.
  unsigned sampler_workers = 2;  // Shared Runtime host task service for sampling/reduction.
  DecodeOptions decode;
};

struct SceneInput {
  // Already resized/padded and normalized exactly as at export, camera order preserved.
  FloatTensor images;      // [6,H,W,3], NHWC
  FloatTensor lidar2img;   // [1,6,4,4], includes the image resize transform
  FloatTensor image_hw;    // [2], padded height and width used for grid normalization
};

struct Detection {
  // x,y,z,width,length,height,yaw,vx,vy; z is bottom center by default.
  std::array<float, 9> box;
  float score;
  int label;
  int query_index;
};

struct PipelineResult {
  FloatTensor class_logits;     // [1,900,10]
  FloatTensor box_predictions;  // [1,900,10], original normalized-box channel convention
  std::vector<Detection> detections;
  std::vector<StageTiming> timings;
  double wall_ms = 0; // Includes an observer, when supplied. Replay times without observers.
};

struct PartitionResult {
  std::vector<FloatTensor> outputs;
  std::vector<StageTiming> timings;
};

using TensorObserver = std::function<void(const std::string&, const FloatTensor&)>;

// One scene at a time. Runners, four checked sampler plans and output buffers persist.
// A failed inference closes runners and poisons this instance: construct another to retry.
// Input/output tensors own their memory; callers need no Neat loan or pool bookkeeping.
class Detr3DPipeline {
public:
  explicit Detr3DPipeline(PipelineConfig config);
  ~Detr3DPipeline();
  Detr3DPipeline(Detr3DPipeline&&) noexcept;
  Detr3DPipeline& operator=(Detr3DPipeline&&) noexcept;
  Detr3DPipeline(const Detr3DPipeline&) = delete;
  Detr3DPipeline& operator=(const Detr3DPipeline&) = delete;

  PipelineResult infer(const SceneInput& scene, const TensorObserver& observer = {});
  // Decoder-only execution for precision ablations or an externally supplied backbone.
  // Four FP32 logical feature tensors in [6,H_l,W_l,256] NHWC camera order.
  PipelineResult infer_from_features(const std::array<FloatTensor,4>& features,
                                    const FloatTensor& lidar2img, const FloatTensor& image_hw,
                                    const TensorObserver& observer = {});
  // Diagnostic replay using logical MPK interfaces (backbone inputs and outputs are NHWC).
  PartitionResult run_partition(const std::string& name, const std::vector<FloatTensor>& inputs);
  void close() noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Deployment assets use a small JSON manifest and little-endian FP32 binary tensors.
PipelineConfig load_pipeline_config(const std::filesystem::path& manifest);
FloatTensor read_tensor(const std::filesystem::path& file, std::vector<std::int64_t> shape);
void write_tensor(const std::filesystem::path& file, const FloatTensor& tensor);

} // namespace detr3d
