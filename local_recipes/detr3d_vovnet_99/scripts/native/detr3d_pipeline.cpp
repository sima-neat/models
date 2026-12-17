#include "detr3d/detr3d_pipeline.h"
#include "detr3d_math.h"
#include "detr3d_cpu.h"

#include <neat.h>
#include <simaai/kernels/ops/grid_sample_2d.h>
#include <simaai/runtime/host_tasks.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace detr3d {
namespace neat = simaai::neat;
namespace {
using Clock = std::chrono::steady_clock;
using Shape = std::vector<std::int64_t>;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

template<class F> auto timed(std::vector<StageTiming>& timings, const std::string& name, F&& fn) {
  const auto start = Clock::now();
  auto result = fn();
  timings.push_back({name, elapsed(start)});
  return result;
}

void require_shape(const FloatTensor& tensor, const Shape& shape, const std::string& name) {
  tensor.validate(name);
  if (tensor.shape != shape) throw std::invalid_argument(name+": unexpected shape");
}

std::size_t elements(const Shape& shape) {
  std::size_t count = 1;
  if (shape.empty()) throw std::invalid_argument("Empty tensor shape");
  for (auto dimension : shape) {
    if (dimension <= 0 || static_cast<std::uint64_t>(dimension) >
        std::numeric_limits<std::size_t>::max()/sizeof(float)/count)
      throw std::invalid_argument("Invalid tensor shape");
    count *= static_cast<std::size_t>(dimension);
  }
  return count;
}

void require_output(const neat::Tensor& tensor, const Shape& shape, const std::string& name) {
  if (tensor.dtype != neat::TensorDType::Float32 || tensor.shape != shape ||
      !tensor.is_dense() || tensor.has_tiled_storage() ||
      tensor.dense_bytes_tight() != elements(shape)*sizeof(float))
    throw std::runtime_error(name+": expected a logical, dense FP32 output with the configured shape");
}

void copy_output(const neat::Tensor& tensor, float* destination, std::size_t count,
                 const Shape& shape, const std::string& name, bool finite = true) {
  require_output(tensor, shape, name);
  if (count != elements(shape)) throw std::runtime_error(name+": output size mismatch");
  bool valid = true;
  if (tensor.is_contiguous()) {
    const auto mapping = tensor.map_read();
    if (!mapping.data || mapping.size_bytes < count*sizeof(float))
      throw std::runtime_error(name+": cannot map output bytes");
    if (finite) valid = cpu::copy_finite(destination, static_cast<const float*>(mapping.data), count);
    else std::memcpy(destination, mapping.data, count*sizeof(float));
  } else {
    if (!tensor.copy_dense_bytes_tight_to(reinterpret_cast<std::uint8_t*>(destination), count*sizeof(float)))
      throw std::runtime_error(name+": cannot copy output bytes");
    if (finite) valid = cpu::finite(destination, count);
  }
  if (!valid)
    throw std::runtime_error(name+": non-finite output");
}

FloatTensor from_neat(const neat::Tensor& tensor, const Shape& shape, const std::string& name,
                      bool finite = true) {
  require_output(tensor, shape, name);
  FloatTensor result{shape, std::vector<float>(elements(shape))};
  copy_output(tensor, result.values.data(), result.values.size(), shape, name, finite);
  // Finite validation was performed on the destination above.
  result.validate(name, false);
  return result;
}

neat::Tensor owned_cpu(const Shape& shape) {
  neat::Tensor result;
  result.dtype = neat::TensorDType::Float32;
  result.layout = neat::TensorLayout::HWC;
  result.shape = shape;
  result.storage = neat::make_cpu_owned_storage(elements(shape)*sizeof(float));
  result.device = result.storage->device;
  result.read_only = false;
  return result;
}

// The mapping must end before a runner consumes the tensor (DMA cache synchronization).
void write_input(neat::Tensor& tensor, const float* source, std::size_t count) {
  const auto bytes = count*sizeof(float);
  if (!tensor.is_contiguous() || tensor.read_only || tensor.byte_offset != 0 ||
      tensor.dense_bytes_tight() != bytes)
    throw std::runtime_error("Reusable input must be writable, contiguous FP32");
  auto mapping = tensor.map_write();
  if (!mapping.data || mapping.size_bytes < bytes) throw std::runtime_error("Cannot map reusable input");
  std::memcpy(mapping.data, source, bytes);
}

struct ModelStage {
  std::filesystem::path path;
  std::vector<Shape> inputs, outputs;
  std::unique_ptr<neat::Model> model;
  std::optional<neat::Model::Runner> runner;
  neat::TensorList input_buffers;
  bool zero_copy_outputs = true;

  void close() noexcept {
    if (runner) { try { runner->close(); } catch (...) {} runner.reset(); }
    model.reset();
    input_buffers.clear();
  }
  ~ModelStage() { close(); }

  void stage_input(std::size_t index, const float* source) {
    if (!input_buffers[index].storage) {
      // This read-only view is used only by the synchronous transfer to owned EV74 memory.
      // The model runner never borrows caller storage.
      neat::Tensor view;
      view.dtype = neat::TensorDType::Float32;
      view.layout = neat::TensorLayout::HWC;
      view.shape = inputs[index];
      view.storage = neat::make_cpu_external_storage(const_cast<float*>(source),
                                                     elements(inputs[index])*sizeof(float));
      view.device = view.storage->device;
      input_buffers[index] = view.cvu();
    } else {
      write_input(input_buffers[index], source, elements(inputs[index]));
    }
  }

  neat::TensorList execute(const std::string& name, int timeout, std::vector<StageTiming>& timings) {
    if (!runner) {
      const auto start = Clock::now();
      neat::Model::Options options;
      options.preprocess.kind = neat::InputKind::Tensor;
      options.preprocess.enable = neat::AutoFlag::Off;
      // Keep the compiler's FP32/BF16 adapters and buffer transforms on their proven backend.
      options.processcvu.pre_run_target = "EV74";
      options.processcvu.post_run_target = "EV74";
      model = std::make_unique<neat::Model>(path.string(), options);
      const auto check = [&](const auto& specs, const auto& expected, const char* direction) {
        if (specs.size() != expected.size()) throw std::runtime_error(name+": unexpected "+direction+" count");
        for (std::size_t i = 0; i < specs.size(); ++i)
          if (specs[i].shape != expected[i] || specs[i].dtypes != std::vector{neat::TensorDType::Float32})
            throw std::runtime_error(name+": unexpected "+direction+" specification at index "+std::to_string(i));
      };
      check(model->input_specs(), inputs, "input");
      check(model->output_specs(), outputs, "output");
      neat::RunOptions run_options;
      run_options.queue_depth = 1; // Synchronous calls retain at most one camera result.
      run_options.output_memory = zero_copy_outputs ? neat::OutputMemory::ZeroCopy : neat::OutputMemory::Owned;
      run_options.input_timeout_ms = timeout;
      neat::Model::RouteOptions route_options;
      route_options.async_queue_depth = 1;
      runner.emplace(model->build(input_buffers, route_options, run_options));
      timings.push_back({"setup/"+name, elapsed(start)});
    }
    auto result = timed(timings, name+"/execute", [&] { return runner->run(input_buffers, timeout); });
    if (result.size() != outputs.size()) throw std::runtime_error(name+": output count mismatch");
    for (std::size_t i = 0; i < result.size(); ++i)
      require_output(result[i], outputs[i], name+" output "+std::to_string(i));
    return result;
  }

  neat::TensorList run_camera(const float* source, int timeout, std::vector<StageTiming>& timings) {
    // infer() already validated the complete six-camera source, including finite values.
    timed(timings, "camera_backbone/input_copy", [&] {
      input_buffers.resize(1);
      stage_input(0, source);
      return 0;
    });
    return execute("camera_backbone", timeout, timings);
  }

  std::vector<FloatTensor> run(const std::string& name, std::span<const FloatTensor* const> values,
                               int timeout, std::vector<StageTiming>& timings) {
    if (values.size() != inputs.size()) throw std::invalid_argument(name+": input count mismatch");
    for (std::size_t i = 0; i < values.size(); ++i)
      require_shape(*values[i], inputs[i], name+" input "+std::to_string(i));
    timed(timings, name+"/input_copy", [&] {
      input_buffers.resize(values.size());
      for (std::size_t i = 0; i < values.size(); ++i) stage_input(i, values[i]->values.data());
      return 0;
    });
    auto result = execute(name, timeout, timings);
    return timed(timings, name+"/output_copy", [&] {
      std::vector<FloatTensor> copied;
      for (std::size_t i = 0; i < result.size(); ++i)
        copied.push_back(from_neat(result[i], outputs[i], name+" output "+std::to_string(i)));
      return copied;
    });
  }
};

namespace kernels = simaai::kernels;
namespace gs = kernels::ops::grid_sample_2d;
struct Sampler {
  std::optional<gs::Plan> plan;
  FloatTensor output;
  void close() noexcept { plan.reset(); output = {}; }
  ~Sampler() { close(); }

  const FloatTensor& sample(const neat::Tensor& features, const FloatTensor& grid, int level, int layer,
                           const kernels::HostServices& services, std::vector<StageTiming>& timings) {
    if (!plan) {
      const auto start = Clock::now();
      const std::array inputs{
        kernels::TensorSpec{kernels::Shape(std::span<const std::int64_t>(features.shape)), kernels::DType::Float32, kernels::Contiguous{}},
        kernels::TensorSpec{kernels::Shape{6,1,900,2}, kernels::DType::Float32, kernels::Contiguous{}}};
      const std::array outputs{kernels::TensorSpec{kernels::Shape{6,1,900,256}, kernels::DType::Float32, kernels::Contiguous{}}};
      auto checked = gs::check_inference(gs::Request{inputs,outputs,{gs::Padding::Zeros,false}});
      if (const auto* error = std::get_if<kernels::Error>(&checked))
        throw std::runtime_error(std::string("GridSample2D prepare: ")+error->message);
      plan.emplace(std::get<gs::Plan>(std::move(checked)));
      output = {{6,1,900,256},std::vector<float>(6*900*256)};
      timings.push_back({"setup/sampler_"+std::to_string(level), elapsed(start)});
    }
    const std::string name = "layer_"+std::to_string(layer)+"/sample_"+std::to_string(level);
    timed(timings, name+"/execute", [&] {
      if (!features.is_contiguous() || features.dtype != neat::TensorDType::Float32 ||
          features.shape != Shape(plan->inputs()[0].shape.dimensions().begin(),plan->inputs()[0].shape.dimensions().end()))
        throw std::runtime_error(name+": incompatible feature storage");
      require_shape(grid,{6,1,900,2},"sampling grid");
      const auto mapping = features.map_read();
      const std::array inputs{
        kernels::ConstHostBuffer{static_cast<const std::byte*>(mapping.data),mapping.size_bytes},
        kernels::ConstHostBuffer{reinterpret_cast<const std::byte*>(grid.values.data()),grid.values.size()*sizeof(float)}};
      const std::array outputs{kernels::HostBuffer{reinterpret_cast<std::byte*>(output.values.data()),output.values.size()*sizeof(float)}};
      if (const auto error = gs::execute(*plan,inputs,outputs,services))
        throw std::runtime_error(name+": "+error->message);
      return 0;
    });
    return output;
  }
};
} // namespace

struct Detr3DPipeline::Impl {
  PipelineConfig config;
  std::map<std::string, std::unique_ptr<ModelStage>> models;
  std::array<Sampler, 4> samplers;
  std::array<neat::Tensor, 4> feature_tensors;
  simaai::runtime::HostTaskService host_tasks;
  bool closed = false;

  explicit Impl(PipelineConfig value) : config(std::move(value)), host_tasks(config.sampler_workers) {
    require_shape(config.initial_query, {1,900,256}, "initial query");
    require_shape(config.initial_references, {1,900,3}, "initial references");
    if (config.image_height <= 0 || config.image_width <= 0 || config.timeout_ms <= 0)
      throw std::invalid_argument("Image dimensions and timeout must be positive");
    if (std::any_of(config.initial_references.values.begin(), config.initial_references.values.end(),
                    [](float v) { return v < 0 || v > 1; }))
      throw std::invalid_argument("Initial references must be normalized to [0,1]");
    const auto add = [&](const std::string& name, const std::filesystem::path& path,
                         std::vector<Shape> inputs, std::vector<Shape> outputs) {
      if (!std::filesystem::is_regular_file(path)) throw std::invalid_argument("Missing MPK: "+path.string());
      auto stage = std::make_unique<ModelStage>();
      stage->path = path; stage->inputs = std::move(inputs); stage->outputs = std::move(outputs);
      stage->zero_copy_outputs = config.zero_copy_outputs;
      models.emplace(name, std::move(stage));
    };
    std::vector<Shape> feature_shapes;
    for (const auto& hw : config.feature_hw) {
      if (hw[0] <= 0 || hw[1] <= 0) throw std::invalid_argument("Invalid feature dimensions");
      feature_shapes.push_back({1,hw[0],hw[1],256});
    }
    add("camera_backbone", config.backbone, {{1,config.image_height,config.image_width,3}}, feature_shapes);
    for (int i = 0; i < 6; ++i) {
      add("pre_"+std::to_string(i), config.pre[i], {{1,900,256}}, {{1,900,256},{1,900,24}});
      std::vector<Shape> outputs{{1,900,256},{1,900,10}};
      if (i == 5) outputs.push_back({1,900,10});
      add("post_"+std::to_string(i), config.post[i], {{1,900,256},{1,900,256},{1,900,3}}, outputs);
    }
  }

  void close() noexcept {
    closed = true;
    for (auto& sampler : samplers) sampler.close();
    for (auto& [name, model] : models) model->close();
    feature_tensors = {};
  }
  ~Impl() { close(); }

  std::vector<FloatTensor> model(const std::string& name, std::span<const FloatTensor* const> inputs,
                                 std::vector<StageTiming>& timings) {
    if (closed) throw std::runtime_error("Detr3DPipeline is closed; construct another instance");
    const auto found = models.find(name);
    if (found == models.end()) throw std::invalid_argument("Unknown partition: "+name);
    try { return found->second->run(name, inputs, config.timeout_ms, timings); }
    catch (const std::exception& error) { throw std::runtime_error(name+": "+error.what()); }
  }

  PipelineResult infer(const SceneInput& scene, const TensorObserver& observer,
                       const std::array<FloatTensor,4>* provided_features = nullptr) {
    const auto start = Clock::now();
    if (closed) throw std::runtime_error("Detr3DPipeline is closed; construct another instance");
    if (!provided_features)
      require_shape(scene.images, {6,config.image_height,config.image_width,3}, "scene images");
    require_shape(scene.lidar2img, {1,6,4,4}, "scene lidar2img");
    require_shape(scene.image_hw, {2}, "scene image_hw");
    // These MPKs accept a fixed padded image size. Matrices must describe that same image.
    if (scene.image_hw.values != std::vector<float>{static_cast<float>(config.image_height),
                                                   static_cast<float>(config.image_width)})
      throw std::invalid_argument("image_hw differs from the deployed padded image dimensions");
    PipelineResult result;
    auto& timings = result.timings;
    const auto observe = [&](const std::string& name, const FloatTensor& tensor) {
      if (observer) observer(name, tensor);
    };
    timed(timings, "feature_cache/allocate", [&] {
      // Allocate once per pipeline. Every element is overwritten before any sampler runs.
      for (int l = 0; l < 4; ++l)
        if (!feature_tensors[l].storage)
          feature_tensors[l] = owned_cpu({6,config.feature_hw[l][0],config.feature_hw[l][1],256});
      return 0;
    });
    if (provided_features) {
      for (int l = 0; l < 4; ++l)
        require_shape((*provided_features)[l], feature_tensors[l].shape,
                      "provided features/"+std::to_string(l));
      timed(timings, "feature_cache/input_copy", [&] {
        for (int l = 0; l < 4; ++l)
          write_input(feature_tensors[l], (*provided_features)[l].values.data(), (*provided_features)[l].values.size());
        return 0;
      });
    } else {
    const std::size_t camera_elements = scene.images.values.size()/6;
    auto& backbone = *models.at("camera_backbone");
    for (int camera = 0; camera < 6; ++camera) {
      auto outputs = backbone.run_camera(scene.images.values.data()+camera*camera_elements, config.timeout_ms, timings);
      timed(timings, "camera_backbone/output_copy", [&] {
        for (int l = 0; l < 4; ++l) {
          const auto count = elements(backbone.outputs[l]);
          auto destination = feature_tensors[l].map_write();
          if (!destination.data || destination.size_bytes < 6*count*sizeof(float))
            throw std::runtime_error("Cannot map feature buffer");
          // The mapping ends before the sampler consumes the buffer. This handles both
          // tight and strided logical MPK outputs without an intermediate byte vector.
          copy_output(outputs[l], static_cast<float*>(destination.data)+camera*count,
                      count, backbone.outputs[l], "camera_backbone output "+std::to_string(l));
        }
        return 0;
      });
    }
    }
    if (observer) timed(timings, "feature_cache/observe", [&] {
      // The public observer still receives an owning FloatTensor. Production inference
      // without an observer never materializes this diagnostic copy.
      for (int l = 0; l < 4; ++l)
        observe("features/"+std::to_string(l), from_neat(feature_tensors[l], feature_tensors[l].shape,
                                                     "features/"+std::to_string(l), false));
      return 0;
    });
    FloatTensor query = config.initial_query, references = config.initial_references, regression;
    for (int layer = 0; layer < 6; ++layer) {
      const auto index = std::to_string(layer);
      const auto pre_name = "pre_"+index, post_name = "post_"+index;
      const std::array<const FloatTensor*,1> pre_inputs{&query};
      auto pre = model(pre_name, pre_inputs, timings);
      observe(pre_name+"/state", pre[0]); observe(pre_name+"/weights", pre[1]);
      auto geometry = timed(timings, "layer_"+index+"/geometry", [&] {
        return math::project(references, scene.lidar2img, scene.image_hw);
      });
      observe("layer_"+index+"/grid", geometry.grid);
      observe("layer_"+index+"/mask", geometry.mask);
      observe("layer_"+index+"/reference_logits", geometry.logits);
      std::array<const FloatTensor*,4> sampled;
      const auto services = host_tasks.services();
      for (int l = 0; l < 4; ++l)
        sampled[l] = &samplers[l].sample(feature_tensors[l], geometry.grid, l, layer, services, timings);
      auto aggregate = timed(timings, "layer_"+index+"/reduce", [&] {
        return math::reduce(sampled, pre[1], geometry.mask, services);
      });
      observe("layer_"+index+"/aggregated", aggregate);
      const std::array<const FloatTensor*,3> post_inputs{&pre[0], &aggregate, &geometry.logits};
      auto post = model(post_name, post_inputs, timings);
      observe(post_name+"/query", post[0]); observe(post_name+"/regression", post[1]);
      if (layer == 5) observe(post_name+"/class_logits", post[2]);
      query = std::move(post[0]); regression = std::move(post[1]);
      references = timed(timings, "layer_"+index+"/refine", [&] {
        return math::refine(regression, geometry.logits);
      });
      observe("layer_"+index+"/references", references);
      if (layer == 5) result.class_logits = std::move(post[2]);
    }
    result.box_predictions = timed(timings, "assemble_boxes", [&] { return math::assemble(regression, references); });
    result.detections = timed(timings, "decode", [&] {
      return math::decode(result.class_logits, result.box_predictions, config.decode);
    });
    observe("class_logits", result.class_logits); observe("box_predictions", result.box_predictions);
    result.wall_ms = elapsed(start);
    return result;
  }
};

Detr3DPipeline::Detr3DPipeline(PipelineConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
Detr3DPipeline::~Detr3DPipeline() = default;
Detr3DPipeline::Detr3DPipeline(Detr3DPipeline&&) noexcept = default;
Detr3DPipeline& Detr3DPipeline::operator=(Detr3DPipeline&&) noexcept = default;
void Detr3DPipeline::close() noexcept { if (impl_) impl_->close(); }
PipelineResult Detr3DPipeline::infer(const SceneInput& scene, const TensorObserver& observer) {
  if (!impl_) throw std::runtime_error("Moved-from Detr3DPipeline");
  try { return impl_->infer(scene, observer); } catch (...) { impl_->close(); throw; }
}
PipelineResult Detr3DPipeline::infer_from_features(const std::array<FloatTensor,4>& features,
    const FloatTensor& lidar2img, const FloatTensor& image_hw, const TensorObserver& observer) {
  if (!impl_) throw std::runtime_error("Moved-from Detr3DPipeline");
  try { return impl_->infer(SceneInput{{},lidar2img,image_hw}, observer, &features); }
  catch (...) { impl_->close(); throw; }
}
PartitionResult Detr3DPipeline::run_partition(const std::string& name, const std::vector<FloatTensor>& inputs) {
  if (!impl_) throw std::runtime_error("Moved-from Detr3DPipeline");
  try {
    PartitionResult result;
    std::vector<const FloatTensor*> views;
    for (const auto& input : inputs) views.push_back(&input);
    result.outputs = impl_->model(name, views, result.timings);
    return result;
  } catch (...) { impl_->close(); throw; }
}
} // namespace detr3d
