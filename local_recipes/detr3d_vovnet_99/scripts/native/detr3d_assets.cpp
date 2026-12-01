#include "detr3d/detr3d_pipeline.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace detr3d {
static_assert(std::endian::native == std::endian::little, "Deployment assets use little-endian FP32");

FloatTensor read_tensor(const std::filesystem::path& path, std::vector<std::int64_t> shape) {
  std::size_t elements = 1;
  if (shape.empty()) throw std::invalid_argument("Empty tensor shape: "+path.string());
  for (auto d : shape) {
    if (d <= 0 || static_cast<std::uint64_t>(d) > std::numeric_limits<std::size_t>::max()/sizeof(float)/elements)
      throw std::invalid_argument("Invalid tensor shape: "+path.string());
    elements *= static_cast<std::size_t>(d);
  }
  const auto bytes = elements*sizeof(float);
  if (std::filesystem::file_size(path) != bytes) throw std::runtime_error("Tensor byte count mismatch: "+path.string());
  FloatTensor result{std::move(shape), std::vector<float>(elements)};
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(result.values.data()), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("Cannot read tensor: "+path.string());
  result.validate(path.string());
  return result;
}

void write_tensor(const std::filesystem::path& path, const FloatTensor& tensor) {
  tensor.validate(path.string());
  std::ofstream output(path, std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(tensor.values.data()),
                    static_cast<std::streamsize>(tensor.values.size()*sizeof(float))))
    throw std::runtime_error("Cannot write tensor: "+path.string());
}

PipelineConfig load_pipeline_config(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot read deployment manifest: "+path.string());
  const auto manifest = nlohmann::json::parse(input);
  if (manifest.at("schema_version") != 1 || manifest.at("cameras") != 6 ||
      manifest.at("layers") != 6 || manifest.at("queries") != 900 || manifest.at("channels") != 256 ||
      manifest.at("layout") != "NHWC" || manifest.at("dtype") != "float32")
    throw std::invalid_argument("Unsupported DETR3D deployment contract");
  const auto base = std::filesystem::absolute(path).parent_path();
  PipelineConfig config;
  const auto& models = manifest.at("models");
  config.backbone = base/models.at("camera_backbone").at("package").get<std::string>();
  for (int i = 0; i < 6; ++i) {
    config.pre[i] = base/models.at("pre_"+std::to_string(i)).at("package").get<std::string>();
    config.post[i] = base/models.at("post_"+std::to_string(i)).at("package").get<std::string>();
  }
  const auto image_hw = manifest.at("image_hw").get<std::array<std::int64_t,2>>();
  config.image_height = image_hw[0]; config.image_width = image_hw[1];
  config.feature_hw = manifest.at("feature_hw").get<decltype(config.feature_hw)>();
  const auto tensor = [&](const auto& spec) {
    if (spec.at("dtype") != "float32") throw std::invalid_argument("Only FP32 deployment tensors are supported");
    return read_tensor(base/spec.at("file").template get<std::string>(),
                       spec.at("shape").template get<std::vector<std::int64_t>>());
  };
  config.initial_query = tensor(manifest.at("initial_state").at("query"));
  config.initial_references = tensor(manifest.at("initial_state").at("references"));
  if (manifest.contains("decode")) {
    const auto& decode = manifest.at("decode");
    config.decode.top_k = decode.value("top_k", config.decode.top_k);
    config.decode.score_threshold = decode.value("score_threshold", config.decode.score_threshold);
    config.decode.bottom_center = decode.value("bottom_center", config.decode.bottom_center);
    if (decode.contains("post_center_range"))
      config.decode.post_center_range = decode.at("post_center_range").get<decltype(config.decode.post_center_range)>();
  }
  return config;
}
} // namespace detr3d
