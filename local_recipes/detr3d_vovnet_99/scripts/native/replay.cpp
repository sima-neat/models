#include "detr3d/detr3d_pipeline.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
namespace {
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }
double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
json load(const fs::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot read "+path.string());
  return json::parse(input);
}
detr3d::SceneInput read_scene(const json& job) {
  const auto read = [&](const char* key) {
    const auto& spec = job.at(key);
    if (spec.at("dtype") != "float32") throw std::runtime_error("Expected float32 fixture");
    return detr3d::read_tensor(spec.at("file"),spec.at("shape"));
  };
  return {read("images"),read("lidar2img"),read("image_hw")};
}
json serialize(const detr3d::PipelineResult& result) {
  json value{{"wall_ms",result.wall_ms},{"timings",json::array()},{"detections",json::array()}};
  for (const auto& t:result.timings)
    value["timings"].push_back({{"name",t.name},{"milliseconds",t.milliseconds}});
  for (const auto& d:result.detections)
    value["detections"].push_back({{"box",d.box},{"score",d.score},{"label",d.label},{"query_index",d.query_index}});
  return value;
}
void compare(const detr3d::FloatTensor& actual,const json& specification,const char* name) {
  const auto expected = detr3d::read_tensor(specification.at("file"),actual.shape);
  double max_error=0;
  for (std::size_t i=0;i<actual.values.size();++i) {
    const double error=std::abs(double(actual.values[i])-expected.values[i]);
    max_error=std::max(max_error,error);
    if (error>1e-3+1e-3*std::abs(double(expected.values[i])))
      throw std::runtime_error(std::string("Fixture comparison failed: ")+name);
  }
  std::cerr<<name<<" max_abs_error="<<max_error<<'\n';
}
}
int main(int argc,char** argv) {
  try {
    fs::path deployment,inputs,output;
    int warmup=2,iterations=50,min_duration=60000;
    bool stream=false,handshake=false;
    for (int i=1;i<argc;++i) {
      const std::string option=argv[i];
      if (option=="--stream") { stream=true;continue; }
      if (option=="--measurement-handshake") { handshake=true;continue; }
      if (option=="--help") {
        std::cout<<"detr3d_replay --deployment FILE [--stream | --inputs FILE --output FILE]\n"
                    "  [--warmup 2 --iterations 50 --min-duration-ms 60000]\n";
        return 0;
      }
      if (++i==argc) throw std::invalid_argument("Missing value for "+option);
      if (option=="--deployment") deployment=argv[i];
      else if (option=="--inputs") inputs=argv[i];
      else if (option=="--output") output=argv[i];
      else if (option=="--warmup") warmup=std::stoi(argv[i]);
      else if (option=="--iterations") iterations=std::stoi(argv[i]);
      else if (option=="--min-duration-ms") min_duration=std::stoi(argv[i]);
      else throw std::invalid_argument("Unknown option: "+option);
    }
    if (deployment.empty() || warmup<1 || iterations<1 || min_duration<0 ||
        (!stream && (inputs.empty() || output.empty()))) throw std::invalid_argument("See --help");
    std::signal(SIGINT,stop);std::signal(SIGTERM,stop);std::signal(SIGHUP,stop);
    detr3d::Detr3DPipeline pipeline(detr3d::load_pipeline_config(deployment));
    if (stream) {
      std::cout<<json{{"event","ready"}}<<std::endl;
      for (std::string line;!stopped && std::getline(std::cin,line);) {
        const auto job=json::parse(line);
        auto result=pipeline.infer(read_scene(job));
        auto value=serialize(result);value["token"]=job.at("token");
        // Core may relay console output in bounded chunks. Large tensor/result
        // records use a file; stdout carries only a short completion notice.
        const fs::path result_path=job.at("result_file").get<std::string>();
        {
          std::ofstream file(result_path.string()+".tmp");
          if (!file || !(file<<value.dump()<<'\n')) throw std::runtime_error("Cannot save stream result");
        }
        fs::rename(result_path.string()+".tmp",result_path);
        std::cout<<json{{"event","completed"},{"token",job.at("token")}}<<std::endl;
      }
    } else {
      const auto job=load(inputs);
      const auto scene=read_scene(job);
      for (int i=0;i<warmup && !stopped;++i) {
        auto result=pipeline.infer(scene);
        if (job.contains("expected")) {
          compare(result.class_logits,job["expected"]["class_logits"],"class_logits");
          compare(result.box_predictions,job["expected"]["box_predictions"],"box_predictions");
        }
      }
      if (stopped) throw std::runtime_error("Interrupted during warmup");
      json report{{"cases",json::array()},{"execution_completed",false},
                  {"timing_scope","resident normalized six-camera tensors to decoded boxes; includes copies and validation; excludes JPEG, fixture I/O and visualization"}};
      std::cout<<json{{"event","measurement_started"}}<<std::endl;
      if (handshake) {
        std::string ready;
        if (!std::getline(std::cin,ready) || ready!="go") throw std::runtime_error("Measurement handshake failed");
      }
      const auto started=Clock::now();
      int measured=0;
      while (!stopped && (measured<iterations || ms(started)<min_duration)) {
        auto result=pipeline.infer(scene);
        auto value=serialize(result);value.erase("detections");
        report["cases"].push_back(value);++measured;
      }
      const double duration=ms(started);
      std::cout<<json{{"event","measurement_finished"}}<<std::endl;
      if (stopped) throw std::runtime_error("Interrupted during measurement");
      report["execution_completed"]=true;report["duration_ms"]=duration;report["samples"]=measured;
      report["token"]=job.at("token");
      std::ofstream file(output);
      if (!file || !(file<<report.dump(2)<<'\n')) throw std::runtime_error("Cannot save report");
    }
    pipeline.close();return 0;
  } catch (const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
