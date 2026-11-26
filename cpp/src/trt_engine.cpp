#include "trt_anomaly/trt_engine.hpp"

#include <NvOnnxParser.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

namespace trt_anomaly {

namespace {
bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::cerr << "[CUDA ERROR] " << what << ": " << cudaGetErrorString(err) << "\n";
        return false;
    }
    return true;
}
}  // namespace

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (static_cast<int>(severity) <= static_cast<int>(min_severity_)) {
        const char* tag = (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR)
                              ? "[TRT ERROR] "
                              : (severity == Severity::kWARNING ? "[TRT WARN]  " : "[TRT INFO]  ");
        std::cerr << tag << msg << "\n";
    }
}

TrtAnomalyEngine::TrtAnomalyEngine() = default;

TrtAnomalyEngine::~TrtAnomalyEngine() {
    release_slots();
}

void TrtAnomalyEngine::release_slots() {
    for (auto& s : slots_) {
        if (s.stream) cudaStreamSynchronize(s.stream);
        if (s.d_input) cudaFree(s.d_input);
        if (s.d_map) cudaFree(s.d_map);
        if (s.d_score) cudaFree(s.d_score);
        if (s.h_input) cudaFreeHost(s.h_input);
        if (s.h_map) cudaFreeHost(s.h_map);
        if (s.h_score) cudaFreeHost(s.h_score);
        if (s.stream) cudaStreamDestroy(s.stream);
        s.context.reset();
    }
    slots_.clear();
}

bool TrtAnomalyEngine::build_from_onnx(const std::string& onnx_path,
                                       const std::string& engine_path,
                                       const TrtBuildConfig& cfg) {
    TrtLogger logger(nvinfer1::ILogger::Severity::kWARNING);

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) {
        std::cerr << "Failed to create TensorRT IBuilder\n";
        return false;
    }

    uint32_t flags = 0;  // TensorRT 10+ uses explicit batch by default
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(flags));
    if (!network) return false;

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) return false;

    if (!parser->parseFromFile(onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "Failed to parse ONNX model: " << onnx_path << "\n";
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "  Parser error: " << parser->getError(i)->desc() << "\n";
        }
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) return false;
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                               cfg.workspace_mb * 1024ULL * 1024ULL);

    if (cfg.use_fp16) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    // Dynamic batch optimization profile
    auto* profile = builder->createOptimizationProfile();
    profile->setDimensions("input", nvinfer1::OptProfileSelector::kMIN,
                           nvinfer1::Dims4{cfg.min_batch, 3, cfg.input_h, cfg.input_w});
    profile->setDimensions("input", nvinfer1::OptProfileSelector::kOPT,
                           nvinfer1::Dims4{cfg.opt_batch, 3, cfg.input_h, cfg.input_w});
    profile->setDimensions("input", nvinfer1::OptProfileSelector::kMAX,
                           nvinfer1::Dims4{cfg.max_batch, 3, cfg.input_h, cfg.input_w});
    config->addOptimizationProfile(profile);

    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    if (!serialized) {
        std::cerr << "TensorRT buildSerializedNetwork failed\n";
        return false;
    }

    std::ofstream ofs(engine_path, std::ios::binary);
    if (!ofs) {
        std::cerr << "Failed to open engine output file: " << engine_path << "\n";
        return false;
    }
    ofs.write(static_cast<const char*>(serialized->data()),
              static_cast<std::streamsize>(serialized->size()));
    return ofs.good();
}

bool TrtAnomalyEngine::load(const std::string& engine_path, int max_batch, int num_streams) {
    release_slots();
    max_batch_ = max_batch;

    std::ifstream ifs(engine_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "Failed to open TensorRT engine: " << engine_path << "\n";
        return false;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(sz));
    if (!ifs.read(blob.data(), sz)) return false;

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) return false;

    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) {
        std::cerr << "Failed to deserialize TensorRT engine\n";
        return false;
    }

    const size_t in_bytes =
        static_cast<size_t>(max_batch_) * input_c_ * input_h_ * input_w_ * sizeof(float);
    const size_t map_bytes =
        static_cast<size_t>(max_batch_) * map_h_ * map_w_ * sizeof(float);
    const size_t score_bytes = static_cast<size_t>(max_batch_) * sizeof(float);

    slots_.resize(static_cast<size_t>(num_streams));
    for (int i = 0; i < num_streams; ++i) {
        auto& s = slots_[i];
        s.context.reset(engine_->createExecutionContext());
        if (!s.context) return false;
        if (!check_cuda(cudaStreamCreate(&s.stream), "cudaStreamCreate")) return false;
        if (!check_cuda(cudaMallocHost(reinterpret_cast<void**>(&s.h_input), in_bytes), "cudaMallocHost input")) return false;
        if (!check_cuda(cudaMallocHost(reinterpret_cast<void**>(&s.h_map), map_bytes), "cudaMallocHost map")) return false;
        if (!check_cuda(cudaMallocHost(reinterpret_cast<void**>(&s.h_score), score_bytes), "cudaMallocHost score")) return false;
        if (!check_cuda(cudaMalloc(&s.d_input, in_bytes), "cudaMalloc input")) return false;
        if (!check_cuda(cudaMalloc(&s.d_map, map_bytes), "cudaMalloc map")) return false;
        if (!check_cuda(cudaMalloc(&s.d_score, score_bytes), "cudaMalloc score")) return false;

        s.context->setTensorAddress("input", s.d_input);
        s.context->setTensorAddress("anomaly_map", s.d_map);
        s.context->setTensorAddress("anomaly_score", s.d_score);
    }
    return true;
}

float* TrtAnomalyEngine::pinned_input_ptr(int stream_idx) {
    return slots_[stream_idx].h_input;
}

const float* TrtAnomalyEngine::pinned_map_ptr(int stream_idx) const {
    return slots_[stream_idx].h_map;
}

const float* TrtAnomalyEngine::pinned_score_ptr(int stream_idx) const {
    return slots_[stream_idx].h_score;
}

bool TrtAnomalyEngine::enqueue_batch_async(int batch_size, int stream_idx) {
    if (batch_size <= 0 || batch_size > max_batch_) return false;
    auto& s = slots_[stream_idx];

    const size_t in_bytes =
        static_cast<size_t>(batch_size) * input_c_ * input_h_ * input_w_ * sizeof(float);
    const size_t map_bytes =
        static_cast<size_t>(batch_size) * map_h_ * map_w_ * sizeof(float);
    const size_t score_bytes = static_cast<size_t>(batch_size) * sizeof(float);

    if (!s.context->setInputShape("input", nvinfer1::Dims4{batch_size, input_c_, input_h_, input_w_})) {
        return false;
    }

    if (!check_cuda(cudaMemcpyAsync(s.d_input, s.h_input, in_bytes,
                                    cudaMemcpyHostToDevice, s.stream),
                    "H2D async")) {
        return false;
    }

    if (!s.context->enqueueV3(s.stream)) {
        std::cerr << "TensorRT enqueueV3 failed\n";
        return false;
    }

    if (!check_cuda(cudaMemcpyAsync(s.h_map, s.d_map, map_bytes,
                                    cudaMemcpyDeviceToHost, s.stream),
                    "D2H map async")) {
        return false;
    }
    if (!check_cuda(cudaMemcpyAsync(s.h_score, s.d_score, score_bytes,
                                    cudaMemcpyDeviceToHost, s.stream),
                    "D2H score async")) {
        return false;
    }
    return true;
}

void TrtAnomalyEngine::sync_stream(int stream_idx) {
    cudaStreamSynchronize(slots_[stream_idx].stream);
}

bool TrtAnomalyEngine::infer_batch(const float* h_input, int batch_size,
                                   float* h_map_out, float* h_score_out,
                                   int stream_idx) {
    const size_t in_bytes =
        static_cast<size_t>(batch_size) * input_c_ * input_h_ * input_w_ * sizeof(float);
    const size_t map_bytes =
        static_cast<size_t>(batch_size) * map_h_ * map_w_ * sizeof(float);
    const size_t score_bytes = static_cast<size_t>(batch_size) * sizeof(float);

    std::memcpy(slots_[stream_idx].h_input, h_input, in_bytes);
    if (!enqueue_batch_async(batch_size, stream_idx)) return false;
    sync_stream(stream_idx);
    std::memcpy(h_map_out, slots_[stream_idx].h_map, map_bytes);
    std::memcpy(h_score_out, slots_[stream_idx].h_score, score_bytes);
    return true;
}

StreamBenchmarkResult TrtAnomalyEngine::benchmark_throughput(int batch_size,
                                                             int num_streams_to_use,
                                                             int total_batches) {
    StreamBenchmarkResult res;
    res.batch_size = batch_size;
    res.num_streams = std::min(num_streams_to_use, static_cast<int>(slots_.size()));

    // Warmup
    for (int i = 0; i < 16; ++i) {
        int s = i % res.num_streams;
        enqueue_batch_async(batch_size, s);
    }
    for (int s = 0; s < res.num_streams; ++s) sync_stream(s);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < total_batches; ++i) {
        int s = i % res.num_streams;
        enqueue_batch_async(batch_size, s);
    }
    for (int s = 0; s < res.num_streams; ++s) sync_stream(s);
    double total_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    res.avg_latency_ms = total_ms / static_cast<double>(total_batches);
    res.throughput_fps =
        static_cast<double>(total_batches * batch_size) / (total_ms * 1e-3);
    return res;
}

}  // namespace trt_anomaly
