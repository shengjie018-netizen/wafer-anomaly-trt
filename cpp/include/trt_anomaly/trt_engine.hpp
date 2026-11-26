#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>
#include <vector>

namespace trt_anomaly {

class TrtLogger : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_sev = Severity::kWARNING) : min_severity_(min_sev) {}
    void log(Severity severity, const char* msg) noexcept override;

private:
    Severity min_severity_;
};

struct TrtBuildConfig {
    int min_batch = 1;
    int opt_batch = 8;
    int max_batch = 32;
    int input_h = 256;
    int input_w = 256;
    bool use_fp16 = true;
    size_t workspace_mb = 1024;
};

struct StreamBenchmarkResult {
    int batch_size = 1;
    int num_streams = 1;
    double avg_latency_ms = 0.0;
    double throughput_fps = 0.0;
};

/**
 * Production Modern C++17 TensorRT 10/11 Inference Engine Wrapper.
 * Features:
 *   - Built-in ONNX -> TensorRT FP16 engine builder with dynamic batch profile
 *   - Pre-allocated Pinned Host Memory (cudaMallocHost) + Device Buffers (zero per-frame alloc)
 *   - Multi-Stream asynchronous execution (enqueueV3) overlapping H2D / Compute / D2H
 */
class TrtAnomalyEngine {
public:
    TrtAnomalyEngine();
    ~TrtAnomalyEngine();

    TrtAnomalyEngine(const TrtAnomalyEngine&) = delete;
    TrtAnomalyEngine& operator=(const TrtAnomalyEngine&) = delete;

    // Build and serialize a TensorRT engine from dynamic-batch ONNX
    static bool build_from_onnx(const std::string& onnx_path,
                                const std::string& engine_path,
                                const TrtBuildConfig& cfg);

    // Deserialize .engine and pre-allocate N independent execution stream slots
    bool load(const std::string& engine_path, int max_batch = 32, int num_streams = 2);

    // Synchronous single-batch inference using pre-allocated slot `stream_idx`
    // h_input: [batch, 3, 256, 256] float32 (NCHW)
    // h_map_out: [batch, 1, 64, 64] float32
    // h_score_out: [batch] float32
    bool infer_batch(const float* h_input, int batch_size,
                     float* h_map_out, float* h_score_out,
                     int stream_idx = 0);

    // Enqueue async batch on stream slot (caller synchronizes later via sync_stream)
    bool enqueue_batch_async(int batch_size, int stream_idx);
    void sync_stream(int stream_idx);

    // Direct access to pinned host buffers for zero-copy preprocessing
    float* pinned_input_ptr(int stream_idx);
    const float* pinned_map_ptr(int stream_idx) const;
    const float* pinned_score_ptr(int stream_idx) const;

    // Throughput benchmark comparing 1 stream vs N overlapped CUDA streams
    StreamBenchmarkResult benchmark_throughput(int batch_size, int num_streams_to_use,
                                               int total_batches = 80);

    int max_batch() const { return max_batch_; }
    int num_streams() const { return static_cast<int>(slots_.size()); }
    int input_h() const { return input_h_; }
    int input_w() const { return input_w_; }
    int map_h() const { return map_h_; }
    int map_w() const { return map_w_; }

private:
    struct StreamSlot {
        std::unique_ptr<nvinfer1::IExecutionContext> context;
        cudaStream_t stream = nullptr;
        float* h_input = nullptr;   // Pinned host memory
        float* h_map = nullptr;     // Pinned host memory
        float* h_score = nullptr;   // Pinned host memory
        void* d_input = nullptr;    // GPU device memory
        void* d_map = nullptr;      // GPU device memory
        void* d_score = nullptr;    // GPU device memory
    };

    void release_slots();

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::vector<StreamSlot> slots_;

    int max_batch_ = 32;
    int input_c_ = 3;
    int input_h_ = 256;
    int input_w_ = 256;
    int map_h_ = 64;
    int map_w_ = 64;
};

}  // namespace trt_anomaly
