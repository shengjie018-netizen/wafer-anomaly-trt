#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "trt_anomaly/tiling_pipeline.hpp"
#include "trt_anomaly/trt_engine.hpp"

using namespace trt_anomaly;
namespace fs = std::filesystem;

namespace {
std::vector<float> load_bin_f32(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open binary file: " + path);
    size_t bytes = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(bytes / sizeof(float));
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    return buf;
}
}  // namespace

int main(int argc, char** argv) {
    std::string root = (argc > 1) ? argv[1] : "..";
    float defect_thresh = (argc > 2) ? std::stof(argv[2]) : 2.5f;

    std::string onnx_path = root + "/models/efficient_ad_dynamic.onnx";
    std::string engine_path = root + "/models/efficient_ad_cpp_fp16.engine";
    std::string wafer_pgm = root + "/data/wafer_ad/highres_2048/wafer_2048.pgm";
    std::string res_dir = root + "/results";

    std::cout << "==============================================================\n";
    std::cout << "  TensorRT C++17 Unsupervised Wafer Anomaly Detection Engine  \n";
    std::cout << "==============================================================\n\n";

    // 1. Build FP16 TensorRT Engine directly in C++ if not cached
    if (!fs::exists(engine_path)) {
        std::cout << "[1/4] Building FP16 TensorRT Engine in C++ from " << onnx_path << " ...\n";
        TrtBuildConfig bcfg;
        bcfg.min_batch = 1;
        bcfg.opt_batch = 16;
        bcfg.max_batch = 32;
        bcfg.use_fp16 = true;
        if (!TrtAnomalyEngine::build_from_onnx(onnx_path, engine_path, bcfg)) {
            std::cerr << "Engine build failed!\n";
            return 1;
        }
        std::cout << "  Saved serialized FP16 engine -> " << engine_path << "\n";
    } else {
        std::cout << "[1/4] Using cached C++ FP16 TensorRT engine: " << engine_path << "\n";
    }

    // 2. Load engine with 2 independent async CUDA streams
    TrtAnomalyEngine engine;
    if (!engine.load(engine_path, 32, 2)) {
        std::cerr << "Failed to load TensorRT engine!\n";
        return 1;
    }

    // 3. Numerical Parity Test vs PyTorch FP32 reference
    std::cout << "\n[2/4] Numerical Parity Check (C++ TensorRT FP16 vs PyTorch FP32)...\n";
    auto ref_in = load_bin_f32(res_dir + "/parity_input.bin");
    auto ref_map = load_bin_f32(res_dir + "/parity_ref_map.bin");
    auto ref_score = load_bin_f32(res_dir + "/parity_ref_score.bin");

    std::vector<float> trt_map(ref_map.size(), 0.0f);
    float trt_score = 0.0f;
    if (!engine.infer_batch(ref_in.data(), 1, trt_map.data(), &trt_score, 0)) {
        std::cerr << "Parity inference failed!\n";
        return 1;
    }

    double max_abs_diff = 0.0, sum_abs_diff = 0.0;
    double dot = 0.0, n_ref = 0.0, n_trt = 0.0;
    for (size_t i = 0; i < ref_map.size(); ++i) {
        double d = std::abs(trt_map[i] - ref_map[i]);
        max_abs_diff = std::max(max_abs_diff, d);
        sum_abs_diff += d;
        dot += static_cast<double>(ref_map[i]) * trt_map[i];
        n_ref += static_cast<double>(ref_map[i]) * ref_map[i];
        n_trt += static_cast<double>(trt_map[i]) * trt_map[i];
    }
    double mean_abs_diff = sum_abs_diff / static_cast<double>(ref_map.size());
    double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_trt) + 1e-12);
    double score_diff = std::abs(trt_score - ref_score[0]);

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "  PyTorch Score=" << ref_score[0] << " | C++ TRT FP16 Score=" << trt_score
              << " (diff=" << score_diff << ")\n";
    std::cout << "  Heatmap MAE=" << mean_abs_diff << " | MaxAbsDiff=" << max_abs_diff
              << " | CosineSim=" << cos_sim << "\n";

    // 4. Single-Stream vs 2-Stream Async Throughput Benchmark
    std::cout << "\n[3/4] C++ TensorRT FP16 Throughput Benchmark (1-Stream vs 2-Stream)...\n";
    auto b1_1s = engine.benchmark_throughput(1, 1, 150);
    auto b8_1s = engine.benchmark_throughput(8, 1, 100);
    auto b16_1s = engine.benchmark_throughput(16, 1, 80);
    auto b16_2s = engine.benchmark_throughput(16, 2, 80);

    std::cout << std::setprecision(2);
    std::cout << "  Batch= 1 (1 stream): " << b1_1s.avg_latency_ms << " ms | " << b1_1s.throughput_fps << " FPS\n";
    std::cout << "  Batch= 8 (1 stream): " << b8_1s.avg_latency_ms << " ms | " << b8_1s.throughput_fps << " FPS\n";
    std::cout << "  Batch=16 (1 stream): " << b16_1s.avg_latency_ms << " ms | " << b16_1s.throughput_fps << " FPS\n";
    std::cout << "  Batch=16 (2 stream): " << b16_2s.avg_latency_ms << " ms | " << b16_2s.throughput_fps << " FPS\n";

    // 5. High-Resolution 2048x2048 Full Wafer Tiled Inspection
    std::cout << "\n[4/4] 2048x2048 Full Wafer Tiled Inspection (64 tiles, 2-Stream Async)...\n";
    GrayImage wafer = load_pgm(wafer_pgm);
    TilingInspectConfig tcfg;
    tcfg.tile_size = 256;
    tcfg.stride = 256;
    tcfg.batch_size = 16;
    tcfg.score_thresh = defect_thresh;
    tcfg.min_defect_area = 24;

    // Warmup run + timed run
    (void)inspect_wafer_tiled(engine, wafer, tcfg);
    auto hr_res = inspect_wafer_tiled(engine, wafer, tcfg);

    std::cout << "  2048x2048 Wafer (" << hr_res.num_tiles << " tiles) End-to-End: "
              << hr_res.total_ms << " ms (" << (1000.0 / hr_res.total_ms) << " wafers/sec)\n";
    std::cout << "  Breakdown -> Preprocess=" << hr_res.preprocess_ms
              << " ms | TRT GPU=" << hr_res.trt_infer_ms
              << " ms | Stitch+Post=" << hr_res.postprocess_ms << " ms\n";
    std::cout << "  Detected " << hr_res.defects.size() << " defects (thresh=" << defect_thresh << "):\n";
    for (const auto& d : hr_res.defects) {
        std::cout << "    Defect #" << d.id << ": bbox=(" << d.x << "," << d.y << ","
                  << d.w << "x" << d.h << ") area=" << d.area
                  << " peak_score=" << d.peak_score << "\n";
    }

    save_heatmap_pgm(res_dir + "/cpp_wafer_2048_heatmap.pgm", hr_res.heatmap, hr_res.width, hr_res.height);
    save_ppm(res_dir + "/cpp_wafer_2048_overlay.ppm", render_defect_overlay(wafer, hr_res));

    // Export C++ metrics JSON for README & visualization script
    std::ostringstream js;
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"parity\": {\n"
       << "    \"pytorch_score\": " << ref_score[0] << ",\n"
       << "    \"cpp_trt_score\": " << trt_score << ",\n"
       << "    \"score_abs_diff\": " << score_diff << ",\n"
       << "    \"heatmap_mae\": " << mean_abs_diff << ",\n"
       << "    \"cosine_similarity\": " << cos_sim << "\n"
       << "  },\n"
       << "  \"cpp_throughput\": {\n"
       << "    \"batch_1_1s\": {\"latency_ms\": " << b1_1s.avg_latency_ms << ", \"fps\": " << b1_1s.throughput_fps << "},\n"
       << "    \"batch_8_1s\": {\"latency_ms\": " << b8_1s.avg_latency_ms << ", \"fps\": " << b8_1s.throughput_fps << "},\n"
       << "    \"batch_16_1s\": {\"latency_ms\": " << b16_1s.avg_latency_ms << ", \"fps\": " << b16_1s.throughput_fps << "},\n"
       << "    \"batch_16_2s\": {\"latency_ms\": " << b16_2s.avg_latency_ms << ", \"fps\": " << b16_2s.throughput_fps << "}\n"
       << "  },\n"
       << "  \"wafer_2048_tiling\": {\n"
       << "    \"num_tiles\": " << hr_res.num_tiles << ",\n"
       << "    \"preprocess_ms\": " << hr_res.preprocess_ms << ",\n"
       << "    \"trt_infer_ms\": " << hr_res.trt_infer_ms << ",\n"
       << "    \"postprocess_ms\": " << hr_res.postprocess_ms << ",\n"
       << "    \"total_ms\": " << hr_res.total_ms << ",\n"
       << "    \"wafers_per_sec\": " << (1000.0 / hr_res.total_ms) << ",\n"
       << "    \"num_defects\": " << hr_res.defects.size() << ",\n"
       << "    \"defects\": [\n";
    for (size_t i = 0; i < hr_res.defects.size(); ++i) {
        const auto& d = hr_res.defects[i];
        js << "      {\"id\": " << d.id << ", \"x\": " << d.x << ", \"y\": " << d.y
           << ", \"w\": " << d.w << ", \"h\": " << d.h << ", \"area\": " << d.area
           << ", \"peak_score\": " << d.peak_score << "}"
           << (i + 1 < hr_res.defects.size() ? "," : "") << "\n";
    }
    js << "    ]\n  }\n}\n";

    std::ofstream jf(res_dir + "/cpp_benchmark_metrics.json");
    jf << js.str();
    std::cout << "\nSaved C++ metrics to " << res_dir << "/cpp_benchmark_metrics.json\n";
    return 0;
}
