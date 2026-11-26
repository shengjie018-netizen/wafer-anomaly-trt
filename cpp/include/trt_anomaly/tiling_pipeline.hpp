#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "trt_anomaly/trt_engine.hpp"

namespace trt_anomaly {

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;
};

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;
};

struct TiledDefect {
    int id = 0;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    int area = 0;
    float peak_score = 0.0f;
};

struct TilingInspectConfig {
    int tile_size = 256;
    int stride = 256;          // 256 = 8x8=64 tiles on 2048x2048; <256 enables Hann-blended overlap
    int batch_size = 16;       // TensorRT batch size per GPU launch
    float score_thresh = 2.0f; // Anomaly map threshold
    int min_defect_area = 24;  // Filter tiny isolated pixel noise
};

struct TilingInspectResult {
    int width = 0;
    int height = 0;
    int num_tiles = 0;
    std::vector<float> heatmap;  // full width x height float anomaly map
    std::vector<TiledDefect> defects;
    double preprocess_ms = 0.0;
    double trt_infer_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

// Native lossless PGM/PPM I/O
GrayImage load_pgm(const std::string& path);
void save_pgm(const std::string& path, const GrayImage& img);
void save_ppm(const std::string& path, const RgbImage& img);
void save_heatmap_pgm(const std::string& path, const std::vector<float>& map, int w, int h);
RgbImage render_defect_overlay(const GrayImage& wafer, const TilingInspectResult& res);

/**
 * High-Resolution Multi-Die Wafer Tiling Inspection Pipeline (e.g., 2048x2048 -> 64 tiles).
 * Uses a 2-Stream asynchronous TensorRT Producer-Consumer pipeline to overlap
 * CPU tile normalization/packing with GPU FP16 inference and post-processing.
 */
TilingInspectResult inspect_wafer_tiled(
    TrtAnomalyEngine& engine,
    const GrayImage& wafer,
    const TilingInspectConfig& cfg);

}  // namespace trt_anomaly
