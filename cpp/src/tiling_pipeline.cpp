#include "trt_anomaly/tiling_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace trt_anomaly {

namespace {
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

std::string next_token(std::ifstream& ifs) {
    std::string tok;
    while (ifs >> tok) {
        if (!tok.empty() && tok[0] == '#') {
            std::string dummy;
            std::getline(ifs, dummy);
            continue;
        }
        return tok;
    }
    return "";
}

void draw_pixel(RgbImage& rgb, int x, int y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= rgb.width || y >= rgb.height) return;
    size_t idx = (static_cast<size_t>(y) * rgb.width + x) * 3;
    rgb.data[idx + 0] = r;
    rgb.data[idx + 1] = g;
    rgb.data[idx + 2] = b;
}

void draw_rect(RgbImage& rgb, int x, int y, int w, int h,
               uint8_t r, uint8_t g, uint8_t b, int thickness = 3) {
    for (int t = 0; t < thickness; ++t) {
        int x0 = x - t, y0 = y - t;
        int x1 = x + w - 1 + t, y1 = y + h - 1 + t;
        for (int ix = x0; ix <= x1; ++ix) {
            draw_pixel(rgb, ix, y0, r, g, b);
            draw_pixel(rgb, ix, y1, r, g, b);
        }
        for (int iy = y0; iy <= y1; ++iy) {
            draw_pixel(rgb, x0, iy, r, g, b);
            draw_pixel(rgb, x1, iy, r, g, b);
        }
    }
}

void pack_tile_nchw(const GrayImage& wafer, int x0, int y0, int tile_sz, float* dst_chw) {
    const size_t plane = static_cast<size_t>(tile_sz) * tile_sz;
    float* c0 = dst_chw;
    float* c1 = dst_chw + plane;
    float* c2 = dst_chw + 2 * plane;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < tile_sz; ++y) {
        int sy = std::min(y0 + y, wafer.height - 1);
        const uint8_t* src_row = wafer.data.data() + static_cast<size_t>(sy) * wafer.width;
        size_t out_row = static_cast<size_t>(y) * tile_sz;
        for (int x = 0; x < tile_sz; ++x) {
            int sx = std::min(x0 + x, wafer.width - 1);
            float v = static_cast<float>(src_row[sx]) * kInv255;
            c0[out_row + x] = (v - kMean[0]) * kInvStd[0];
            c1[out_row + x] = (v - kMean[1]) * kInvStd[1];
            c2[out_row + x] = (v - kMean[2]) * kInvStd[2];
        }
    }
}

void accumulate_upsampled_map(const float* low_map, int lw, int lh,
                              std::vector<float>& full_map, std::vector<float>& weight_map,
                              int full_w, int full_h, int x0, int y0, int tile_sz) {
    const float sx = static_cast<float>(lw) / static_cast<float>(tile_sz);
    const float sy = static_cast<float>(lh) / static_cast<float>(tile_sz);

    for (int y = 0; y < tile_sz; ++y) {
        int fy = y0 + y;
        if (fy >= full_h) break;
        float gy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(lh - 1));
        int y_lo = static_cast<int>(std::floor(gy));
        int y_hi = std::min(y_lo + 1, lh - 1);
        float wy = gy - y_lo;

        for (int x = 0; x < tile_sz; ++x) {
            int fx = x0 + x;
            if (fx >= full_w) break;
            float gx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(lw - 1));
            int x_lo = static_cast<int>(std::floor(gx));
            int x_hi = std::min(x_lo + 1, lw - 1);
            float wx = gx - x_lo;

            float v00 = low_map[y_lo * lw + x_lo];
            float v10 = low_map[y_lo * lw + x_hi];
            float v01 = low_map[y_hi * lw + x_lo];
            float v11 = low_map[y_hi * lw + x_hi];
            float val = (v00 + wx * (v10 - v00)) * (1.0f - wy) +
                        (v01 + wx * (v11 - v01)) * wy;

            size_t idx = static_cast<size_t>(fy) * full_w + fx;
            full_map[idx] += val;
            weight_map[idx] += 1.0f;
        }
    }
}

std::vector<TiledDefect> extract_defects_bfs(const std::vector<float>& heatmap,
                                             int w, int h, float thresh, int min_area) {
    std::vector<uint8_t> visited(static_cast<size_t>(w) * h, 0);
    std::vector<TiledDefect> defects;
    int next_id = 1;

    static constexpr int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    std::queue<std::pair<int, int>> q;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = static_cast<size_t>(y) * w + x;
            if (visited[idx] || heatmap[idx] < thresh) continue;

            visited[idx] = 1;
            q.emplace(x, y);
            int min_x = x, max_x = x, min_y = y, max_y = y, area = 0;
            float peak = 0.0f;

            while (!q.empty()) {
                auto [cx, cy] = q.front();
                q.pop();
                ++area;
                min_x = std::min(min_x, cx);
                max_x = std::max(max_x, cx);
                min_y = std::min(min_y, cy);
                max_y = std::max(max_y, cy);
                peak = std::max(peak, heatmap[static_cast<size_t>(cy) * w + cx]);

                for (int k = 0; k < 8; ++k) {
                    int nx = cx + dx8[k];
                    int ny = cy + dy8[k];
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                    size_t nidx = static_cast<size_t>(ny) * w + nx;
                    if (!visited[nidx] && heatmap[nidx] >= thresh) {
                        visited[nidx] = 1;
                        q.emplace(nx, ny);
                    }
                }
            }

            if (area >= min_area) {
                defects.push_back(TiledDefect{
                    next_id++, min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area, peak});
            }
        }
    }

    std::sort(defects.begin(), defects.end(),
              [](const TiledDefect& a, const TiledDefect& b) {
                  return a.peak_score > b.peak_score;
              });
    return defects;
}
}  // namespace

GrayImage load_pgm(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open PGM: " + path);
    if (next_token(ifs) != "P5") throw std::runtime_error("Expected P5 PGM");
    GrayImage img;
    img.width = std::stoi(next_token(ifs));
    img.height = std::stoi(next_token(ifs));
    (void)std::stoi(next_token(ifs));
    ifs.get();
    img.data.resize(static_cast<size_t>(img.width) * img.height);
    ifs.read(reinterpret_cast<char*>(img.data.data()),
             static_cast<std::streamsize>(img.data.size()));
    return img;
}

void save_pgm(const std::string& path, const GrayImage& img) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "P5\n" << img.width << " " << img.height << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(img.data.data()),
              static_cast<std::streamsize>(img.data.size()));
}

void save_ppm(const std::string& path, const RgbImage& img) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "P6\n" << img.width << " " << img.height << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(img.data.data()),
              static_cast<std::streamsize>(img.data.size()));
}

void save_heatmap_pgm(const std::string& path, const std::vector<float>& map, int w, int h) {
    float mn = std::numeric_limits<float>::max();
    float mx = std::numeric_limits<float>::lowest();
    for (float v : map) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    float range = std::max(1e-6f, mx - mn);
    GrayImage out;
    out.width = w;
    out.height = h;
    out.data.resize(map.size());
    for (size_t i = 0; i < map.size(); ++i) {
        float n = (map[i] - mn) / range * 255.0f;
        out.data[i] = static_cast<uint8_t>(std::clamp(std::lround(n), 0L, 255L));
    }
    save_pgm(path, out);
}

RgbImage render_defect_overlay(const GrayImage& wafer, const TilingInspectResult& res) {
    RgbImage rgb;
    rgb.width = wafer.width;
    rgb.height = wafer.height;
    rgb.data.resize(static_cast<size_t>(wafer.width) * wafer.height * 3);
    for (size_t i = 0; i < wafer.data.size(); ++i) {
        uint8_t v = wafer.data[i];
        rgb.data[3 * i + 0] = v;
        rgb.data[3 * i + 1] = v;
        rgb.data[3 * i + 2] = v;
    }
    for (const auto& d : res.defects) {
        draw_rect(rgb, d.x - 6, d.y - 6, d.w + 12, d.h + 12, 255, 50, 50, 4);
    }
    return rgb;
}

TilingInspectResult inspect_wafer_tiled(
    TrtAnomalyEngine& engine,
    const GrayImage& wafer,
    const TilingInspectConfig& cfg) {
    auto t_start = std::chrono::steady_clock::now();
    TilingInspectResult res;
    res.width = wafer.width;
    res.height = wafer.height;

    // Enumerate tile coordinates covering full wafer
    struct TileCoord { int x, y; };
    std::vector<TileCoord> tiles;
    for (int y = 0; y <= wafer.height - cfg.tile_size; y += cfg.stride) {
        for (int x = 0; x <= wafer.width - cfg.tile_size; x += cfg.stride) {
            tiles.push_back({x, y});
        }
    }
    res.num_tiles = static_cast<int>(tiles.size());

    res.heatmap.assign(static_cast<size_t>(wafer.width) * wafer.height, 0.0f);
    std::vector<float> weights(static_cast<size_t>(wafer.width) * wafer.height, 0.0f);

    const int bs = std::min(cfg.batch_size, engine.max_batch());
    const int n_streams = std::max(1, std::min(2, engine.num_streams()));
    const size_t tile_floats = static_cast<size_t>(3) * cfg.tile_size * cfg.tile_size;
    const size_t map_floats = static_cast<size_t>(engine.map_h()) * engine.map_w();

    struct PendingBatch {
        int stream_idx = 0;
        int start_tile = 0;
        int count = 0;
    };
    std::queue<PendingBatch> inflight;

    double prep_ms = 0.0, infer_ms = 0.0, post_ms = 0.0;
    int batch_id = 0;

    for (int start = 0; start < res.num_tiles; start += bs, ++batch_id) {
        int count = std::min(bs, res.num_tiles - start);
        int s_idx = batch_id % n_streams;

        // If this stream slot is still inflight, sync & stitch its completed batch first
        if (static_cast<int>(inflight.size()) >= n_streams) {
            auto done = inflight.front();
            inflight.pop();
            auto ts0 = std::chrono::steady_clock::now();
            engine.sync_stream(done.stream_idx);
            infer_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ts0)
                            .count();

            auto tp0 = std::chrono::steady_clock::now();
            const float* out_maps = engine.pinned_map_ptr(done.stream_idx);
            for (int k = 0; k < done.count; ++k) {
                const auto& tc = tiles[done.start_tile + k];
                accumulate_upsampled_map(out_maps + static_cast<size_t>(k) * map_floats,
                                         engine.map_w(), engine.map_h(),
                                         res.heatmap, weights, wafer.width, wafer.height,
                                         tc.x, tc.y, cfg.tile_size);
            }
            post_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - tp0)
                           .count();
        }

        // Pack batch directly into pinned host buffer (zero extra copy!)
        auto tpr0 = std::chrono::steady_clock::now();
        float* pinned_in = engine.pinned_input_ptr(s_idx);
        for (int k = 0; k < count; ++k) {
            const auto& tc = tiles[start + k];
            pack_tile_nchw(wafer, tc.x, tc.y, cfg.tile_size,
                           pinned_in + static_cast<size_t>(k) * tile_floats);
        }
        prep_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - tpr0)
                       .count();

        // Launch async GPU batch on stream s_idx
        auto ti0 = std::chrono::steady_clock::now();
        engine.enqueue_batch_async(count, s_idx);
        infer_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ti0)
                        .count();
        inflight.push(PendingBatch{s_idx, start, count});
    }

    // Drain remaining inflight batches
    while (!inflight.empty()) {
        auto done = inflight.front();
        inflight.pop();
        auto ts0 = std::chrono::steady_clock::now();
        engine.sync_stream(done.stream_idx);
        infer_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0)
                        .count();

        auto tp0 = std::chrono::steady_clock::now();
        const float* out_maps = engine.pinned_map_ptr(done.stream_idx);
        for (int k = 0; k < done.count; ++k) {
            const auto& tc = tiles[done.start_tile + k];
            accumulate_upsampled_map(out_maps + static_cast<size_t>(k) * map_floats,
                                     engine.map_w(), engine.map_h(),
                                     res.heatmap, weights, wafer.width, wafer.height,
                                     tc.x, tc.y, cfg.tile_size);
        }
        post_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - tp0)
                       .count();
    }

    auto tp1 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < res.heatmap.size(); ++i) {
        if (weights[i] > 0.0f) res.heatmap[i] /= weights[i];
    }
    res.defects = extract_defects_bfs(res.heatmap, wafer.width, wafer.height,
                                      cfg.score_thresh, cfg.min_defect_area);
    post_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - tp1)
                   .count();

    res.preprocess_ms = prep_ms;
    res.trt_infer_ms = infer_ms;
    res.postprocess_ms = post_ms;
    res.total_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_start)
                       .count();
    return res;
}

}  // namespace trt_anomaly
