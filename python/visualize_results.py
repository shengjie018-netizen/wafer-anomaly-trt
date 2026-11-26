#!/usr/bin/env python3
"""
Render 4 publication-grade README visual panels (PNG) for Project 2:
  1. 01_defect_heatmaps.png         (5 defect types: Raw / GT / Anomaly Heatmap)
  2. 02_escape_overkill_curve.png   (Score separation + Industrial Escape vs Overkill curve)
  3. 03_backend_speedup.png         (PyTorch vs ORT-GPU vs TRT FP16/INT8 vs C++ TRT FPS chart)
  4. 04_wafer_2048_cpp_tiling.png   (C++17 TensorRT 2048x2048 Wafer Tiled Detection overlay)
"""
import json
import os
import cv2
import numpy as np


def add_banner(img_bgr: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    h, w = img_bgr.shape[:2]
    bar_h = 54 if subtitle else 34
    canvas = np.full((h + bar_h, w, 3), (22, 24, 30), dtype=np.uint8)
    canvas[bar_h:, :] = img_bgr
    cv2.putText(canvas, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 215, 255), 1, cv2.LINE_AA)
    return canvas


def hstack_panels(panels, pad=10):
    max_h = max(p.shape[0] for p in panels)
    out = []
    for i, p in enumerate(panels):
        if p.shape[0] < max_h:
            padded = np.full((max_h, p.shape[1], 3), (22, 24, 30), dtype=np.uint8)
            y0 = (max_h - p.shape[0]) // 2
            padded[y0 : y0 + p.shape[0], :] = p
            p = padded
        out.append(p)
        if i + 1 < len(panels):
            out.append(np.full((max_h, pad, 3), (22, 24, 30), dtype=np.uint8))
    return np.hstack(out)


def render_defect_heatmaps(py_summary: dict, data_dir: str, res_dir: str, out_path: str):
    maps = np.load(os.path.join(res_dir, "eff_test_maps.npy"))
    scores = np.load(os.path.join(res_dir, "eff_test_scores.npy"))
    vmax = float(np.percentile(maps, 99.8))
    vmax = max(vmax, 1.0)

    cols = []
    sz = 190
    for item in py_summary["sample_defects"][:5]:
        tname = item["type"]
        idx = item["map_idx"]
        raw = cv2.imread(item["path"], cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(data_dir, "ground_truth", "defect", os.path.basename(item["path"])), cv2.IMREAD_GRAYSCALE)
        amap = maps[idx]

        raw_bgr = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), (sz, sz))
        gt_bgr = cv2.resize(cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR), (sz, sz))
        norm = np.clip(amap / vmax * 255.0, 0, 255).astype(np.uint8)
        heat = cv2.resize(cv2.applyColorMap(norm, cv2.COLORMAP_JET), (sz, sz))
        blend = cv2.addWeighted(raw_bgr, 0.45, heat, 0.55, 0)

        # Stack Raw / GT / Heatmap vertically
        col = np.vstack([
            add_banner(raw_bgr, tname, f"Score={scores[idx]:.2f}"),
            add_banner(gt_bgr, "GT Mask"),
            add_banner(blend, "Anomaly Map"),
        ])
        cols.append(col)

    grid = hstack_panels(cols, pad=8)
    eff = py_summary["efficient_ad"]
    final = add_banner(
        grid,
        "Unsupervised Wafer Defect Localization (EfficientAD-Lite, Trained on Normal-Only Dies)",
        f"Image-AUROC: {eff['image_auroc']:.4f} | Pixel-AUROC: {eff['pixel_auroc']:.4f} | Overkill @ 0% Escape: {eff['overkill_at_0_escape']*100:.1f}%",
    )
    cv2.imwrite(out_path, final)


def render_escape_overkill(py_summary: dict, res_dir: str, out_path: str):
    scores = np.load(os.path.join(res_dir, "eff_test_scores.npy"))
    labels = np.load(os.path.join(res_dir, "eff_test_labels.npy"))
    good_s = scores[labels == 0]
    def_s = scores[labels == 1]

    W, H = 500, 340
    # Left panel: Score distribution histogram (Normal vs Defect)
    p1 = np.full((H, W, 3), (30, 33, 40), dtype=np.uint8)
    mx, my, mw, mh = 55, 25, W - 80, H - 70
    cv2.rectangle(p1, (mx, my), (mx + mw, my + mh), (80, 88, 100), 1)

    s_min, s_max = 0.0, float(max(scores.max() * 1.05, 1.0))
    bins = np.linspace(s_min, s_max, 26)
    h_good, _ = np.histogram(good_s, bins=bins)
    h_def, _ = np.histogram(def_s, bins=bins)
    max_cnt = max(int(h_good.max()), int(h_def.max()), 1)

    bw = mw / (len(bins) - 1)
    for i in range(len(bins) - 1):
        x0 = int(mx + i * bw) + 1
        x1 = int(mx + (i + 1) * bw) - 1
        if h_good[i] > 0:
            bh = int(h_good[i] / max_cnt * (mh - 10))
            cv2.rectangle(p1, (x0, my + mh - bh), (x1, my + mh - 1), (80, 210, 120), -1)
        if h_def[i] > 0:
            bh = int(h_def[i] / max_cnt * (mh - 10))
            cv2.rectangle(p1, (x0, my + mh - bh), (x1, my + mh - 1), (70, 90, 245), -1)

    th = py_summary["recommended_threshold"]
    tx = int(mx + (th - s_min) / (s_max - s_min) * mw)
    cv2.line(p1, (tx, my), (tx, my + mh), (0, 230, 255), 2)
    cv2.putText(p1, f"0%-Escape Thresh={th:.2f}", (max(mx + 4, min(tx - 60, W - 180)), my + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(p1, "Green: Normal Good Dies | Red: Defective Dies", (mx, H - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 215, 225), 1, cv2.LINE_AA)

    # Right panel: Escape vs Overkill trade-off curve
    p2 = np.full((H, W, 3), (30, 33, 40), dtype=np.uint8)
    cv2.rectangle(p2, (mx, my), (mx + mw, my + mh), (80, 88, 100), 1)
    for g in [0.25, 0.5, 0.75]:
        gy = int(my + mh - g * mh)
        gx = int(mx + g * mw)
        cv2.line(p2, (mx, gy), (mx + mw, gy), (48, 52, 62), 1)
        cv2.line(p2, (gx, my), (gx, my + mh), (48, 52, 62), 1)

    curve = py_summary["escape_overkill_curve"]
    pts = []
    for c in curve:
        px = int(mx + c["overkill"] * mw)
        py = int(my + mh - (1.0 - c["escape"]) * mh)
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(p2, pts[i], pts[i + 1], (80, 210, 255), 2, cv2.LINE_AA)

    cv2.putText(p2, "Overkill Rate (False Positive Rate: 0% -> 100%)", (mx + 20, H - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(p2, "Recall", (8, my + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(p2, "100%", (10, my + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 230, 150), 1, cv2.LINE_AA)
    cv2.putText(p2, "0%", (22, my + mh), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 190), 1, cv2.LINE_AA)
    eff = py_summary["efficient_ad"]
    cv2.putText(p2, f"Overkill @ 0% Escape = {eff['overkill_at_0_escape']*100:.1f}%", (mx + 95, my + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 255, 160), 1, cv2.LINE_AA)

    combined = hstack_panels([
        add_banner(p1, "Anomaly Score Distribution", f"Normal max={eff['good_score_max']:.2f} vs Defect min={eff['defect_score_min']:.2f}"),
        add_banner(p2, "Industrial ROC (Overkill vs Recall)", f"Image-AUROC={eff['image_auroc']:.4f} | Pixel-AUROC={eff['pixel_auroc']:.4f}"),
    ])
    cv2.imwrite(out_path, combined)


def render_speed_chart(py_summary: dict, cpp_metrics: dict, out_path: str):
    bb = py_summary["backend_benchmarks"]
    rows = []
    if "pytorch_fp32" in bb:
        rows.append(("PyTorch FP32 (B16)", bb["pytorch_fp32"]["batch_16"]["throughput_fps"], (110, 130, 180)))
    if "onnxruntime_gpu_fp32" in bb:
        rows.append(("ONNXRuntime-GPU FP32 (B16)", bb["onnxruntime_gpu_fp32"]["batch_16"]["throughput_fps"], (210, 165, 80)))
    if "tensorrt_fp16" in bb:
        rows.append(("TensorRT Py FP16 (B16)", bb["tensorrt_fp16"]["batch_16"]["throughput_fps"], (80, 200, 240)))
    if "tensorrt_int8" in bb:
        rows.append(("TensorRT Py INT8 (B16)", bb["tensorrt_int8"]["batch_16"]["throughput_fps"], (100, 235, 150)))
    if cpp_metrics and "cpp_throughput" in cpp_metrics:
        ct = cpp_metrics["cpp_throughput"]
        rows.append(("C++17 TRT FP16 1-Stream (B16)", ct["batch_16_1s"]["fps"], (60, 220, 255)))
        rows.append(("C++17 TRT FP16 2-Stream (B16)", ct["batch_16_2s"]["fps"], (80, 255, 110)))

    W = 920
    row_h = 52
    H = 60 + len(rows) * row_h
    canvas = np.full((H, W, 3), (28, 31, 38), dtype=np.uint8)
    max_fps = max(r[1] for r in rows) * 1.18 if rows else 100.0
    x_label = 18
    x_bar = 310
    bar_max_w = W - x_bar - 130

    for i, (name, fps, color) in enumerate(rows):
        y = 26 + i * row_h
        cv2.putText(canvas, name, (x_label, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 245), 1, cv2.LINE_AA)
        bw = max(6, int(fps / max_fps * bar_max_w))
        cv2.rectangle(canvas, (x_bar, y + 6), (x_bar + bw, y + 32), color, -1)
        cv2.putText(canvas, f"{fps:.0f} FPS", (x_bar + bw + 10, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 250, 255), 2, cv2.LINE_AA)

    gpu = py_summary.get("gpu_name", "GPU")
    parity_txt = ""
    if cpp_metrics and "parity" in cpp_metrics:
        p = cpp_metrics["parity"]
        parity_txt = f" | C++ vs PyTorch CosineSim={p['cosine_similarity']:.5f}, ScoreDiff={p['score_abs_diff']:.4f}"
    out = add_banner(canvas, f"Throughput Benchmark on {gpu} (256x256 Tiles)",
                     f"End-to-End Unsupervised Anomaly Detection{parity_txt}")
    cv2.imwrite(out_path, out)


def render_wafer_2048_panel(data_dir: str, res_dir: str, cpp_metrics: dict, out_path: str):
    raw = cv2.imread(os.path.join(data_dir, "highres_2048", "wafer_2048.png"), cv2.IMREAD_GRAYSCALE)
    heat_g = cv2.imread(os.path.join(res_dir, "cpp_wafer_2048_heatmap.pgm"), cv2.IMREAD_GRAYSCALE)
    overlay = cv2.imread(os.path.join(res_dir, "cpp_wafer_2048_overlay.ppm"))
    if raw is None or heat_g is None or overlay is None:
        print("[WARN] Missing C++ 2048x2048 outputs, skipping panel 4")
        return

    sz = (360, 360)
    raw_bgr = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), sz)
    heat_bgr = cv2.resize(cv2.applyColorMap(heat_g, cv2.COLORMAP_INFERNO), sz)
    ov_bgr = cv2.resize(overlay, sz)

    wt = cpp_metrics["wafer_2048_tiling"]
    # Annotate detected defect numbers cleanly on scaled overlay
    sx = sz[0] / 2048.0
    for d in wt["defects"]:
        px = max(4, int(d["x"] * sx) - 8)
        py = max(16, int(d["y"] * sx) - 6)
        cv2.putText(ov_bgr, f"#{d['id']} ({d['peak_score']:.1f})", (px, py),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 255, 255), 1, cv2.LINE_AA)

    panel = hstack_panels([
        add_banner(raw_bgr, "1. Raw 2048x2048 Wafer", "8x8 Multi-Die Grid (64 Tiles)"),
        add_banner(heat_bgr, "2. Stitched TensorRT Heatmap", f"TRT GPU={wt['trt_infer_ms']:.1f}ms | Prep={wt['preprocess_ms']:.1f}ms"),
        add_banner(ov_bgr, "3. C++17 Async Detections", f"Found {wt['num_defects']} defects | Total={wt['total_ms']:.1f}ms ({wt['wafers_per_sec']:.1f} wafers/s)"),
    ])
    cv2.imwrite(out_path, panel)


def main():
    data_dir = os.path.join("data", "wafer_ad")
    res_dir = "results"
    asset_dir = os.path.join("docs", "assets")
    os.makedirs(asset_dir, exist_ok=True)

    with open(os.path.join(res_dir, "python_benchmark_summary.json"), "r", encoding="utf-8") as f:
        py_summary = json.load(f)

    cpp_json = os.path.join(res_dir, "cpp_benchmark_metrics.json")
    cpp_metrics = json.load(open(cpp_json, "r", encoding="utf-8")) if os.path.exists(cpp_json) else None

    render_defect_heatmaps(py_summary, data_dir, res_dir, os.path.join(asset_dir, "01_defect_heatmaps.png"))
    render_escape_overkill(py_summary, res_dir, os.path.join(asset_dir, "02_escape_overkill_curve.png"))
    render_speed_chart(py_summary, cpp_metrics, os.path.join(asset_dir, "03_backend_speedup.png"))
    if cpp_metrics:
        render_wafer_2048_panel(data_dir, res_dir, cpp_metrics, os.path.join(asset_dir, "04_wafer_2048_cpp_tiling.png"))
    print(f"Rendered README visuals into {asset_dir}")


if __name__ == "__main__":
    main()
