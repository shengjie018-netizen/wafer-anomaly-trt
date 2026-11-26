#!/usr/bin/env python3
"""
End-to-End Unsupervised Anomaly Detection Training, Industrial Evaluation,
ONNX Export, and Multi-Backend GPU Benchmark (PyTorch FP32 / ORT-GPU / TensorRT FP16 & INT8).
"""
import argparse
import glob
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.anomaly_models import EfficientADLite, PatchCoreLite


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image(path: str, size: int = 256) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = np.stack([img, img, img], axis=0).astype(np.float32) / 255.0
    return (rgb - IMAGENET_MEAN) / IMAGENET_STD


class NormalWaferDataset(Dataset):
    def __init__(self, folder: str, size: int = 256):
        self.paths = sorted(glob.glob(os.path.join(folder, "*.png")))
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return torch.from_numpy(preprocess_image(self.paths[idx], self.size))


def compute_industrial_metrics(scores: np.ndarray, labels: np.ndarray,
                               maps: np.ndarray, masks: np.ndarray):
    """
    Compute academic (Image/Pixel AUROC) AND semiconductor AOI metrics:
      - Overkill (FPR) @ 0% Escape (100% Defect Recall)
      - Overkill (FPR) @ 2% Escape (98% Defect Recall)
      - Optimal Threshold (F1 / 0-Escape operating point)
    """
    img_auroc = float(roc_auc_score(labels, scores))
    # Pixel AUROC across all test pixels
    flat_maps = maps.reshape(-1)
    flat_masks = (masks.reshape(-1) > 0).astype(np.int32)
    pix_auroc = float(roc_auc_score(flat_masks, flat_maps))

    good_scores = scores[labels == 0]
    def_scores = scores[labels == 1]

    # Threshold guaranteeing 0% Escape (every single defective die caught)
    thresh_zero_escape = float(def_scores.min()) - 1e-6
    overkill_at_0_escape = float((good_scores >= thresh_zero_escape).mean())

    # Threshold allowing <=2% Escape
    q2 = float(np.quantile(def_scores, 0.02)) - 1e-6
    overkill_at_2_escape = float((good_scores >= q2).mean())

    # Midpoint operating threshold between max normal and min defect (or 0-escape threshold)
    best_thresh = float(0.5 * (good_scores.max() + def_scores.min())) if good_scores.max() < def_scores.min() else thresh_zero_escape

    # Sweeping curve points for README visualization
    ts = np.linspace(float(scores.min()) * 0.9, float(scores.max()) * 1.05, 80)
    curve = []
    for t in ts:
        escape = float((def_scores < t).mean())
        overkill = float((good_scores >= t).mean())
        curve.append({"thresh": float(t), "escape": escape, "overkill": overkill})

    return {
        "image_auroc": img_auroc,
        "pixel_auroc": pix_auroc,
        "overkill_at_0_escape": overkill_at_0_escape,
        "overkill_at_2_escape": overkill_at_2_escape,
        "recommended_threshold": best_thresh,
        "good_score_max": float(good_scores.max()),
        "good_score_mean": float(good_scores.mean()),
        "defect_score_min": float(def_scores.min()),
        "defect_score_mean": float(def_scores.mean()),
        "escape_overkill_curve": curve,
    }


@torch.no_grad()
def evaluate_torch_model(predict_fn, test_good_paths, test_def_paths, gt_dir, device):
    scores, labels, maps, masks = [], [], [], []
    t_all = []
    # Warmup
    dummy = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(10):
        _ = predict_fn(dummy)
    torch.cuda.synchronize()

    for p in test_good_paths:
        x = torch.from_numpy(preprocess_image(p)).unsqueeze(0).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        amap, sc = predict_fn(x)
        torch.cuda.synchronize()
        t_all.append((time.perf_counter() - t0) * 1000.0)
        amap_up = F.interpolate(amap, size=(256, 256), mode="bilinear", align_corners=False)
        maps.append(amap_up[0, 0].cpu().numpy())
        masks.append(np.zeros((256, 256), dtype=np.uint8))
        scores.append(float(sc[0].item()))
        labels.append(0)

    for p in test_def_paths:
        x = torch.from_numpy(preprocess_image(p)).unsqueeze(0).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        amap, sc = predict_fn(x)
        torch.cuda.synchronize()
        t_all.append((time.perf_counter() - t0) * 1000.0)
        amap_up = F.interpolate(amap, size=(256, 256), mode="bilinear", align_corners=False)
        maps.append(amap_up[0, 0].cpu().numpy())
        mpath = os.path.join(gt_dir, os.path.basename(p))
        m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
        masks.append((m > 0).astype(np.uint8))
        scores.append(float(sc[0].item()))
        labels.append(1)

    metrics = compute_industrial_metrics(
        np.array(scores), np.array(labels), np.stack(maps), np.stack(masks)
    )
    metrics["avg_latency_b1_ms"] = float(np.mean(t_all))
    metrics["fps_b1"] = 1000.0 / metrics["avg_latency_b1_ms"]
    return metrics, np.stack(maps), np.array(scores), np.array(labels)


def train_efficient_ad(train_loader, device, epochs: int = 35) -> EfficientADLite:
    model = EfficientADLite(feat_dim=128).to(device)
    print("[1/5] Fitting frozen Teacher channel normalization stats on normal wafer dies...")
    model.fit_teacher_stats(train_loader, device)

    opt = torch.optim.AdamW(
        list(model.student.parameters()) + list(model.autoencoder.parameters()),
        lr=2e-3, weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"[2/5] Training EfficientADLite (Student + Global AE) for {epochs} epochs on {device}...")
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.student.train()
        model.autoencoder.train()
        model.teacher.eval()
        loss_st_acc, loss_ae_acc, n = 0.0, 0.0, 0
        for imgs in train_loader:
            imgs = imgs.to(device)
            t_feat = model.teacher_normalized(imgs)
            s_feat = model.student(imgs)
            a_feat = model.autoencoder(imgs)

            # Hard-mining distillation loss (focus on top 10% hardest normal patches + full MSE)
            diff_st = (t_feat - s_feat).pow(2).mean(dim=1)
            q90 = torch.quantile(diff_st.flatten(1), 0.90, dim=1).view(-1, 1, 1)
            loss_st = diff_st.mean() + 0.5 * diff_st[diff_st >= q90].mean()

            loss_ae = (t_feat - a_feat).pow(2).mean()
            loss = loss_st + loss_ae

            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_st_acc += float(loss_st.item())
            loss_ae_acc += float(loss_ae.item())
            n += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | loss_st={loss_st_acc/n:.4f} | loss_ae={loss_ae_acc/n:.4f}")

    model.calibrate_map_scales(train_loader, device)
    print(f"  Training completed in {time.perf_counter() - t0:.1f}s")
    return model


def benchmark_backends(model: EfficientADLite, onnx_path: str, calib_paths,
                       test_good_paths, test_def_paths, gt_dir, models_dir: str, device):
    """Benchmark PyTorch FP32, ONNXRuntime-GPU FP32, TensorRT FP16, and TensorRT INT8."""
    results = {}
    batch_sizes = [1, 8, 16]

    # 1. PyTorch FP32 throughput
    model.eval()
    pt_bench = {}
    for bs in batch_sizes:
        x = torch.randn(bs, 3, 256, 256, device=device)
        with torch.no_grad():
            for _ in range(15):
                _ = model(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 60
            for _ in range(iters):
                _ = model(x)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        pt_bench[f"batch_{bs}"] = {"latency_ms": ms, "throughput_fps": bs * 1000.0 / ms}
    results["pytorch_fp32"] = pt_bench

    # 2. ONNXRuntime-GPU FP32
    try:
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_path, providers=providers)
        ort_bench = {}
        for bs in batch_sizes:
            x_np = np.random.randn(bs, 3, 256, 256).astype(np.float32)
            for _ in range(10):
                _ = sess.run(None, {"input": x_np})
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                _ = sess.run(None, {"input": x_np})
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            ort_bench[f"batch_{bs}"] = {"latency_ms": ms, "throughput_fps": bs * 1000.0 / ms}
        results["onnxruntime_gpu_fp32"] = ort_bench
    except Exception as e:
        print(f"  [WARN] ONNXRuntime-GPU skipped: {e}")

    # 3. TensorRT FP16 & INT8 (via official NVIDIA TensorRT Python API)
    try:
        import tensorrt as trt
        logger = trt.Logger(trt.Logger.WARNING)

        class WaferEntropyCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, img_paths, batch_size=8, cache_file="int8.cache"):
                super().__init__()
                self.paths = img_paths[:64]
                self.bs = batch_size
                self.cache_file = cache_file
                self.idx = 0
                self.buf = torch.empty((batch_size, 3, 256, 256), dtype=torch.float32, device="cuda")

            def get_batch_size(self):
                return self.bs

            def get_batch(self, names):
                if self.idx + self.bs > len(self.paths):
                    return None
                batch_np = np.stack([preprocess_image(p) for p in self.paths[self.idx : self.idx + self.bs]])
                self.idx += self.bs
                self.buf.copy_(torch.from_numpy(batch_np).cuda())
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):
                return open(self.cache_file, "rb").read() if os.path.exists(self.cache_file) else None

            def write_calibration_cache(self, cache):
                with open(self.cache_file, "wb") as f:
                    f.write(cache)

        def build_trt_engine(precision: str, engine_path: str):
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        print("TRT Parse Error:", parser.get_error(i))
                    raise RuntimeError("Failed to parse ONNX")

            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB
            profile = builder.create_optimization_profile()
            profile.set_shape("input", (1, 3, 256, 256), (8, 3, 256, 256), (32, 3, 256, 256))
            config.add_optimization_profile(profile)

            if precision in ("fp16", "int8"):
                config.set_flag(trt.BuilderFlag.FP16)
            if precision == "int8":
                config.set_flag(trt.BuilderFlag.INT8)
                cal_profile = builder.create_optimization_profile()
                cal_profile.set_shape("input", (8, 3, 256, 256), (8, 3, 256, 256), (8, 3, 256, 256))
                config.set_calibration_profile(cal_profile)
                config.int8_calibrator = WaferEntropyCalibrator(
                    calib_paths, batch_size=8, cache_file=os.path.join(models_dir, "wafer_int8.cache")
                )

            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError(f"Failed to build TensorRT {precision} engine")
            with open(engine_path, "wb") as f:
                f.write(serialized)
            runtime = trt.Runtime(logger)
            return runtime.deserialize_cuda_engine(serialized)

        for prec in ("fp16", "int8"):
            epath = os.path.join(models_dir, f"efficient_ad_{prec}.engine")
            print(f"  Building TensorRT {prec.upper()} engine -> {epath} ...")
            engine = build_trt_engine(prec, epath)
            ctx = engine.create_execution_context()
            stream = torch.cuda.Stream()

            # Speed benchmark
            bench = {}
            for bs in batch_sizes:
                ctx.set_input_shape("input", (bs, 3, 256, 256))
                inp = torch.randn(bs, 3, 256, 256, dtype=torch.float32, device="cuda")
                out_map = torch.empty((bs, 1, 64, 64), dtype=torch.float32, device="cuda")
                out_sc = torch.empty((bs,), dtype=torch.float32, device="cuda")
                ctx.set_tensor_address("input", int(inp.data_ptr()))
                ctx.set_tensor_address("anomaly_map", int(out_map.data_ptr()))
                ctx.set_tensor_address("anomaly_score", int(out_sc.data_ptr()))

                for _ in range(20):
                    ctx.execute_async_v3(stream.cuda_stream)
                stream.synchronize()

                iters = 100
                t0 = time.perf_counter()
                for _ in range(iters):
                    ctx.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                bench[f"batch_{bs}"] = {"latency_ms": ms, "throughput_fps": bs * 1000.0 / ms}

            # Accuracy verification on full test set (detect FP16/INT8 quantization drift!)
            ctx.set_input_shape("input", (1, 3, 256, 256))
            inp = torch.empty((1, 3, 256, 256), dtype=torch.float32, device="cuda")
            out_map = torch.empty((1, 1, 64, 64), dtype=torch.float32, device="cuda")
            out_sc = torch.empty((1,), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address("input", int(inp.data_ptr()))
            ctx.set_tensor_address("anomaly_map", int(out_map.data_ptr()))
            ctx.set_tensor_address("anomaly_score", int(out_sc.data_ptr()))

            trt_scores, trt_labels, trt_maps, trt_masks = [], [], [], []
            for p, lbl in [(x, 0) for x in test_good_paths] + [(x, 1) for x in test_def_paths]:
                inp.copy_(torch.from_numpy(preprocess_image(p)).unsqueeze(0).cuda())
                ctx.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                amap_up = F.interpolate(out_map, size=(256, 256), mode="bilinear", align_corners=False)
                trt_maps.append(amap_up[0, 0].cpu().numpy())
                trt_scores.append(float(out_sc[0].item()))
                trt_labels.append(lbl)
                if lbl == 0:
                    trt_masks.append(np.zeros((256, 256), dtype=np.uint8))
                else:
                    m = cv2.imread(os.path.join(gt_dir, os.path.basename(p)), cv2.IMREAD_GRAYSCALE)
                    trt_masks.append((m > 0).astype(np.uint8))

            acc = compute_industrial_metrics(
                np.array(trt_scores), np.array(trt_labels), np.stack(trt_maps), np.stack(trt_masks)
            )
            bench["image_auroc"] = acc["image_auroc"]
            bench["pixel_auroc"] = acc["pixel_auroc"]
            bench["overkill_at_0_escape"] = acc["overkill_at_0_escape"]
            results[f"tensorrt_{prec}"] = bench
            print(f"  TensorRT {prec.upper()}: B1={bench['batch_1']['latency_ms']:.3f}ms ({bench['batch_1']['throughput_fps']:.0f} FPS) "
                  f"| B16={bench['batch_16']['throughput_fps']:.0f} FPS | Img-AUROC={acc['image_auroc']:.4f} | Overkill@0%Esc={acc['overkill_at_0_escape']*100:.1f}%")

    except Exception as e:
        print(f"  [WARN] TensorRT benchmark error: {e}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/wafer_ad")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--use-cached", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    train_ds = NormalWaferDataset(os.path.join(args.data_dir, "train", "good"))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
    test_good = sorted(glob.glob(os.path.join(args.data_dir, "test", "good", "*.png")))
    test_def = sorted(glob.glob(os.path.join(args.data_dir, "test", "defect", "*.png")))
    gt_dir = os.path.join(args.data_dir, "ground_truth", "defect")

    # 1. Train & Evaluate EfficientADLite
    ckpt_path = os.path.join(args.models_dir, "efficient_ad.pth")
    if args.use_cached and os.path.exists(ckpt_path):
        print(f"[1-2/5] Loading cached EfficientADLite checkpoint -> {ckpt_path}")
        eff_model = EfficientADLite(feat_dim=128).to(device)
        eff_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        eff_model = train_efficient_ad(train_loader, device, epochs=args.epochs)
        torch.save(eff_model.state_dict(), ckpt_path)

    print("[3/5] Evaluating EfficientADLite vs PatchCoreLite baseline...")
    eff_model.eval()
    eff_metrics, eff_maps, eff_scores, eff_labels = evaluate_torch_model(
        lambda x: eff_model(x), test_good, test_def, gt_dir, device
    )
    print(f"  EfficientADLite -> Img-AUROC={eff_metrics['image_auroc']:.4f} | Pix-AUROC={eff_metrics['pixel_auroc']:.4f} "
          f"| Overkill@0%Escape={eff_metrics['overkill_at_0_escape']*100:.1f}% | B1={eff_metrics['avg_latency_b1_ms']:.2f}ms")

    # Baseline comparison: PatchCoreLite
    pc_model = PatchCoreLite(coreset_ratio=0.10).to(device)
    pc_model.fit(train_loader, device)
    pc_metrics, _, _, _ = evaluate_torch_model(
        lambda x: pc_model.predict(x), test_good, test_def, gt_dir, device
    )
    print(f"  PatchCoreLite   -> Img-AUROC={pc_metrics['image_auroc']:.4f} | Pix-AUROC={pc_metrics['pixel_auroc']:.4f} "
          f"| Overkill@0%Escape={pc_metrics['overkill_at_0_escape']*100:.1f}% | B1={pc_metrics['avg_latency_b1_ms']:.2f}ms")

    # 2. Export Dynamic-Batch ONNX
    onnx_path = os.path.join(args.models_dir, "efficient_ad_dynamic.onnx")
    print(f"[4/5] Exporting dynamic-batch ONNX -> {onnx_path} ...")
    dummy = torch.randn(1, 3, 256, 256, device=device)
    torch.onnx.export(
        eff_model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["anomaly_map", "anomaly_score"],
        dynamic_axes={"input": {0: "batch"}, "anomaly_map": {0: "batch"}, "anomaly_score": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    # Save exact reference input/output sample for C++ TensorRT numerical parity unit test!
    ref_img_path = test_def[0]
    ref_in = preprocess_image(ref_img_path)[None, ...]  # [1, 3, 256, 256]
    with torch.no_grad():
        ref_map, ref_score = eff_model(torch.from_numpy(ref_in).to(device))
    ref_in.astype(np.float32).tofile(os.path.join(args.results_dir, "parity_input.bin"))
    ref_map.cpu().numpy().astype(np.float32).tofile(os.path.join(args.results_dir, "parity_ref_map.bin"))
    ref_score.cpu().numpy().astype(np.float32).tofile(os.path.join(args.results_dir, "parity_ref_score.bin"))

    # Save sample qualitative defect predictions for README visualization
    sample_indices = []
    seen_types = set()
    for i, p in enumerate(test_def):
        tname = os.path.basename(p).rsplit("_", 1)[0]
        if tname not in seen_types:
            seen_types.add(tname)
            sample_indices.append((tname, p, len(test_good) + i))
    np.save(os.path.join(args.results_dir, "eff_test_maps.npy"), eff_maps)
    np.save(os.path.join(args.results_dir, "eff_test_scores.npy"), eff_scores)
    np.save(os.path.join(args.results_dir, "eff_test_labels.npy"), eff_labels)

    # 3. Multi-Backend GPU Benchmark (PyTorch FP32 / ORT-GPU / TensorRT FP16 & INT8)
    print("[5/5] Running multi-backend GPU benchmarks (PyTorch / ORT-GPU / TensorRT FP16 & INT8)...")
    backend_bench = benchmark_backends(
        eff_model, onnx_path, train_ds.paths, test_good, test_def, gt_dir, args.models_dir, device
    )

    summary = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "efficient_ad": {k: v for k, v in eff_metrics.items() if k != "escape_overkill_curve"},
        "patchcore_baseline": {k: v for k, v in pc_metrics.items() if k != "escape_overkill_curve"},
        "escape_overkill_curve": eff_metrics["escape_overkill_curve"],
        "backend_benchmarks": backend_bench,
        "recommended_threshold": eff_metrics["recommended_threshold"],
        "sample_defects": [{"type": t, "path": p, "map_idx": idx} for (t, p, idx) in sample_indices],
    }
    out_json = os.path.join(args.results_dir, "python_benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll Python training/export/TensorRT benchmarks saved to {out_json}")


if __name__ == "__main__":
    main()
