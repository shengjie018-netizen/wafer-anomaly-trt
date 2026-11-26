#!/usr/bin/env python3
"""
Synthetic Semiconductor Wafer / IC Die Unsupervised Anomaly Detection Dataset Generator.

Generates:
  - train/good/          : 120 defect-free normal wafer dies (with realistic lighting/noise/jitter)
  - test/good/           : 50 defect-free test dies (for Overkill / False Positive Rate evaluation)
  - test/defect/         : 50 defective dies spanning 5 semiconductor defect types
  - ground_truth/defect/ : Exact pixel-level binary masks for Pixel-AUROC & Escape evaluation
  - highres_2048/        : 2048x2048 multi-die wafer image + GT mask for C++ TensorRT Tiling benchmark
"""
import argparse
import json
import os
import cv2
import numpy as np


def render_base_wafer_die(size: int = 256) -> np.ndarray:
    """Create a realistic bright-field silicon die template with interconnects, pads, and macro."""
    img = np.full((size, size), 58.0, dtype=np.float32)

    # Periodic metal interconnect bus lines
    for x in range(16, size - 12, 16):
        cv2.rectangle(img, (x, 14), (x + 3, size - 14), 148.0, -1)
    for y in range(16, size - 12, 16):
        cv2.rectangle(img, (14, y), (size - 14, y + 3), 148.0, -1)

    # Perimeter aluminum bond pads
    for k in range(26, size - 30, 30):
        cv2.rectangle(img, (k, 20), (k + 14, 34), 208.0, -1)
        cv2.rectangle(img, (k, size - 35), (k + 14, size - 21), 208.0, -1)

    # Central SRAM/Logic macro block + alignment cross
    c0, c1 = size // 3, size - size // 3
    cv2.rectangle(img, (c0, c0), (c1, c1), 98.0, -1)
    for y in range(c0 + 8, c1 - 6, 10):
        cv2.rectangle(img, (c0 + 8, y), (c1 - 8, y + 3), 178.0, -1)
    mid = size // 2
    cv2.line(img, (mid, mid - 16), (mid, mid + 16), 232.0, 2)
    cv2.line(img, (mid - 16, mid), (mid + 16, mid), 232.0, 2)

    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return img


def apply_realistic_optics(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle real-world wafer scanner variation (sub-pixel jitter, illumination, noise)."""
    h, w = base.shape
    dx = float(rng.uniform(-1.2, 1.2))
    dy = float(rng.uniform(-1.2, 1.2))
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    out = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Slight illumination gain + shading gradient + camera readout noise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gain = float(rng.uniform(0.92, 1.08))
    offset = float(rng.uniform(-8.0, 8.0))
    grad_x = float(rng.uniform(-0.06, 0.06))
    grad_y = float(rng.uniform(-0.06, 0.06))
    shading = gain + grad_x * (xx / w - 0.5) + grad_y * (yy / h - 0.5)
    out = out * shading + offset + rng.normal(0.0, 2.5, size=(h, w)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def inject_defect(base: np.ndarray, defect_type: str, rng: np.random.Generator):
    """Inject a realistic semiconductor defect and return (defective_float_img, binary_mask_u8)."""
    h, w = base.shape
    img = base.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    if defect_type == "micro_scratch":
        x1 = int(rng.integers(36, w - 80))
        y1 = int(rng.integers(42, h - 80))
        length = int(rng.integers(26, 52))
        ang = float(rng.uniform(0, np.pi))
        x2 = int(np.clip(x1 + length * np.cos(ang), 20, w - 20))
        y2 = int(np.clip(y1 + length * np.sin(ang), 20, h - 20))
        val = float(rng.choice([245.0, 18.0]))
        cv2.line(img, (x1, y1), (x2, y2), val, 2)
        cv2.line(mask, (x1, y1), (x2, y2), 255, 3)

    elif defect_type == "bright_particle":
        cx = int(rng.integers(36, w - 36))
        cy = int(rng.integers(44, h - 44))
        r = int(rng.integers(4, 8))
        cv2.circle(img, (cx, cy), r, float(rng.uniform(232.0, 252.0)), -1)
        cv2.circle(mask, (cx, cy), r + 1, 255, -1)

    elif defect_type == "dark_pit":
        cx = int(rng.integers(40, w - 40))
        cy = int(rng.integers(44, h - 44))
        r = int(rng.integers(4, 8))
        cv2.circle(img, (cx, cy), r, float(rng.uniform(8.0, 24.0)), -1)
        cv2.circle(mask, (cx, cy), r + 1, 255, -1)

    elif defect_type == "missing_pad":
        # Remove one of the top or bottom aluminum bond pads
        pad_xs = list(range(26, w - 30, 30))
        px = int(rng.choice(pad_xs))
        py = int(rng.choice([20, h - 35]))
        cv2.rectangle(img, (px - 1, py - 1), (px + 15, py + 15), 58.0, -1)
        cv2.rectangle(mask, (px, py), (px + 14, py + 14), 255, -1)

    elif defect_type == "bridge_short":
        # Metallic bridge shorting two adjacent vertical interconnects
        xs = list(range(32, w - 48, 16))
        bx = int(rng.choice(xs))
        by = int(rng.integers(50, h - 60))
        cv2.rectangle(img, (bx, by), (bx + 18, by + 6), 230.0, -1)
        cv2.rectangle(mask, (bx, by), (bx + 18, by + 6), 255, -1)

    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return img, mask


def save_pgm(path: str, img_u8: np.ndarray) -> None:
    h, w = img_u8.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(img_u8.tobytes())


def generate_dataset(out_dir: str, num_train: int = 120, num_test_good: int = 50,
                     num_test_defect: int = 50, seed: int = 2026):
    rng = np.random.default_rng(seed)
    base = render_base_wafer_die(256)

    dirs = [
        os.path.join(out_dir, "train", "good"),
        os.path.join(out_dir, "test", "good"),
        os.path.join(out_dir, "test", "defect"),
        os.path.join(out_dir, "ground_truth", "defect"),
        os.path.join(out_dir, "highres_2048"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    # 1. Normal-only training set
    for i in range(num_train):
        img = apply_realistic_optics(base, rng)
        cv2.imwrite(os.path.join(out_dir, "train", "good", f"good_{i:03d}.png"), img)

    # 2. Normal test set
    for i in range(num_test_good):
        img = apply_realistic_optics(base, rng)
        cv2.imwrite(os.path.join(out_dir, "test", "good", f"good_{i:03d}.png"), img)

    # 3. Defective test set with exact pixel masks
    defect_types = ["micro_scratch", "bright_particle", "dark_pit", "missing_pad", "bridge_short"]
    meta = []
    for i in range(num_test_defect):
        dtype = defect_types[i % len(defect_types)]
        def_f, mask = inject_defect(base, dtype, rng)
        # Apply identical sub-pixel jitter to mask & image so GT stays pixel-aligned
        dx = float(rng.uniform(-1.0, 1.0))
        dy = float(rng.uniform(-1.0, 1.0))
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        def_w = cv2.warpAffine(def_f, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask_w = cv2.warpAffine(mask, M, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        gain = float(rng.uniform(0.93, 1.07))
        offset = float(rng.uniform(-7.0, 7.0))
        img_u8 = np.clip(def_w * gain + offset + rng.normal(0.0, 2.5, (256, 256)), 0, 255).astype(np.uint8)

        fname = f"{dtype}_{i:03d}.png"
        cv2.imwrite(os.path.join(out_dir, "test", "defect", fname), img_u8)
        cv2.imwrite(os.path.join(out_dir, "ground_truth", "defect", fname), mask_w)
        meta.append({"file": fname, "type": dtype})

    # 4. High-Resolution 2048x2048 Multi-Die Wafer Frame (8x8 grid of 256x256 dies)
    # Used directly by the C++17 TensorRT Tiling Pipeline benchmark!
    wafer = np.zeros((2048, 2048), dtype=np.uint8)
    wafer_mask = np.zeros((2048, 2048), dtype=np.uint8)
    injected_tiles = {
        (1, 2): "micro_scratch",
        (2, 5): "missing_pad",
        (4, 3): "bright_particle",
        (5, 6): "bridge_short",
        (6, 1): "dark_pit",
    }
    hr_defects = []
    for r in range(8):
        for c in range(8):
            y0, x0 = r * 256, c * 256
            if (r, c) in injected_tiles:
                dtype = injected_tiles[(r, c)]
                def_f, m = inject_defect(base, dtype, rng)
                tile_u8 = np.clip(def_f * float(rng.uniform(0.95, 1.05)) + rng.normal(0.0, 2.2, (256, 256)), 0, 255).astype(np.uint8)
                wafer[y0 : y0 + 256, x0 : x0 + 256] = tile_u8
                wafer_mask[y0 : y0 + 256, x0 : x0 + 256] = m
                ys, xs = np.where(m > 0)
                hr_defects.append({
                    "tile": [r, c],
                    "type": dtype,
                    "bbox": [int(x0 + xs.min()), int(y0 + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                })
            else:
                wafer[y0 : y0 + 256, x0 : x0 + 256] = apply_realistic_optics(base, rng)

    hr_dir = os.path.join(out_dir, "highres_2048")
    cv2.imwrite(os.path.join(hr_dir, "wafer_2048.png"), wafer)
    save_pgm(os.path.join(hr_dir, "wafer_2048.pgm"), wafer)
    cv2.imwrite(os.path.join(hr_dir, "wafer_2048_mask.png"), wafer_mask)
    with open(os.path.join(hr_dir, "wafer_2048_gt.json"), "w", encoding="utf-8") as f:
        json.dump(hr_defects, f, indent=2)

    with open(os.path.join(out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"train_good": num_train, "test_good": num_test_good, "test_defect": meta}, f, indent=2)

    print(f"Generated Wafer AD dataset in {out_dir}: {num_train} train, {num_test_good} good test, {num_test_defect} defect test, + 2048x2048 wafer frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/wafer_ad")
    args = parser.parse_args()
    generate_dataset(args.out_dir)
