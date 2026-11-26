# Wafer Unsupervised Anomaly Detection & TensorRT C++17 Inference Engine

面向**半导体晶圆 / IC 芯片表面缺陷检测（AOI）**的高吞吐工业深度学习与 **TensorRT 10.9 C++17** 部署框架。
针对半导体产线“**良品率极高、缺陷样本稀缺、未知缺陷层出不穷、要求零漏检且高吞吐**”的真实痛点，本项目完整实现了从**仅正样本无监督训练（EfficientAD-Lite vs PatchCore-Lite）→ 动态 Batch ONNX 导出 → TensorRT FP16/INT8 熵校准量化 → Modern C++17 多流异步推理与 `2048×2048` 大图切块流水线**的端到端工业落地闭环。

---

## 一、实测精度与多后端 GPU 加速基准（NVIDIA GeForce RTX 4070 SUPER）

### 1. 无监督异常检测算法对比（仅使用 120 张正常晶圆 Die 训练，测试集含 5 类未知缺陷）
> 测试缺陷覆盖：**微划痕 (`micro_scratch`)、亮颗粒 (`bright_particle`)、暗坑 (`dark_pit`)、缺失焊盘 (`missing_pad`)、金属桥连短路 (`bridge_short`)**。

| 算法模型 | Image-AUROC | Pixel-AUROC | **Overkill @ 0% Escape（零漏检过杀率）** | TensorRT 端到端部署友好度 |
| :--- | :---: | :---: | :---: | :--- |
| **PatchCore-Lite** (ResNet18 Coreset + kNN) | `0.9884` | `0.9964` | `58.0%`（逻辑缺焊盘偏弱） | 依赖外部记忆库检索，难单图固化 |
| **EfficientAD-Lite** (Student-Teacher + Global AE) | **`1.0000`** | **`0.9989`** | **`0.0%`**（正常上限 `0.91` vs 缺陷下限 `1.21`） | **100% 纯卷积图，单 Engine 固化** |

### 2. 多推理后端与精度量化实测（`256×256` Tile，RTX 4070 SUPER）

| 推理后端 & 精度 | Batch 1 延迟 / 吞吐 | Batch 8 吞吐 | Batch 16 吞吐 | 相对 PyTorch 加速比 | Image-AUROC / Overkill@0%Esc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch 2.6 FP32** | `5.79 ms` / `173 FPS` | `378 FPS` | `339 FPS` | `1.00×` | `1.0000` / `0.0%` |
| **ONNXRuntime-GPU FP32** | `6.37 ms` / `157 FPS` | `390 FPS` | `361 FPS` | `1.06×` | `1.0000` / `0.0%` |
| **TensorRT 10.9 FP16 (Python)** | `1.75 ms` / `573 FPS` | `1,734 FPS` | `1,545 FPS` | **`4.56×`** | **`1.0000` / `0.0%`** |
| **TensorRT 10.9 INT8 (Entropy Calib v2)** | `2.10 ms` / `476 FPS` | `3,347 FPS` | **`3,266 FPS`** | **`9.63×`** | **`1.0000` / `0.0%`（零掉点）** |
| **TensorRT 10.9 FP16 (C++17 引擎, WSL2)** | `2.35 ms` / `426 FPS` | **`1,536 FPS`** | `1,465 FPS` | **`4.32×`** | **与 PyTorch 余弦相似度 `1.00000`** |

### 3. C++17 高分辨率 `2048×2048` 整片晶圆切块流水线（64 Tiles, 2-Stream 异步）
* **数值一致性校验（C++ TensorRT FP16 vs PyTorch FP32）**：得分绝对误差 **`0.00018`**，热力图 MAE **`0.00044`**，余弦相似度 **`1.00000`**。
* **端到端耗时**：**`73.28 ms / 晶圆`（`13.65 wafers/sec`）**，其中 CPU 零拷贝锁页打包 `5.05 ms` | TensorRT GPU `20.80 ms` | 拼接与连通域后处理 `33.56 ms`。
* **检出表现**：在 `64` 颗 Die（`5` 颗缺陷 + `59` 颗正常）上精确检出 **`5/5` 缺陷（0 漏检、0 过杀）**。

---

## 二、可视化实测效果

### 1. 五类半导体缺陷无监督像素级定位（仅正样本训练）
![Defect Heatmaps](docs/assets/01_defect_heatmaps.png)

### 2. 工业评测指标：异常分分布与 Escape-Overkill 曲线
![Escape Overkill Curve](docs/assets/02_escape_overkill_curve.png)

### 3. RTX 4070 SUPER 多后端吞吐对比（PyTorch / ORT-GPU / TensorRT FP16 & INT8 / C++17）
![Backend Speedup](docs/assets/03_backend_speedup.png)

### 4. C++17 TensorRT `2048×2048` 多 Die 整片晶圆切块异步检测
![Wafer 2048 C++ Tiling](docs/assets/04_wafer_2048_cpp_tiling.png)

---

## 三、工程架构与核心技术亮点

```text
wafer-anomaly-trt/
├── README.md
├── LEARNING_GUIDE.md                   # 6 周学习改造路线 + 5 大手撕挑战 + 15 道 TensorRT/AOI 面试题
├── python/
│   ├── data/wafer_ad_dataset.py        # 合成晶圆异常检测集（含 5 类真值掩码 + 2048x2048 整片图）
│   ├── models/anomaly_models.py        # EfficientADLite (ST+AE 融合 ONNX 化) & PatchCoreLite 基准
│   ├── train_export_bench.py           # 正样本训练、AUROC/Overkill评测、ONNX 导出、TRT FP16/INT8 校准
│   └── visualize_results.py            # 生成高对比度 README 评测图
└── cpp/
    ├── CMakeLists.txt                  # 标准 CMake 构建（支持 Linux / WSL2 / Windows）
    ├── Makefile                        # WSL2 / Linux 一键快速编译
    ├── include/trt_anomaly/
    │   ├── trt_engine.hpp              # TensorRT 10/11 RAII 封装、Pinned Memory、多 Stream enqueueV3
    │   └── tiling_pipeline.hpp         # 2048x2048 切块打包、异步流水线、拼接与 BFS 缺陷提取
    └── src/
        ├── trt_engine.cpp
        ├── tiling_pipeline.cpp
        └── main_trt_demo.cpp           # C++ 在线建引擎 + 数值对齐校验 + 多流压测 + 整片检测 CLI
```

**关键工程亮点**：
* **TensorRT 10/11 原生现代 API**：完整采用 `setInputShape` + `setTensorAddress` + `enqueueV3(stream)`，支持动态 Batch `OptimizationProfile (MIN=1, OPT=16, MAX=32)`。
* **零逐帧分配与锁页直写（Zero-Copy Pinned Packing）**：预先通过 `cudaMallocHost` 与 `cudaMalloc` 分配各 Stream 独立缓冲区，切块预处理直接写入锁页内存供 GPU DMA 异步读取。
* **双 Stream 异步重叠流水线**：多批 `256×256` Tile 在 2 条独立 `cudaStream_t` 与独立 `IExecutionContext` 间交替下发，将 CPU 打包、GPU 推理与后处理拼接流水化。

---

## 四、快速复现指南

### 1. Python 端：生成数据 → 训练 → 导出 ONNX → FP16/INT8 压测
```bash
# 依赖: torch (CUDA), torchvision, onnx, onnxruntime-gpu, tensorrt-cu12, opencv-python, scikit-learn
python python/data/wafer_ad_dataset.py --out-dir data/wafer_ad
python python/train_export_bench.py --data-dir data/wafer_ad --models-dir models --results-dir results
```
> 亦支持直接将 `--data-dir` 指向 **MVTec AD**（如 `transistor` / `grid` / `metal_nut`）真实工业数据集目录。

### 2. C++17 端：编译并运行 TensorRT 推理与 `2048×2048` 整片检测（Linux / WSL2）
```bash
cd cpp
make -j
./build/trt_anomaly_demo .. 1.15
```

### 3. 生成可视化结果图
```bash
python python/visualize_results.py
```

---

## 配套系列项目（半导体 AOI 双核简历组合）
* **项目 1（纯传统视觉 + 亚像素量测 + 频域/D2D + Modern C++17）**：[wafer-aoi-metrology](https://github.com/shengjie018-netizen/wafer-aoi-metrology)
* **项目 2（本仓库：无监督异常检测 + TensorRT 10.9 C++17 部署）**：`wafer-anomaly-trt`
* 详细原理拆解与面试题库见 **[LEARNING_GUIDE.md](LEARNING_GUIDE.md)**。
