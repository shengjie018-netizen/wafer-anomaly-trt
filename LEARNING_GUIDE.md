# 半导体无监督异常检测 + TensorRT C++17 部署实战学习指南

这份指南对应你的**简历【项目 2】**，专为半导体 AOI / 工业视觉算法工程师的**深度学习落地与高性能推理部署**面试打造。建议沿用与项目 1 相同的 **“先跑通看实测指标 → 再逐模块倒推原理 → 动手改造与手撕关键代码”** 闭环学习法。

---

## 一、6 周学习与改造路线（每周约 15 小时）

| 周次 | 核心主题 | 精读文件 | 必须完成的动手验证 |
| :--- | :--- | :--- | :--- |
| **Week 1** | 无监督异常检测范式对比 | `python/models/anomaly_models.py`, `python/data/wafer_ad_dataset.py` | 跑通数据生成、训练与评测；搞懂为什么工业缺陷检测必须用“仅正样本训练”，以及 **PatchCore vs EfficientAD** 的精度/部署权衡 |
| **Week 2** | 工业评测指标与阈值标定 | `python/train_export_bench.py` | 理解 `Image-AUROC` / `Pixel-AUROC` 与产线红线指标 **Overkill @ 0% Escape（零漏检过杀率）** 的换算关系，学会画 Escape-Overkill 曲线 |
| **Week 3** | ONNX 动态导出与 FP16/INT8 量化 | `python/train_export_bench.py` | 吃透 `dynamic_axes` 动态 Batch 导出、TensorRT `OptimizationProfile` (`MIN/OPT/MAX`)、以及 `IInt8EntropyCalibrator2`（熵校准）的底层原理与精度掉点排查 |
| **Week 4** | TensorRT 10/11 C++17 推理引擎 | `cpp/include/trt_anomaly/trt_engine.hpp`, `cpp/src/trt_engine.cpp` | 吃透 `IBuilder` / `IRuntime` / `ICudaEngine` / `IExecutionContext` 生命周期、`setTensorAddress` + `enqueueV3`、**Pinned Memory（锁页内存）**与显存预分配 |
| **Week 5** | 多流异步与 2048×2048 大图切块流水线 | `cpp/include/trt_anomaly/tiling_pipeline.cpp` | 吃透 2-Stream 异步重叠（H2D / Compute / D2H）、`2048×2048` 大图切块（Tiling）与结果无缝拼接、数值一致性校验（PyTorch vs C++ TRT） |
| **Week 6** | 真实数据集迁移与面试模拟 | 本文件下方 15 道面试题 | 把 `data/wafer_ad` 替换成 **MVTec AD (`transistor` / `grid` / `metal_nut`)** 真实工业图像重新训练并导出部署，口述完整 15 问 |

---

## 二、5 个核心动手挑战（把代码真正内化成自己的）

1. **挑战 1（无监督模型消融）**：
   在 `EfficientADLite.forward()` 里分别关闭 `ae_map`（只留 Student-Teacher）和关闭 `st_map`（只留 Autoencoder），重跑测试集，观察 **`missing_pad`（逻辑结构缺失）** 和 **`micro_scratch`（局部细微划痕）** 各自的 AUROC 变化——面试官问你“为什么不能只用 Student-Teacher 或只用 Autoencoder”时，你直接甩出亲手跑的消融数据！
2. **挑战 2（C++17 TensorRT 引擎手撕）**：
   清空 `cpp/src/trt_engine.cpp` 中的 `load()` 和 `enqueue_batch_async()`，自己重写反序列化、锁页内存 `cudaMallocHost` 分配、绑定张量地址 `setTensorAddress` 与异步推理 `enqueueV3`，直到数值一致性 `CosineSim > 0.9999` 通过。
3. **挑战 3（锁页内存对比实验）**：
   把 `cudaMallocHost` 临时改成普通 `malloc`/`std::vector`，重跑 `benchmark_throughput(16, 2)`，记录 H2D+D2H 吞吐掉速幅度，深刻理解 DMA 零拷贝传输机制。
4. **挑战 4（切块重叠与 Hann 加权融合）**：
   在 `tiling_pipeline.cpp` 里把 `stride` 从 `256` 改为 `224`（32 px 重叠区），并把均匀权重 `1.0f` 升级为 2D Hann 中心加权，消除缺陷恰好落在两个 tile 边界时的漏检问题。
5. **挑战 5（真实数据集 MVTec AD 迁移）**：
   下载 MVTec AD 的 `transistor` 和 `grid` 类别，直接通过 `--data-dir` 喂给 `train_export_bench.py`，把真实芯片/网格数据的 AUROC 与 C++ TensorRT 耗时追加进 README。

---

## 三、半导体 AI 视觉与 TensorRT 部署面试高频 15 问

### A. 工业无监督异常检测算法
1. **半导体产线为什么大量用无监督异常检测，而不是直接标数据训 YOLO / 分割？**
   * 答：① 产线良率高达 99%+，新工艺冷启动阶段几乎没有缺陷样本；② 缺陷形态千奇百怪（长尾/未知缺陷），有监督分类器对未见过的新缺陷直接漏检（Escape）；③ 仅用海量良品（Normal-Only）建模正常分布，任何偏离正常流形的区域都能检出。
2. **PatchCore 和 EfficientAD（Student-Teacher + AE）在产线落地怎么选？**
   * 答：PatchCore 靠 k-center 采样的记忆库（Memory Bank）+ 最近邻搜索（kNN），小样本静态精度极高，但检索显存大、难以内嵌进纯 TensorRT 图里，高吞吐产线延迟受限；EfficientAD 全程纯卷积前向，可直接编译进单个 TensorRT FP16/INT8 `.engine`，吞吐高一个数量级，极适合高速在线 AOI。
3. **EfficientAD 里为什么同时需要 Student-Teacher 分支和 Autoencoder 分支？**
   * 答：Student 感受野小，专精捕捉**局部高频结构异常**（划痕、颗粒、针孔）；Autoencoder 经过极窄瓶颈层（`8×8`），被迫记住整颗 Die 的**全局逻辑布局**，专精捕捉“局部纹理很正常但全局缺了一块”的**逻辑异常**（如缺少焊盘 `missing_pad`、错位）。
4. **为什么在训练 EfficientAD 时要先对 Teacher 特征做通道均值方差归一化，并在推理前对两支异常图做 99.5% 分位数标定？**
   * 答：不同通道量纲悬殊，直接 MSE 会被少数高幅值通道主导；同样，Student 与 AE 的残差分布尺度不同，必须用正常集高分位数（`q99.5`）把两张异常图归一化到同一量纲后再加权融合。
5. **产线为什么不看 mAP/F1，而死盯“Overkill @ 0% Escape”？**
   * 答：一片晶圆价值数千至数万美元，漏检（Escape）流到下游封装测试会造成整批报废和客户索赔，因此产线往往先钉死**零漏检红线（Recall = 100%）**，再在此约束下尽可能压低过杀率（Overkill），减少人工复判（ADC/VRS）机台负担。

### B. ONNX 与 TensorRT 量化/优化
6. **TensorRT 为什么能比 PyTorch 快 3~6 倍？底层做了哪几件核心优化？**
   * 答：① **层融合（Layer & Tensor Fusion）**：把 `Conv + BN + ReLU` 甚至分支拼接融合成单个 CUDA Kernel，大幅减少显存读写（Memory-Bound 变 Compute-Bound）；② **精度校准（FP16/INT8 Tensor Cores）**：算力翻 2~4 倍、带宽减半；③ **Kernel 自动调优（Auto-Tuning）**：针对当前具体 GPU 架构（如 RTX 4070 SUPER Ada Lovelace）实测选择最优 cuDNN/cuBLAS 战术；④ **静态显存复用（Memory Pool）**：推理期零动态分配。
7. **INT8 量化里的 Entropy Calibration v2（熵校准）是怎么工作的？怎么防止 INT8 精度崩塌？**
   * 答：用一批代表性正常校准图跑 FP32 收集每层激活直方图，寻找截断阈值 $|T|$ 使得量化后的 INT8 分布与原 FP32 分布的 **KL 散度（相对熵）最小**。对于异常检测模型，若某些关键层（如最终异常残差计算层或特征归一化层）对动态范围极其敏感，应通过混合精度（敏感层强制回退 FP16）防止掉点。
8. **Dynamic Shape（动态 Batch）在 TensorRT 中怎么配置？`MIN / OPT / MAX` 分别起什么作用？**
   * 答：通过 `IOptimizationProfile::setDimensions` 设置。TensorRT 构建引擎时会以 `OPT` 形状为主要目标调优 Kernel 战术，同时保证 `[MIN, MAX]` 内任意输入合法运行；推理前通过 `context->setInputShape()` 动态指定本次真实 Batch（如大图切块最后一批不足 16 张的尾批）。

### C. C++17 高性能推理与系统工程
9. **TensorRT 10/11 的 `enqueueV3` 相比旧版 `enqueueV2` 有什么变化？**
   * 答：废弃了按整数索引传 `void* bindings[]` 的易错做法，改用按张量名显式绑定 `context->setTensorAddress("input", d_input)` + `setInputShape(...)` + `enqueueV3(stream)`，动态多分支模型更安全清晰。
10. **为什么你的 C++ 引擎里专门用 `cudaMallocHost`（Pinned Memory 锁页内存）而不是 `std::vector`？**
    * 答：普通分页内存（Pageable）做 `cudaMemcpyAsync` 时，CUDA 驱动必须先在 CPU 侧临时拷贝一份到隐式锁页缓冲区再走 PCIe DMA，导致异步拷贝退化成同步阻塞；使用 `cudaMallocHost` 锁定物理页后，GPU DMA 引擎直接异步直读，真正实现 H2D / Compute / D2H 多流并行重叠。
11. **单 Stream 和双 Stream（Multi-Stream）异步流水线为什么能提高吞吐？需要注意什么坑？**
    * 答：单 Stream 内 H2D、Kernel、D2H 严格串行；双 Stream 下，Stream 1 跑 GPU 推理的同时 Stream 0 可以并行做 D2H 回传或下一批 H2D 传输。**核心坑**：每个 Stream 必须拥有**独立的 `IExecutionContext` 和独立的显存/锁页缓冲区**，绝不能两个 Stream 共用同一个 Context 或覆盖同一块显存！
12. **高分辨率晶圆图（`2048×2048` / `4096×4096`）如果直接 Resize 到 `256×256` 会怎样？切块推理（Tiling）有什么工程细节？**
    * 答：直接缩图会让 `3~5 px` 的微米级颗粒/划痕直接消失导致 100% 漏检。必须切块（Tiling）成 `256×256` 小图组 Batch 送入 TensorRT；实际产线还需设置重叠步长（Overlap Stride）+ 中心加权融合防止块边界截断缺陷。
13. **C++ 部署完 TensorRT 后，怎么验证部署没有写错（比如预处理通道序/归一化/对齐 Bug）？**
    * 答：做**端到端数值一致性校验（Numerical Parity Test）**——固定同一份预处理后的 `.bin` 输入张量，分别跑 PyTorch FP32 和 C++ TensorRT FP16，校验输出热力图的 MAE 与余弦相似度（本项目实测 `CosineSim > 0.999`）。一旦误差大，优先排查：RGB/BGR 顺序、HWC vs NCHW 排布、均值方差顺序、以及 FP16 溢出。
14. **为什么你把 `2048×2048` 切块的预处理直接写进 `pinned_input_ptr()` 里？**
    * 答：省去一次 `CPU temp buffer -> Pinned buffer` 的大内存拷贝（Zero-Copy Packing），降低 CPU L3 缓存污染和预处理延迟。
15. **项目 1（传统视觉）和项目 2（深度学习 TensorRT）在真实半导体 AOI 机台里怎么串联？**
    * 答：真实产线就是**“传统 + DL 级联架构”**：① 先用项目 1 的**金字塔形状匹配 + Guizar-Sicairos 亚像素对齐**把歪斜晶圆精准摆正并裁出 Die ROI；② 高对比度规则尺寸用项目 1 的**亚像素几何量测**出微米级 GR&R；③ 复杂纹理表面缺陷同时送入项目 2 的 **TensorRT FP16 无监督异常检测**，检出未知划痕/颗粒/缺焊盘，最后用规则/面积过滤压低过杀。
