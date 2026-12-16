# SG-VLA：语义-几何解耦的视觉-语言-动作策略模型

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="docs/EXPERIMENT_REPORT.md">完整技术与实验报告</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.9%20%7C%20CUDA%2013.0-ee4c2c.svg">
  <img alt="LIBERO" src="https://img.shields.io/badge/LIBERO-97.35%25-16a34a.svg">
  <img alt="LIBERO-Plus" src="https://img.shields.io/badge/LIBERO--Plus-86.09%25%20(Macro--7%2086.89%25)-1d4ed8.svg">
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-slate.svg">
</p>

**SG-VLA**（*Semantic-Geometric Decoupled Vision-Language-Action Policy*）是一个基于 **Qwen3.5-2B**、**DINOv2-Large**、**V-JEPA 2.1** 与 **Wan2.2-TI2V-5B 初始化的 30 层 Flow-Matching 动作专家** 构建的 3.39B（可训练 2.88B）具身操作策略模型。

通过在架构层面严格实现 **高层语义意图** 与 **底层空间几何 / 物理动态表征** 的解耦，SG-VLA 彻底消除了动作头通过 VLM 视觉 Patch 走捷径导致的过拟合问题：在 **LIBERO-Plus** 七大分布外（OOD）扰动评测中取得 **86.09% Overall / 86.89% Macro-7**（较官方 Copper-Policy 基线提升 **+4.58%**，在最难 Level-5 扰动下领先 **+9.38%**），并在标准 **LIBERO** 基准上达到 **97.35%**（`1947/2000`）。

<p align="center">
  <img src="docs/figures/architecture.png" alt="SG-VLA 架构图" width="100%">
</p>

---

## 核心设计：语义-几何解耦（Semantic-Geometric Decoupling）

当多模态大模型（VLM）直接向连续动作扩散头开放全序列 Cross-Attention 时，动作头容易跳过语言指令，直接利用 VLM 的稠密视觉 Patch 拟合训练集中的背景纹理、相机视角与机械臂初始姿态，导致分布外泛化急剧下降。

SG-VLA 通过四条职责正交的信息通路打破这一瓶颈：

1. **解耦语义主干（`Qwen3.5-2B` + $K=8$ 可学习语义意图查询）**  
   将双视角 RGB 与自然语言指令送入 Qwen3.5-2B（24 层 GatedDeltaNet + Full-Attention 混合架构），并在指令末尾追加 $K=8$ 个可学习 **Semantic Intent Queries**。面向下游严格切片提取 **视觉之后（post-vision）纯语义表征**（`[:, text_start:, :]`，即 `[Text, Intent]`），**杜绝任何 VLM 视觉 Patch 泄漏到动作专家的 Cross-Attention**。
2. **意图引导的几何空间流（`DINOv2-Large` + `IntentGuidedGridSampler` $\rightarrow V_t$, 32 tokens）**  
   可训练的 DINOv2-with-registers-Large 提取双视角 $14\times 14$ 高精度几何特征网格，由 Qwen3.5 顶层语义意图动态调制每视角的 16 个双线性采样坐标并注入坐标编码。
3. **意图调制的物理动态流（`V-JEPA 2.1 ViT-L/16` + `7h+7v AxisSpatialPhysicsCompactor` $\rightarrow Z_t$, 28 tokens）**  
   冻结的 V-JEPA 2.1 时空特征通过意图条件化的 7 行 + 7 列轴向空间压缩器压缩为每视角 14 个物理动态 Token。
4. **Wan2.2 初始化的 30 层 Flow-Matching 动作专家（DiT, $d=1280$）**  
   对 `[Z_t (28), V_t (32), A_noisy (32)]` 执行块因果自注意力，并对 6 区间 Full-Attention 锚点融合后的 Qwen3.5 纯语义隐状态 + 8-DoF 本体感觉 Token 做 Per-Head Cross-Attention，通过 10 步 ODE Flow Matching 输出 32 步连续动作块（推理时启用前缀 KV Cache）。

---

## 实验结果总览

### 与主流开源 VLA / 世界动作模型（WAM）横向对比

以下主流对比数据均取自各论文官方主表（[Copper-Policy](https://arxiv.org/abs/2609.32779) Table 3、[Faster-WAM](https://arxiv.org/abs/2608.02365) Table 6/28、LIBERO-Plus Table 1）。**SG-VLA** 在**无任何具身预训练**条件下于 LIBERO 从零训练，在标准 LIBERO（`2,000` 局，`seed=7`）与 4D 分层 20% LIBERO-Plus（`2,006` 局，`sample_seed=0`；官方 Copper-Policy 在同一 2,006 局评测集为 `81.51%`，全量为 `80.85%`）下实测。完整消融与机理分析请参阅 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

<p align="center">
  <img src="docs/figures/benchmark_comparison.png" alt="SOTA 基准对比" width="100%">
</p>

| 模型 | 具身预训练 | 标准 LIBERO 平均 | LIBERO-Plus 总成功率 |
| :--- | :---: | :---: | :---: |
| **SG-VLA（本文）** | ✗ | 97.35% | **86.09%** *(25K; 30K: 85.34%)* |
| $\pi_{0.5}$ | ✓ | 96.9% | 85.7% |
| Cosmos-Policy | ✗ | 98.5% | 82.2% |
| Copper-Policy *(论文 / 同环境实测)* | ✗ | 97.25% / 96.25% | 80.85% / 81.51% |
| ABot-M0 | ✓ | **98.6%** | 80.5% |
| Faster-WAM | ✗ | 98.3% | 78.3% |
| VLA-JEPA | ✓ | 97.2% | 77.9% |
| OpenVLA-OFT | ✓ | 97.1% | 71.4% |
| X-VLA | ✓ | 98.1% | 71.4% |
| $\pi_0$ | ✓ | 94.2% | 53.6% |
| Fast-WAM | ✗ | 97.6% | 51.5% |

### LIBERO-Plus 七大 OOD 扰动分项成绩

<p align="center">
  <img src="docs/figures/libero_plus_categories.png" alt="LIBERO-Plus 七大扰动分项" width="94%">
</p>

| 扰动类别（样本数） | SG-VLA (25K) | Copper-Policy (同环境实测) | Faster-WAM *(论文)* | VLA-JEPA *(论文)* | 相对 Copper-Policy 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 光照条件 Light Conditions (228) | **99.56%** | 96.05% | 94.2% | 91.8% | **+3.51%** |
| 背景纹理 Background Textures (216) | **93.52%** | 81.48% | 60.7% | 93.4% | **+12.04%** |
| 传感器噪声 Sensor Noise (320) | 90.31% | **96.88%** | 84.6% | 65.8% | -6.56% |
| 机械臂初始位姿 Robot Initial States (311) | **86.82%** | 74.60% | 58.3% | 67.7% | **+12.22%** |
| 相机视角 Camera Viewpoints (319) | **82.13%** | 79.62% | 76.5% | 64.2% | **+2.51%** |
| 物体布局 Objects Layout (305) | 80.98% | 77.38% | 81.7% | **83.9%** | **+3.61%** |
| 语言指令改写 Language Instructions (307) | 74.92% | 67.75% | **90.9%** | 88.1% | **+7.17%** |
| **Overall / 7 类宏平均** | **86.09% / 86.89%** | 81.51% / 81.97% | 78.3% / — | 77.9% / — | **+4.58% / +4.92%** |

### 核心受控消融摘要

| 变体（完全相同训练与评测条件） | 标准 LIBERO | LIBERO-Plus Overall | Level-5 极难 (n=416) | 相对完整版 OOD 影响 |
| :--- | :---: | :---: | :---: | :---: |
| **SG-VLA（完整版）** | **97.35%** *(30K)* | **86.09%** *(25K)* | **67.79%** | 基线（本文） |
| 去除语义-几何解耦 | 97.05% | 82.30% | 64.18% | **-3.79%**（VLM 视觉 Patch 泄漏） |
| 去除 Wan2.2-TI2V-5B 初始化 | 96.25% | 80.61% | 62.26% | **-5.48%**（意图引导幅值减半） |
| 增加强正则化 | 96.80% | 80.56% | 58.65% | **-5.53%**（过度正则化削弱控制精度） |
| 去除双视觉流（Pure VLA 1B） | 95.45% | 78.61% | 51.20% | **-7.48%**（L5 下降 -16.59%） |

---

## 系统工程亮点

- **Blackwell (`sm_120`) 视觉 Patch-Embed 算子等价加速**：针对 PyTorch 2.9 / cuDNN 9 在 RTX 5090 上对 Qwen3.5 非重叠 `Conv3d(k=(2,16,16), s=(2,16,16))` 触发慢速回退的问题，采用复用原权重的数学等价 `F.linear` 视图替换，单次前向耗时由 **37.6 s 降至 0.38 ms**（提速约 99,000×）。
- **弹性分片 FP32 ZeRO-1 优化器（`MasterZeRO1Optimizer`）**：按 DDP Rank 分片保存 FP32 主权重与 AdamW 一/二阶矩，支持**跨卡数断点无缝重分片续训**（如 8 卡训至中途无缝切换至 4 卡续训）。8×RTX 5090（32 GB）峰值显存仅 **`17.93 GiB`**，迭代速度 **`~1.19 s/it`**（30K 步约 10 小时）。
- **精细化 BF16/FP32 混合精度保护**：统一守护 RoPE `inv_freq`、V-JEPA 统计量、Qwen3.5 GatedDeltaNet `A_log`/`norm.weight` 以及 `interval_logits` 在 `.to(bf16)` 与权重导出中全程维持 FP32。
- **高吞吐多卡动态微批评测框架**：单卡常驻 `12` 个 MuJoCo 环境客户端 + `5 ms` 动态聚批（`max_batch_size=8`）+ LPT 最长任务优先调度 + 动作去噪前缀 KV Cache，在 4×RTX 5090 上仅需 **~35 分钟**即可完成 2,006 局 LIBERO-Plus 评测（标准 LIBERO 2,000 局仅需 **~33.5 分钟**）。
- **端到端严格等价验证**：剥离全部研究期历史分支与 9.07M 冗余无效参数后，加载实训最优权重 `policy_step_025000.pt` 与原始代码进行前向训练损失及推理动作逐元素比对，最大绝对误差 **`0.000e+00`**。

---

## 快速开始

```bash
# 1. 安装依赖（Python 3.11 + PyTorch 2.9 / CUDA 13.0）
uv sync --python 3.11 && source .venv/bin/activate
pytest tests/test_sg_vla.py -v

# 2. 下载预训练基础权重与仿真器
python scripts/download_weights.py all --yes
python scripts/setup_simulators.py all

# 3. 构建 LIBERO 缓存数据集（LMDB 帧 + V-JEPA 2.1 特征）
python -m sg_vla.data.prepare_libero --raw-dir data/libero_raw --out-dir data/libero_cached --stage all

# 4. 启动 8 卡 DDP 分布式训练（Global BS=128，30,000 步）
NPROC=8 BATCH_SIZE=16 GRAD_ACCUM=1 bash scripts/train_libero.sh

# 5. 多卡动态微批评测（LIBERO-Plus / 标准 LIBERO）
GPU_IDS=0,1,2,3 bash scripts/eval_libero.sh libero-plus train_out/sg_vla_libero/checkpoints/policy_step_025000.pt outputs/eval_plus
GPU_IDS=0,1,2,3 bash scripts/eval_libero.sh libero      train_out/sg_vla_libero/checkpoints/policy_step_030000.pt outputs/eval_libero
```

---

## 致谢与协议

本项目基于 [Copper-Policy](https://github.com/Mark455/Copper-Policy)（Apache 2.0）、[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)、[DINOv2](https://huggingface.co/facebook/dinov2-with-registers-large)、[V-JEPA 2](https://github.com/facebookresearch/vjepa2)、[Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 与 [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) 等开源生态构建，采用 [Apache 2.0 许可证](LICENSE) 发布。
