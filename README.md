# SG-VLA: Semantic-Geometric Decoupled Vision-Language-Action Policy

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a> | <a href="docs/EXPERIMENT_REPORT.md">Technical &amp; Experiment Report (中文)</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.9%20%7C%20CUDA%2013.0-ee4c2c.svg">
  <img alt="LIBERO" src="https://img.shields.io/badge/LIBERO-97.35%25-16a34a.svg">
  <img alt="LIBERO-Plus" src="https://img.shields.io/badge/LIBERO--Plus-86.09%25%20(Macro--7%2086.89%25)-1d4ed8.svg">
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-slate.svg">
</p>

**SG-VLA** (*Semantic-Geometric Decoupled Vision-Language-Action Policy*) is a 3.39B-parameter (2.88B trainable) robotic manipulation policy built on **Qwen3.5-2B**, **DINOv2-Large**, **V-JEPA 2.1**, and a **30-layer Flow-Matching Action Expert** initialized from **Wan2.2-TI2V-5B**.

By strictly decoupling **high-level semantic intent** from **low-level spatial geometry and physical dynamics**, SG-VLA eliminates VLM visual-patch shortcutting in action cross-attention and achieves strong out-of-distribution (OOD) generalization across all 7 perturbation dimensions of **LIBERO-Plus** (**86.09%** Overall / **86.89%** Macro-7, **+4.58%** over official Copper-Policy and **+9.38%** at the hardest Level-5 perturbations) while reaching **97.35%** on standard **LIBERO**.

<p align="center">
  <img src="docs/figures/architecture.png" alt="SG-VLA Architecture" width="100%">
</p>

---

## Core Idea: Semantic-Geometric Decoupling

When a Vision-Language Model (VLM) is directly connected to a diffusion/flow-matching action head via full cross-attention, the action head can take a shortcut through the VLM's dense visual patch tokens—overfitting to training-time textures, viewpoints, and initial arm poses while weakening language grounding.

SG-VLA enforces a clean structural separation across four specialized pathways:

1. **Decoupled Semantic Backbone (`Qwen3.5-2B` + $K=8$ Semantic Intent Queries)**  
   Multi-view RGB frames and natural-language instructions pass through Qwen3.5-2B's 24 hybrid GatedDeltaNet + Full-Attention layers, followed by $K=8$ learnable post-instruction **Semantic Intent Queries**. Downstream modules receive **strictly post-vision semantic states** (`[:, text_start:, :]`, i.e., `[Text, Intent]` only)—**zero VLM visual patches enter Action Cross-Attention**.
2. **Intent-Guided Geometric Stream (`DINOv2-Large` + `IntentGuidedGridSampler` $\rightarrow V_t$, 32 tokens)**  
   A trainable DINOv2-with-registers-Large encoder extracts $14\times 14$ geometric feature grids per view. Top-layer Qwen3.5 semantic intent tokens steer per-view bilinear coordinate sampling (`16` coordinate-embedded geometric keypoints per view).
3. **Intent-Conditioned Physical Dynamics Stream (`V-JEPA 2.1 ViT-L/16` + `7h+7v AxisSpatialPhysicsCompactor` $\rightarrow Z_t$, 28 tokens)**  
   Frozen V-JEPA 2.1 spatiotemporal features are compressed into 7 horizontal + 7 vertical band tokens per view via intent-modulated patch-motivation keys.
4. **Wan2.2-Initialized Flow-Matching Action Expert (30-layer DiT, $d=1280$)**  
   Processes `[Z_t (28), V_t (32), A_noisy (32)]` with block-causal self-attention, 6-interval Full-Attention-anchored cross-attention over fused Qwen3.5 semantic states + 8-DoF proprioception, and AdaLN-Zero continuous-time Flow Matching (`10`-step ODE denoising with prefix KV caching).

---

## Benchmark Results

### Comparison with State-of-the-Art VLAs & World Action Models

All published baselines are reported from their official tables ([Copper-Policy](https://arxiv.org/abs/2609.32779) Table 3, [Faster-WAM](https://arxiv.org/abs/2608.02365) Table 6/28, and LIBERO-Plus Table 1). **SG-VLA** is trained from scratch on LIBERO with **no embodied pretraining**, evaluated on full **Standard LIBERO** (`2,000` episodes, `seed=7`) and the 4D-stratified 20% **LIBERO-Plus** split (`2,006` episodes, `sample_seed=0`; official Copper-Policy scores `81.51%` on the exact same split vs. `80.85%` full).

<p align="center">
  <img src="docs/figures/benchmark_comparison.png" alt="SOTA Benchmark Comparison" width="100%">
</p>

| Model | Embodied Pretrain | Standard LIBERO Avg. | LIBERO-Plus Overall |
| :--- | :---: | :---: | :---: |
| **SG-VLA (Ours)** | ✗ | 97.35% | **86.09%** *(25K; 30K: 85.34%)* |
| $\pi_{0.5}$ | ✓ | 96.9% | 85.7% |
| Cosmos-Policy | ✗ | 98.5% | 82.2% |
| Copper-Policy *(paper / same-split eval)* | ✗ | 97.25% / 96.25% | 80.85% / 81.51% |
| ABot-M0 | ✓ | **98.6%** | 80.5% |
| Faster-WAM | ✗ | 98.3% | 78.3% |
| VLA-JEPA | ✓ | 97.2% | 77.9% |
| OpenVLA-OFT | ✓ | 97.1% | 71.4% |
| X-VLA | ✓ | 98.1% | 71.4% |
| $\pi_0$ | ✓ | 94.2% | 53.6% |
| Fast-WAM | ✗ | 97.6% | 51.5% |

### LIBERO-Plus Breakdown by 7 Perturbation Categories

<p align="center">
  <img src="docs/figures/libero_plus_categories.png" alt="LIBERO-Plus Categories" width="94%">
</p>

| Perturbation Category (n) | SG-VLA (Ours, 25K) | Copper-Policy (Official, same eval) | Faster-WAM *(paper)* | VLA-JEPA *(paper)* | Δ (SG-VLA vs. Copper-Policy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Light Conditions (228) | **99.56%** | 96.05% | 94.2% | 91.8% | **+3.51%** |
| Background Textures (216) | **93.52%** | 81.48% | 60.7% | 93.4% | **+12.04%** |
| Sensor Noise (320) | 90.31% | **96.88%** | 84.6% | 65.8% | -6.56% |
| Robot Initial States (311) | **86.82%** | 74.60% | 58.3% | 67.7% | **+12.22%** |
| Camera Viewpoints (319) | **82.13%** | 79.62% | 76.5% | 64.2% | **+2.51%** |
| Objects Layout (305) | 80.98% | 77.38% | 81.7% | **83.9%** | **+3.61%** |
| Language Instructions (307) | 74.92% | 67.75% | **90.9%** | 88.1% | **+7.17%** |
| **Overall / Macro-7** | **86.09% / 86.89%** | 81.51% / 81.97% | 78.3% / — | 77.9% / — | **+4.58% / +4.92%** |

### Key Controlled Ablations

| Variant (Identical Training & Eval Harness) | Standard LIBERO | LIBERO-Plus Overall | LIBERO-Plus Level-5 (n=416) | Net OOD Impact |
| :--- | :---: | :---: | :---: | :---: |
| **SG-VLA (Full)** | **97.35%** *(30K)* | **86.09%** *(25K)* | **67.79%** | Baseline (Ours) |
| w/o Semantic-Geometric Decoupling | 97.05% | 82.30% | 64.18% | **-3.79%** (VLM patch leakage) |
| w/o Wan2.2-TI2V-5B Init | 96.25% | 80.61% | 62.26% | **-5.48%** (`grid_cond_rms` halves) |
| + Heavy Regularization | 96.80% | 80.56% | 58.65% | **-5.53%** (over-regularized flow) |
| w/o Dual Vision Streams (Pure VLA 1B) | 95.45% | 78.61% | 51.20% | **-7.48%** (-16.59% at Level-5) |

### Standard LIBERO Per-Suite Breakdown (2,000 Episodes)

| Model | Spatial | Object | Goal | LIBERO-10 | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SG-VLA (Ours, 30K)** | **99.20%** | **99.60%** | 97.20% | 93.40% | **97.35%** (`1947/2000`) |
| Copper-Policy (Official, same eval) | 97.20% | 98.80% | 94.80% | 94.20% | 96.25% (`1925/2000`) |
| VLA-JEPA *(paper)* | 96.2% | **99.6%** | 97.2% | **95.8%** | 97.2% |
| $\pi_{0.5}$ *(paper)* | 98.8% | 98.2% | **98.0%** | 92.4% | 96.9% |

### Mechanistic Insight: Why Wan2.2 Initialization Boosts OOD by +5.48%

<p align="center">
  <img src="docs/figures/difficulty_and_training.png" alt="Difficulty Curve and Training Dynamics" width="100%">
</p>

Comparing training trajectories (`results/` and `docs/EXPERIMENT_REPORT.md`) reveals a clear mechanistic signature: without Wan2.2-TI2V-5B initialization, the 30-layer Action Expert overfits training Flow-Matching loss slightly **lower** (`0.0219` vs `0.0274` at 25K), yet the semantic intent steering amplitude (`grid_cond_rms` in `IntentGuidedGridSampler`) stagnates at **`0.072–0.076`**. With Wan2.2 initialization, the Action Expert starts with strong spatiotemporal denoising priors, allowing gradients to drive **`~2×` stronger intent-guided spatial selection** (`grid_cond_rms = 0.134–0.190`), directly yielding **+5.48%** on LIBERO-Plus (`86.09%` vs `80.61%`) and **+5.53%** at Level-5 difficulty.

---

## Systems & Engineering Highlights

- **Blackwell (`sm_120`) Vision Patch-Embed Fast Path**: Replaces Qwen3.5's exact-stride non-overlapping `Conv3d(k=(2,16,16), s=(2,16,16))` with a mathematically identical `F.linear` view over the exact same weight tensor (`sg_vla/models/qwen35_backbone.py`), eliminating a PyTorch 2.9 / cuDNN 9 fallback on RTX 5090 (**37.6 s $\rightarrow$ 0.38 ms** per forward pass).
- **Elastic Sharded FP32 ZeRO-1 (`MasterZeRO1Optimizer`)**: Maintains FP32 master weights and AdamW moments sharded across DDP ranks with automatic **cross-world-size resharding** (e.g., seamlessly resuming an 8-GPU run on 4 GPUs). Runs full 3.39B training at **`17.93 GiB` peak VRAM / `~1.19 s/it`** on 8×RTX 5090 (32 GB) — `~10 hours` for 30K steps.
- **FP32 Mixed-Precision Guard (`sg_vla/models/precision.py`)**: Automatically preserves RoPE `inv_freq`, V-JEPA normalization buffers, Qwen3.5 GatedDeltaNet `A_log` / `linear_attn.norm.weight`, and `interval_logits` in FP32 across `.to(bfloat16)` and checkpoint export.
- **High-Throughput Dynamic Micro-Batching Evaluator**: Persistent multi-GPU workers (`12` MuJoCo env clients/GPU, dynamic batching up to `max_batch_size=8` with `5 ms` coalesce window, Longest-Processing-Time scheduling, and prefix KV-cached Flow Matching) complete **2,006 LIBERO-Plus episodes in ~35 minutes** and **2,000 standard LIBERO episodes in ~33.5 minutes** on 4×RTX 5090.
- **Verified Equivalence**: Extracting this standalone codebase from the research repository removed 9.07M dead/bypassed parameters and achieved **`0.000e+00` bit-exact equivalence** against the original training checkpoint (`policy_step_025000.pt`) across both `forward_train` and `infer_action`.

---

## Repository Structure

```text
SG-VLA/
├── sg_vla/
│   ├── config.py                     # SGVLAConfig & TrainConfig dataclasses
│   ├── models/
│   │   ├── sg_vla_policy.py          # Unified SGVLAPolicy & checkpoint loader
│   │   ├── qwen35_backbone.py        # Qwen3.5-2B + K=8 Intent Queries + semantic_only slicing
│   │   ├── spatial_encoder.py        # Trainable DINOv2-Large + IntentGuidedGridSampler (V_t)
│   │   ├── physics_compactor.py      # 7h+7v AxisSpatialPhysicsCompactor (Z_t)
│   │   ├── action_expert.py          # 30L Flow-Matching DiT + 6-interval fusion + Wan2.2 init
│   │   ├── blocks.py                 # RMSNorm, PerHeadRMSNorm, RoPE, ContinuousFlowMatcher
│   │   ├── precision.py              # FP32 precision preservation policy
│   │   ├── vjepa_hub.py              # Local V-JEPA 2.1 loader
│   │   └── backbone_presets.py       # Pretrained weight cache paths
│   ├── data/
│   │   ├── prepare_libero.py         # 2-stage LIBERO LMDB + V-JEPA 2.1 feature caching
│   │   └── libero_dataset.py         # Zero-copy LMDB PyTorch dataset & collator
│   ├── train/
│   │   ├── train_libero.py           # DDP + BF16 + Sharded FP32 ZeRO-1 trainer
│   │   └── optim.py                  # Elastic MasterZeRO1Optimizer & CPUOffloadMasterOptimizer
│   └── eval/
│       ├── evaluate.py               # LIBERO & LIBERO-Plus 4D-stratified dispatcher
│       ├── persistent_worker.py      # Multi-GPU dynamic micro-batching inference server
│       ├── runner.py                 # MuJoCo rollout client with V-JEPA history buffer
│       └── prompt_mapping.py         # Exact LIBERO prompt mapping (preserves OOD paraphrases)
├── scripts/
│   ├── download_weights.py           # Download Qwen3.5-2B, DINOv2, V-JEPA 2.1, Wan2.2-TI2V-5B
│   ├── setup_simulators.py           # Clone & patch LIBERO and LIBERO-Plus
│   ├── train_libero.sh               # Multi-GPU DDP training launcher
│   └── eval_libero.sh                # Multi-GPU dynamic-batching evaluation launcher
├── tests/test_sg_vla.py              # CPU-safe end-to-end unit & equivalence tests
├── results/                          # Sanitized benchmark & ablation summary JSONs
└── docs/
    ├── EXPERIMENT_REPORT.md          # Comprehensive technical & experimental report (Chinese)
    └── figures/                      # Publication-grade architecture & result charts
```

---

## Quickstart

### 1. Environment Installation

Requires Python 3.11, CUDA 13.0 (or compatible PyTorch 2.9 CUDA build), and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.11
source .venv/bin/activate
```

Run the CPU-safe unit test suite to verify installation:

```bash
pytest tests/test_sg_vla.py -v
```

### 2. Download Foundation Weights & Simulators

```bash
# Download Qwen3.5-2B, V-JEPA 2.1 ViT-L/16, DINOv2-Large, and Wan2.2-TI2V-5B transformer
python scripts/download_weights.py all --yes

# Clone official LIBERO & LIBERO-Plus and apply the PyTorch >= 2.6 init-state patch
python scripts/setup_simulators.py all
```

> For LIBERO-Plus evaluation, also extract the perturbed MuJoCo assets from [`sylvest/libero_plus_assets`](https://huggingface.co/datasets/sylvest/libero_plus_assets) into `third_party/LIBERO-plus/libero/libero/assets/`.

### 3. Prepare Cached LIBERO Training Dataset

SG-VLA uses a fast 2-stage cache (`frames` LMDB + pre-extracted `vjepa` 2.1 spatiotemporal features; no UMT5 text cache needed):

```bash
python -m sg_vla.data.prepare_libero \
  --raw-dir data/libero_raw \
  --out-dir data/libero_cached \
  --stage all
```

### 4. Distributed Training (DDP + BF16 + Sharded FP32 ZeRO-1)

Default recipe reproduces the 86.09% LIBERO-Plus / 97.35% LIBERO model (Global Batch Size = 128, 30,000 steps):

```bash
# 8 GPUs (16 micro-batch/GPU x 1 accum = 128 global batch, ~17.9 GiB VRAM/GPU)
NPROC=8 BATCH_SIZE=16 GRAD_ACCUM=1 bash scripts/train_libero.sh

# 4 GPUs (16 micro-batch/GPU x 2 accum = 128 global batch)
NPROC=4 BATCH_SIZE=16 GRAD_ACCUM=2 bash scripts/train_libero.sh
```

### 5. High-Throughput Multi-GPU Evaluation

```bash
# LIBERO-Plus (2,006 4D-stratified OOD episodes, ~35 min on 4x RTX 5090)
GPU_IDS=0,1,2,3 bash scripts/eval_libero.sh libero-plus train_out/sg_vla_libero/checkpoints/policy_step_025000.pt outputs/eval_plus

# Standard LIBERO (2,000 episodes across all 4 suites, ~33.5 min on 4x RTX 5090)
GPU_IDS=0,1,2,3 bash scripts/eval_libero.sh libero train_out/sg_vla_libero/checkpoints/policy_step_030000.pt outputs/eval_libero
```

---

## Acknowledgements & License

SG-VLA builds upon open-source foundations from [Copper-Policy](https://github.com/Mark455/Copper-Policy) (Apache 2.0), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), [DINOv2](https://huggingface.co/facebook/dinov2-with-registers-large), [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus).

Released under the [Apache 2.0 License](LICENSE).
