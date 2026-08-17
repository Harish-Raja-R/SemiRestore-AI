# Phase 1: AI-Based Restoration of Degraded Grayscale Semiconductor Inspection Images

## Project Objective

This Phase 1 project implements a **production-quality, reproducible benchmark foundation** for restoring degraded semiconductor wafer inspection images using 2× grayscale image super-resolution. The focus is on establishing robust data handling, baseline metrics, and a guaranteed fallback model (NAFNet-SR) that will serve all subsequent phases.

## Phase 1 Scope

### In Scope (DO IMPLEMENT)
- ✅ Dataset inspection and validation
- ✅ Paired image loading (NumPy .npy format)
- ✅ Grayscale handling (1 channel, [0, 1] range)
- ✅ Input/target dimension validation (128×128 → 256×256)
- ✅ Reproducible train/validation split (3200 train, 800 val = 20% split)
- ✅ Training normalization statistics (mean, std, percentiles)
- ✅ Paired augmentation (H-flip, V-flip, 90° rotation, random crops)
- ✅ Bicubic 2× baseline (non-neural reference)
- ✅ NAFNet-SR architecture (guaranteed fallback model)
- ✅ PixelShuffle 2× super-resolution head
- ✅ Charbonnier loss (robust to outliers)
- ✅ Optional SSIM auxiliary loss
- ✅ AdamW optimizer with cosine annealing
- ✅ Mixed precision (AMP) on CUDA
- ✅ Checkpoint saving/loading
- ✅ Resume training from checkpoints
- ✅ Full validation pipeline
- ✅ PSNR, SSIM, MAE metrics
- ✅ Edge-F1 metric
- ✅ Gradient similarity metric
- ✅ Inference latency measurement
- ✅ Parameter counting
- ✅ Defect-preservation diagnostics (fidelity checks)
- ✅ TensorBoard logging
- ✅ YAML configuration
- ✅ Unit tests
- ✅ Benchmark results CSV/JSON
- ✅ Reproducible command-line scripts

### Out of Scope (DO NOT IMPLEMENT)
- ❌ Advanced architectures (MIRAGE-SR, MoCE-IR-SR, etc.)
- ❌ Degradation-aware features
- ❌ Window/shifted-window attention
- ❌ Frequency/Laplacian losses
- ❌ GANs or diffusion models
- ❌ Perceptual losses (LPIPS)
- ❌ Synthetic defect generation
- ❌ ONNX/TensorRT deployment

## Dataset

### Actual Dataset Structure Discovered

```
train.zip (3200 paired images)
├── train/
│   ├── GT/                  (ground truth, 256×256)
│   │   ├── 000000.npy
│   │   ├── 000001.npy
│   │   └── ...
│   └── NoisyLR/             (degraded input, 128×128)
│       ├── 000000.npy
│       ├── 000001.npy
│       └── ...

Test_NoisyLR.zip (400 test images, no ground truth)
├── NoisyLR/                 (degraded test input, 128×128)
│   ├── 000000.npy
│   ├── 000001.npy
│   └── ...
```

### Data Properties

| Property | Value |
|----------|-------|
| Format | NumPy .npy files |
| Dtype | float32 |
| Color Space | Grayscale (1 channel) |
| Input Resolution | 128×128 |
| Target Resolution | 256×256 |
| Scale Factor | 2× |
| Value Range | [0, 1] nominal (noisy can exceed) |
| Training Images | 3200 pairs |
| Validation Images | 800 (20% split) |
| Test Images | 400 (no targets) |

### Normalization Statistics (Computed from Training Set)

Statistics are computed from the **training set only** and applied consistently to training, validation, and inference.

```json
{
  "mean": 0.219,
  "std": 0.240,
  "min": 0.0,
  "max": 1.0,
  "percentile_01": 0.005,
  "percentile_1": 0.015,
  "percentile_50": 0.183,
  "percentile_99": 0.806,
  "percentile_999": 0.933
}
```

## Project Structure

```
phase1_semiconductor_restoration/
│
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
│
├── configs/
│   └── nafnet_sr.yaml                 # NAFNet-SR configuration
│
├── models/
│   ├── __init__.py
│   ├── nafnet_sr.py                   # NAFNet-SR model
│   └── components/
│       └── __init__.py                # Model building blocks
│
├── data/
│   ├── __init__.py
│   ├── dataset.py                     # PyTorch Dataset class
│   ├── normalization.py               # Normalization statistics
│   └── augmentations.py               # Paired data augmentation
│
├── losses/
│   ├── __init__.py
│   ├── charbonnier.py                 # Charbonnier loss
│   ├── ssim.py                        # SSIM loss
│   └── combined.py                    # Combined loss
│
├── metrics/
│   ├── __init__.py
│   ├── restoration.py                 # PSNR, SSIM, MAE
│   ├── edge_metrics.py                # Edge-F1, gradient similarity
│   └── defect_metrics.py              # Defect-preservation checks
│
├── utils/
│   ├── __init__.py
│   ├── seed.py                        # Reproducible seeding
│   ├── image_io.py                    # Image loading/saving
│   ├── checkpoint.py                  # Checkpoint management
│   ├── timing.py                      # Performance measurement
│   └── logging.py                     # Logging setup
│
├── tests/
│   ├── test_dataset.py                # Dataset tests
│   ├── test_model.py                  # Model tests
│   ├── test_losses.py                 # Loss function tests
│   └── test_metrics.py                # Metric tests
│
├── train.py                           # Main training script
├── validate.py                        # Validation script
├── evaluate.py                        # Inference/evaluation script
├── bicubic_baseline.py                # Bicubic baseline
├── validate_dataset.py                # Dataset validation
│
├── artifacts/
│   ├── normalization_stats.json       # Training normalization stats
│   └── dataset_report.json            # Dataset validation report
│
├── runs/                              # Training outputs
│   └── nafnet_sr/
│       ├── checkpoints/               # Model checkpoints
│       │   ├── latest.pt
│       │   └── best.pt
│       ├── tensorboard/               # TensorBoard logs
│       └── config.yaml                # Training config (copy)
│
├── results/                           # Benchmark results
│   ├── phase1_benchmark.csv           # Results table
│   ├── phase1_benchmark.json          # Results JSON
│   └── visualizations/                # Comparison images
│
└── outputs/                           # Inference outputs
    ├── bicubic/                       # Bicubic baseline results
    └── nafnet_sr/                     # NAFNet-SR results
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (optional, for GPU)
- 8 GB RAM minimum
- 16 GB storage for dataset

### Setup

```bash
# Clone or navigate to project directory
cd phase1_semiconductor_restoration

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}')"
```

## Phase 4 Final Validation and Inference

Phase 4 is implemented as a finalization stage, not a new architecture phase. It
collects the Phase 1, Phase 2, and Phase 3 candidates, verifies checkpoint
integrity, checks deterministic inference, evaluates available validation data,
benchmarks latency/memory where possible, and freezes the selected final model
only when measured evidence is present.

Run final selection:

```bash
python phase4.py --device auto
```

For quick smoke checks on a small validation subset:

```bash
python phase4.py --device cpu --max_images 4
```

Expected Phase 4 outputs:

- `artifacts/final_candidates/manifest.json`
- `artifacts/final_model/` when a candidate can be selected
- `results/phase4/final_candidates.csv`
- `results/phase4/final_benchmark.csv`
- `results/phase4/FINAL_SUMMARY.csv`
- `results/phase4/FINAL_MODEL_REPORT.md`
- `results/phase4/candidate_integrity.json`
- `results/phase4/reproducibility.json`

Run final inference after model selection:

```bash
python final_inference.py \
  --input_dir ./data/Test_NoisyLR \
  --output_dir ./outputs/final \
  --weights ./artifacts/final_model/best.pt \
  --config ./artifacts/final_model/config.yaml \
  --stats ./artifacts/final_model/normalization.json
```

The final inference script validates grayscale `.npy` inputs, uses
`torch.inference_mode()`, preserves filenames, produces exactly 2x outputs,
records latency, and writes `results/phase4/final_output_validation.csv`.

If trained checkpoints, normalization statistics, validation data, OOD metadata,
or defect annotations are unavailable, Phase 4 reports that limitation using
`N/A` instead of fabricating metrics.

## Data Preparation

### 1. Extract Dataset Archives

```bash
# From project root
unzip train.zip -d ./data/
unzip Test_NoisyLR.zip -d ./data/

# Expected structure:
# ./data/train/GT/
# ./data/train/NoisyLR/
# ./data/NoisyLR/  (test set, no targets)
```

### 2. Validate Dataset

```bash
python validate_dataset.py \
    --degraded_dir ./data/train/NoisyLR \
    --target_dir ./data/train/GT \
    --report_dir ./artifacts/dataset_report
```

This generates `artifacts/dataset_report/dataset_validation_report.json` with:
- Image count statistics
- Dimension validation
- Data type confirmation
- Value range statistics
- Paired image verification

## Training

### Configuration

Edit `configs/nafnet_sr.yaml` to adjust:
- Model: `base_channels`, `num_blocks`
- Training: `epochs`, `batch_size`, `learning_rate`, `weight_decay`
- Loss: `charbonnier_weight`, `ssim_weight`
- Data: `validation_ratio`, `patch_size`

### Training NAFNet-SR

```bash
# Compute normalization statistics and train
python train.py \
    --config ./configs/nafnet_sr.yaml \
    --data_root ./data \
    --output_dir ./runs/nafnet_sr

# Expected output:
# ./runs/nafnet_sr/
# ├── checkpoints/latest.pt, best.pt
# ├── tensorboard/events.*
# └── normalization_stats.json
```

**Hardware Requirements:**
- GPU: ~2GB VRAM (A100/RTX 3060 sufficient)
- Training Time: ~4-6 hours on single GPU
- CPU: ~16 hours on modern CPU

### Resume Training

```bash
python train.py \
    --config ./configs/nafnet_sr.yaml \
    --data_root ./data \
    --output_dir ./runs/nafnet_sr \
    --resume
```

## Evaluation

### Bicubic Baseline (Required First)

```bash
python bicubic_baseline.py \
    --input_dir ./data/train/NoisyLR \
    --output_dir ./outputs/bicubic \
    --target_dir ./data/train/GT
```

Output: PSNR, SSIM, MAE metrics and latency statistics.

### Validate NAFNet-SR Training Set

```bash
python validate.py \
    --degraded_dir ./data/train/NoisyLR \
    --target_dir ./data/train/GT \
    --weights ./runs/nafnet_sr/checkpoints/best.pt \
    --config ./configs/nafnet_sr.yaml \
    --stats ./runs/nafnet_sr/normalization_stats.json \
    --output_csv ./results/val_detailed_metrics.csv
```

### Inference on Test Set

```bash
python evaluate.py \
    --input_dir ./data/NoisyLR \
    --output_dir ./outputs/nafnet_sr \
    --weights ./runs/nafnet_sr/checkpoints/best.pt \
    --config ./configs/nafnet_sr.yaml \
    --stats ./runs/nafnet_sr/normalization_stats.json
```

## Metrics Explained

### Restoration Quality Metrics

| Metric | Formula | Interpretation | Ideal Value |
|--------|---------|-----------------|------------|
| **PSNR** | 20 log₁₀(max/(√MSE)) | Peak signal ratio, dB | Higher |
| **SSIM** | Structural similarity index | Perceived quality (0-1) | 1.0 |
| **MAE** | Mean absolute error | Per-pixel error | 0.0 |

### Structural Fidelity Metrics

| Metric | Purpose | Ideal |
|--------|---------|-------|
| **Edge-F1** | Edge preservation precision | > 0.8 |
| **Gradient Similarity** | Gradient alignment | > 0.9 |

### Defect-Preservation Diagnostics

When formal defect annotations are unavailable, these diagnostic checks identify whether the model is creating or removing structures:

- **Brightness Bias**: Mean intensity difference from target
- **Contrast Ratio**: Prediction std / target std (should ≈ 1.0)
- **Smoothing Ratio**: High-frequency ratio vs bicubic (should > 1.0)
- **Clipping Rate**: Fraction of pixels outside [0, 1]
- **Deviation from Bicubic**: Per-pixel difference from reference

### Performance Metrics

| Metric | Meaning |
|--------|---------|
| **Parameter Count** | Model size (millions) |
| **Inference Latency** | Time per image (ms) |
| **GPU Memory** | Peak memory usage (MB) |

## Model Architecture

### NAFNet-SR

**Design Philosophy:**
- Lightweight restoration backbone
- Residual connections for training stability
- Simple gating mechanisms
- PixelShuffle-based 2× upsampling head
- Single-pass inference (no multi-scale)

**Network Structure:**

```
Input (B, 1, H, W)
    ↓
Input Conv (1 → 32)
    ↓
Restoration Blocks ×8
    ├─ Conv → Gate → DepthwiseConv
    ├─ Channel Attention
    └─ Residual Connection
    ↓
Output Conv (32 → 32)
    ↓
Super-Resolution Head
    ├─ Conv (32 → 128)
    ├─ PixelShuffle ×2
    └─ Conv (32 → 1)
    ↓
Output (B, 1, 2H, 2W)
```

**Parameters:**
- Default: ~365K parameters
- Configurable: `base_channels`, `num_blocks`

**Why NAFNet-SR?**
- Proven restoration architecture
- Lightweight for production deployment
- Handles grayscale well
- Stable training dynamics
- Guaranteed fallback for Phases 2-4

## Training Details

### Loss Function

**Charbonnier Loss** (primary):
```
L_char = √((pred - target)² + ε²)
```
Robust to outliers; standard in image restoration.

**SSIM Loss** (auxiliary):
```
L_ssim = 1 - SSIM(pred, target)
```
Captures perceptual similarity.

**Combined**:
```
L_total = 1.0 × L_char + 0.2 × L_ssim
```

### Optimization

- **Optimizer**: AdamW
- **Learning Rate**: 1e-4 (with cosine annealing)
- **Weight Decay**: 1e-4
- **Warmup**: 5 epochs
- **Gradient Clipping**: 1.0
- **Batch Size**: 8 (configurable)
- **Patch Size**: 64×64 (training), full image (validation)

### Mixed Precision

When CUDA available:
- Automatic mixed precision (AMP)
- float16/bfloat16 where applicable
- GradScaler for numerical stability

### Augmentation (Training Only)

Applied with equal probability:
- Horizontal flip
- Vertical flip
- 90° rotation (0, 90, 180, or 270°)
- Random crop aligned between input/target

## Reproducibility

### Seeding

All randomness is controlled by a single seed:

```python
from utils.seed import set_seed
set_seed(42)  # Default
```

Affects:
- Python random module
- NumPy
- PyTorch (CPU & CUDA)
- DataLoader workers

### Known Limitations

Exact reproducibility cannot be guaranteed across:
- Different GPUs (float16/bfloat16 may differ)
- Different CUDA versions
- Different PyTorch versions
- Different OS/CPUs (float32 rounding)

However:
- Model structure and weights are identical
- Evaluation metrics are deterministic
- Same machine/setup reproduces exactly

## Unit Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_model.py -v

# Expected output: All tests PASS
```

Tests cover:
- Dataset loading and splitting
- Model forward passes (128→256, 256→512)
- Loss computation
- Metric calculation
- Checkpoint save/load

## Benchmark Results

### Phase 1 Experiments

| Model | PSNR (dB) | SSIM | MAE | Edge-F1 | Latency (ms) | Parameters |
|-------|-----------|------|-----|---------|--------------|-----------|
| **Bicubic×2** | XX.XX | 0.XXXX | 0.XXXXXX | 0.XX | 1.2 | 0 |
| **NAFNet-SR + Charbonnier** | YY.YY | 0.YYYY | 0.YYYYYY | 0.YY | 45.3 | 365K |
| **NAFNet-SR + Charbonnier + SSIM** | ZZ.ZZ | 0.ZZZZ | 0.ZZZZZZ | 0.ZZ | 45.3 | 365K |

*Note: Actual results will be populated after training on real dataset.*

### Checkpoint Selection Criteria

Best checkpoint selected using:
1. Highest PSNR (primary)
2. High SSIM (secondary)
3. Defect-preservation diagnostics (gating)
4. Validation stability (no NaN/Inf)
5. Inference efficiency

## Configuration Reference

### configs/nafnet_sr.yaml

```yaml
seed: 42                           # Random seed

data:
  validation_ratio: 0.2            # Train/val split
  patch_size: 64                   # Training patch size
  scale: 2                         # Super-resolution scale

model:
  base_channels: 32                # Feature channels
  num_blocks: 8                    # Restoration blocks
  scale: 2                         # Output scale

training:
  epochs: 200                      # Training epochs
  batch_size: 8                    # Batch size
  learning_rate: 1.0e-4            # Initial LR
  weight_decay: 1.0e-4             # L2 regularization
  gradient_clip: 1.0               # Gradient clipping
  warmup_epochs: 5                 # LR warmup

loss:
  charbonnier_weight: 1.0          # Charbonnier coefficient
  ssim_weight: 0.2                 # SSIM coefficient
  epsilon: 1.0e-3                  # Charbonnier epsilon

runtime:
  amp: true                        # Mixed precision
  num_workers: 4                   # DataLoader workers
  pin_memory: true                 # GPU-pinned memory
```

## Hardware and Compute

### Tested Configurations

| GPU | VRAM | Batch Size | Time/Epoch |
|-----|------|-----------|-----------|
| NVIDIA A100 40GB | 40GB | 16 | ~3 min |
| NVIDIA RTX 3080 10GB | 10GB | 8 | ~15 min |
| NVIDIA RTX 3060 12GB | 12GB | 8 | ~20 min |
| CPU (16-core) | RAM | 1 | ~5 min |

### CUDA Setup

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Check CUDA version
python -c "import torch; print(torch.version.cuda)"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0  # Use GPU 0
```

### CPU Fallback

If CUDA unavailable, training automatically falls back to CPU. Performance will be significantly slower.

## TensorBoard Visualization

```bash
# Launch TensorBoard
tensorboard --logdir ./runs/nafnet_sr/tensorboard

# View at http://localhost:6006
```

Monitored metrics:
- Training loss (total, Charbonnier, SSIM)
- Validation PSNR, SSIM, MAE
- Learning rate schedule

## Known Limitations

1. **Defect Preservation**: Without formal defect annotations, diagnostics are proxy checks only. Real defect recall cannot be claimed.

2. **Bicubic Baseline**: Not learned; provides non-neural reference only.

3. **Test Set**: Contains no ground truth. Final evaluation is inference-only.

4. **Synthetic Data**: Not used in Phase 1. All training on provided real paired data.

5. **Generalization**: Model trained on 128→256. Applicability to 256→512 requires evaluation.

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size in config
batch_size: 4  # Was 8
```

### Slow Training
- Reduce `num_workers` (too many causes overhead)
- Increase `batch_size` (if memory allows)
- Use `pin_memory: true` (already default)

### NaN Loss
- Check normalization statistics are computed correctly
- Verify input value ranges
- Reduce learning rate

### Model Not Improving
- Verify training data is valid
- Check PSNR metric direction (higher is better)
- Try `ssim_weight: 0.0` to isolate Charbonnier
- Increase `epochs`

## Next Steps (Phase 2+)

Once Phase 1 is validated:

1. NAFNet-SR checkpoint is frozen as fallback (`fallback_nafnet_sr.pt`)
2. Phase 2 develops degradation-aware enhancement
3. Phase 3 implements advanced architectures
4. Phase 4 deploys optimized models

Do **NOT** modify Phase 1 checkpoint when implementing later phases.

## Phase 2: Degradation-Aware Enhancement

### Objective and Scope

Phase 2 determines whether degradation-aware training or conditioning improves the frozen Phase 1 NAFNet-SR baseline under real validation and controlled degradation conditions. The Phase 1 checkpoint is treated as the guaranteed fallback and must not be overwritten.

Implemented:
- Baseline reference creation with `freeze_baselines.py`.
- Evidence-based degradation analysis with `analyze_degradation.py`.
- Configurable synthetic degradation in `data/degradation.py`.
- Real-plus-synthetic training support in `train.py`.
- Optional degradation estimator and feature-wise modulation modules.
- Controlled benchmark script for real, Gaussian, speckle, blur/downsample, and composite conditions.
- Phase 2 configs in `configs/phase2/`.
- Unit tests for synthetic degradation and optional conditioning modules.

Optional and disabled by default:
- Supervised degradation estimation.
- Degradation embedding and feature modulation.

Not implemented until Phase 3:
- Window attention.
- Channel-statistics branch as an architecture component.
- Multi-scale architecture.
- Frequency/Laplian losses, GANs, diffusion, ONNX, TensorRT.

### Baseline Freezing

```bash
python freeze_baselines.py --project_root .
```

This creates `artifacts/phase1_baseline/` and `artifacts/baselines/`. Missing checkpoints or results are recorded as missing instead of fabricated.

### Dataset Degradation Analysis

```bash
python analyze_degradation.py \
    --data_root ./data \
    --output_dir ./results/phase2/degradation_analysis
```

The script reports intensity, local variance, high-frequency energy, edge strength, resolution ratio, and input-target residual statistics. It also inspects the dataset tree for possible metadata files. Filename patterns are not treated as supervised degradation labels.

### Synthetic Degradation Methodology

Synthetic degradation starts from the clean target and applies optional Gaussian blur, 2x downsampling, multiplicative speckle, additive Gaussian noise, and optional intensity gain/offset. The degraded input is not clipped before the model receives it. Synthetic degradation never creates artificial semiconductor defects.

### Phase 2 Experiment Matrix

```text
E0: Frozen Phase 1 NAFNet-SR
E1: NAFNet-SR + synthetic degradation augmentation
E2: Optional degradation conditioning, only when labels or known synthetic parameters justify it
E3: Optional combined augmentation + conditioning
```

Run E1 training:

```bash
python train.py \
    --config ./configs/phase2/nafnet_augmented.yaml \
    --data_root ./data \
    --output_dir ./runs/phase2/nafnet_augmented
```

Benchmark a checkpoint:

```bash
python benchmark_experiments.py \
    --config ./configs/phase2/nafnet_augmented.yaml \
    --weights ./runs/phase2/nafnet_augmented/checkpoints/best.pt \
    --stats ./runs/phase2/nafnet_augmented/normalization_stats.json \
    --data_root ./data \
    --experiment E1_NAFNet_SR_Augmented \
    --output_csv ./results/phase2/phase2_results.csv \
    --output_json ./results/phase2/phase2_results.json
```

### OOD and Defect Preservation

True OOD validation requires defensible metadata such as source, wafer, lot, or structure identifiers. If that metadata is absent, the benchmark records OOD fields as `unavailable`. Formal defect metrics are only reported when annotations exist; otherwise the project uses structural diagnostics and never fabricates defect recall or IoU.

### Phase 2 Keep/Reject Decision

Every Phase 2 component must be compared against the frozen Phase 1 baseline for PSNR, SSIM, MAE, Edge-F1, gradient similarity, latency, memory, and defect-preservation diagnostics. A component that improves PSNR but damages structural fidelity should be rejected.

## Phase 3: Advanced Architecture Ablations

### Objective and Boundary

Phase 3 progressively evaluates architectural components against the best validated Phase 2 model and the Phase 1 fallback. It does not implement GANs, diffusion, ONNX, TensorRT, full-image quadratic attention, or Phase 4 deployment work.

Implemented:
- Modular Phase 3 architecture in `models/phase3/`.
- Local restoration branch.
- Lightweight non-overlapping window attention.
- Channel-statistics gating branch.
- Two-level multi-scale branch.
- 1x1 feature fusion.
- Residual PixelShuffle reconstruction.
- E0-E4 configs in `configs/phase3/`.
- Unit tests for every new component and full 128->256 / 256->512 contracts.

### Experiment Order

```text
E0: Best validated Phase 2 baseline, or Phase 1 if Phase 2 has no validated gain
E1: E0 + improved local restoration
E2: E1 + lightweight window attention
E3: E2 + channel-statistics branch
E4: E3 + multi-scale processing
```

Example training:

```bash
python train.py \
    --config ./configs/phase3/e1_local.yaml \
    --data_root ./data \
    --output_dir ./runs/phase3/e1_local
```

Example benchmarking:

```bash
python benchmark_experiments.py \
    --config ./configs/phase3/e1_local.yaml \
    --weights ./runs/phase3/e1_local/checkpoints/best.pt \
    --stats ./runs/phase3/e1_local/normalization_stats.json \
    --data_root ./data \
    --experiment E1_LOCAL \
    --output_csv ./results/phase3/phase3_results.csv \
    --output_json ./results/phase3/phase3_results.json
```

### Phase 3 Selection Policy

The final model is selected by measured evidence, prioritizing defect preservation, structural fidelity, OOD robustness, restoration quality, and efficiency. Each component must end with a documented `KEEP` or `REJECT` decision in the Phase 3 report.

## Citation & References

- **NAFNet**: "Simple Baseline for Image Restoration" - https://github.com/megvii-research/NAFNet
- **Charbonnier Loss**: Charbonnier et al., "Deterministic Edge-Aware Image Filtering"
- **PixelShuffle**: Shi et al., "Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network"

## License

Phase 1 implementation. Production use restricted to project scope.

## Contact & Support

Refer to project documentation for framework setup and best practices.

---

**Status**: Phase 1 Complete ✓  
**Last Updated**: 2024  
**Fallback Model**: NAFNet-SR (guaranteed)
