# Phase 1 Contracts: MobileNetV4-Conv-Small Public Rust API & CLI Interface

**Feature**: `004-mobilenetv4-small-backbone`
**Date**: 2026-12-01
**Prerequisite**: [research.md](./research.md), [data-model.md](./data-model.md)

---

## 1. DSP 3-Channel Dynamic Spectrogram Contract (`src/dsp.rs`)

### 1.1 `compute_delta`

```rust
pub fn compute_delta(spec: &ndarray::Array2<f32>, width: usize) -> ndarray::Array2<f32>
```

- **Input**: `spec` of shape `(F, T)` (typically `(128, 128)`), finite values; regression half-width `width` (`>= 1`, standard `2`).
- **Formula**: Edge-replicated symmetric weighted regression along axis `1` (time):
  $$\Delta[m, t] = \frac{\sum_{n=1}^{N} n \cdot (S[m, \text{clamp}(t+n, 0, T-1)] - S[m, \text{clamp}(t-n, 0, T-1)])}{2 \sum_{n=1}^{N} n^2}$$
- **Guarantees**:
    - Output shape strictly equals `(F, T)`.
    - If `T <= 1` or `width == 0`, returns an all-zero `Array2<f32>` of shape `(F, T)`.
    - For constant/silent input, all outputs equal `0.0`.
    - All outputs are finite (`!is_nan() && !is_infinite()`).

### 1.2 `build_3ch_spectrogram`

```rust
pub fn build_3ch_spectrogram(log_mel: &ndarray::Array2<f32>) -> [ndarray::Array2<f32>; 3]
```

- **Output**: `[ch0, ch1, ch2]` where:
    - `ch0`: exact copy of `log_mel`
    - `ch1`: `compute_delta(log_mel, 2)`
    - `ch2`: `compute_delta(&ch1, 2)`
- **Guarantees**: All 3 arrays share identical shape `(F, T)` and contain only finite `f32` values.

### 1.3 `ChannelNormStats` & `normalize_3ch_spectrogram`

```rust
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChannelNormStats {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ChannelNormStats {
    pub const STD_FLOOR: f32 = 1e-6;
    pub fn identity() -> Self; // mean = [0.0; 3], std = [1.0; 3]
    pub fn validate(&self) -> anyhow::Result<()>;
}

pub fn normalize_3ch_spectrogram(
    channels: &[ndarray::Array2<f32>; 3],
    stats: &ChannelNormStats,
) -> Vec<f32>
```

- **Output**: Channel-first contiguous `Vec<f32>` of length `3 * F * T` (`[C, F, T]` layout) with `(x - stats.mean[c]) / stats.std[c].max(ChannelNormStats::STD_FLOOR)`.
- **Train-Serving Parity**: Both `collate_tap_batch` (training/validation/test) and Phase 4 mobile inference call `build_3ch_spectrogram` followed by `normalize_3ch_spectrogram` with the persisted `ChannelNormStats`.

---

## 2. Neural Network Model & Pretrained Weight Contract (`src/model.rs`)

### 2.1 Public Types

- `pub enum PoolingMode { FreqPreserve { freq_bands: usize }, GlobalAvg }`
- `pub enum BackboneInitMode { ImagenetPretrained, CrossPlatformWarmStart, RandomInit }`
- `pub struct PretrainedManifest { ... }` (see `data-model.md §4.1`)
- `pub struct ModelBundleMetadata { ... }` (see `data-model.md §4.3`)
- `pub struct ConvBnAct` (implements `burn::module::Module`)
- `pub struct FusedInvertedBottleneck` (implements `burn::module::Module`)
- `pub struct UniversalInvertedBottleneck` (implements `burn::module::Module`)
- `pub struct MobileNetV4Backbone` (implements `burn::module::Module`)
- `pub struct AcousticFusionHead` (implements `burn::module::Module`)
- `pub struct DurianMobileNetV4` (implements `burn::module::Module`)

### 2.2 `MobileNetV4Backbone` Methods

```rust
impl MobileNetV4Backbone {
    pub fn new(pooling_mode: PoolingMode, device: &Device) -> Self;
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4>; // [B, 3, H, W] -> [B, 1280, F_bands, 1]
    pub fn num_params_count(&self) -> usize;
    pub fn load_pretrained_package<P: AsRef<Path>>(
        self,
        burnpack_path: P,
    ) -> anyhow::Result<Self>;
    pub fn prepare_from_safetensors<P: AsRef<Path>, Q: AsRef<Path>>(
        safetensors_path: P,
        output_burnpack_path: Q,
        source_repo: &str,
        device: &Device,
    ) -> anyhow::Result<PretrainedManifest>;
}
```

- **Strict Pretrained Loading Contract (`FR-004`)**:
    - `load_pretrained_package` verifies:
        1. `.burnpack` file exists.
        2. Sibling `.manifest.json` exists and parses cleanly.
        3. `manifest.architecture == "mobilenetv4_conv_small"` and `manifest.format_version == 1`.
        4. Recomputed SHA-256 of `.burnpack` matches `manifest.package_sha256` byte-for-byte.
        5. `BurnpackStore::from_file(&path).allow_partial(false)` loads 100% of backbone tensors with zero missing keys and zero shape mismatches.
    - Any failure returns `Err(anyhow::Error)` with an explicit diagnostic reason — NEVER falls back to random weights.

### 2.3 `DurianMobileNetV4` Methods

```rust
impl DurianMobileNetV4 {
    pub fn new(
        num_classes: usize,
        dropout_rate: f64,
        pooling_mode: PoolingMode,
        head_proj_dim: usize,
        device: &Device,
    ) -> Self;

    pub fn from_config(config: &ModelConfig, device: &Device) -> anyhow::Result<Self>;

    pub fn forward(&self, mel_spec_3ch: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2>;
    pub fn forward_proba(&self, mel_spec_3ch: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2>;

    pub fn num_params_count(&self) -> usize;

    pub fn freeze_backbone(self) -> Self;
    pub fn unfreeze_backbone(self) -> Self;

    pub fn load_backbone_from_checkpoint<P: AsRef<Path>>(
        self,
        checkpoint_mpk_path: P,
    ) -> anyhow::Result<Self>;

    pub fn save_mpk<P: AsRef<Path>>(&self, output_path: P) -> anyhow::Result<PathBuf>;
    pub fn load_mpk<P: AsRef<Path>>(self, input_path: P, device: &Device) -> anyhow::Result<Self>;

    pub fn save_bundle<P: AsRef<Path>>(
        &self,
        output_path: P,
        metadata: &ModelBundleMetadata,
    ) -> anyhow::Result<(PathBuf, PathBuf)>; // returns (.mpk, .meta.json)
}
```

- **Shape & Stability Guarantees (`SC-001`)**:
    - Accepts any valid batch size `B >= 1` (`[B, 3, H, W]` with `H, W >= 32` divisible by `32`; default `128 x 128`, also supports `224 x 224`) and `[B, 4]` physics features.
    - `forward` returns finite `[B, 3]` raw logits.
    - `forward_proba` returns `[B, 3]` probabilities in `[0.0, 1.0]` with each row summing to `1.0` within `< 1e-5`.
    - When frozen (`model.clone().freeze()`), repeated forward passes on identical inputs are strictly deterministic (within `< 1e-6`).
    - `save_mpk` / `load_mpk` round-trip preserves logits within `< 1e-6` and enforces `file_size <= config.model.max_model_size_bytes` (`20,000,000` bytes default; old `< 2,000,000` rejection removed).

---

## 3. Training & Transfer Learning Pipeline Contract (`src/training.rs`)

### 3.1 `TrainingOptions`

```rust
#[derive(Debug, Clone)]
pub struct TrainingOptions {
    pub init_mode: BackboneInitMode,
    pub pretrained_path: Option<PathBuf>,
    pub warm_start_checkpoint: Option<PathBuf>,
    pub exclude_target_eval_platform: Option<PlatformTarget>,
}
```

### 3.2 Core Training Functions

```rust
pub fn compute_channel_norm_stats(train_samples: &[TapSample]) -> ChannelNormStats;

pub fn collate_tap_batch(
    samples: &[TapSample],
    norm_stats: &ChannelNormStats,
    device: &Device,
) -> DurianBatch;

pub fn train_model_on_splits(
    model: DurianMobileNetV4,
    splits: &DataSplits,
    class_weights: &[f32; 3],
    norm_stats: &ChannelNormStats,
    config: &Config,
    options: &TrainingOptions,
    checkpoint_dir: &Path,
    device: &Device,
) -> anyhow::Result<TrainingOutcome>;

pub fn run_platform_training(
    config: &Config,
    platform: PlatformTarget,
    output_path: &Path,
    options: &TrainingOptions,
    device: &Device,
) -> anyhow::Result<TrainingOutcome>;

pub fn verify_cross_platform_anti_leakage(
    source_meta: &ModelBundleMetadata,
    target_val_fruit_ids: &HashSet<u32>,
    target_test_fruit_ids: &HashSet<u32>,
) -> anyhow::Result<()>;
```

### 3.3 Behavioral Invariants

1. **Zero Data Leakage (`FR-008`, `FR-009`, `SC-003`)**:
    - Single-platform: `train_fruits ∩ val_fruits = ∅`, `train_fruits ∩ test_fruits = ∅`, `val_fruits ∩ test_fruits = ∅`.
    - Cross-platform source (`exclude_target_eval_platform = Some(PlatformTarget::Iphone)`): removes all `fruit_id ∈ (iphone_val_fruits ∪ iphone_test_fruits)` from Android `Train` split before tap extraction, and records both `train_fruit_ids` and `excluded_fruit_ids` in `<stem>.meta.json`.
    - Cross-platform warm-start (`warm_start_checkpoint = Some(path)`): reads `<path>.meta.json` and calls `verify_cross_platform_anti_leakage`; aborts with explicit error if `source.train_fruit_ids ∩ (target_val ∪ target_test) != ∅`.
2. **Train-Only Statistics & Augmentation (`FR-003`, `FR-008`)**:
    - `ChannelNormStats` is computed strictly over `splits.train` (never touches `Val` or `Test`).
    - On-the-fly symmetric `SpecAugment` runs ONLY on `Train`, mutating 2D `mel_spec` BEFORE `build_3ch_spectrogram` so `Delta` and `Delta-Delta` remain physically consistent.
3. **Two-Stage Fine-Tuning & BatchNorm Safety (`FR-006`, `FR-007`)**:
    - Stage 1 (`1..=stage1_epochs`): backbone frozen (`.freeze_backbone()` — gradients + BN running stats frozen); only `head_optim` steps; early stopping does NOT halt.
    - Stage 2 (`(stage1_epochs + 1)..=epochs`): backbone unfrozen (`.unfreeze_backbone()`); `early_stopping.patience_counter` reset to `0`; `backbone_optim` steps at `head_lr * backbone_lr_multiplier` (`0.1x`), `head_optim` steps at `head_lr`; early stopping eligible only after `stage2_min_epochs`.
    - Any trailing `batch_indices.len() == 1` chunk during training (when `splits.train.len() > 1`) is skipped to protect `BatchNorm`; evaluation uses `model.clone().freeze()` and scores `100%` of `Val` and `Test` samples.
4. **Expanded Reporting (`FR-011`)**:
    - `TrainingOutcome`, `metrics.json`, `evaluation_report.md`, and `confusion_matrix.csv` include: `architecture`, `pooling_mode`, `init_mode`, `pretrained_source`, `num_parameters`, `artifact_size_bytes`, `max_model_size_bytes`, and `channel_norm_stats`.

---

## 4. CLI Contract (`src/main.rs`)

### 4.1 `verify-dataset` (Backward-Compatible, Unchanged Contract)

```bash
cargo run -- verify-dataset --config configs/default.toml --data-dir data
```

### 4.2 `prepare-backbone` (New One-Time Weight Package Preparation Command)

```bash
cargo run --release -- prepare-backbone \
  --input pretrained/raw/mobilenetv4_conv_small.safetensors \
  --output pretrained/mobilenetv4_conv_small.burnpack \
  --source-repo timm/mobilenetv4_conv_small.e2400_r224_in1k
```

- **Exit `0`**: Prints mapped tensor count, backbone parameter count, output `.burnpack` size, computed SHA-256, and written `.manifest.json` path.
- **Exit `1`**: Missing input file, SafeTensors parse error, any unmapped/missing backbone key, tensor shape mismatch, or non-finite dummy forward output.

### 4.3 `train` (Extended for Direct Cutover, Pretrained Control & Cross-Platform Transfer)

```bash
# Standard Android training (full seed=42 split, ImageNet-1K pretrained MobileNetV4-Conv-Small)
cargo run --release -- train --platform android --device auto

# Standard iPhone training (standalone from ImageNet-1K pretrained)
cargo run --release -- train --platform iphone --device auto

# Filtered Android source training for leak-free Android -> iPhone transfer
cargo run --release -- train \
  --platform android \
  --exclude-target-eval iphone \
  --output artifacts/durian_android_for_iphone_transfer \
  --device auto

# iPhone warm-start transfer from filtered Android checkpoint
cargo run --release -- train \
  --platform iphone \
  --warm-start artifacts/durian_android_for_iphone_transfer/model_best.mpk \
  --output artifacts/durian_iphone_transfer \
  --device auto

# Ablation: random init (no pretrained) + global average pooling
cargo run --release -- train \
  --platform iphone \
  --no-pretrained \
  --pooling global_avg \
  --device auto
```

**CLI Flags for `train`**:

| Flag                    | Type              | Default                       | Description                                                                                             |
| :---------------------- | :---------------- | :---------------------------- | :------------------------------------------------------------------------------------------------------ |
| `--platform`            | `String`          | _(required)_                  | `"iphone"` or `"android"` (case-insensitive)                                                            |
| `--config`              | `PathBuf`         | `configs/default.toml`        | Path to TOML configuration file                                                                         |
| `--data-dir`            | `Option<PathBuf>` | `None`                        | Override `config.dataset.data_dir`                                                                      |
| `--output`              | `Option<PathBuf>` | `artifacts/durian_{platform}` | Output directory / artifact stem                                                                        |
| `--device`              | `String`          | `"auto"`                      | `"auto"`, `"gpu"`, or `"cpu"`                                                                           |
| `--pretrained-path`     | `Option<PathBuf>` | `None`                        | Override `config.model.pretrained_path`                                                                 |
| `--no-pretrained`       | `bool`            | `false`                       | Explicitly disable pretrained init (random init ablation)                                               |
| `--warm-start`          | `Option<PathBuf>` | `None`                        | Path to verified source `.mpk` checkpoint for cross-platform transfer                                   |
| `--exclude-target-eval` | `Option<String>`  | `None`                        | Target platform (`"iphone"` or `"android"`) whose Val/Test `fruit_id`s are excluded from source `Train` |
| `--pooling`             | `Option<String>`  | `None`                        | Override `config.model.pooling_mode` (`"freq_preserve"` or `"global_avg"`)                              |

**Validation & Conflict Rules**:

- `--no-pretrained` combined with `--warm-start` is rejected immediately with exit code `1`.
- `--exclude-target-eval` equal to `--platform` is rejected immediately with exit code `1`.
- Artifact size check prints `PASS (<= 20.00 MB FP32 budget)` instead of the legacy `< 2.0 MB` failure check.
- Zero emojis in all stdout/stderr output (`Constitution §I`).
