# Interface Contracts: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Feature**: `009-gpu-accelerated-augmentation` | **Date**: 2026-12-27

---

## 1. CLI Contract (`durian-sonic train`)

### Command Flags

```text
durian-sonic train
  --platform <iphone|android>
  [--config <PATH>]                   # default: configs/default.toml
  [--data-dir <PATH>]
  [--output <PATH>]
  [--device <auto|gpu|cpu>]           # default: auto
  [--warm-start <PATH>]
  [--exclude-target-eval <PLATFORM>]
  [--no-augment]                      # NEW: disable on-the-fly spectrogram augmentation for this run
  [--augment]                         # NEW: force-enable on-the-fly spectrogram augmentation for this run (conflicts with --no-augment)
```

### Precedence, Persistence, Isolation & Device Rules (`FR-011`, `FR-012`)

1. Load `Config` from `--config` (default `configs/default.toml`). Missing `training.enable_augmentation` defaults to `true`.
2. Apply CLI override if provided:
   - `--no-augment` -> `config.training.enable_augmentation = false`
   - `--augment` -> `config.training.enable_augmentation = true`
   - Passing both `--augment` and `--no-augment` is rejected at CLI parse time by `clap` (`conflicts_with`).
3. Persist effective `config` via `write_run_initialization_artifacts` into `<run_dir>/config_snapshot.toml` (and later `<run_dir>/metrics.json` and `<run_dir>/evaluation_report.md`) so all persisted artifacts record the exact resolved boolean.
4. Report the effective augmentation state before Epoch 1 without duplicating CLI stdout output:
   - `src/main.rs` prints to stdout and emits `tracing::info!` with `On-the-Fly Augmentation: enabled (on-device)` (when `true`) or `On-the-Fly Augmentation: disabled` (when `false`).
   - `src/training/trainer.rs` emits `tracing::info!` only (no duplicate `println!`) so library callers also receive structured startup logs.
5. **Custom `--output` Isolation**: Runs specifying `--output <PATH>` MUST NOT create or modify `artifacts/<platform>/latest_run.json`.
6. **CPU-Only Device Fallback (`FR-012`)**: When no GPU adapter is available, `--device auto` falls back to CPU (`flex`) with an explicit `tracing::warn!`, while explicit `--device gpu` fails fast with an actionable error message.
7. **Supported Training Workflows**: Identical unified on-device pipeline support applies across `--platform iphone`, `--platform android`, `--warm-start`, and `--exclude-target-eval` (with cross-device evaluation strictly unaugmented).

---

## 2. TOML Configuration Contract (`configs/default.toml` & `TrainingConfig`)

```toml
[training]
epochs = 80
batch_size = 64
learning_rate = 0.0005
weight_decay = 0.0001
label_smoothing = 0.05
early_stopping_patience = 15
stage1_epochs = 5
stage1_learning_rate = 0.001
backbone_lr_multiplier = 0.1
stage2_min_epochs = 5
enable_augmentation = true
```

- **Backward Compatibility**: Any existing TOML file omitting `enable_augmentation` parses with `enable_augmentation == true`.
- **Snapshot Fidelity**: `Config::from_file(<run_dir>/config_snapshot.toml)` round-trips `enable_augmentation` losslessly with full struct equality.

---

## 3. Public Rust API Contract — `durian_sonic::augment`

All existing CPU reference functions (`apply_onset_jitter`, `add_background_noise`, `apply_spectral_tilt`, `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment`, `apply_noise_floor_augment_with_rng`, `apply_spec_augment`, `apply_spec_augment_with_rng`) remain **100% unchanged** for backward compatibility and numerical reference verification.

### New Public Types & Functions

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecAugmentParams {
    pub tilt_prob_pct: u8,
    pub max_tilt_db: f32,
    pub noise_floor_prob_pct: u8,
    pub soft_gate_min: f32,
    pub soft_gate_max: f32,
    pub soft_gate_atten_min: f32,
    pub soft_gate_atten_max: f32,
    pub ambient_floor_min: f32,
    pub ambient_floor_max: f32,
    pub spec_mask_prob_pct: u8,
    pub max_freq_mask: usize,
    pub max_time_mask: usize,
    pub noise_floor_val: f32,
    pub top_db: f32,
}

impl SpecAugmentParams {
    /// Validated physical training defaults:
    /// tilt ±3.0 dB (50%), noise-floor (40%: 50/50 SoftGate [0.12..0.32]/[0.15..0.55]
    /// or AmbientFloor [0.05..0.24]), SpecAugment (30%: max_freq=8, max_time=10, floor=0.0).
    pub fn training_defaults(top_db: f32) -> Self;
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchAugmentPlan {
    pub batch_size: usize,
    pub n_mels: usize,
    pub n_frames: usize,
    pub tilt_db: Vec<f32>,
    pub any_tilt: bool,
    pub soft_gate_threshold: Vec<f32>,
    pub soft_gate_atten: Vec<f32>,
    pub any_soft_gate: bool,
    pub ambient_floor: Vec<f32>,
    pub ambient_active: Vec<f32>,
    pub any_ambient: bool,
    pub freq_mask_ranges: Vec<(usize, usize)>,
    pub time_mask_ranges: Vec<(usize, usize)>,
    pub noise_floor_val: f32,
    pub any_spec_mask: bool,
}

impl BatchAugmentPlan {
    /// Sample a deterministic per-batch augmentation plan using the caller's seeded RNG.
    pub fn sample<R: rand::Rng + ?Sized>(
        batch_size: usize,
        n_mels: usize,
        n_frames: usize,
        params: &SpecAugmentParams,
        rng: &mut R,
    ) -> Self;

    /// Construct a no-op plan (all transforms inactive) for deterministic tests or explicit overrides.
    pub fn identity(batch_size: usize, n_mels: usize, n_frames: usize) -> Self;
}

/// Build the linear Mel frequency ramp `[1, 1, n_mels, 1]` on `device`.
pub fn build_spectral_tilt_ramp(n_mels: usize, device: &Device) -> Tensor<4>;

/// Apply batched linear spectral tilt on-device to `[B, 1, F, T]`.
/// Output is strictly finite and clamped to `[0.0, 1.0]`.
pub fn apply_spectral_tilt_batch(
    mel_batch: Tensor<4>,
    tilt_db: &[f32],
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4>;

/// Apply batched cross-device noise-floor augmentation (SoftGate + AmbientFloor) on-device to `[B, 1, F, T]`.
/// Output is strictly finite and clamped to `[0.0, 1.0]`.
pub fn apply_noise_floor_batch(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
) -> Tensor<4>;

/// Apply batched SpecAugment frequency and time masking on-device to `[B, 1, F, T]`.
/// Output is strictly finite and clamped to `[0.0, 1.0]`.
pub fn apply_spec_augment_batch(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
) -> Tensor<4>;

/// Apply the full 3-stage on-device spectrogram augmentation chain in strict physical order:
/// (1) Spectral tilt -> (2) Noise-floor simulation -> (3) SpecAugment freq/time masking.
/// Executes strictly without autodiff tracking and preserves `[0.0, 1.0]` finite bounds.
pub fn apply_batch_spectrogram_augment(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4>;
```

### Numerical & Safety Guarantees

- **Parity (`SC-004`, `FR-009`)**: Given identical sampled parameters, each of `apply_spectral_tilt_batch`, `apply_noise_floor_batch`, and `apply_spec_augment_batch` matches its CPU reference in `src/augment.rs` within `<= 1e-4` maximum absolute error across all elements on both CPU (`Flex`) and GPU (`Wgpu`).
- **Bounds, Sanitization & Safe Degradation (`FR-003`–`FR-005`, `FR-013`)**: Pre-existing `NaN`/`Inf` input spectrogram elements are explicitly sanitized to `0.0` before `[0.0, 1.0]` clamping on both CPU and GPU backends (never relying on backend-specific `clamp` behavior for `NaN`). Every output element is finite and strictly within `[0.0, 1.0]` across silent (`0.0`), saturated (`1.0`), out-of-range, non-finite, tiny-dimension (`F <= 1`, `dim < 4`), zero-width/boundary mask, and degenerate-parameter inputs (swapped inverted `min > max`, probabilities capped at `100`, `abs()` on negative `max_tilt_db`, `top_db <= 0.0 / NaN` as bounded clamp/no-op).
- **Memory & Determinism (`FR-009`, `FR-012`, `SC-003`, `SC-005`)**: Combined host allocations for `BatchAugmentPlan` + 1D SpecAugment keep-masks stay `<= 128 KB` at `B = 64`. Same RNG seed + same `(B, F, T)` + same device -> identical `BatchAugmentPlan` and numerically identical outputs; epoch batch shuffling and augmentation sampling use two independent deterministic `ChaCha8Rng` streams; cross-device (`CPU` vs `GPU`) drift stays `<= 1e-4` on both augmented 1-channel and normalized 3-channel outputs.

---

## 4. Public Rust API Contract — `durian_sonic::training` Facade

### Preserved Public Symbols (38 existing — 100% backward compatible)

- `collate_tap_batch(samples: &[TapSample], device: &Device) -> DurianBatch` — unchanged.
- `collate_tap_batch_3ch(samples: &[TapSample], norm_stats: &ChannelNormStats, device: &Device) -> DurianBatch` — **upgraded internally** to single-transfer 1-channel H2D upload + on-device 3-channel expansion & normalization (no augmentation). Preserves exact signature and `<= 1e-4` (actual `<= 1e-6`) numerical equivalence with the prior CPU path.
- `compute_channel_norm_stats`, `evaluate_model`, `train_model_on_splits`, `run_platform_training`, and all other 34 symbols — signatures unchanged.

### New Public Symbols Added to `src/training/mod.rs` (Total: 40 symbols)

```rust
/// Compute batched temporal derivative (Delta) on-device along time axis (dim 3)
/// using symmetric weighted regression with edge replication, matching `dsp::compute_delta`.
/// Input & output shape: `[B, 1, F, T]`.
pub fn compute_delta_on_device(spec: &Tensor<4>, width: usize) -> Tensor<4>;

/// Reusable on-device batch preparer for unified single-transfer training & evaluation.
///
/// Caches immutable pre-Epoch-1 unaugmented Train-split normalization tensors `[1, 3, 1, 1]`
/// (non-finite mean -> `0.0`, std floored at `STD_FLOOR = 1e-6`) and a default `[1, 1, 128, 1]`
/// spectral tilt ramp on `device.without_autodiff()` (building a matching `[1, 1, F, 1]` ramp
/// dynamically whenever `F != 128`). Accepts any `B >= 1` (`trainer.rs` skips trailing `B == 1`
/// batches when `N_train > 1` to satisfy BatchNorm constraints).
pub struct OnDeviceBatchPreparer { /* private fields */ }

impl OnDeviceBatchPreparer {
    /// Construct a preparer for training or evaluation on `device`.
    pub fn new(norm_stats: &ChannelNormStats, top_db: f32, device: &Device) -> Self;

    /// Prepare an unaugmented 3-channel normalized batch from a contiguous sample slice (eval/test/unaugmented train).
    pub fn prepare_eval_batch(&self, samples: &[TapSample]) -> DurianBatch;

    /// Prepare an unaugmented 3-channel normalized batch directly from indexed references (zero TapSample cloning).
    pub fn prepare_eval_batch_indexed(&self, all_samples: &[TapSample], indices: &[usize]) -> DurianBatch;

    /// Prepare a training batch with on-device augmentation -> 3-channel expansion -> Z-score normalization
    /// directly from indexed references (zero TapSample cloning), driven by the epoch's deterministic RNG.
    pub fn prepare_train_batch_indexed<R: rand::Rng + ?Sized>(
        &self,
        all_samples: &[TapSample],
        indices: &[usize],
        rng: &mut R,
    ) -> DurianBatch;

    /// Expand a `[B, 1, F, T]` on-device spectrogram into Z-score normalized `[B, 3, F, T]`
    /// without gradient tracking, restoring the target device's autodiff context.
    pub fn expand_and_normalize_3ch(&self, mel_1ch: Tensor<4>) -> Tensor<4>;
}
```

### Architectural Gate Synchronization (`scripts/verify_training_modules.py`)

- `LAYER_MAP`: Unchanged (17 files across Layers 0–6; all new batch-prep logic lives in Layer 1 `src/training/batch.rs`).
- `REQUIRED_PUBLIC_SYMBOLS`: Updated from 38 to 40 by adding `"compute_delta_on_device"` and `"OnDeviceBatchPreparer"`.
- `src/training/mod.rs`: Updated explicit `pub use batch::{...}` and the 4 mandatory rustdoc sections (`Submodule Responsibility Catalog`, `Public Facade Boundary`, `Acyclic Dependency Hierarchy`, `Placement Guidelines`).
- `GATE-SIZE`: Every `.rs` file in `src/training/` remains strictly `<= 800` production lines.
