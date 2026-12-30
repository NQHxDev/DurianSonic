# Data Model: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Feature**: `009-gpu-accelerated-augmentation` | **Date**: 2026-12-27

---

## 1. Entities & Data Structures

### 1.1 `TrainingConfig` (Modified — `src/config.rs`)

Adds one backward-compatible boolean toggle to the existing `[training]` TOML configuration section.

| Field                 | Type          | Default                                                      | Constraints & Semantics                                                                                                                                                                                |
| :-------------------- | :------------ | :----------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| _(existing fields)_   | _(unchanged)_ | _(unchanged)_                                                | `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `label_smoothing`, `early_stopping_patience`, `stage1_epochs`, `stage1_learning_rate`, `backbone_lr_multiplier`, `stage2_min_epochs`          |
| `enable_augmentation` | `bool`        | `true` (`#[serde(default = "default_enable_augmentation")]`) | Strictly controls on-the-fly spectrogram augmentation during training regardless of split size. Never applies to validation or test splits. Serialized into `config_snapshot.toml` and `metrics.json`. |

**Validation & Compatibility Rules**:

- Existing TOML files omitting `enable_augmentation` deserialize cleanly with `enable_augmentation = true`.
- CLI flags (`--no-augment` -> `false`, `--augment` -> `true`) override the loaded value before `run_platform_training` writes `config_snapshot.toml`.

---

### 1.2 `SpecAugmentParams` (New — `src/augment.rs`)

Immutable physical acoustic augmentation hyperparameters representing the validated cross-device defaults (`FR-003`–`FR-006`, `FR-011`).

| Field                  | Type    | Training Default                  | Valid Domain / Safe Degradation                                                                      |
| :--------------------- | :------ | :-------------------------------- | :--------------------------------------------------------------------------------------------------- |
| `tilt_prob_pct`        | `u8`    | `50`                              | `0..=100`; values `> 100` capped to `100`                                                            |
| `max_tilt_db`          | `f32`   | `3.0`                             | Non-finite or `0.0` disables tilt (bounded clamp/no-op); negative finite uses `.abs()`               |
| `noise_floor_prob_pct` | `u8`    | `40`                              | `0..=100`; values `> 100` capped to `100`; 50/50 split between soft-gate and ambient floor           |
| `soft_gate_min`        | `f32`   | `0.12`                            | Inverted `min > max` swapped, then clamped to `(0.0, 1.0]` (`>= 1e-6` floor against zero div)        |
| `soft_gate_max`        | `f32`   | `0.32`                            | Inverted `min > max` swapped, then clamped to `[soft_gate_min, 1.0]`                                 |
| `soft_gate_atten_min`  | `f32`   | `0.15`                            | Inverted `min > max` swapped, then clamped to `[0.0, 1.0]`                                           |
| `soft_gate_atten_max`  | `f32`   | `0.55`                            | Inverted `min > max` swapped, then clamped to `[soft_gate_atten_min, 1.0]`                           |
| `ambient_floor_min`    | `f32`   | `0.05`                            | Inverted `min > max` swapped, then clamped to `[0.0, 1.0]`                                           |
| `ambient_floor_max`    | `f32`   | `0.24`                            | Inverted `min > max` swapped, then clamped to `[ambient_floor_min, 1.0]`                             |
| `spec_mask_prob_pct`   | `u8`    | `30`                              | `0..=100`; values `> 100` capped to `100`; single Bernoulli draw gating both freq and time masks     |
| `max_freq_mask`        | `usize` | `8`                               | Effective width bound `min(max_freq_mask, n_mels / 4)`; `0` disables freq mask                       |
| `max_time_mask`        | `usize` | `10`                              | Effective width bound `min(max_time_mask, n_frames / 4)`; `0` disables time mask                     |
| `noise_floor_val`      | `f32`   | `0.0`                             | Replacement fill value (`0.0 = -80 dB` floor); non-finite degrades to `0.0`, clamped to `[0.0, 1.0]` |
| `top_db`               | `f32`   | `80.0` (from `config.dsp.top_db`) | Non-finite or `<= 0.0` degrades tilt & ambient floor safely to bounded clamp/no-op                   |

**Physical Invariant (`FR-006`)**: No pitch-shift or time-stretch fields or operations exist anywhere in this structure or its execution paths.

---

### 1.3 `BatchAugmentPlan` (New — `src/augment.rs`)

Deterministic per-batch, per-sample augmentation parameter bundle sampled on host from the epoch's seeded `ChaCha8Rng` (or constructed explicitly in unit tests for exact parameter-level parity verification).

| Field                 | Type                  | Length / Shape        | Invariants                                                                                    |
| :-------------------- | :-------------------- | :-------------------- | :-------------------------------------------------------------------------------------------- |
| `batch_size`          | `usize`               | `B >= 1`              | Matches batch tensor dim 0                                                                    |
| `n_mels`              | `usize`               | `F` (typically `128`) | Matches batch tensor dim 2                                                                    |
| `n_frames`            | `usize`               | `T` (typically `128`) | Matches batch tensor dim 3                                                                    |
| `tilt_db`             | `Vec<f32>`            | `B`                   | `0.0` when inactive; finite in `[-abs(max_tilt_db), +abs(max_tilt_db)]` when active           |
| `any_tilt`            | `bool`                | scalar                | `true` iff any `tilt_db[b] != 0.0`                                                            |
| `soft_gate_threshold` | `Vec<f32>`            | `B`                   | `1.0` when inactive; in `[0.12, 0.32]` when SoftGate active (always strictly `> 0.0`)         |
| `soft_gate_atten`     | `Vec<f32>`            | `B`                   | `1.0` when inactive; in `[0.15, 0.55]` when SoftGate active                                   |
| `any_soft_gate`       | `bool`                | scalar                | `true` iff any sample selected SoftGate                                                       |
| `ambient_floor`       | `Vec<f32>`            | `B`                   | `0.0` when inactive; in `[0.05, 0.24]` when AmbientFloor active                               |
| `ambient_active`      | `Vec<f32>`            | `B`                   | `1.0` when AmbientFloor active, `0.0` otherwise (mutually exclusive with SoftGate per sample) |
| `any_ambient`         | `bool`                | scalar                | `true` iff any sample selected AmbientFloor                                                   |
| `freq_mask_ranges`    | `Vec<(usize, usize)>` | `B`                   | `(f0, width)` per sample; `width == 0` is no-op; `f0 + width <= n_mels`                       |
| `time_mask_ranges`    | `Vec<(usize, usize)>` | `B`                   | `(t0, width)` per sample; `width == 0` is no-op; `t0 + width <= n_frames`                     |
| `noise_floor_val`     | `f32`                 | scalar                | Finite fill value in `[0.0, 1.0]` (default `0.0`)                                             |
| `any_spec_mask`       | `bool`                | scalar                | `true` iff any sample has non-zero freq or time mask width                                    |

**Host Footprint (`FR-012`, `SC-003`)**: For `B = 64` (`F = 128, T = 128`), `BatchAugmentPlan` occupies ~2.5 KB and the 1D SpecAugment keep-masks (`freq_keep` 32 KB + `time_keep` 32 KB) occupy 64 KB — combined auxiliary host allocations are ~66.5 KB (`<= 128 KB` budget), generated in `< 0.05 ms` from the epoch's dedicated augmentation `ChaCha8Rng` stream (independent of the batch-shuffle `ChaCha8Rng` stream) without touching or mutating any `TapSample`.

---

### 1.4 `OnDeviceBatchPreparer` (New — `src/training/batch.rs`)

Reusable per-run (or per-eval) on-device batch preparation engine holding pre-uploaded static device tensors so hot-loop batches never re-upload normalization statistics or frequency ramps.

| Field           | Type        | Device / Shape                             | Lifecycle & Purpose                                                                                           |
| :-------------- | :---------- | :----------------------------------------- | :------------------------------------------------------------------------------------------------------------ |
| `target_device` | `Device`    | Caller device (autodiff or non-autodiff)   | Target autodiff context restored onto final `DurianBatch` tensors                                             |
| `raw_device`    | `Device`    | `target_device.clone().without_autodiff()` | Non-autodiff compute device executing all preprocessing ops with zero tape tracking (`FR-010`)                |
| `norm_mean`     | `Tensor<4>` | `raw_device`, `[1, 3, 1, 1]`               | Cached unaugmented Train-split per-channel means (non-finite entries sanitized to `0.0`)                      |
| `norm_std`      | `Tensor<4>` | `raw_device`, `[1, 3, 1, 1]`               | Cached unaugmented Train-split per-channel stds (zero/negative/non-finite floored at `1e-6`)                  |
| `freq_ramp`     | `Tensor<4>` | `raw_device`, `[1, 1, 128, 1]`             | Cached default linear Mel ramp `(2m / 127 - 1)` for `128×128`; dynamically built `[1, 1, F, 1]` if `F != 128` |
| `top_db`        | `f32`       | scalar                                     | Configured acoustic dynamic range (`config.dsp.top_db`, default `80.0`)                                       |

---

### 1.5 Unchanged Existing Domain Entities

- **`TapSample` (`src/training/types.rs`)**: Remains compact 1-channel (`mel_data: Vec<f32>` of length `16,384` in `[0.0, 1.0]`, `physics_feats: [f32; 4]`, `label: RipenessLabel`). Strictly immutable in host memory across all epochs (`FR-012`).
- **`DurianBatch` (`src/training/types.rs`)**: Unchanged output contract (`mel_specs: Tensor<4>` `[B, 3, 128, 128]`, `phys_feats: Tensor<2>` `[B, 4]`, `targets: Tensor<1, Int>` `[B]`) with `!mel_specs.is_tracked() && !mel_specs.is_require_grad()`.
- **`ChannelNormStats` (`src/dsp/dynamic.rs`)**: Unchanged Train-only 3-channel statistics struct (`mean: [f32; 3]`, `std: [f32; 3]`, `STD_FLOOR = 1e-6`).

---

## 2. On-Device Tensor State Pipeline

```text
Host Memory (Immutable)
  &[TapSample] (compact 1-channel, 16,384 f32 / sample)
       │
       │  Single contiguous pack (0 TapSample/Array2 clones, host NaN/Inf -> 0.0 sanitize) + 1 H2D upload
       │  Volume: B × 1 × F × T × 4 bytes  (66.7% / 3x smaller spectrogram payload than 3-ch; default 128×128)
       ▼
On-Device Raw Context (raw_device = device.without_autodiff(); zero grad tape)
  [1] Raw Log-Mel Batch          : Tensor<4> [B, 1, F, T] (direct Tensor<4> APIs also sanitize NaN/Inf -> 0.0 before [0.0, 1.0] clamp)
       │
       ├──► (Training + enable_augmentation == true ONLY)
       │      [1a] Sample BatchAugmentPlan via independent epoch aug ChaCha8Rng (host, ~2.5 KB; + 64 KB 1D masks <= 128 KB)
       │      [1b] Spectral Tilt (±3.0 dB, 50%)            -> [B, 1, F, T] in [0.0, 1.0]
       │      [1c] Noise-Floor (SoftGate / Ambient, 40%)   -> [B, 1, F, T] in [0.0, 1.0]
       │      [1d] SpecAugment (Freq ≤ 8, Time ≤ 10, 30%)  -> [B, 1, F, T] in [0.0, 1.0]
       │
       ├──► (Eval / Test OR enable_augmentation == false)
       │      Bypass [1a]–[1d] strictly (zero augmentation)
       ▼
  [2] 3-Channel Temporal Expansion (on raw_device)
       ch0 = mel_1ch                                       : [B, 1, F, T]
       ch1 = compute_delta_on_device(&ch0, width=2)        : [B, 1, F, T]
       ch2 = compute_delta_on_device(&ch1, width=2)        : [B, 1, F, T]
       mel_3ch = Tensor::cat(vec![ch0, ch1, ch2], dim=1)   : [B, 3, F, T]
       │
       ▼
  [3] Per-Channel Z-Score Normalization (on raw_device; immutable pre-Epoch-1 Train stats)
       mel_norm = (mel_3ch - norm_mean) / norm_std         : [B, 3, F, T] (all finite)
       │
       ▼
  [4] Autodiff Context Restoration (zero-copy handle wrap)
       mel_specs = restore_autodiff(mel_norm, &target_device)
       Invariant: !mel_specs.is_tracked() && !mel_specs.is_require_grad()
       │
       ▼
  DurianBatch { mel_specs: [B, 3, F, T], phys_feats: [B, 4], targets: [B] }
       │
       ▼
  DurianMobileNetV4::forward / forward_proba (zero D2H roundtrips during step)
```
