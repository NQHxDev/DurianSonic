# Research: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Feature**: `009-gpu-accelerated-augmentation` | **Date**: 2026-12-27

This document consolidates the Phase 0 codebase audit, Burn `0.22.1` tensor/autodiff API verification, mathematical derivations for branchless on-device transformations, and architectural placement decisions.

---

## 1. Root-Cause Audit of the Current Training Hot Path

Code inspection of `src/training/trainer.rs`, `src/training/batch.rs`, `src/training/evaluation.rs`, and `src/augment.rs` reveals four compounding CPU bottlenecks per batch (`B = 64`, `128 × 128 = 16,384` floats per spectrogram):

1. **Redundant Host Cloning (`src/training/trainer.rs:287-327`)**:
   - Every training batch clones all `B` `TapSample` structs (`splits.train[idx].clone()`, ~4 MB/batch) before running sequential per-sample `Array2::from_shape_vec` + CPU augmentations (`apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng`, `apply_spec_augment_with_rng`).
   - Hardcoded workaround `let apply_on_the_fly_aug = false;` currently sits at `src/training/trainer.rs:278` to temporarily bypass the ~600s/epoch slowdown.
2. **Sequential CPU 3-Channel Expansion & Normalization (`src/training/batch.rs:205-248`)**:
   - `collate_tap_batch_3ch` clones `sample.mel_data.clone()` a second time (~4 MB/batch), runs two nested scalar CPU `compute_delta` passes per sample (`build_3ch_spectrogram` -> 64 × 2 × 16,384 × 4 inner loop ops), and flattens into a 12 MB `[B, 3, 128, 128]` host `Vec<f32>`.
3. **3x Oversized Host-to-Device Transfer (`src/training/batch.rs:220-223`, `src/training/evaluation.rs:42`)**:
   - Both training and validation/test evaluation upload `[B, 3, 128, 128]` (12 MB at `B = 64`) instead of compact 1-channel `[B, 1, 128, 128]` (4 MB at `B = 64`).
4. **GPU Starvation**:
   - Because each batch executes synchronously on a single CPU thread before submitting GPU work to Burn `wgpu`, the GPU sits idle ~85% of each epoch when CPU augmentation is active.

---

## 2. Technical Decisions

### Decision 1: Burn `0.22.1` Autodiff & Gradient Isolation Strategy (`FR-010`)

- **Decision**: Strip autodiff from the target device before running all preprocessing ops via `let raw_device = device.clone().without_autodiff();`, execute host-to-device upload, batched augmentation, 3-channel Delta/Delta-Delta expansion, and Z-score normalization strictly on `raw_device`, and re-associate the final `[B, 3, 128, 128]` tensor with `device`'s autodiff context via `Tensor::autodiff()` (and `.with_gradient_checkpointing_strategy(strategy)` if `device.gradient_checkpointing_strategy()` is `Some(strategy)`).
- **Rationale**:
  - Direct verification of `burn-tensor-0.22.1/src/tensor/api/autodiff.rs` and `device.rs` confirms:
    - `Device::without_autodiff(self)` is idempotent and strips the autodiff wrapper without copying or recreating hardware handles.
    - Operations on non-autodiff tensors pay **zero autodiff dispatch overhead** and record **zero backward tape nodes**.
    - `Tensor::autodiff(self)` (equivalent to `Tensor::from_inner`) re-wraps the finished tensor with zero data copy while leaving `is_tracked() == false` and `is_require_grad() == false`, matching `DurianMobileNetV4::forward`'s device contract seamlessly.
  - Works identically on `Device::flex()`, `Device::flex().autodiff()`, `Device::wgpu_options().init()`, and `gpu_device.autodiff()`.
- **Alternatives Considered**:
  - Calling `.detach()` on tensors created directly on the autodiff device: Rejected because `.detach()` keeps the autodiff wrapper active, so every intermediate op inside augmentation/delta/normalization would still pay autodiff dispatch overhead before being detached.
  - Leaving the output tensor permanently without autodiff: Rejected because Burn's autodiff `Conv2d` / `BatchNorm` operations expect input tensors to share the module's autodiff context and checkpointing strategy, and existing callers (`collate_tap_batch_3ch` tests) expect `batch.mel_specs` to match `device`.

---

### Decision 2: Pure Branchless Float Tensor Formulations & Portable Non-Finite Sanitization (`FR-001`, `FR-003`–`FR-006`, `FR-009`, `FR-013`)

- **Decision**: Separate host-side deterministic per-batch parameter sampling (`BatchAugmentPlan`, driven by an epoch augmentation `ChaCha8Rng` stream independent of the epoch batch-shuffle `ChaCha8Rng` stream) from branchless, fully vectorized GPU/on-device `Tensor<4>` augmentation math using Burn `0.22.1` float primitives (`+`, `-`, `*`, `/`, `.abs()`, `.exp()`, `.log1p()`, `.clamp(0.0, 1.0)`), with fast-path skips whenever a transform is inactive for all samples in a batch. To satisfy `FR-013` portably across `flex` (CPU) and `wgpu` (`Metal`/`Vulkan`/`DX12`) without relying on driver-specific `clamp` behavior for `NaN`, apply explicit non-finite sanitization at two layers:
  - **Host-packing layer (`OnDeviceBatchPreparer`)**: sanitize non-finite values to `0.0` before clamping to `[0.0, 1.0]` during the single linear pass over `&[TapSample]` (zero extra allocation and zero extra GPU kernel launch).
  - **Direct `Tensor<4>` API layer (`sanitize_unit_spectrogram`)**: for direct tensor callers (`apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, `apply_batch_spectrogram_augment`, `expand_and_normalize_3ch`), zero non-finite elements before clamping using Burn `0.22.1`'s same-shape non-finite mask primitive (`let non_finite = mel.is_nan().bool_or(mel.is_inf()); mel.mask_fill(non_finite, 0.0).clamp(0.0, 1.0)` — verified on both `flex` and `wgpu` in TDD Red/Green).
- **Mathematical Equivalence & Verified Burn `0.22.1` Ops**:
  1. **Spectral Tilt (`FR-003`)**:
     - Precompute `freq_ramp[m] = 2.0 * m / (F - 1) - 1.0` as `[1, 1, F, 1]` on `raw_device` (cached once as `[1, 1, 128, 1]` in `OnDeviceBatchPreparer`, dynamically rebuilt when `F != 128`, degrading to `0.0` when `F <= 1`).
     - Upload `scale[b] = tilt_db[b] / top_db` (`0.0` for inactive samples) as `[B, 1, 1, 1]`.
     - Compute `(sanitize_unit_spectrogram(mel) + scale * freq_ramp).clamp(0.0, 1.0)`.
     - Error vs CPU `apply_spectral_tilt_with_rng`: `<= 1e-7`.
  2. **Cross-Device Noise-Floor Simulation (`FR-004`)**:
     - Sanitize and clamp `v = sanitize_unit_spectrogram(mel)`.
     - **Soft-Knee Noise Gate** (applied in one pass when `plan.any_soft_gate`):
       - For active `SoftGate` samples: `gate[b] in [0.12, 0.32]`, `atten[b] in [0.15, 0.55]`.
       - For all other samples (inactive or `AmbientFloor`): `gate[b] = 1.0`, `atten[b] = 1.0`.
       - Compute `ratio = (v / gate).clamp(0.0, 1.0)`, `gain = atten + (1.0 - atten) * ratio`, `v = (v * gain).clamp(0.0, 1.0)`.
       - Algebraically identical to the CPU `if v < gate` branch: when `v >= gate`, `ratio = 1.0` so `gain = 1.0` (`v * 1.0 = v`); for non-`SoftGate` samples, `atten = 1.0` so `gain = 1.0` (exact no-op). Never divides by zero (`gate >= 0.12`).
     - **Power-Domain Ambient Floor Elevation** (applied in one pass when `plan.any_ambient`):
       - Let `k = (top_db / 10.0) * LN_10`. Using `10^(-scale * diff) = exp(-k * diff)` and `log10(1 + u) / scale = log1p(u) / k`:
       - Upload `floor_t [B, 1, 1, 1]` (`0.0` for non-ambient) and `active_t [B, 1, 1, 1]` (`1.0` for ambient, `0.0` otherwise).
       - Compute `diff = (v - floor_t).abs()`, `hi = (v + floor_t + diff) * 0.5` (exact algebraic identity for `max(v, floor)` that reuses `diff` and avoids `Bool` mask broadcasting), `lifted = (hi + (diff * (-k)).exp().log1p() / k).clamp(0.0, 1.0)`.
       - Blend cleanly: `v = (lifted * active_t + v * (1.0 - active_t)).clamp(0.0, 1.0)`. Because `diff >= 0` and `-k * diff <= 0`, `exp(-k * diff) in (0, 1]` and `lifted` is strictly finite in `[0, 1]` for all samples, preventing any `0.0 * NaN` hazard.
     - Error vs CPU `apply_noise_floor_augment_with_rng`: `<= 1e-6`.
  3. **SpecAugment Frequency & Time Masking (`FR-005`)**:
     - Sample `f_mask in 0..=min(max_freq_mask, F/4)` and `f0 in 0..=(F - f_mask)` (when `f_mask > 0 && f_mask < F`), and analogously `t_mask`/`t0` along time.
     - Construct two compact 1D-per-sample float keep-masks on host: `freq_keep [B, 1, F, 1]` (32 KB for `B=64, F=128`) and `time_keep [B, 1, 1, T]` (32 KB for `B=64, T=128`), with `1.0` for unmasked bins and `0.0` for masked bins.
     - On device: when `noise_floor_val == 0.0` (default), `mel = (mel * freq_keep * time_keep).clamp(0.0, 1.0)`; for non-zero finite `floor`, `keep = freq_keep * time_keep; mel = (mel * keep + (1.0 - keep) * floor).clamp(0.0, 1.0)`.
     - Error vs CPU `apply_spec_augment_with_rng`: `0.0` (exact bit-for-bit equality).
- **Rationale**:
  - Avoids broadcasted `Bool` mask expansion inside the three augmentation transforms (tilt, SoftGate, AmbientFloor, SpecAugment keep-masks), while reserving a single same-shape non-finite `mask_fill` strictly for portable `NaN`/`Inf` -> `0.0` input sanitization (`FR-013`).
  - Every augmentation operation is a standard float elementwise op that Burn's CubeCL/WGPU fusion compiler fuses into minimal GPU compute kernels.
  - Separating `BatchAugmentPlan` from execution enables exact parameter-level mathematical parity tests (`<= 1e-4`, `SC-004`) against the existing CPU reference functions in `src/augment.rs` while guaranteeing deterministic seeded execution via independent shuffle and augmentation `ChaCha8Rng` streams (`FR-009`, `SC-005`).
- **Alternatives Considered**:
  - `Bool` mask tensors (`lower`, `greater`, `mask_where`, `mask_fill`) with `.expand([B, 1, F, T])`: Rejected because `mask_where` requires explicit shape matching / expansion, adds extra bool-conversion kernels, and offers no accuracy advantage over branchless float algebra.
  - On-GPU RNG (`Tensor::random` with `device.seed(...)`): Rejected because Burn's WGPU/CubeCL random kernels do not share deterministic PRNG streams with host `ChaCha8Rng`, making exact parameter-level parity testing and cross-run reproducibility harder, whereas sampling ~7 scalars × `B` samples on host takes `< 0.05 ms` and uploads `< 65 KB` (compared to 4 MB spectrogram payload).

---

### Decision 3: On-Device Temporal Derivative (`compute_delta`) & 3-Channel Z-Score Normalization (`FR-002`, `FR-008`)

- **Decision**: Implement `compute_delta_on_device(spec: &Tensor<4>, width: usize) -> Tensor<4>` via edge-replicated concatenation along the time axis (`dim = 3`) followed by shifted slices and weighted difference accumulation:
  - For `T <= 1 || width == 0`: return `spec.zeros_like()`.
  - Replicate `left_edge = spec.slice([0..b, 0..1, 0..f, 0..1]).repeat_dim(3, width)` and `right_edge = spec.slice([0..b, 0..1, 0..f, (t-1)..t]).repeat_dim(3, width)`.
  - Concatenate `padded = Tensor::cat(vec![left_edge, spec.clone(), right_edge], 3)` (`[B, 1, F, T + 2*width]`).
  - For `width == 2` (default):
    `((padded[.., 3..t+3] - padded[.., 1..t+1]) + (padded[.., 4..t+4] - padded[.., 0..t]) * 2.0) / 10.0` (generalized cleanly over `k in 1..=width`).
  - Stack `mel_3ch = Tensor::cat(vec![ch0, ch1, ch2], 1)` (`[B, 3, F, T]`).
  - Normalize in one broadcasted op using cached `[1, 3, 1, 1]` device tensors: `(mel_3ch - &self.norm_mean) / &self.norm_std` (with `std` floored at `ChannelNormStats::STD_FLOOR = 1e-6`).
- **Rationale**:
  - Matches `src/dsp/dynamic.rs::compute_delta` algebraically term-for-term (`<= 1e-6` error, well inside `1e-4`), including exact edge clamping even for tiny `T = 2`.
  - Avoids `Conv2d` im2col/GEMM kernel setup overhead for a 5-tap 1D filter with a zero center weight (`[-2, -1, 0, +1, +2] / 10.0`), and fuses directly on CubeCL/WGPU.
  - Upgrading `collate_tap_batch_3ch` and introducing `OnDeviceBatchPreparer` migrates both training and validation/test evaluation (`src/training/evaluation.rs`) to a single unified code path with 66.7% (3x) less H2D spectrogram transfer volume (`SC-003`) and zero CPU `Array2` conversions.
- **Alternatives Considered**:
  - Fixed-kernel `Conv2d([1, 1], [1, 5])`: Rejected because it still requires manual edge-replicated padding (Burn `PaddingConfig2d` is zero-padding only), introduces unnecessary 2D convolution dispatch overhead for a 4-nonzero-tap 1D stencil, and alters floating-point accumulation order compared to `compute_delta`.

---

### Decision 4: Module Architecture, Visibility & `verify_training_modules.py` Governance

- **Decision**:
  1. Place the batched on-device spectrogram augmentation primitives (`SpecAugmentParams`, `BatchAugmentPlan`, `apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, `apply_batch_spectrogram_augment`) in `src/augment.rs` right alongside the existing CPU reference functions (`apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng`, `apply_spec_augment_with_rng`).
  2. Place `compute_delta_on_device` and `OnDeviceBatchPreparer` (with `expand_and_normalize_3ch` as a method) in `src/training/batch.rs` (Layer 1), upgrading `collate_tap_batch_3ch` in-place to use the same strictly unaugmented on-device path.
  3. Update `src/training/evaluation.rs` (Layer 2) to instantiate `OnDeviceBatchPreparer` once per evaluation call and process chunks via `prepare_eval_batch` (augmentation structurally absent).
  4. Update `src/training/trainer.rs` (Layer 4) to remove the hardcoded `let apply_on_the_fly_aug = false;`, remove the `TapSample` cloning + CPU augmentation loop, instantiate `OnDeviceBatchPreparer` once before the epoch loop, strictly obey `config.training.enable_augmentation` using independent shuffle and augmentation `ChaCha8Rng` streams, and use zero-clone indexed collation (`prepare_train_batch_indexed` / `prepare_eval_batch_indexed`).
  5. Verify and add cross-workflow integration tests in `src/training/pipeline.rs` (Layer 5) confirming unified unaugmented evaluation and `enable_augmentation` propagation across `iphone`, `android`, `--warm-start`, and `--exclude-target-eval`.
  6. Re-export `compute_delta_on_device` and `OnDeviceBatchPreparer` explicitly through `src/training/mod.rs` (Layer 6, exact 40 public symbols; `expand_and_normalize_3ch` remains a method on `OnDeviceBatchPreparer`) and synchronize `REQUIRED_PUBLIC_SYMBOLS` (38 -> 40) in `scripts/verify_training_modules.py` plus the 4 mandatory rustdoc sections in `src/training/mod.rs`.
- **Rationale**:
  - Keeps every `.rs` file in `src/training/` well below the 800-line `GATE-SIZE` limit (`batch.rs`: ~470 prod lines, `trainer.rs`: ~620 prod lines, `evaluation.rs`: ~135 prod lines).
  - Preserves the exact 17-file, 7-layer acyclic DAG (`src/training/mod.rs`) with zero new submodules or upward edges (`batch.rs` Layer 1 -> `evaluation.rs` Layer 2 & `trainer.rs` Layer 4).
  - Keeps CPU reference functions and GPU/on-device batched augmentation functions co-located in `src/augment.rs` (~585 prod lines) so parameter-level parity tests sit next to both implementations.
  - Preserves 100% backward compatibility for all existing public APIs (`collate_tap_batch`, `collate_tap_batch_3ch`, `compute_channel_norm_stats`, `evaluate_model`, `train_model_on_splits`, `run_platform_training`, and all CPU functions in `src/augment.rs`).
- **Alternatives Considered**:
  - Adding a new `src/training/gpu_augment.rs` submodule: Rejected because augmentation primitives are domain-level acoustic transforms belonging in `src/augment.rs` (not training orchestration), and keeping them in `src/augment.rs` avoids duplicating augmentation concepts across two top-level modules.

---

### Decision 5: Configuration & CLI Control Surface (`FR-011`, Clarifications 3 & 4)

- **Decision**:
  - Add `#[serde(default = "default_enable_augmentation")] pub enable_augmentation: bool` (default `true`) to `TrainingConfig` in `src/config.rs`, set `enable_augmentation = true` in `Config::default()` and `configs/default.toml`, and keep all physical augmentation parameters (`±3.0 dB` tilt at 50%, noise-floor at 40% `[0.12..0.32]/[0.15..0.55]` & `[0.05..0.24]`, SpecAugment at 30% `max_freq_mask=8`, `max_time_mask=10`, `noise_floor_val=0.0`) as validated fixed defaults (`SpecAugmentParams::training_defaults(top_db)`).
  - Add `--no-augment` (and complementary `--augment` with `conflicts_with = "no_augment"`) to `Commands::Train` in `src/main.rs`:
    - Neither flag provided -> use `config.training.enable_augmentation` from TOML (default `true`).
    - `--no-augment` -> override `config.training.enable_augmentation = false` before `run_platform_training`.
    - `--augment` -> override `config.training.enable_augmentation = true` before `run_platform_training`.
  - Apply the override **before** `run_platform_training` calls `write_run_initialization_artifacts`, so `config_snapshot.toml`, `metrics.json`, and `evaluation_report.md` automatically record the exact effective resolved setting, while custom `--output <PATH>` runs never create or modify `artifacts/<platform>/latest_run.json`.
  - Report effective augmentation state before Epoch 1 without duplicating CLI stdout output: `src/main.rs` prints the startup banner (`println!`) and logs via `tracing::info!`, while `src/training/trainer.rs` emits `tracing::info!` only (ensuring library callers receive structured logs while CLI runs print the banner once).
  - In CPU-only environments without a GPU adapter: `--device auto` falls back to CPU with an explicit `tracing::warn!`, and `--device gpu` fails fast with an actionable error.
  - Remove any hidden dataset-size threshold: always obey `config.training.enable_augmentation` strictly even on small synthetic splits.
- **Rationale**:
  - Zero breaking changes for existing TOML configs (missing `enable_augmentation` defaults to `true`).
  - Enables one-flag A/B GPU benchmarking (`--no-augment` vs default) without editing code or config files.
  - Guarantees full run-snapshot reproducibility (`config_snapshot.toml` reflects the exact runtime behavior).
- **Alternatives Considered**:
  - Adding a separate `enable_augmentation` field on `TrainingOptions`: Rejected because `TrainingConfig` is already serialized into `config_snapshot.toml` and `metrics.json`; keeping a single source of truth on `config.training.enable_augmentation` prevents config/options drift.
  - Auto-disabling augmentation for `< 32` training samples: Explicitly rejected per Clarification 3; explicit configuration is cleaner and eliminates magic behavior (`Constitution §I`).

---

## 3. Verification & Benchmark Plan Alignment (`Constitution §II & §IV`, Clarification 5)

1. **Automated Unit & Integration Tests (CPU `Flex` + GPU `Wgpu`)**:
   - Exact parameter-level parity (`<= 1e-4` max absolute error) for all 3 augmentations against `src/augment.rs` CPU references.
   - Exact numerical parity (`<= 1e-4` max absolute error) for on-device 3-channel expansion + Z-score normalization against `build_3ch_spectrogram` + `normalize_3ch_spectrogram`.
   - Invariant tests: `[0.0, 1.0]` bounds, finiteness on silent/all-one/constant/zero-std inputs, zero-width & boundary masks, invalid config guards (`top_db <= 0`, `max_tilt_db = NaN/0`), host `TapSample` immutability, dynamic batch sizes (`B = 1, 2, 7, 32, 64`), and autodiff gradient isolation (`!is_tracked() && !is_require_grad()`).
   - Determinism tests: identical seed + device -> byte-identical `BatchAugmentPlan` and numerically identical batches + reproducible multi-epoch training loss trajectories.
   - Isolation tests: validation and test splits never receive augmentation; `--no-augment` / `--augment` CLI parsing, config override, and `config_snapshot.toml` persistence.
2. **Criterion Micro-Benchmarks (`benches/training_benchmarks.rs`)**:
   - Add a `batch_preparation` benchmark group comparing legacy CPU 3-channel collation vs unified on-device batch preparation (unaugmented and augmented, `B = 32` and `B = 64`) on CPU (`Flex`) and GPU (`Wgpu` with `device.sync()` when adapter available), verifying `>= 5x` GPU speedup over legacy CPU augmentation + 3-channel collation at `B = 64` (`<= 50%` overhead vs unaugmented on-device batch preparation) while preserving all 4 existing benchmark groups with zero regression.
3. **Live GPU A/B Acceptance Gate (`SC-001`, `SC-002`)**:
   - Run a 3-epoch live GPU benchmark on the real Android dataset at default `batch_size = 64` using a temporary config with `stage1_epochs = 1` (covering both Stage 1 frozen-backbone and Stage 2 unfrozen-backbone execution) comparing default augmentation enabled vs `--no-augment`, averaging full-epoch wall-clock time (including validation) across Epochs 2–3 (excluding Epoch 1 GPU shader warmup) to verify `SC-001` (`< 100s/epoch`) and `SC-002` (`<= 25%` overhead). Full up-to-80-epoch Macro F1 comparison (`SC-006`) runs post-implementation.
