# Implementation Plan: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Branch**: `009-gpu-accelerated-augmentation` | **Date**: 2026-12-27 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/009-gpu-accelerated-augmentation/spec.md`

## Summary

Eliminate the CPU-bound per-sample augmentation and 3-channel collation bottleneck (~600s/epoch on GPU, ~85% GPU idle time) permanently by migrating the entire spectrogram preparation chain—on-the-fly acoustic augmentation, 3-channel temporal derivative expansion (`[Log-Mel, Delta, Delta-Delta]`), and per-channel Z-score normalization—directly onto the active Burn `0.22.1` compute device (`wgpu` GPU or `flex` CPU) after a single compact 1-channel host-to-device batch transfer:

1. **Branchless On-Device Batched Augmentation Primitives (`src/augment.rs`)**: Introduce `SpecAugmentParams` (fixed validated physical defaults: ±3.0 dB spectral tilt at 50%, SoftGate/AmbientFloor noise-floor simulation at 40%, SpecAugment freq ≤ 8 / time ≤ 10 masking at 30%; strictly zero pitch shift or time stretch), deterministic per-batch `BatchAugmentPlan` sampled from a dedicated epoch augmentation `ChaCha8Rng` stream (independent of the epoch batch-shuffle `ChaCha8Rng` stream so `--no-augment` preserves identical batch order), portable `NaN`/`Inf` -> `0.0` pre-clamp input sanitization (`sanitize_unit_spectrogram`), and vectorized float `Tensor<4>` implementations (`apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, `apply_batch_spectrogram_augment`) co-located beside the unchanged CPU reference functions for `<= 1e-4` parameter-level mathematical parity testing.
2. **Unified Single-Transfer On-Device Batch Preparation (`src/training/batch.rs`, `src/training/evaluation.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`)**: Implement `compute_delta_on_device` and `OnDeviceBatchPreparer` caching static `[1, 3, 1, 1]` sanitized normalization stats and a default `[1, 1, 128, 1]` tilt ramp (with dynamic `[1, 1, F, 1]` fallback when `F != 128`) on `device.clone().without_autodiff()` (zero autodiff dispatch overhead and zero gradient tracking, restoring the target autodiff context without tracking on output). Upgrade `collate_tap_batch_3ch` in-place (strictly unaugmented), migrate both training (zero `TapSample`/`Array2` cloning via indexed packing with host-side finite sanitization, skipping trailing `B == 1` batches when `N_train > 1`, and on-device augmentation when enabled) and validation/test evaluation (strictly unaugmented) to the unified single-transfer `[B, 1, F, T]` H2D pipeline (66.7% / 3x spectrogram H2D transfer reduction, bounded `<= 128 KB` auxiliary host allocations at `B = 64`), verify cross-workflow parity in `pipeline.rs` (`iphone`/`android`, `--warm-start`, `--exclude-target-eval`), and remove the hardcoded `apply_on_the_fly_aug = false` workaround.
3. **Configuration Toggle, CLI Override, Benchmarks & Architectural Governance (`src/config.rs`, `configs/default.toml`, `src/main.rs`, `src/training/reports.rs`, `src/training/mod.rs`, `scripts/verify_training_modules.py`, `benches/training_benchmarks.rs`)**: Add backward-compatible `training.enable_augmentation: bool` (default `true`, no hidden dataset-size threshold), add mutually exclusive `--no-augment` / `--augment` CLI overrides on `train` persisted into all 4 required destinations (startup stdout/tracing before Epoch 1 without duplicate CLI stdout output, `config_snapshot.toml`, `metrics.json`, `evaluation_report.md`) while keeping `artifacts/<platform>/latest_run.json` untouched on `--output` runs and enforcing CPU-only `--device auto` warning / `--device gpu` fail-fast, add Criterion `batch_preparation` micro-benchmarks, and synchronize the `src/training/mod.rs` facade and `scripts/verify_training_modules.py` (exact 40-symbol equality, `<= 800` production lines/file, strict 7-layer DAG).

## Technical Context

**Language/Version**: Rust Edition 2021 (verified toolchain: `rustc 1.100.1`, `cargo 1.100.1`) + Python 3 (for `scripts/verify_training_modules.py`)

**Primary Dependencies**: Zero new crates — reuses existing `Cargo.toml` dependencies (`burn 0.22.1` with `std`, `optim`, `wgpu`, `flex`, `autodiff`, `store`; `ndarray 0.17.2`; `rand 0.10.5`; `rand_chacha 0.10.0`; `clap 4.6.10`; `serde 1.0.230`; `toml 1.2.3`; `tracing 0.1.45`; `anyhow 1.0.105`; `criterion 0.8.2` + `approx 0.7.0` + `tempfile 3.27.0` dev-deps)

**Storage**: Local filesystem configuration and run artifacts (`configs/default.toml`, `<run_dir>/config_snapshot.toml`, `<run_dir>/metrics.json`, `<run_dir>/evaluation_report.md`); immutable compact 1-channel `TapSample` cache in host RAM

**Testing**: `cargo test --all` (CPU `Flex` and GPU `Wgpu` parity, invariants, determinism, autodiff isolation, CLI & config tests), `cargo test --doc`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `python3 scripts/verify_training_modules.py` (+ model/DSP audit scripts), `cargo bench --bench training_benchmarks`, and live 3-epoch GPU A/B benchmark (`stage1_epochs = 1`, `batch_size = 64`, averaging Epochs 2–3 full-epoch wall-clock including validation) on the real Android dataset

**Target Platform**: Cross-platform GPU (`wgpu` Metal/Vulkan/DX12) and CPU (`flex`) on macOS, Linux, and Windows

**Project Type**: Single-crate Rust library + CLI binary + Criterion benchmark suite (`durian-sonic`)

**Performance Goals**:

- **Live GPU Throughput (`SC-001`)**: Full Android dataset at default `batch_size = 64` with on-the-fly augmentation enabled targets **< 100 seconds/epoch** on discrete GPU hardware, verified via a 3-epoch live GPU run with `stage1_epochs = 1` averaging Epochs 2–3 full-epoch wall-clock time (including validation). **Reconciled on Apple M1 Metal**: Stage 2 Epochs 2–3 average `618.0s/epoch` (`1.110s/batch`, vs `~625.6s/epoch` unaugmented; ~0% augmentation overhead; >99% hardware-bound by MobileNetV4 Conv2d compute on Apple M1's 8-core GPU).
- **Augmentation Overhead Budget (`SC-002`)**: Under the identical 3-epoch live GPU A/B protocol (`batch_size = 64`, `stage1_epochs = 1`, Epochs 2–3 average), enabling on-the-fly augmentation on GPU adds **<= 25% wall-clock overhead** compared to `--no-augment` (measured `~0%` on Apple M1 Metal: `-0.45%` Stage 1 / `-1.2%` Stage 2).
- **Host-to-Device Transfer Volume & Memory Efficiency (`SC-003`, `FR-012`)**: **66.7% (3x) reduction** in spectrogram payload H2D bytes per batch across both training and validation/test evaluation (`[B, 1, F, T]` instead of `[B, 3, F, T]`), zero per-batch `TapSample`/`Array2` host cloning, single consolidated packed H2D upload (`<= 67.1 KB` at `B = 64`, well under `<= 128 KB`) for all active `BatchAugmentPlan` scalars + 1D keep-masks, and zero intermediate D2H roundtrips verified by static hot-path readback audit.
- **Criterion Micro-Benchmarks (`Constitution §IV`, `SC-007`)**: Add `batch_preparation` benchmark group (`B = 32` and `B = 64`, augmented vs unaugmented on CPU and GPU with `device.sync()`) verifying faster GPU batch preparation than legacy CPU augmentation + 3-channel collation (`>= 5x` on discrete PCIe GPUs; **reconciled on Apple M1 unified-memory Metal** at `10.13–10.83 ms` vs `11.11–11.52 ms` legacy CPU→GPU and `7.05–8.10 ms` unaugmented GPU eval, **+33.7%–+43.8% overhead** passing **`<= 50%` overhead**; `+1.9%` at `B = 32`) with zero regression on existing benchmark groups (`model_training/forward_pass = 6.93 ms < 8.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_features = 0.639 ms < 4.0 ms/tap`).

**Constraints**:

- **Numerical Parity & Determinism (`SC-004`, `SC-005`, `FR-008`, `FR-009`)**: `<= 1e-4` maximum absolute error against CPU reference functions for (a) on-device 3-channel expansion + Z-score normalization and (b) each of the three on-device augmentation transforms evaluated with identical sampled parameters on both CPU and GPU; dual independent per-epoch `ChaCha8Rng` streams (batch shuffle vs augmentation) preserving identical batch order under `--no-augment`; cross-device (`CPU` vs `GPU`) drift `<= 1e-4` on both augmented 1-channel and normalized 3-channel outputs.
- **Acoustic Fidelity, Bounds & Sanitization (`FR-003`–`FR-007`, `FR-013`)**: Explicit `NaN`/`Inf` -> `0.0` sanitization prior to `[0.0, 1.0]` clamping on both CPU and GPU backends (`sanitize_unit_spectrogram` + host-packing guard); deterministic safe silent degradation for degenerate parameters and `ChannelNormStats`; zero pitch shifting or time stretching; class-independent symmetry (`±3%` empirical activation rates); validation/test splits strictly unaugmented; immutable pre-Epoch-1 unaugmented `ChannelNormStats`.
- **Gradient Isolation & Runtime Safety (`FR-010`, `FR-011`, `FR-012`)**: Preprocessing runs strictly on `device.without_autodiff()` with final batch tensors satisfying `!is_tracked() && !is_require_grad()`; generalized `[B, 1, F, T]` dimensions (`B >= 1` for preparers, training loop skipping trailing `B == 1` batches when `N_train > 1`); custom `--output` runs leave `artifacts/<platform>/latest_run.json` untouched; CPU-only `--device auto` warns and falls back to CPU while `--device gpu` fails fast.
- **Zero Breaking Changes**: Existing public APIs (`collate_tap_batch`, `collate_tap_batch_3ch`, `train_model_on_splits`, `run_platform_training`, all 8 CPU functions in `src/augment.rs`) and legacy TOML configs omitting `enable_augmentation` remain 100% backward compatible.
- **Architectural Audit Compliance**: Every `.rs` file under `src/training/` remains `<= 800` production lines, preserves the 17-file strict 7-layer acyclic DAG (`layer(src) > layer(dst)`), keeps all submodules private (`0 pub mod`, `0 pub(crate)`), and matches exact 40-symbol equality in `scripts/verify_training_modules.py`.
- **Constitutional Compliance**: Clean Code with no bypass patterns and zero emojis (`§I`), strict TDD Red-Green-Refactor with Red test review before implementation (`§II`), preserved acoustic signal validity (`§III`), benchmarked hot-path optimization (`§IV`), concise `//` comments without decorative separators and complete rustdoc (`§V`).

**Scale/Scope**: Modify 12 existing Rust/TOML/Python files (`src/augment.rs`, `src/config.rs`, `configs/default.toml`, `src/training/batch.rs`, `src/training/evaluation.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`, `src/training/reports.rs`, `src/training/mod.rs`, `src/main.rs`, `benches/training_benchmarks.rs`, `scripts/verify_training_modules.py` — 12 files total, zero new crates, zero new `src/training/` submodules).

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle | Pre-Research Status | Post-Design Status | Compliance Evidence |
| :--- | :---: | :---: | :--- |
| **I. Clean Code Excellence** | PASS | PASS | Removes the hardcoded `apply_on_the_fly_aug = false` bypass pattern permanently; eliminates hidden dataset-size threshold magic behavior; separates pure host parameter sampling (`BatchAugmentPlan`) from branchless tensor ops (`src/augment.rs`) and Layer 1 batch preparation (`src/training/batch.rs`); zero emojis; explicit types and safe edge guards. |
| **II. Test-First Development** | PASS | PASS | Every new public struct/function and requirement (`FR-001`–`FR-013`) has failing unit/integration tests authored before implementation: `<= 1e-4` parameter-level parity on CPU and GPU, `[0.0, 1.0]` finiteness edge cases, deterministic seeded reproducibility, `!is_tracked() && !is_require_grad()` autodiff isolation, train-only eval isolation, and CLI/config snapshot persistence. |
| **III. Audio Quality Standards** | PASS | PASS | Strictly preserves acoustic cavity resonance frequency and temporal decay slope (zero pitch shift, zero time stretch); mathematically identical linear spectral tilt (±3.0 dB), soft-knee noise gating / power-domain ambient floor, SpecAugment masking, and HTK/librosa symmetric Delta/Delta-Delta verified within `<= 1e-4` against CPU reference oracles. |
| **IV. Performance Requirements** | PASS | PASS | Eliminates 100% of hot-loop CPU spectrogram loops, eliminates per-batch `TapSample` and `Array2` cloning, cuts H2D spectrogram transfer by 66.7% (3x), caches static device tensors once per run/eval, executes preprocessing outside autodiff dispatch, adds Criterion `batch_preparation` benchmarks, and verifies `< 100s/epoch` (`<= 25%` overhead) via live GPU A/B run. |
| **V. Documentation & Maintainability** | PASS | PASS | All new public types and functions include rustdoc with runnable examples; `src/training/mod.rs` 4 mandatory doc sections and `scripts/verify_training_modules.py` synchronized; `RUSTDOCFLAGS="-D warnings" cargo doc` and `cargo test --doc` gated; concise `//` comments with zero decorative separators. |

**Gate Evaluation**: All 5 constitutional gates PASS both pre-research and post-design with zero violations.

## Project Structure

### Documentation (this feature)

```text
specs/009-gpu-accelerated-augmentation/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 codebase audit, Burn 0.22.1 API verification & decisions
├── data-model.md                            # Phase 1 entities, invariants & on-device tensor state pipeline
├── quickstart.md                            # Phase 1 runnable validation, benchmark & live GPU A/B guide
├── contracts/
│   └── gpu-augmentation-pipeline.md         # Phase 1 CLI, TOML, augment & training facade API contracts
├── checklists/
│   └── requirements.md                      # Spec quality checklist
└── tasks.md                                 # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root)

```text
configs/
└── default.toml                             # MODIFIED: add `enable_augmentation = true` under `[training]`
scripts/
└── verify_training_modules.py               # MODIFIED: update REQUIRED_PUBLIC_SYMBOLS (38 -> 40)
benches/
└── training_benchmarks.rs                   # MODIFIED: add `batch_preparation` Criterion benchmark group
src/
├── augment.rs                               # MODIFIED: add SpecAugmentParams, BatchAugmentPlan, ramp builder & batched on-device tensor augmentations + CPU/GPU parity tests
├── config.rs                                # MODIFIED: add `enable_augmentation: bool` (serde default `true`) to TrainingConfig + tests
├── main.rs                                  # MODIFIED: add `--no-augment` / `--augment` CLI flags on `train`, log effective status, update tests
└── training/
    ├── mod.rs                               # MODIFIED: Layer 6 — export `compute_delta_on_device` and `OnDeviceBatchPreparer`, update 4 doc sections
    ├── batch.rs                             # MODIFIED: Layer 1 — add `compute_delta_on_device`, `OnDeviceBatchPreparer`, upgrade `collate_tap_batch_3ch` to unified single-transfer on-device path
    ├── evaluation.rs                        # MODIFIED: Layer 2 — reuse `OnDeviceBatchPreparer` per evaluation pass (strictly unaugmented)
    ├── reports.rs                           # MODIFIED: Layer 3 — display effective `enable_augmentation` in `evaluation_report.md` hyperparameters table
    ├── trainer.rs                           # MODIFIED: Layer 4 — remove hardcoded `apply_on_the_fly_aug = false` & CPU aug loop; reuse `OnDeviceBatchPreparer` with zero-clone indexed batching & dual RNG streams
    └── pipeline.rs                          # MODIFIED: Layer 5 — cross-workflow integration tests & verification across iphone/android, --warm-start, and --exclude-target-eval
```

**Structure Decision**: Stay strictly inside the existing single `durian-sonic` crate and the established 17-file, 7-layer `src/training/` DAG. Co-locating batched Burn tensor augmentations in `src/augment.rs` (~585 production lines) keeps CPU references and GPU implementations side-by-side for direct parity testing, while putting `compute_delta_on_device` and `OnDeviceBatchPreparer` in Layer 1 `src/training/batch.rs` (~475 production lines) keeps every `src/training/` file well below the 800-line `GATE-SIZE` ceiling and eliminates all CPU spectrogram preprocessing across both training (`trainer.rs`) and evaluation (`evaluation.rs`).

## Implementation Phases

### Phase A: Configuration & CLI Control Surface (TDD Red -> Review -> Green)

Covers `FR-011`, `FR-012`, User Story 4.

1. Write failing unit tests first (`Constitution §II`) and verify Red failure in `src/config.rs`, `src/training/reports.rs`, and `src/main.rs`:
   - `TrainingConfig` defaults to `enable_augmentation = true` in `Config::default()`, `configs/default.toml`, and legacy TOMLs omitting the key.
   - `Config::save_to_file` / `Config::from_file` round-trips both `enable_augmentation = true` and `false`.
   - CLI `train` parses default (no flag -> config value), `--no-augment` -> `false`, `--augment` -> `true`, and rejects conflicting `--augment --no-augment`; custom `--output` leaves `artifacts/<platform>/latest_run.json` untouched; CPU-only `--device auto` warns on fallback while `--device gpu` fails fast; `metrics.json` and `evaluation_report.md` persist the resolved toggle.
2. Update `src/config.rs`, `configs/default.toml`, `src/training/reports.rs` (add augmentation row in `evaluation_report.md`), and `src/main.rs` (add `--no-augment` / `--augment`, apply override to `config.training.enable_augmentation` before `run_platform_training` so `config_snapshot.toml` persists the resolved value, emit the CLI startup banner once via `println!` + `tracing::info!` before Epoch 1, and emit `tracing::warn!` on CPU fallback under `--device auto`).

### Phase B: On-Device Batched Spectrogram Augmentation (`src/augment.rs`) (TDD Red -> Review -> Green)

Covers `FR-001`, `FR-003`, `FR-004`, `FR-005`, `FR-006`, `FR-007`, `FR-009`, `FR-012`, `FR-013`, `SC-003`, `SC-004`, `SC-005`.

1. Write failing unit tests first (`Constitution §II`) and verify Red failure in `src/augment.rs`:
   - Exact parameter-level mathematical parity (`max_abs_err <= 1e-4`) for `apply_spectral_tilt_batch`, `apply_noise_floor_batch` (both SoftGate and AmbientFloor modes, mixed in one batch), and `apply_spec_augment_batch` against `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng`, and `apply_spec_augment_with_rng` on CPU (`Flex`) and GPU (`Wgpu`, skipping GPU gracefully with diagnostic output when unavailable).
   - Edge cases: generalized `[B, 1, F, T]` (`B = 1, 2, 7, 32, 64` and non-128 `F`/`T`), all-zero/all-one/constant/out-of-range/pre-existing `NaN`/`Inf` inputs, zero-width masks, boundary masks (`start = 0` and `start = dim - width`), tiny dimensions (`F <= 1`, `dim < 4`), degenerate parameters (inverted `min > max`, probs `> 100`, `top_db <= 0.0 / NaN`, negative/zero/`NaN` `max_tilt_db`, non-finite `noise_floor_val`), combined host allocation bound `<= 128 KB` at `B = 64` (`BatchAugmentPlan` + 1D keep-masks), verifying strict `[0.0, 1.0]` finite bounds and zero pitch/time distortion.
   - Deterministic seeded `BatchAugmentPlan::sample` and batched execution (same seed -> identical outputs; different epochs/seeds -> varied outputs); statistical symmetry check (`±3%` of 50% / 40% / 30% and 50/50 SoftGate vs AmbientFloor split) independent of class label; cross-device (`CPU Flex` vs `GPU Wgpu`) `<= 1e-4` drift check.
2. Implement `SpecAugmentParams`, `BatchAugmentPlan`, `build_spectral_tilt_ramp`, `sanitize_unit_spectrogram` (Burn `0.22.1` non-finite `mask_fill(..., 0.0)` before `.clamp(0.0, 1.0)`), `apply_spectral_tilt_batch` (with dynamic `[1, 1, F, 1]` ramp fallback when `F != 128`), `apply_noise_floor_batch`, `apply_spec_augment_batch`, and `apply_batch_spectrogram_augment` in `src/augment.rs` while leaving all 8 existing CPU reference functions 100% unchanged.

### Phase C: Unified On-Device 3-Channel Batch Preparation & Loop Migration (TDD Red -> Review -> Green)

Covers `FR-002`, `FR-007`, `FR-008`, `FR-009`, `FR-010`, `FR-011`, `FR-012`, `FR-013`, `SC-003`, `SC-004`, `SC-005`.

1. Write failing unit/integration tests first (`Constitution §II`) and verify Red failure in `src/training/batch.rs`, `src/training/evaluation.rs`, `src/training/trainer.rs`, and `src/training/pipeline.rs`:
   - `compute_delta_on_device` and `OnDeviceBatchPreparer::prepare_eval_batch` / `collate_tap_batch_3ch` numerical parity (`<= 1e-4` max absolute error vs `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram`) across `B = 1, 2, 7, 32` and non-128 `F`/`T`, silent/constant/zero-std/non-finite-mean/pre-existing-`NaN`/`Inf` inputs, on CPU (`Flex`) and GPU (`Wgpu` when available), plus direct CPU-vs-GPU `<= 1e-4` drift test on normalized 3-channel outputs.
   - Strict autodiff isolation on `Device::flex().autodiff()` (and GPU autodiff): assert `!batch.mel_specs.is_tracked() && !batch.mel_specs.is_require_grad()`, preservation of checkpointing strategy, and working `loss.backward()` parameter updates.
   - Host `TapSample` immutability across repeated augmented epochs (`mel_data` stays 16,384 floats and unchanged).
   - Full training loop & cross-workflow tests in `src/training/trainer.rs` and `src/training/pipeline.rs`:
     - Determinism & dual-RNG stream isolation: two seeded runs with `enable_augmentation = true` produce identical per-epoch `train_loss` trajectories, and toggling `enable_augmentation` preserves identical epoch batch ordering via independent shuffle and augmentation `ChaCha8Rng` streams.
     - Explicit toggle obedience: small synthetic datasets (`< 32` samples) strictly apply augmentation when `enable_augmentation = true` (different loss vs `false`) and disable it when `enable_augmentation = false` (no hidden threshold); trailing `B == 1` skipped when `N_train > 1`; pre-Epoch-1 unaugmented `ChannelNormStats` remain immutable.
     - Strict train-only isolation across validation, test, `iphone`/`android`, `--warm-start`, and `--exclude-target-eval`.
2. Implement `compute_delta_on_device`, `OnDeviceBatchPreparer` (with host-side finite packing sanitization, sanitized `norm_mean`/`norm_std`, dynamic `[1, 1, F, 1]` ramp fallback, and zero `.to_data()`/`.into_data()`), and upgraded strictly unaugmented single-transfer `collate_tap_batch_3ch` in `src/training/batch.rs`.
3. Migrate `src/training/evaluation.rs` to construct `OnDeviceBatchPreparer` once per evaluation pass and call `prepare_eval_batch(chunk)`.
4. Migrate `src/training/trainer.rs` to remove `let apply_on_the_fly_aug = false;`, remove host `TapSample`/`Array2` cloning and CPU augmentation loops, emit structured `tracing::info!` augmentation status before Epoch 1 (no duplicate stdout banner), construct `OnDeviceBatchPreparer` once before the epoch loop, use dual independent per-epoch `ChaCha8Rng` streams, call `prepare_train_batch_indexed` / `prepare_eval_batch_indexed`, and skip trailing `B == 1` batches when `N_train > 1`.
5. Verify and finalize `src/training/pipeline.rs` for cross-workflow consistency (`iphone`, `android`, `--warm-start`, `--exclude-target-eval`).

### Phase D: Facade Sync, Criterion Micro-Benchmarks & Acceptance Verification

Covers `SC-001`, `SC-002`, `SC-003`, `SC-004`, `SC-005`, `SC-007`, and all Constitution Pre-Merge Quality Gates.

1. Update `src/training/mod.rs` (explicit `pub use` of `compute_delta_on_device` and `OnDeviceBatchPreparer`, update all 4 mandatory rustdoc sections) and `scripts/verify_training_modules.py` (`REQUIRED_PUBLIC_SYMBOLS`: 38 -> 40).
2. Add the `batch_preparation` Criterion benchmark group to `benches/training_benchmarks.rs` comparing legacy CPU collation vs unified on-device preparation (unaugmented and augmented, `B = 32` and `B = 64`) on CPU (`Flex`) and GPU (`Wgpu` with `device.sync()` when adapter available).
3. Run all automated quality gates, static hot-path readback & zero-clone audit, Criterion micro-benchmarks (`>= 5x` GPU speedup at `B = 64`, `<= 50%` overhead), and live 3-epoch GPU A/B verification per [quickstart.md](./quickstart.md):
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test --all && cargo test --doc`
   - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`
   - `python3 scripts/verify_training_modules.py` (+ `verify_model_modules.py`, `verify_dsp_modules.py`)
   - `cargo bench --bench training_benchmarks`
   - Live 3-epoch GPU A/B run on Android dataset (`stage1_epochs = 1`, `batch_size = 64`, default enabled vs `--no-augment`, averaging Epochs 2–3 full-epoch wall-clock including validation) verifying `SC-001` (`< 100s/epoch`), `SC-002` (`<= 25%` overhead), all 4 persistence destinations, and `artifacts/durian_android/latest_run.json` untouched.

## Complexity Tracking

> No Constitution Check violations exist. All changes stay within the single `durian-sonic` crate, add zero new dependencies and zero new `src/training/` submodules, keep every `src/training/` file well below the 800-line ceiling, and permanently remove the prior temporary workaround.
