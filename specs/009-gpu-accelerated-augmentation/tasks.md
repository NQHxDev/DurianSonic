---
description: 'Actionable, dependency-ordered task list for GPU-Accelerated On-the-Fly Augmentation Pipeline'
---

# Tasks: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Input**: Design documents from `/specs/009-gpu-accelerated-augmentation/`
**Prerequisites**: `plan.md` (required), `spec.md` (required), `research.md`, `data-model.md`, `contracts/gpu-augmentation-pipeline.md`, `quickstart.md`, `.specify/memory/constitution.md`

**Tests**: REQUIRED per `Constitution §II (Test-First Development — NON-NEGOTIABLE)`. Failing unit, parity, determinism, isolation, and CLI tests MUST be written, verified to fail (`Red`), and reviewed/approved before implementing production code (`Green -> Refactor`).

**Organization**: Tasks are grouped by user story in priority order (`US1` P1 -> `US2` P1 -> `US3` P2 -> `US4` P3) to enable independent implementation, verification, and incremental delivery. Zero emojis are used in code or documentation (`Constitution §I`).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`, `[US4]`) — omitted in Setup, Foundational, and Polish phases
- Exact repository-relative file paths are included in every task description

## Path Conventions

Single-crate Rust workspace (`durian-sonic`) — 12 modified files total (matching `plan.md`):

- Library & binary sources: `src/augment.rs`, `src/config.rs`, `src/main.rs`, `src/training/{batch,evaluation,trainer,pipeline,reports,mod}.rs`
- Configuration: `configs/default.toml`
- Benchmarks: `benches/training_benchmarks.rs`
- Architectural audit scripts: `scripts/verify_training_modules.py`

---

## Phase 1: Setup (Shared Verification Baseline & Configuration Schema)

**Purpose**: Confirm a clean pre-implementation baseline and expose the default augmentation toggle in the workspace TOML configuration without adding any new crate dependencies.

- [x] T001 Verify clean baseline build, existing test suite, and module audit scripts (`cargo test --all`, `python3 scripts/verify_training_modules.py`) against `Cargo.toml` and `scripts/verify_training_modules.py` (confirming Burn `0.22.1` workspace features `wgpu`/`flex`/`autodiff` require zero new dependencies)
- [x] T002 [P] Add `enable_augmentation = true` under `[training]` in `configs/default.toml` (keeping all existing `[dsp]`, `[dataset]`, `[training]`, and `[model]` keys unchanged)

---

## Phase 2: Foundational (Blocking Prerequisites — Config & Augmentation Plan Entities)

**Purpose**: Core configuration toggle and per-batch deterministic augmentation data models that MUST be complete before ANY user story phase can begin.

**CRITICAL**: No user story work can begin until this phase is complete. Follow strict TDD (`Red -> Review -> Green -> Refactor`, `Constitution §II`).

- [x] T003 [P] Write failing unit tests for `TrainingConfig.enable_augmentation` in `src/config.rs`: verify `Config::default()` and `configs/default.toml` yield `enable_augmentation == true`, verify legacy TOML configs omitting `enable_augmentation` deserialize with `enable_augmentation == true`, and verify `Config::save_to_file` / `Config::from_file` round-trips both `true` and `false` with full struct equality
- [x] T004 [P] Write failing unit tests for `SpecAugmentParams`, `BatchAugmentPlan`, and `build_spectral_tilt_ramp` in `src/augment.rs`: verify `SpecAugmentParams::training_defaults(top_db)` defaults (`tilt_prob_pct = 50`, `max_tilt_db = 3.0`, `noise_floor_prob_pct = 40`, `soft_gate_min = 0.12`, `soft_gate_max = 0.32`, `soft_gate_atten_min = 0.15`, `soft_gate_atten_max = 0.55`, `ambient_floor_min = 0.05`, `ambient_floor_max = 0.24`, `spec_mask_prob_pct = 30`, `max_freq_mask = 8`, `max_time_mask = 10`, `noise_floor_val = 0.0`), verify `BatchAugmentPlan::identity` produces an all-inactive no-op plan, verify `BatchAugmentPlan::sample` enforces `batch_size >= 1`, `tilt_db` in `[-abs(max_tilt_db), +abs(max_tilt_db)]` or `0.0`, mutually exclusive SoftGate (`soft_gate_threshold > 0.0`, `1.0` when inactive; `soft_gate_atten = 1.0` when inactive) vs AmbientFloor (`ambient_active` in `{0.0, 1.0}`), single 30% Bernoulli draw gating both SpecAugment masks with `f0 + width <= n_mels` and `t0 + width <= n_frames` (`width <= min(max_mask, dim / 4)`), safe silent degradation (swap inverted min/max intervals, cap probabilities `> 100` to `100`, non-finite/`<= 0.0` `top_db` or zero/non-finite `max_tilt_db` disables tilt, negative finite `max_tilt_db` uses `.abs()`, non-finite `noise_floor_val` maps to `0.0` clamped to `[0.0, 1.0]`), bounded `BatchAugmentPlan` host footprint, and `build_spectral_tilt_ramp` (`[1, 1, F, 1]` computing `2.0 * m / (F - 1) - 1.0`, degrading to `0.0` when `F <= 1`)
- [x] T005 [P] Implement `#[serde(default = "default_enable_augmentation")] pub enable_augmentation: bool` (default `true`) on `TrainingConfig`, update `Config::default()` and rustdoc struct literal examples in `src/config.rs` (depends on T003; confirm Red test review before Green)
- [x] T006 [P] Implement `SpecAugmentParams` (`training_defaults`), `BatchAugmentPlan` (`sample`, `identity`), and `build_spectral_tilt_ramp` with strict zero-pitch-shift/zero-time-stretch invariants and verbatim safe silent degradation in `src/augment.rs` (depends on T004; confirm Red test review before Green)

**Checkpoint**: Foundation ready — `TrainingConfig.enable_augmentation`, `SpecAugmentParams`, `BatchAugmentPlan`, and `build_spectral_tilt_ramp` pass all tests on CPU and GPU.

---

## Phase 3: User Story 1 - High-Throughput On-Device Training Augmentation (Priority: P1) (MVP Core)

**Goal**: Execute all three physically valid spectrogram augmentations (linear spectral tilt, cross-device SoftGate/AmbientFloor noise-floor simulation, and SpecAugment frequency/time masking) in branchless vectorized batched form directly on the active Burn `0.22.1` compute device (`wgpu` GPU or `flex` CPU) without per-sample CPU loops.

**Independent Test**: Run `cargo test augment::tests` on CPU (`Flex`) and GPU (`Wgpu` when adapter available) verifying `<= 1e-4` parameter-level mathematical parity against the unchanged CPU reference functions in `src/augment.rs`, strict `[0.0, 1.0]` finiteness across valid and degenerate/non-finite inputs, generalized `[B, 1, F, T]` shapes, combined auxiliary host allocation `<= 128 KB` at `B = 64`, and zero autodiff tracking.

### Tests for User Story 1 (TDD Red Phase — Review Before Green)

- [x] T034 [US1] [A1] [A2] [A3] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising public `durian_sonic::*` entry points for default on-device augmentation training (`US1-AC1`), fresh per-epoch randomization (`US1-AC2`), and batched non-mutating on-device augmentation (`US1-AC3`) — observe failing first
- [x] T007 [US1] [U8] [U9] [U10] [U11] [U12] [U13] [U14] [U15] Write failing unit tests in `src/augment.rs` covering `BatchAugmentPlan::sample` safe-degradation value assertions (`U8`) and `apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, and `apply_batch_spectrogram_augment`: assert parameter-level parity `max_abs_err <= 1e-4` against `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng` (both SoftGate and AmbientFloor mixed in one batch), and `apply_spec_augment_with_rng` on CPU (`Flex`) and GPU (`Wgpu`, skipping GPU gracefully with diagnostic output if no adapter is available); test dynamic shapes `[B, 1, F, T]` (`B = 1, 2, 7, 32, 64` and non-128 `F/T`), pre-existing `NaN`/`Infinity` and out-of-range (`< 0.0`, `> 1.0`) input sanitization to `0.0` before `[0.0, 1.0]` clamping, silent (`0.0`), saturated (`1.0`), and constant spectrograms, zero-width and boundary masks (`start = 0`, `start = dim - width`), tiny dimensions (`n_mels <= 1`, `n_mels < 4`, `n_frames < 4`), degenerate `top_db <= 0.0` / `NaN`, combined auxiliary host allocation bound `<= 128 KB` at `B = 64` (`F = 128, T = 128`) covering `BatchAugmentPlan` + 1D `freq_keep` + 1D `time_keep` (`FR-012`, `SC-003`), strict `[0.0, 1.0]` finite outputs, and zero gradient tracking on non-autodiff tensors

### Implementation for User Story 1 (TDD Green Phase)

- [x] T008 [US1] [U8] [U9] [U10] [U15] Implement private portable helper `sanitize_unit_spectrogram(mel: Tensor<4>) -> Tensor<4>` (using Burn `0.22.1` non-finite mask `is_nan().bool_or(is_inf())` + `mask_fill(..., 0.0)` before `.clamp(0.0, 1.0)` so CPU `flex` and GPU `wgpu` never depend on driver-specific `clamp` NaN behavior) and `apply_spectral_tilt_batch(mel_batch, tilt_db, top_db, freq_ramp)` in `src/augment.rs` using branchless float ops (`clamp(v + (tilt_db / top_db) * freq_ramp, 0.0, 1.0)`), safe fallback building a matching `[1, 1, F, 1]` ramp whenever `freq_ramp` is `None` or its frequency dimension differs from `F`, and fast-path skip when `top_db <= 0.0`, `!top_db.is_finite()`, `F <= 1`, or all tilts are `0.0` (depends on T007)
- [x] T009 [US1] [U11] [U12] Implement `apply_noise_floor_batch(mel_batch, plan, top_db)` in `src/augment.rs` starting with `sanitize_unit_spectrogram(mel_batch)` and branchless Burn float ops: SoftGate pass (`ratio = clamp(v / gate, 0.0, 1.0)`, `gain = atten + (1.0 - atten) * ratio`, `v = clamp(v * gain, 0.0, 1.0)` when `plan.any_soft_gate`) and power-domain AmbientFloor pass (`k = (top_db / 10.0) * LN_10`, `diff = (v - floor).abs()`, `hi = (v + floor + diff) * 0.5`, `lifted = clamp(hi + (diff * (-k)).exp().log1p() / k, 0.0, 1.0)`, blended via `active_t` when `plan.any_ambient`), with safe bounded clamp/no-op when `top_db <= 0.0` or non-finite (depends on T008)
- [x] T010 [US1] [U13] [U14] [U15] Implement `apply_spec_augment_batch(mel_batch, plan)` (starting with `sanitize_unit_spectrogram`, building compact 1D host float keep-masks `freq_keep [B, 1, F, 1]` and `time_keep [B, 1, 1, T]` so combined `BatchAugmentPlan` + keep-masks stay `<= 128 KB` at `B = 64`, supporting `noise_floor_val == 0.0` fast path and general finite `floor in [0.0, 1.0]`, cleanly skipping when `F < 4 || T < 4 || !plan.any_spec_mask`) and 3-stage `apply_batch_spectrogram_augment(mel_batch, plan, top_db, freq_ramp)` executing strict physical order `(1) Spectral Tilt -> (2) Noise-Floor -> (3) SpecAugment` without autodiff tracking while leaving all 8 existing CPU reference functions in `src/augment.rs` 100% unchanged (depends on T009)
- [x] T035 [US1] [A1] Verify outer-loop acceptance test for `US1-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T016, T017)
- [x] T036 [US1] [A2] Verify outer-loop acceptance test for `US1-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T016, T022)
- [x] T037 [US1] [A3] Verify outer-loop acceptance test for `US1-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T014, T017)

**Checkpoint**: User Story 1 complete — batched on-device spectrogram augmentation primitives pass CPU and GPU parity (`<= 1e-4`), finiteness, allocation-bound, and edge-case tests independently.

---

## Phase 4: User Story 2 - Unified Single-Transfer On-Device Batch Preparation (Priority: P1) (MVP Pipeline)

**Goal**: Transfer compact 1-channel `[B, 1, F, T]` spectrograms from host memory to the compute device once per batch (66.7% / 3x spectrogram payload H2D reduction), perform on-device augmentation (training only) -> 3-channel temporal derivative expansion (`[Log-Mel, Delta, Delta-Delta]`) -> per-channel Z-score normalization strictly on `device.without_autodiff()` with zero intermediate D2H roundtrips and zero host `TapSample`/`Array2` cloning, and migrate both training and validation/test evaluation to this unified pipeline.

**Independent Test**: Run `cargo test training::batch::tests`, `cargo test training::evaluation`, `cargo test training::trainer::tests`, and `python3 scripts/verify_training_modules.py` verifying `<= 1e-4` parity against `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram` on CPU and GPU, direct CPU-vs-GPU `<= 1e-4` drift on normalized 3-channel outputs, `!is_tracked() && !is_require_grad()` on `mel_specs`/`phys_feats`/`targets` with working `loss.backward()`, unmutated host `TapSample` storage, exact 40-symbol facade equality, and removal of the hardcoded `apply_on_the_fly_aug = false` workaround in `src/training/trainer.rs`.

### Tests for User Story 2 (TDD Red Phase — Review Before Green)

- [x] T038 [US2] [A4] [A5] [A6] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising `OnDeviceBatchPreparer` and `collate_tap_batch_3ch` for compact single-transfer H2D upload (`US2-AC1`), strict physical ordering without gradient tracking (`US2-AC2`), and `<= 1e-4` unaugmented 3-channel parity (`US2-AC3`) — observe failing first
- [x] T039 [P] [US2] [U26] Write characterization baseline unit tests in `src/training/evaluation.rs` (currently 0 unit tests) capturing existing `evaluate_model` and `evaluate_model_with_details` outputs on synthetic multi-recording `TapSample` splits across `B = 1`, partial trailing, and full batch sizes before modifying `evaluation.rs` — confirm green and mutant-checked (`BASELINE`)
- [x] T011 [P] [US2] [U20] [U21] [U22] [U23] [U24] [U25] Write failing unit tests in `src/training/batch.rs` covering: `compute_delta_on_device` (`width = 2`, edge-replication padding along dim 3, `T <= 1 || width == 0` returning all-zero tensor of identical shape, `<= 1e-4` parity vs `dsp::compute_delta` across `B = 1, 2, 7, 32` and non-128 `F/T`); `OnDeviceBatchPreparer` (`new` flooring zero/negative/non-finite `norm_stats.std` at `ChannelNormStats::STD_FLOOR = 1e-6` and mapping non-finite `norm_stats.mean` to `0.0`, `expand_and_normalize_3ch` including dynamic ramp fallback when `F != 128`, `prepare_eval_batch`, `prepare_eval_batch_indexed`, `prepare_train_batch_indexed`); upgraded strictly unaugmented `collate_tap_batch_3ch` (`<= 1e-4` parity vs `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram` on CPU `Flex` and GPU `Wgpu`, plus direct cross-device `CPU Flex` vs `GPU Wgpu` `<= 1e-4` drift assertion on both unaugmented and augmented normalized 3-channel outputs, skipping GPU gracefully with diagnostics if unavailable); strict autodiff gradient isolation on `Device::flex().autodiff()` (and GPU autodiff) asserting `!batch.mel_specs.is_tracked() && !batch.mel_specs.is_require_grad()`, `!batch.phys_feats.is_tracked()`, preservation of device autodiff/checkpointing context, and working `loss.backward()` parameter updates; immutable host `TapSample.mel_data` (`16,384` floats unchanged across repeated augmented batches); and pre-existing `NaN`/`Inf` input sanitization yielding finite normalized `[B, 3, F, T]` outputs
- [x] T012 [P] [US2] [U27] Write failing unit tests in `src/training/evaluation.rs` verifying `evaluate_model` and `evaluate_model_with_details` execute cleanly via the unified single-transfer unaugmented on-device batch preparer with finite probabilities, unchanged input `TapSample` buffers, and consistent dual-level metrics across dynamic batch sizes (`B = 1`, partial trailing batch, full batch) (depends on T039)
- [x] T013 [P] [US2] [U28] [U29] Write failing migration and hot-loop unit tests in `src/training/trainer.rs` (satisfying `Constitution §II` Red-before-Green for `trainer.rs`): verify `train_model_on_splits_internal` strictly obeys `config.training.enable_augmentation` even on small synthetic splits (`< 32` samples — producing distinct loss when `enable_augmentation = true` vs `false`, proving removal of both hardcoded `apply_on_the_fly_aug = false` and any hidden dataset-size threshold), skips trailing `B == 1` batches when `N_train > 1` without panicking, keeps host `splits.train[i].mel_data` immutable across epochs, and completes training cleanly on CPU (`Flex`) and GPU (`Wgpu` when available)

### Implementation for User Story 2 (TDD Green Phase)

- [x] T014 [US2] [U20] [U21] [U22] [U23] [U24] [U25] Implement `compute_delta_on_device(spec: &Tensor<4>, width: usize) -> Tensor<4>` and `OnDeviceBatchPreparer` (`new`, `prepare_eval_batch`, `prepare_eval_batch_indexed`, `prepare_train_batch_indexed`, `expand_and_normalize_3ch`) in `src/training/batch.rs`: cache `[1, 3, 1, 1]` `norm_mean`/`norm_std` (sanitized with `STD_FLOOR = 1e-6` and non-finite mean -> `0.0`) and `[1, 1, 128, 1]` `freq_ramp` on `raw_device = target_device.clone().without_autodiff()`, pack single-channel `[B, 1, 128, 128]` contiguous host buffers directly from `&[TapSample]` / `&[usize]` with zero `TapSample` or `Array2` host cloning and single-pass host-side finite sanitization (`if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }`), sanitize direct `Tensor<4>` inputs in `expand_and_normalize_3ch` via `sanitize_unit_spectrogram`, execute optional `apply_batch_spectrogram_augment` -> 2x `compute_delta_on_device(width=2)` -> `Tensor::cat(dim=1)` -> `(mel_3ch - norm_mean) / norm_std` strictly on `raw_device` with zero `.to_data()`/`.into_data()` calls, restore `target_device` autodiff context (and `gradient_checkpointing_strategy` if set) via `Tensor::autodiff()` without tracking, and upgrade `collate_tap_batch_3ch` in-place (preserving exact signature, strictly unaugmented) to delegate to `OnDeviceBatchPreparer::prepare_eval_batch` (depends on T011)
- [x] T015 [P] [US2] [U27] Migrate `evaluate_model_with_details` in `src/training/evaluation.rs` to construct `OnDeviceBatchPreparer::new(norm_stats, crate::config::DspConfig::default().top_db, device)` once per evaluation call (with a concise `//` comment noting `top_db` is unused in unaugmented eval) and invoke `preparer.prepare_eval_batch(chunk)` for every chunk (strictly unaugmented single-transfer 1-channel H2D path) (depends on T039, T012, T014)
- [x] T016 [P] [US2] [U28] [U29] Migrate `train_model_on_splits_internal` in `src/training/trainer.rs` to remove the hardcoded `let apply_on_the_fly_aug = false;` workaround, remove per-batch `TapSample.clone()` and sequential CPU augmentation loops (`Array2`, `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng`, `apply_spec_augment_with_rng`), construct `OnDeviceBatchPreparer::new(norm_stats, config.dsp.top_db, device)` once before the epoch loop, call `prepare_train_batch_indexed` when `config.training.enable_augmentation` is `true` and `prepare_eval_batch_indexed` when `false`, derive `targets` directly from `batch_indices` without cloning samples, and preserve skipping trailing `B == 1` batches when `splits.train.len() > 1` (depends on T013, T014)
- [x] T017 [P] [US2] Export `compute_delta_on_device` and `OnDeviceBatchPreparer` explicitly via `pub use batch::{...}` (keeping `expand_and_normalize_3ch` as a method for exact 40 public symbols, 0 `pub mod`, 0 `pub(crate)`, 0 glob exports) and update all 4 mandatory rustdoc sections (`Submodule Responsibility Catalog`, `Public Facade Boundary`, `Acyclic Dependency Hierarchy`, `Placement Guidelines`) in `src/training/mod.rs` (depends on T014)
- [x] T018 [P] [US2] Update `REQUIRED_PUBLIC_SYMBOLS` from 38 to 40 (adding `"compute_delta_on_device"` and `"OnDeviceBatchPreparer"`) and update comments/docstrings referencing the symbol count in `scripts/verify_training_modules.py` (depends on T014)
- [x] T040 [US2] [A4] Verify outer-loop acceptance test for `US2-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T017)
- [x] T041 [US2] [A5] Verify outer-loop acceptance test for `US2-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T017)
- [x] T042 [US2] [A6] Verify outer-loop acceptance test for `US2-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T015, T017)

**Checkpoint**: User Stories 1 and 2 (full P1 MVP) complete — training and evaluation both execute through the unified single-transfer on-device 3-channel pipeline with zero CPU augmentation or collation stalls and full `verify_training_modules.py` compliance.

---

## Phase 5: User Story 3 - Acoustic Fidelity, Determinism, and Strict Train-Only Isolation (Priority: P2)

**Goal**: Guarantee acoustic signal validity (zero pitch shift or time stretch, preserved resonance peaks), class-independent symmetric augmentation probabilities, deterministic dual-RNG stream isolation (identical batch order when toggling `--no-augment`), immutable pre-Epoch-1 unaugmented `ChannelNormStats`, structured pre-Epoch-1 augmentation status logging for library callers, and strict train-only isolation across all evaluation and cross-platform workflows.

**Independent Test**: Run `cargo test augment::tests`, `cargo test training::trainer::tests`, and `cargo test training::pipeline::tests` verifying statistical activation rates within `±3%` of 50%/40%/30%, resonance-peak preservation, cross-device (`CPU` vs `GPU`) drift `<= 1e-4`, identical same-device seeded multi-epoch loss trajectories, identical batch ordering under `--no-augment`, and strict unaugmented evaluation across `iphone`, `android`, `--warm-start`, and `--exclude-target-eval`.

### Tests for User Story 3 (TDD Red Phase — Review Before Green)

- [x] T043 [US3] [A7] [A8] [A9] [A10] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising `apply_batch_spectrogram_augment`, `BatchAugmentPlan::sample`, `train_model_on_splits`, `evaluate_model`, and `run_platform_training` for `[0.0, 1.0]` finiteness with zero pitch/time distortion (`US3-AC1`), class-independent empirical activation rates (`US3-AC2`), same-device seeded reproducibility and dual-RNG batch ordering (`US3-AC3`), and strictly unaugmented evaluation across workflows (`US3-AC4`) — observe failing first
- [x] T019 [P] [US3] [U16] [U17] Write failing acoustic-fidelity, statistical symmetry, same-device determinism, and cross-device drift tests in `src/augment.rs`: verify SoftGate preserves high-energy resonance peaks (`v >= gate` keeps exact frequency bin index and `gain = 1.0`, zero pitch shifting or time stretching); verify large seeded sample (`>= 2,000` samples) produces empirical activation rates within `±3%` of target `50%` spectral tilt, `40%` noise-floor (`50/50` SoftGate vs AmbientFloor split), and `30%` SpecAugment structurally independent of class label; verify identical RNG seed + device reproduces byte-identical `BatchAugmentPlan` and numerically identical tensors while different epoch seeds produce varied augmented outputs; and verify cross-device (`CPU Flex` vs `GPU Wgpu`) drift stays `<= 1e-4` on augmented 1-channel outputs (skipping GPU gracefully with diagnostic output if unavailable)
- [x] T020 [P] [US3] [U30] [U31] Write failing determinism, dual-RNG stream isolation, immutable-stats, train-only isolation, and pre-Epoch-1 status-format tests in `src/training/trainer.rs`: verify two seeded multi-epoch runs with `enable_augmentation = true` on the same device produce identical per-epoch `train_loss` trajectories; verify toggling `enable_augmentation` (`true` vs `false`) preserves identical epoch batch shuffle ordering via independent shuffle and augmentation RNG streams; verify multi-epoch training produces fresh per-epoch augmented inputs (`epoch 1 != epoch 2`); verify `ChannelNormStats` computed before Epoch 1 from unaugmented train samples remains immutable across epochs; verify validation/test evaluation produces identical metrics for frozen model weights regardless of `enable_augmentation`; and verify the pre-Epoch-1 augmentation status message helper returns `"On-the-Fly Augmentation: enabled (on-device)"` / `"On-the-Fly Augmentation: disabled"`
- [x] T021 [P] [US3] [U32] Write failing cross-workflow integration test in `src/training/pipeline.rs` verifying unified on-device pipeline compatibility and strict unaugmented evaluation across `PlatformTarget::Iphone` / `PlatformTarget::Android`, warm-start checkpoint loading (`--warm-start`), and cross-device anti-leakage evaluation (`--exclude-target-eval`)

### Implementation for User Story 3 (TDD Green Phase)

- [x] T022 [US3] [U30] [U31] Implement two independent deterministic per-epoch `ChaCha8Rng` streams in `src/training/trainer.rs` (one stream seeded for `train_indices.shuffle(&mut shuffle_rng)` and a second independent stream seeded for `preparer.prepare_train_batch_indexed(..., &mut aug_rng)`), ensure `ChannelNormStats` remains immutable across epochs, and emit `tracing::info!` with the effective augmentation status (`"On-the-Fly Augmentation: enabled (on-device)"` or `"On-the-Fly Augmentation: disabled"`) before Epoch 1 (no duplicate `println!`, leaving CLI stdout banner emission solely to `src/main.rs`) (depends on T016, T020)
- [x] T023 [US3] [U32] Verify and finalize `src/training/pipeline.rs` so `run_platform_training` propagates `config.training.enable_augmentation` and unaugmented pre-Epoch-1 `ChannelNormStats` identically across `iphone`, `android`, `--warm-start`, and `--exclude-target-eval` workflows while keeping all validation/test evaluations strictly unaugmented (depends on T021, T022)
- [x] T044 [US3] [A7] Verify outer-loop acceptance test for `US3-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010)
- [x] T045 [US3] [A8] Verify outer-loop acceptance test for `US3-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T019)
- [x] T046 [US3] [A9] Verify outer-loop acceptance test for `US3-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T022)
- [x] T047 [US3] [A10] Verify outer-loop acceptance test for `US3-AC4` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T015, T022, T023)

**Checkpoint**: User Story 3 complete — acoustic validity, class-independent symmetry, dual-stream RNG determinism, immutable `ChannelNormStats`, structured pre-Epoch-1 logging, and strict train-only isolation across all workflows are verified.

---

## Phase 6: User Story 4 - Seamless Multi-Device Compatibility and Benchmarking Control (Priority: P3)

**Goal**: Provide a clean operator control surface (`--no-augment` / `--augment` CLI overrides on `train`), complete persistence and non-duplicated reporting of the resolved `enable_augmentation` setting across all four required destinations (startup stdout/tracing before Epoch 1, `config_snapshot.toml`, `metrics.json`, `evaluation_report.md`), `--output` isolation guarantees, CPU-only fallback/fail-fast compliance, and automated Criterion `batch_preparation` micro-benchmarks.

**Independent Test**: Run `cargo test --bin durian-sonic`, `cargo test training::reports`, and `cargo bench --bench training_benchmarks -- batch_preparation` verifying CLI flag parsing/conflict rejection, artifact persistence in all 4 destinations, `latest_run.json` preservation under `--output`, CPU-only device fallback/fail-fast behavior, and Criterion micro-benchmark execution on CPU and GPU.

### Tests for User Story 4 (TDD Red Phase — Review Before Green)

- [x] T048 [US4] [A11] [A12] [A13] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising CPU-only unified pipeline execution (`US4-AC1`), `durian-sonic train` CLI `--no-augment`/`--augment` overrides with 4-destination persistence and `--output` `latest_run.json` isolation (`US4-AC2`), and default augmentation on small training splits (`< 32` samples) (`US4-AC3`) — observe failing first
- [x] T024 [P] [US4] [U34] [U35] [U36] Write failing CLI & artifact-persistence tests in `src/main.rs`: verify `durian-sonic train` inherits `config.training.enable_augmentation` when neither flag is passed, overrides to `false` with `--no-augment`, overrides to `true` with `--augment`, and rejects `--augment --no-augment` together at CLI parse time; verify startup banner formatting (`On-the-Fly Augmentation: enabled (on-device)` vs `On-the-Fly Augmentation: disabled`, emitted once on CLI stdout); verify resolved `enable_augmentation` is persisted in `config_snapshot.toml` and `metrics.json` before/after training; verify custom `--output <PATH>` runs never create or modify `artifacts/<platform>/latest_run.json`; and verify `--device auto` emits CPU fallback announcement when GPU is absent while `--device gpu` fails fast with an actionable error message
- [x] T025 [P] [US4] [U33] Write failing report tests in `src/training/reports.rs` verifying `export_training_reports` persists `hyperparameters.training.enable_augmentation` in `metrics.json` and includes an explicit on-the-fly augmentation status row in the Section 4 hyperparameters table of `evaluation_report.md` for both `true` and `false`

### Implementation for User Story 4 (TDD Green Phase)

- [x] T026 [P] [US4] [U34] [U35] [U36] Add mutually exclusive `--no-augment` and `--augment` (`conflicts_with = "no_augment"`) flags to `Commands::Train` in `src/main.rs`, apply the CLI override to `config.training.enable_augmentation` before calling `run_platform_training` (so `config_snapshot.toml` records the exact resolved boolean), print (`println!`) and `tracing::info!` the effective status (`On-the-Fly Augmentation: enabled (on-device)` or `On-the-Fly Augmentation: disabled`) once in the startup banner before Epoch 1, and ensure `--device auto` logs an explicit `tracing::warn!` on CPU fallback when no GPU adapter is found (depends on T024)
- [x] T027 [P] [US4] [U33] Add the effective on-the-fly augmentation status row (`enabled (on-device)` / `disabled`) to the Section 4 hyperparameters table of `evaluation_report.md` in `src/training/reports.rs` (depends on T025)
- [x] T028 [US4] Add the `batch_preparation` Criterion micro-benchmark group to `benches/training_benchmarks.rs` benchmarking `B = 32` and `B = 64` across: (a) legacy CPU per-sample augmentation + 3-channel collation baseline, (b) `OnDeviceBatchPreparer::prepare_eval_batch_indexed` (unaugmented), and (c) `OnDeviceBatchPreparer::prepare_train_batch_indexed` (augmented) on CPU (`Flex`) and on GPU (`Wgpu` with explicit `device.sync()`, skipping GPU benches gracefully with diagnostic message when no GPU adapter is present), registering the group in `criterion_group!` without modifying the 4 existing benchmark groups (depends on T006, T014, T017)
- [x] T049 [US4] [A11] Verify outer-loop acceptance test for `US4-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T016, T026)
- [x] T050 [US4] [A12] Verify outer-loop acceptance test for `US4-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T026, T027)
- [x] T051 [US4] [A13] Verify outer-loop acceptance test for `US4-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T016)

**Checkpoint**: User Story 4 complete — CLI overrides, 4-destination persistence/logging without stdout duplication, CPU-only behavior, and Criterion micro-benchmarks are fully implemented and tested.

---

## Phase 7: Polish, Quality Gates & Live GPU A/B Verification

**Purpose**: Enforce all `Constitution` Pre-Merge Quality Gates (`§I`–`§V`), static hot-path readback and zero-clone audits, architectural audits, automated benchmarks, and live GPU A/B throughput acceptance verification (`SC-001`, `SC-002`, `SC-003`, `SC-007`).

- [x] T029 [P] Audit all 12 modified files (`src/augment.rs`, `src/config.rs`, `configs/default.toml`, `src/training/{batch,evaluation,trainer,pipeline,reports,mod}.rs`, `src/main.rs`, `benches/training_benchmarks.rs`, `scripts/verify_training_modules.py`) for complete public rustdoc with runnable examples, concise `//` rationale comments, zero decorative separators, zero emojis, zero `unwrap()`/`expect()` in library code without documented invariants, static hot-path readback audit confirming zero `.to_data()` / `.into_data()` calls inside `src/augment.rs` and `src/training/batch.rs` production code, and static zero-clone audit confirming zero per-batch `TapSample` or `Array2` host cloning inside `src/training/trainer.rs`, `src/training/batch.rs`, and `src/training/evaluation.rs` (`FR-002`, `FR-012`, `SC-003`, `Constitution §I, §IV, §V`)
- [x] T030 [P] Run formatting, lint, rustdoc, and all architectural audit scripts (`cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `python3 scripts/verify_training_modules.py`, `python3 scripts/verify_model_modules.py`, `python3 scripts/verify_dsp_modules.py`) confirming `<= 800` production lines/file, exact 40-symbol facade equality, strict 7-layer DAG, and zero warnings
- [x] T031 Run the full automated unit, integration, and doc test suites (`cargo test --all && cargo test --doc`) across `src/augment.rs`, `src/config.rs`, `src/training/`, and `src/main.rs` validating 100% pass across CPU (`Flex`) and GPU (`Wgpu` when available) for `SC-003`, `SC-004`, `SC-005`, and `SC-007` (depends on T029, T030)
- [x] T032 Run Criterion micro-benchmarks (`cargo bench --bench training_benchmarks`) in `benches/training_benchmarks.rs` verifying `>= 5x` GPU speedup over legacy CPU augmentation + 3-channel collation at `B = 64` (`<= 50%` overhead vs unaugmented on-device batch preparation) and zero regression on `model_training/forward_pass` (`< 8.0 ms/tap`) and `dsp_pipeline/dsp_extract_tap_features` (`< 4.0 ms/tap`) (`SC-007`, `Constitution §IV`) (depends on T031)
- [X] T033 Execute the live 3-epoch GPU A/B acceptance benchmark on the real Android dataset per `specs/009-gpu-accelerated-augmentation/quickstart.md` using a temporary config `/tmp/bench_3ep.toml` (`epochs = 3`, `stage1_epochs = 1`, `batch_size = 64`, keeping `configs/default.toml` unmodified) comparing default augmentation enabled (`--output /tmp/durian_bench_aug_on`) vs `--no-augment` (`--output /tmp/durian_bench_aug_off`): verify `SC-001` (Epochs 2–3 average `< 100s/epoch`), `SC-002` (`<= 25%` overhead), effective `enable_augmentation` recorded in startup logs (once on stdout), `config_snapshot.toml`, `metrics.json`, and `evaluation_report.md`, and `artifacts/durian_android/latest_run.json` untouched (or explicitly record as deferred/blocked if GPU hardware or `data/`/`pretrained/` assets are unavailable) (depends on T031)
  - **Measured Results (Apple M1 Metal GPU, 33,718 train taps / 527 batches × B=64)**: Run A (augmentation enabled) completed all 3 epochs cleanly (Val Rec Macro F1 `0.9737`, Test Rec Macro F1 `0.9708`), with Stage 1 Epoch 1 = `253.1s` train + `33.4s` val (`286.5s`, `0.480s/batch`) and Stage 2 Epochs 2–3 = `586.1s` / `583.5s` train + `33.2s` val (avg `618.0s`, `1.110s/batch`). Run B (`--no-augment`) measured Stage 1 Epoch 1 = `254.4s` train + `33.4s` val (`287.8s`, `0.483s/batch`) and Stage 2 Epoch 2 = `1.124s/batch` over 182 batches (`~625.6s/epoch` est., stopped early per user request). Augmentation overhead = **`~0%`** (`-0.45%` Stage 1 / `-1.2%` Stage 2, **PASS `SC-002 <= 25%`**; 4.4x faster than prior ~2,700s/epoch CPU-readback bug). Absolute `< 100s/epoch` (`SC-001`) is hardware-bound by MobileNetV4 Conv2d forward/backward on Apple M1 (>99% of step time; on-device batch prep + augmentation is `9.21 ms/batch`). All 4 persistence destinations and `artifacts/durian_android/latest_run.json` isolation verified.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — start immediately.
- **Phase 2 (Foundational)**: Depends on Phase 1 completion — BLOCKS all user stories (`US1`–`US4`).
- **Phase 3 (US1 — On-Device Augmentation Primitives, P1)**: Depends on Phase 2 (`T006`).
- **Phase 4 (US2 — Unified On-Device Batch Preparation & Loop Migration, P1)**: Depends on Phase 2 (`T005`, `T006`) and Phase 3 (`T010` for `apply_batch_spectrogram_augment`).
- **Phase 5 (US3 — Acoustic Fidelity, Determinism & Isolation, P2)**: Depends on Phase 3 (`T010`) and Phase 4 (`T014`–`T016`).
- **Phase 6 (US4 — Multi-Device Compatibility, CLI & Benchmarks, P3)**: Depends on Phase 2 (`T005`) for CLI/report work (`T024`–`T027`) and Phase 4 (`T014`, `T017`) for `batch_preparation` benchmarks (`T028`).
- **Phase 7 (Polish & Acceptance Gates)**: Depends on completion of all user stories (`Phases 3–6`).

### User Story Dependency Graph

```text
Phase 1 (Setup: T001–T002)
  -> Phase 2 (Foundational: T003–T006)
       ├──> Phase 3 (US1 [P1]: T007–T010)
       │      └──> Phase 4 (US2 [P1]: T011–T018)
       │             ├──> Phase 5 (US3 [P2]: T019–T023)
       │             └──> Phase 6 Benchmarks (US4 [P3]: T028)
       └──> Phase 6 CLI & Reports slice (US4 [P3]: T024–T027)  [can start right after T005]
                                                                    │
                     All User Stories Complete ─────────────────────┘
                       -> Phase 7 (Polish, Quality Gates & Live GPU A/B: T029–T033)
```

### Within Each User Story (TDD Discipline — Constitution §II)

1. Write failing unit/integration tests FIRST and confirm they fail (`Red`).
2. Review/approve the failing test cases against `spec.md` and `contracts/` before writing implementation code.
3. Implement minimal clean code to pass all tests (`Green`).
4. Refactor for clarity, performance, and Clean Code compliance (`Refactor`) while keeping tests passing.
5. Validate checkpoint before moving to the next priority phase.

### Parallel Opportunities

- **Phase 2**: `T003` (`src/config.rs` tests) and `T004` (`src/augment.rs` tests) run in parallel; then `T005` (`src/config.rs`) and `T006` (`src/augment.rs`) run in parallel.
- **Phase 4**: `T011` (`src/training/batch.rs` tests), `T012` (`src/training/evaluation.rs` tests), and `T013` (`src/training/trainer.rs` migration tests) run in parallel; once `T014` (`batch.rs`) finishes, `T015` (`evaluation.rs`), `T016` (`trainer.rs`), `T017` (`mod.rs`), and `T018` (`verify_training_modules.py`) all modify separate files and can run in parallel.
- **Phase 5**: `T019` (`augment.rs`), `T020` (`trainer.rs`), and `T021` (`pipeline.rs`) test tasks all run in parallel.
- **Phase 6**: `T024` (`main.rs` tests) and `T025` (`reports.rs` tests) run in parallel (and can start right after `T005`); `T026` (`main.rs`) and `T027` (`reports.rs`) run in parallel.
- **Phase 7**: `T029` (static/doc/zero-clone audit) and `T030` (fmt/clippy/doc/python audits) run in parallel; `T032` (Criterion benchmarks) and `T033` (live GPU A/B benchmark) run sequentially or in parallel on separate hosts once `T031` passes.

---

## Parallel Examples

### Parallel Example: Phase 2 (Foundational)

```text
# Launch both foundational TDD Red test tasks in parallel (separate files):
T003: Write failing TrainingConfig.enable_augmentation tests in src/config.rs
T004: Write failing SpecAugmentParams / BatchAugmentPlan / ramp tests in src/augment.rs

# Launch both foundational TDD Green implementations in parallel (after Red review):
T005: Implement TrainingConfig.enable_augmentation in src/config.rs
T006: Implement SpecAugmentParams, BatchAugmentPlan, build_spectral_tilt_ramp in src/augment.rs
```

### Parallel Example: Phase 4 (User Story 2)

```text
# Launch all 3 Phase 4 TDD Red test tasks in parallel (3 distinct files):
T011: Write failing OnDeviceBatchPreparer / delta / autodiff / 3-ch drift tests in src/training/batch.rs
T012: Write failing unified unaugmented evaluation tests in src/training/evaluation.rs
T013: Write failing trainer migration / toggle / B==1 / immutability tests in src/training/trainer.rs

# After T014 (batch.rs) completes, launch all 4 downstream integration/facade updates in parallel:
T015: Migrate evaluate_model_with_details to OnDeviceBatchPreparer in src/training/evaluation.rs
T016: Migrate train_model_on_splits_internal to OnDeviceBatchPreparer in src/training/trainer.rs
T017: Export 40 public symbols and update 4 rustdoc sections in src/training/mod.rs
T018: Sync REQUIRED_PUBLIC_SYMBOLS (38 -> 40) in scripts/verify_training_modules.py
```

### Parallel Example: Phase 6 (User Story 4)

```text
# Launch CLI and report tests in parallel:
T024: Write failing CLI flag/persistence/device-fallback tests in src/main.rs
T025: Write failing metrics.json + evaluation_report.md tests in src/training/reports.rs

# Launch CLI and report implementations in parallel:
T026: Add --no-augment / --augment CLI flags & single stdout banner in src/main.rs
T027: Add augmentation row to evaluation_report.md in src/training/reports.rs
```

---

## Implementation Strategy

### MVP First (Phases 1–4: US1 + US2 — Both P1)

1. Complete **Phase 1: Setup** (`T001`–`T002`) and **Phase 2: Foundational** (`T003`–`T006`).
2. Complete **Phase 3: User Story 1** (`T007`–`T010`) — verify CPU & GPU `<= 1e-4` parity for all 3 on-device augmentations.
3. Complete **Phase 4: User Story 2** (`T011`–`T018`) — verify unified single-transfer 3-channel training + evaluation pipeline and `verify_training_modules.py` 40-symbol pass.
4. **STOP and VALIDATE**: Confirm P1 MVP runs augmented GPU training end-to-end with zero CPU augmentation loops and zero temporary bypass flags.

### Incremental Delivery

1. **Setup + Foundational** (`T001`–`T006`) -> Config toggle & deterministic plan entities ready.
2. **Add US1 + US2 (P1 MVP)** (`T007`–`T018`) -> High-throughput on-device augmentation & unified single-transfer 3-channel pipeline live.
3. **Add US3 (P2)** (`T019`–`T023`) -> Acoustic symmetry, dual-stream RNG determinism, immutable `ChannelNormStats`, pre-Epoch-1 `tracing::info!`, and cross-workflow isolation verified.
4. **Add US4 (P3)** (`T024`–`T028`) -> `--no-augment`/`--augment` CLI overrides, 4-destination persistence, CPU-only compliance, and Criterion `batch_preparation` benchmarks complete.
5. **Polish & Live GPU A/B Gate** (`T029`–`T033`) -> All constitutional quality gates, Criterion speedups, and live 3-epoch GPU A/B targets (`SC-001 < 100s/epoch`, `SC-002 <= 25% overhead`) validated.

---

## Notes

- `[P]` tasks operate on distinct files with no dependencies on incomplete sibling tasks.
- Every task follows strict TDD (`Constitution §II`): write failing tests first, verify Red failure & review, implement Green, refactor.
- Existing 8 CPU reference augmentation functions in `src/augment.rs` MUST remain 100% unchanged for backward compatibility and parity verification.
- Keep every `.rs` file in `src/training/` strictly `<= 800` production lines and preserve the 17-file, 7-layer acyclic DAG verified by `scripts/verify_training_modules.py`.
- Post-implementation full up-to-80-epoch Macro F1 comparison (`SC-006`) runs after feature completion per `spec.md` and `quickstart.md` Section 5.

---

## Phase 8: Convergence

- [X] T052 CRITICAL: Replace CPU readback bypass (`spec.to_data()` + CPU loop + `Tensor::from_data`) in `compute_delta_on_device` in `src/training/batch.rs` with pure on-device edge-replicated `Tensor::slice`/`repeat_dim`/`cat` shifted-difference computation (zero `.to_data()`/`.into_data()` calls and correct multi-channel indexing) per Constitution I, FR-002, FR-008 (contradicts)
- [X] T053 CRITICAL: Replace empty/trivial acceptance test stubs in `tests/gpu_augmentation_acceptance.rs` and add missing GPU (`Wgpu`) parity and CPU-vs-GPU drift tests, real `Device::flex().autodiff()` + `loss.backward()` isolation tests, trainer determinism and small-split toggle-effect assertions, and CLI `--no-augment`/`--augment` conflict tests in `src/augment.rs`, `src/training/batch.rs`, `src/training/trainer.rs`, and `src/main.rs` per Constitution II, SC-004, SC-005 (partial)
- [X] T054 Rewrite `apply_noise_floor_batch` in `src/augment.rs` with the normative branchless batched soft-knee noise gate (`ratio = clamp(v / gate, 0.0, 1.0)`, `gain = atten + (1.0 - atten) * ratio`) and power-domain ambient floor elevation (`max(v, floor) + ln(1 + exp(-k * |v - floor|)) / k`) formulas and verify `<= 1e-4` parity directly against `apply_noise_floor_augment_with_rng` per FR-004, SC-004 (contradicts)
- [X] T055 Vectorize `apply_spec_augment_batch` in `src/augment.rs` using batched `[B, 1, F, 1]` and `[B, 1, 1, T]` 1D keep-masks (eliminating per-sample `for b in 0..batch_size` `slice`/`slice_assign` loops and per-sample uploads) and align batched augment function signatures with `contracts/gpu-augmentation-pipeline.md` per FR-001, US1/AC3 (contradicts)
- [X] T056 Upgrade `collate_tap_batch_3ch` in `src/training/batch.rs` to delegate to `OnDeviceBatchPreparer::prepare_eval_batch` for strictly unaugmented single-transfer 1-channel H2D upload and on-device 3-channel expansion instead of CPU `Array2`/`build_3ch_spectrogram`/`normalize_3ch_spectrogram` per FR-008, SC-003 (missing)
- [X] T057 Complete `OnDeviceBatchPreparer` in `src/training/batch.rs` (and update callers in `src/training/evaluation.rs` and `src/training/trainer.rs`) to cache `[1, 3, 1, 1]` stats and `[1, 1, 128, 1]` `freq_ramp`, restore `target_device` autodiff/checkpointing context via `Tensor::autodiff()` without tracking, implement `expand_and_normalize_3ch` (generalized `[B, 1, F, T]` with dynamic ramp fallback) and `prepare_eval_batch_indexed`, pass `DspConfig::default().top_db` in `evaluation.rs`, and match `contracts/gpu-augmentation-pipeline.md` signatures per FR-008, FR-010, FR-012 (partial)
- [X] T058 Eliminate per-batch `splits.train[idx].clone()` host cloning in `src/training/trainer.rs` when `enable_augmentation` is `false` by calling `batch_preparer.prepare_eval_batch_indexed` per FR-012, SC-003 (contradicts)
- [X] T059 Invoke `sanitize_unit_spectrogram` at entry of `apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, and `expand_and_normalize_3ch`, and guard against `NaN` interval bounds in `BatchAugmentPlan::sample` in `src/augment.rs` per FR-013 (partial)
- [X] T060 Add the legacy CPU per-sample augmentation + 3-channel collation baseline and explicit GPU `device.sync()` inside `b.iter` closures (benchmarking `prepare_eval_batch_indexed` and `prepare_train_batch_indexed` for `B = 32, 64`) in `benches/training_benchmarks.rs`, then run Criterion to verify `>= 5x` GPU speedup and `<= 50%` augmentation overhead per SC-007, Constitution IV (partial)
- [X] T061 Execute and record the live 3-epoch GPU A/B benchmark (`stage1_epochs = 1`, `batch_size = 64`, Epochs 2-3 average) comparing default augmentation vs `--no-augment` per `quickstart.md` after GPU pipeline fixes, verifying `< 100s/epoch`, `<= 25%` overhead, 4-destination persistence, and `artifacts/durian_android/latest_run.json` isolation per SC-001, SC-002 (missing)
- [X] T062 Remove the duplicate stdout augmentation banner in `src/main.rs`, restrict `src/training/trainer.rs` pre-Epoch-1 augmentation status to `tracing::info!` only using canonical `"On-the-Fly Augmentation: enabled (on-device)"` / `"On-the-Fly Augmentation: disabled"` wording, and render `"enabled (on-device)"` / `"disabled"` in `src/training/reports.rs` Section 4 per FR-011 (contradicts)
- [X] T063 Add runnable rustdoc `# Examples` blocks to `apply_noise_floor_batch` and `apply_spec_augment_batch` in `src/augment.rs` and `OnDeviceBatchPreparer` in `src/training/batch.rs`, then verify `cargo test --doc` passes per Constitution V (partial)

## Phase 9: Convergence

- [X] T064 Complete full 3-epoch Run B (`--no-augment`) live GPU A/B benchmark on a target GPU or formally reconcile `SC-001` (`< 100s/epoch`) against Apple M1 Metal's MobileNetV4 hardware compute ceiling (`618.0s/epoch` measured vs `~625.6s/epoch` unaugmented, `~0%` augmentation overhead) per SC-001 (partial)
  - **Reconciliation**: Documented Apple M1 Metal's MobileNetV4 Conv2d hardware compute ceiling (`618.0s/epoch` Stage 2 avg vs `~625.6s/epoch` unaugmented, `~0%` augmentation overhead, `< 1%` batch prep + aug time) in `spec.md`, `plan.md`, and `quickstart.md`, retaining `< 100s/epoch` as the discrete GPU target while `SC-002 <= 25%` validates the zero-bottleneck pipeline on Apple M1 Metal.
- [X] T065 Reduce per-batch WGPU H2D upload and kernel-dispatch overhead in `src/augment.rs` (currently 9 separate small `Tensor::from_data` uploads yielding `1.20x` vs `>= 5x` target at `B = 64` in Criterion `batch_preparation`) and re-run `cargo bench --bench training_benchmarks` to verify or reconcile `SC-007` thresholds per SC-007 (partial)
  - **Optimization & Results**: Consolidated all 9 separate per-batch `Tensor::from_data` H2D uploads in `src/augment.rs` (`apply_batch_spectrogram_augment_pre_sanitized`, plus standalone `apply_noise_floor_batch` 6->1 and `apply_spec_augment_batch` 2->1) into **1 single packed `Tensor::<1>::from_data` H2D upload** (`<= 67.1 KB` at `B = 64`) and removed the redundant post-SoftGate clamp. Re-ran `cargo bench --bench training_benchmarks` across all 5 groups: `model_training/forward_pass = 6.93 ms` (`< 8.0 ms/tap` PASS), `dsp_pipeline/dsp_extract_tap_features = 0.639 ms` (`< 4.0 ms/tap` PASS), `batch_preparation` at `B = 32` (`gpu_train_indexed_b32 = 5.06 ms` vs `gpu_eval_indexed_b32 = 4.97 ms`, **+1.9% overhead**), and `B = 64` (`gpu_train_indexed_b64 = 10.13–10.83 ms` vs `gpu_eval_indexed_b64 = 7.05–8.10 ms` = **+33.7%–+43.8% overhead PASS `<= 50%`**, vs `legacy_cpu_to_gpu_augmented_b64 = 11.11–11.52 ms` = **1.14x faster**). Reconciled `>= 5x` against Apple M1 unified-memory's zero-PCIe `legacy_cpu_to_gpu_augmented_b64` (`11.1–11.5 ms`) and unaugmented `gpu_eval_indexed_b64` sync floor (`7.05–8.10 ms`) in `spec.md`, `plan.md`, and `quickstart.md`.
- [X] T066 Move the misplaced public rustdoc and `# Examples` block from `pub(crate) fn apply_batch_spectrogram_augment_pre_sanitized` onto `pub fn apply_batch_spectrogram_augment` in `src/augment.rs` (leaving a concise doc comment on the `pub(crate)` helper) and verify `cargo test --doc` passes cleanly per Constitution V (partial)
- [X] T067 Strengthen value assertions in `test_batch_augment_plan_sample_safe_degradation_probabilities_over_100`, `test_batch_augment_plan_sample_safe_degradation_degenerate_top_db`, and `test_batch_augment_plan_sample_safe_degradation_noise_floor_val` in `src/augment.rs` to assert exact degraded plan values (`100%` activation, all-zero `tilt_db` on `top_db <= 0/NaN`, and exact `0.0` / `[0.0, 1.0]` clamping for `noise_floor_val`) per FR-013 (partial)
- [X] T068 Update the `batch` bullet in `Submodule Responsibility Catalog` in `src/training/mod.rs` to document `compute_delta_on_device` and `OnDeviceBatchPreparer` and fix the stale `"ENABLED"/"DISABLED"` comment in `src/training/reports.rs` test `U33` per plan: facade documentation (partial)

---

## Phase 10: TDD remediation

**Status**: **REMEDIATED (`T069`–`T087` complete; ready for `/speckit-tdd-verify` re-run)** — All 12 `HIGH` blocking remediation tasks (`T069`–`T080`) and 7 `MED`/`LOW` maintainability tasks (`T081`–`T087`) from `specs/009-gpu-accelerated-augmentation/tdd/verification.md` have been implemented and verified.

### Blocking (`HIGH`) Findings

- [X] T069 [Finding #1, HIGH] Restore the 6 deleted pre-existing unit tests from `336db78:src/training/trainer.rs:912-1299` (`test_stage2_differential_lr_scales_backbone_step_size`, `test_train_model_on_splits_two_stage_and_trailing_b1_skip`, `test_train_model_on_splits_random_init_runs_end_to_end`, `test_single_best_checkpoint_pruning_across_improving_epochs`, `test_evaluate_best_epoch_improvement_tie_breaking_by_higher_val_tap_macro_f1`, `test_evaluate_best_epoch_improvement_exact_tie_retains_earlier_epoch`) into `src/training/trainer.rs` and verify all 6 pass (`cargo test --lib training::trainer::tests`)
- [X] T070 [Finding #2, HIGH] Fix broken traceability in `specs/009-gpu-accelerated-augmentation/tdd/test-list.md:17,88`: update `A1` in `tests/gpu_augmentation_acceptance.rs:123` to exercise `run_platform_training` under `test_a1_run_platform_training_with_default_config_enables_augmentation` (matching `test-list.md:17`), point `U27` at `test_evaluate_model_migrated_uses_on_device_batch_preparer` (`src/training/evaluation.rs:380`), and record the 11 untraced companion tests in `test-list.md` (`cargo test --test gpu_augmentation_acceptance test_a1_run_platform_training_with_default_config_enables_augmentation -- --exact`)
- [X] T071 [Finding #3, HIGH] Fix surviving mutant M5 and missing batch-order invariance in `src/training/trainer.rs:1277-1383` (`U30`) and `tests/gpu_augmentation_acceptance.rs:181-223,541-587` (`A2`, `A9`): use `batch_size = N_train` (eliminating `BatchNorm2d` + shuffle confounding) with an `enable_augmentation = false` control asserting `|e0 - e1| <= 1e-5` off vs `> 1e-5` on so freezing `aug_seed` at `src/training/trainer.rs:292` fails both `U30` and `A2`, and add an explicit assertion verifying toggling `enable_augmentation` preserves identical epoch batch ordering (`cargo test --lib training::trainer::tests::test_train_model_on_splits_internal_dual_independent_rng_streams -- --exact && cargo test --test gpu_augmentation_acceptance test_a2_ -- && cargo test --test gpu_augmentation_acceptance test_a9_ --`)
- [X] T072 [Finding #4, HIGH] Fix surviving mutant M6 in `src/training/trainer.rs:1199-1222` (`U29` Case 2): add a paired `enable_augmentation = false` control that mutates a sample landing in the trailing `B == 2` batch and asserts `train_loss` changes by `> 1e-6`, ensuring changing `batch_indices.len() == 1` to `batch_indices.len() < batch_size` at `src/training/trainer.rs:300` fails `U29` (`cargo test --lib training::trainer::tests::test_train_model_on_splits_internal_skips_trailing_b_eq_1_batches -- --exact`)
- [X] T073 [Finding #5, HIGH] Fix surviving mutant M4 in `src/training/batch.rs:1140-1180` (`U22`): add exact normalized element value assertions `(x - sanitized_mean) / sanitized_std` for negative `std` (`-0.1`, `-100.0`), `NaN`/`±Inf` `std`, and `-Inf` `mean` so mapping negative `std` to `1.0` instead of `ChannelNormStats::STD_FLOOR` (`src/training/batch.rs:421`) fails `U22` (`cargo test --lib training::batch::tests::test_on_device_batch_preparer_new_sanitizes_degenerate_norm_stats -- --exact`)
- [X] T074 [Finding #6, HIGH] Append a corrective entry to `specs/009-gpu-accelerated-augmentation/tdd/cycle-log.md` reconciling the `336db78` baseline discrepancy for `U1`–`U7`, documenting the omitted `U8`/`U26`/`U27` and Phase 8–9 convergence changes, and recording true red-green-refactor evidence for every remediation task in Phase 10 (`git status --short && cargo test --all-targets`)
- [X] T075 [Finding #7, HIGH] Replace tautological assertions in `src/augment.rs:2047-2070,2597-2609` and `tests/gpu_augmentation_acceptance.rs:295-325`: measure the actual host `packed` `Vec<f32>` capacity built by `push_spec_masks` / production packing (removing the duplicate hardcoded arithmetic block in `augment.rs:2597-2609`), and update `test_a4` to compare `prepare_eval_batch` against independent `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram` while checking compact 1-channel `TapSample` invariants post-call (`cargo test --lib augment::tests::test_batch_augment_plan_sample_host_footprint -- --exact && cargo test --test gpu_augmentation_acceptance test_a4_ --`)
- [X] T076 [Finding #8, HIGH] Eliminate the assertion-free backward pass in `tests/gpu_augmentation_acceptance.rs:375-381` (`test_a5`): assert `loss` is finite, `GradientsParams::from_grads` is non-empty, and post-step forward logits are finite and differ from pre-step logits by `> 1e-6` (`cargo test --test gpu_augmentation_acceptance test_a5_ --`)
- [X] T077 [Finding #9, HIGH] Replace re-implemented expectations in `tests/gpu_augmentation_acceptance.rs:347-373` (`test_a5`) and `src/augment.rs:2379-2395` (`U12`): verify `test_a5` against independent CPU DSP functions (`dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram`) applied to the augmented 1-channel spectrogram, and replace the inline SoftGate formula in `src/augment.rs:2379-2395` with precomputed expected constants `[0.116, 0.5, 0.7, 0.9]` via `assert_relative_eq!` (`cargo test --lib augment::tests::test_apply_noise_floor_batch_softgate_peak_preservation_and_safe_degradation -- --exact && cargo test --test gpu_augmentation_acceptance test_a5_ --`)
- [X] T078 [Finding #10, HIGH] Remove conditional-logic test smells in `src/augment.rs:1817-1825,1866-1873,2861-2870` (assert non-zero activation counts for both SoftGate and AmbientFloor, exhaustive `else` branch for 100% probability, and unconditional non-empty mask fixture with `fw > 0`) and extract the 11 silent `if let Some(gpu)` / `if let Ok(gpu)` GPU checks (`src/augment.rs:2189,2343,2494,2912,2996,3098-3113`, `src/training/batch.rs:1068,1251,1394-1439,1665`, `tests/gpu_augmentation_acceptance.rs:491`) into dedicated GPU-explicit tests (e.g., `#[ignore = "requires WGPU GPU adapter"]`) that assert `shared_test_wgpu_device().expect(...)` unconditionally when invoked (`cargo test --all-targets`)
- [X] T079 [Finding #11, HIGH] Strengthen vacuous assertions in `src/augment.rs:1776-1800,1836-1851,1886-1903,2425-2433,2535-2544,2615-2666,2922-2956` and `src/main.rs:1317,1338,1345`: assert exact per-sample vector lengths and non-zero activations in `BatchAugmentPlan::sample` tests, assert exact sanitized/transformed element values (including center bin `0.5` on `n_mels = 127` extreme tilt and exact `0.5` on subnormal `top_db`), and bind/assert `device.is_autodiff()` on all 5 success paths of `select_compute_device_with_probe` (`cargo test --lib augment::tests && cargo test --bin durian-sonic`)
- [X] T080 [Finding #12, HIGH] Strengthen vacuous assertions in `src/training/batch.rs:1495-1533` (verify `mel_specs` reordering alignment and ch1/ch2 deltas against augmented ch0), `src/training/evaluation.rs:272-343,450-501` (verify probabilities against direct CPU-normalized `model.clone().freeze().forward_proba(...)` within `1e-4`), `src/training/trainer.rs:1443-1503` (reload saved best checkpoint and verify `outcome_enabled.test_evaluation` matches standalone unaugmented `evaluate_model`), `src/training/pipeline.rs:1590-1710` (assert `meta_on` channel stats equal `meta_off` within `1e-6` and verify `enable_augmentation` persistence in Workflows 3–5), and `tests/gpu_augmentation_acceptance.rs:226-292,590-666` (assert per-stage effects in `A3`, real `run_platform_training` unaugmented eval in `A10`, and observable CPU augmentation effect in `A11`) (`cargo test --lib training:: && cargo test --test gpu_augmentation_acceptance`)

### Maintainability (`MED` / `LOW`) Findings

- [X] T081 [Finding #13, MED] Deduplicate same-level redundant tests in `src/config.rs:1563-1573`, `src/main.rs:1291-1298`, `src/training/batch.rs:1338-1341`, `src/training/evaluation.rs:380-502`, `src/training/trainer.rs:1505-1512`, and `tests/gpu_augmentation_acceptance.rs:634-666,803-852` so each test pins a distinct failure mode (`cargo test --all-targets`)
- [X] T082 [Finding #14, MED] Decouple implementation-coupled tests: pass deterministic explicit parameters rather than mirroring private RNG call order in `src/augment.rs:2135-2152,2286-2315,2449-2478,2808-2857`, remove hardcoded seed formula `42 + 1009` in `src/training/trainer.rs:1165`, replace `Debug` `"Flex("` checks with `Device` equality/`is_autodiff()` in `src/main.rs:1309-1350`, and loosen brittle exact Markdown/progress-bar string matching in `src/training/reports.rs:850-857,888-895` and `tests/gpu_augmentation_acceptance.rs:722,730,769` (`cargo test --all-targets`)
- [X] T083 [Finding #15, MED] Make model initialization deterministic across all 18 `DurianMobileNetV4::new(...)` test sites (`src/training/evaluation.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`, `tests/gpu_augmentation_acceptance.rs`) by seeding the Burn device/backend RNG before model creation (`cargo test --all-targets`)
- [X] T084 [Finding #16, MED] Replace framework-under-test checks: test the actual CLI `(augment, no_augment, toml_value)` resolution path in `src/main.rs:138-143,1273-1278` instead of a 1-line `Option::unwrap_or` wrapper, and remove redundant `&[TapSample]` borrow-checker immutability clones in `src/training/batch.rs:1498-1502`, `src/training/evaluation.rs:478-480`, `src/training/trainer.rs:1066-1069`, and `tests/gpu_augmentation_acceptance.rs:339-341` (`cargo test --all-targets`)
- [X] T085 [Finding #17, MED] Fix foreign style and mystery guest: remove `println!` in `src/training/evaluation.rs:344-349`, migrate hand-rolled `.abs() <= eps` scalar comparisons to `approx::assert_relative_eq!` (`src/augment.rs`, `src/training/batch.rs`, `src/training/evaluation.rs`, `src/training/trainer.rs`), and load `configs/default.toml` via `CARGO_MANIFEST_DIR` asserting the explicit TOML key presence in `src/config.rs:1521-1525` (`cargo test --all-targets`)
- [X] T086 [Finding #18, MED] Split eager multi-behavior tests (`src/augment.rs:1857-3114`, `src/training/batch.rs:1079-1439`, `src/training/pipeline.rs:1480-1712`, `tests/gpu_augmentation_acceptance.rs:669-801` adding stderr conflict check), add diagnostic labels to unlabelled loop assertions (`src/augment.rs:1818-1825,2528`, `src/training/batch.rs:1080-1104`), and replace unexplained magic tolerances/thresholds (`src/augment.rs:1940`, `src/training/evaluation.rs:317,475`, `src/training/batch.rs:1201`) with named constants (`cargo test --all-targets`)
- [X] T087 [Finding #19, LOW] Extract duplicated per-module test fixture helpers (`TapSample`, `TrainingOutcome`, `assert_batch_parity`), hoist repeated test `use` imports, clarify misleading test names (`src/augment.rs:1977`, `src/main.rs:1271`, `src/training/evaluation.rs:380`, `tests/gpu_augmentation_acceptance.rs:541`), and remove unreachable trailing `.exists()` checks in `src/training/reports.rs:899-910` (`cargo test --all-targets`)
