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

- [X] T001 Verify clean baseline build, existing test suite, and module audit scripts (`cargo test --all`, `python3 scripts/verify_training_modules.py`) against `Cargo.toml` and `scripts/verify_training_modules.py` (confirming Burn `0.22.1` workspace features `wgpu`/`flex`/`autodiff` require zero new dependencies)
- [X] T002 [P] Add `enable_augmentation = true` under `[training]` in `configs/default.toml` (keeping all existing `[dsp]`, `[dataset]`, `[training]`, and `[model]` keys unchanged)

---

## Phase 2: Foundational (Blocking Prerequisites — Config & Augmentation Plan Entities)

**Purpose**: Core configuration toggle and per-batch deterministic augmentation data models that MUST be complete before ANY user story phase can begin.

**CRITICAL**: No user story work can begin until this phase is complete. Follow strict TDD (`Red -> Review -> Green -> Refactor`, `Constitution §II`).

- [X] T003 [P] Write failing unit tests for `TrainingConfig.enable_augmentation` in `src/config.rs`: verify `Config::default()` and `configs/default.toml` yield `enable_augmentation == true`, verify legacy TOML configs omitting `enable_augmentation` deserialize with `enable_augmentation == true`, and verify `Config::save_to_file` / `Config::from_file` round-trips both `true` and `false` with full struct equality
- [X] T004 [P] Write failing unit tests for `SpecAugmentParams`, `BatchAugmentPlan`, and `build_spectral_tilt_ramp` in `src/augment.rs`: verify `SpecAugmentParams::training_defaults(top_db)` defaults (`tilt_prob_pct = 50`, `max_tilt_db = 3.0`, `noise_floor_prob_pct = 40`, `soft_gate_min = 0.12`, `soft_gate_max = 0.32`, `soft_gate_atten_min = 0.15`, `soft_gate_atten_max = 0.55`, `ambient_floor_min = 0.05`, `ambient_floor_max = 0.24`, `spec_mask_prob_pct = 30`, `max_freq_mask = 8`, `max_time_mask = 10`, `noise_floor_val = 0.0`), verify `BatchAugmentPlan::identity` produces an all-inactive no-op plan, verify `BatchAugmentPlan::sample` enforces `batch_size >= 1`, `tilt_db` in `[-abs(max_tilt_db), +abs(max_tilt_db)]` or `0.0`, mutually exclusive SoftGate (`soft_gate_threshold > 0.0`, `1.0` when inactive; `soft_gate_atten = 1.0` when inactive) vs AmbientFloor (`ambient_active` in `{0.0, 1.0}`), single 30% Bernoulli draw gating both SpecAugment masks with `f0 + width <= n_mels` and `t0 + width <= n_frames` (`width <= min(max_mask, dim / 4)`), safe silent degradation (swap inverted min/max intervals, cap probabilities `> 100` to `100`, non-finite/`<= 0.0` `top_db` or zero/non-finite `max_tilt_db` disables tilt, negative finite `max_tilt_db` uses `.abs()`, non-finite `noise_floor_val` maps to `0.0` clamped to `[0.0, 1.0]`), bounded `BatchAugmentPlan` host footprint, and `build_spectral_tilt_ramp` (`[1, 1, F, 1]` computing `2.0 * m / (F - 1) - 1.0`, degrading to `0.0` when `F <= 1`)
- [X] T005 [P] Implement `#[serde(default = "default_enable_augmentation")] pub enable_augmentation: bool` (default `true`) on `TrainingConfig`, update `Config::default()` and rustdoc struct literal examples in `src/config.rs` (depends on T003; confirm Red test review before Green)
- [X] T006 [P] Implement `SpecAugmentParams` (`training_defaults`), `BatchAugmentPlan` (`sample`, `identity`), and `build_spectral_tilt_ramp` with strict zero-pitch-shift/zero-time-stretch invariants and verbatim safe silent degradation in `src/augment.rs` (depends on T004; confirm Red test review before Green)

**Checkpoint**: Foundation ready — `TrainingConfig.enable_augmentation`, `SpecAugmentParams`, `BatchAugmentPlan`, and `build_spectral_tilt_ramp` pass all tests on CPU and GPU.

---

## Phase 3: User Story 1 - High-Throughput On-Device Training Augmentation (Priority: P1) (MVP Core)

**Goal**: Execute all three physically valid spectrogram augmentations (linear spectral tilt, cross-device SoftGate/AmbientFloor noise-floor simulation, and SpecAugment frequency/time masking) in branchless vectorized batched form directly on the active Burn `0.22.1` compute device (`wgpu` GPU or `flex` CPU) without per-sample CPU loops.

**Independent Test**: Run `cargo test augment::tests` on CPU (`Flex`) and GPU (`Wgpu` when adapter available) verifying `<= 1e-4` parameter-level mathematical parity against the unchanged CPU reference functions in `src/augment.rs`, strict `[0.0, 1.0]` finiteness across valid and degenerate/non-finite inputs, generalized `[B, 1, F, T]` shapes, combined auxiliary host allocation `<= 128 KB` at `B = 64`, and zero autodiff tracking.

### Tests for User Story 1 (TDD Red Phase — Review Before Green)

- [ ] T034 [US1] [A1] [A2] [A3] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising public `durian_sonic::*` entry points for default on-device augmentation training (`US1-AC1`), fresh per-epoch randomization (`US1-AC2`), and batched non-mutating on-device augmentation (`US1-AC3`) — observe failing first
- [ ] T007 [US1] [U8] [U9] [U10] [U11] [U12] [U13] [U14] [U15] Write failing unit tests in `src/augment.rs` covering `BatchAugmentPlan::sample` safe-degradation value assertions (`U8`) and `apply_spectral_tilt_batch`, `apply_noise_floor_batch`, `apply_spec_augment_batch`, and `apply_batch_spectrogram_augment`: assert parameter-level parity `max_abs_err <= 1e-4` against `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng` (both SoftGate and AmbientFloor mixed in one batch), and `apply_spec_augment_with_rng` on CPU (`Flex`) and GPU (`Wgpu`, skipping GPU gracefully with diagnostic output if no adapter is available); test dynamic shapes `[B, 1, F, T]` (`B = 1, 2, 7, 32, 64` and non-128 `F/T`), pre-existing `NaN`/`Infinity` and out-of-range (`< 0.0`, `> 1.0`) input sanitization to `0.0` before `[0.0, 1.0]` clamping, silent (`0.0`), saturated (`1.0`), and constant spectrograms, zero-width and boundary masks (`start = 0`, `start = dim - width`), tiny dimensions (`n_mels <= 1`, `n_mels < 4`, `n_frames < 4`), degenerate `top_db <= 0.0` / `NaN`, combined auxiliary host allocation bound `<= 128 KB` at `B = 64` (`F = 128, T = 128`) covering `BatchAugmentPlan` + 1D `freq_keep` + 1D `time_keep` (`FR-012`, `SC-003`), strict `[0.0, 1.0]` finite outputs, and zero gradient tracking on non-autodiff tensors

### Implementation for User Story 1 (TDD Green Phase)

- [ ] T008 [US1] [U8] [U9] [U10] [U15] Implement private portable helper `sanitize_unit_spectrogram(mel: Tensor<4>) -> Tensor<4>` (using Burn `0.22.1` non-finite mask `is_nan().bool_or(is_inf())` + `mask_fill(..., 0.0)` before `.clamp(0.0, 1.0)` so CPU `flex` and GPU `wgpu` never depend on driver-specific `clamp` NaN behavior) and `apply_spectral_tilt_batch(mel_batch, tilt_db, top_db, freq_ramp)` in `src/augment.rs` using branchless float ops (`clamp(v + (tilt_db / top_db) * freq_ramp, 0.0, 1.0)`), safe fallback building a matching `[1, 1, F, 1]` ramp whenever `freq_ramp` is `None` or its frequency dimension differs from `F`, and fast-path skip when `top_db <= 0.0`, `!top_db.is_finite()`, `F <= 1`, or all tilts are `0.0` (depends on T007)
- [ ] T009 [US1] [U11] [U12] Implement `apply_noise_floor_batch(mel_batch, plan, top_db)` in `src/augment.rs` starting with `sanitize_unit_spectrogram(mel_batch)` and branchless Burn float ops: SoftGate pass (`ratio = clamp(v / gate, 0.0, 1.0)`, `gain = atten + (1.0 - atten) * ratio`, `v = clamp(v * gain, 0.0, 1.0)` when `plan.any_soft_gate`) and power-domain AmbientFloor pass (`k = (top_db / 10.0) * LN_10`, `diff = (v - floor).abs()`, `hi = (v + floor + diff) * 0.5`, `lifted = clamp(hi + (diff * (-k)).exp().log1p() / k, 0.0, 1.0)`, blended via `active_t` when `plan.any_ambient`), with safe bounded clamp/no-op when `top_db <= 0.0` or non-finite (depends on T008)
- [ ] T010 [US1] [U13] [U14] [U15] Implement `apply_spec_augment_batch(mel_batch, plan)` (starting with `sanitize_unit_spectrogram`, building compact 1D host float keep-masks `freq_keep [B, 1, F, 1]` and `time_keep [B, 1, 1, T]` so combined `BatchAugmentPlan` + keep-masks stay `<= 128 KB` at `B = 64`, supporting `noise_floor_val == 0.0` fast path and general finite `floor in [0.0, 1.0]`, cleanly skipping when `F < 4 || T < 4 || !plan.any_spec_mask`) and 3-stage `apply_batch_spectrogram_augment(mel_batch, plan, top_db, freq_ramp)` executing strict physical order `(1) Spectral Tilt -> (2) Noise-Floor -> (3) SpecAugment` without autodiff tracking while leaving all 8 existing CPU reference functions in `src/augment.rs` 100% unchanged (depends on T009)
- [ ] T035 [US1] [A1] Verify outer-loop acceptance test for `US1-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T016, T017)
- [ ] T036 [US1] [A2] Verify outer-loop acceptance test for `US1-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T016, T022)
- [ ] T037 [US1] [A3] Verify outer-loop acceptance test for `US1-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010, T014, T017)

**Checkpoint**: User Story 1 complete — batched on-device spectrogram augmentation primitives pass CPU and GPU parity (`<= 1e-4`), finiteness, allocation-bound, and edge-case tests independently.

---

## Phase 4: User Story 2 - Unified Single-Transfer On-Device Batch Preparation (Priority: P1) (MVP Pipeline)

**Goal**: Transfer compact 1-channel `[B, 1, F, T]` spectrograms from host memory to the compute device once per batch (66.7% / 3x spectrogram payload H2D reduction), perform on-device augmentation (training only) -> 3-channel temporal derivative expansion (`[Log-Mel, Delta, Delta-Delta]`) -> per-channel Z-score normalization strictly on `device.without_autodiff()` with zero intermediate D2H roundtrips and zero host `TapSample`/`Array2` cloning, and migrate both training and validation/test evaluation to this unified pipeline.

**Independent Test**: Run `cargo test training::batch::tests`, `cargo test training::evaluation`, `cargo test training::trainer::tests`, and `python3 scripts/verify_training_modules.py` verifying `<= 1e-4` parity against `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram` on CPU and GPU, direct CPU-vs-GPU `<= 1e-4` drift on normalized 3-channel outputs, `!is_tracked() && !is_require_grad()` on `mel_specs`/`phys_feats`/`targets` with working `loss.backward()`, unmutated host `TapSample` storage, exact 40-symbol facade equality, and removal of the hardcoded `apply_on_the_fly_aug = false` workaround in `src/training/trainer.rs`.

### Tests for User Story 2 (TDD Red Phase — Review Before Green)

- [ ] T038 [US2] [A4] [A5] [A6] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising `OnDeviceBatchPreparer` and `collate_tap_batch_3ch` for compact single-transfer H2D upload (`US2-AC1`), strict physical ordering without gradient tracking (`US2-AC2`), and `<= 1e-4` unaugmented 3-channel parity (`US2-AC3`) — observe failing first
- [ ] T039 [P] [US2] [U26] Write characterization baseline unit tests in `src/training/evaluation.rs` (currently 0 unit tests) capturing existing `evaluate_model` and `evaluate_model_with_details` outputs on synthetic multi-recording `TapSample` splits across `B = 1`, partial trailing, and full batch sizes before modifying `evaluation.rs` — confirm green and mutant-checked (`BASELINE`)
- [ ] T011 [P] [US2] [U20] [U21] [U22] [U23] [U24] [U25] Write failing unit tests in `src/training/batch.rs` covering: `compute_delta_on_device` (`width = 2`, edge-replication padding along dim 3, `T <= 1 || width == 0` returning all-zero tensor of identical shape, `<= 1e-4` parity vs `dsp::compute_delta` across `B = 1, 2, 7, 32` and non-128 `F/T`); `OnDeviceBatchPreparer` (`new` flooring zero/negative/non-finite `norm_stats.std` at `ChannelNormStats::STD_FLOOR = 1e-6` and mapping non-finite `norm_stats.mean` to `0.0`, `expand_and_normalize_3ch` including dynamic ramp fallback when `F != 128`, `prepare_eval_batch`, `prepare_eval_batch_indexed`, `prepare_train_batch_indexed`); upgraded strictly unaugmented `collate_tap_batch_3ch` (`<= 1e-4` parity vs `dsp::build_3ch_spectrogram` + `dsp::normalize_3ch_spectrogram` on CPU `Flex` and GPU `Wgpu`, plus direct cross-device `CPU Flex` vs `GPU Wgpu` `<= 1e-4` drift assertion on both unaugmented and augmented normalized 3-channel outputs, skipping GPU gracefully with diagnostics if unavailable); strict autodiff gradient isolation on `Device::flex().autodiff()` (and GPU autodiff) asserting `!batch.mel_specs.is_tracked() && !batch.mel_specs.is_require_grad()`, `!batch.phys_feats.is_tracked()`, preservation of device autodiff/checkpointing context, and working `loss.backward()` parameter updates; immutable host `TapSample.mel_data` (`16,384` floats unchanged across repeated augmented batches); and pre-existing `NaN`/`Inf` input sanitization yielding finite normalized `[B, 3, F, T]` outputs
- [ ] T012 [P] [US2] [U27] Write failing unit tests in `src/training/evaluation.rs` verifying `evaluate_model` and `evaluate_model_with_details` execute cleanly via the unified single-transfer unaugmented on-device batch preparer with finite probabilities, unchanged input `TapSample` buffers, and consistent dual-level metrics across dynamic batch sizes (`B = 1`, partial trailing batch, full batch) (depends on T039)
- [ ] T013 [P] [US2] [U28] [U29] Write failing migration and hot-loop unit tests in `src/training/trainer.rs` (satisfying `Constitution §II` Red-before-Green for `trainer.rs`): verify `train_model_on_splits_internal` strictly obeys `config.training.enable_augmentation` even on small synthetic splits (`< 32` samples — producing distinct loss when `enable_augmentation = true` vs `false`, proving removal of both hardcoded `apply_on_the_fly_aug = false` and any hidden dataset-size threshold), skips trailing `B == 1` batches when `N_train > 1` without panicking, keeps host `splits.train[i].mel_data` immutable across epochs, and completes training cleanly on CPU (`Flex`) and GPU (`Wgpu` when available)

### Implementation for User Story 2 (TDD Green Phase)

- [ ] T014 [US2] [U20] [U21] [U22] [U23] [U24] [U25] Implement `compute_delta_on_device(spec: &Tensor<4>, width: usize) -> Tensor<4>` and `OnDeviceBatchPreparer` (`new`, `prepare_eval_batch`, `prepare_eval_batch_indexed`, `prepare_train_batch_indexed`, `expand_and_normalize_3ch`) in `src/training/batch.rs`: cache `[1, 3, 1, 1]` `norm_mean`/`norm_std` (sanitized with `STD_FLOOR = 1e-6` and non-finite mean -> `0.0`) and `[1, 1, 128, 1]` `freq_ramp` on `raw_device = target_device.clone().without_autodiff()`, pack single-channel `[B, 1, 128, 128]` contiguous host buffers directly from `&[TapSample]` / `&[usize]` with zero `TapSample` or `Array2` host cloning and single-pass host-side finite sanitization (`if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }`), sanitize direct `Tensor<4>` inputs in `expand_and_normalize_3ch` via `sanitize_unit_spectrogram`, execute optional `apply_batch_spectrogram_augment` -> 2x `compute_delta_on_device(width=2)` -> `Tensor::cat(dim=1)` -> `(mel_3ch - norm_mean) / norm_std` strictly on `raw_device` with zero `.to_data()`/`.into_data()` calls, restore `target_device` autodiff context (and `gradient_checkpointing_strategy` if set) via `Tensor::autodiff()` without tracking, and upgrade `collate_tap_batch_3ch` in-place (preserving exact signature, strictly unaugmented) to delegate to `OnDeviceBatchPreparer::prepare_eval_batch` (depends on T011)
- [ ] T015 [P] [US2] [U27] Migrate `evaluate_model_with_details` in `src/training/evaluation.rs` to construct `OnDeviceBatchPreparer::new(norm_stats, crate::config::DspConfig::default().top_db, device)` once per evaluation call (with a concise `//` comment noting `top_db` is unused in unaugmented eval) and invoke `preparer.prepare_eval_batch(chunk)` for every chunk (strictly unaugmented single-transfer 1-channel H2D path) (depends on T039, T012, T014)
- [ ] T016 [P] [US2] [U28] [U29] Migrate `train_model_on_splits_internal` in `src/training/trainer.rs` to remove the hardcoded `let apply_on_the_fly_aug = false;` workaround, remove per-batch `TapSample.clone()` and sequential CPU augmentation loops (`Array2`, `apply_spectral_tilt_with_rng`, `apply_noise_floor_augment_with_rng`, `apply_spec_augment_with_rng`), construct `OnDeviceBatchPreparer::new(norm_stats, config.dsp.top_db, device)` once before the epoch loop, call `prepare_train_batch_indexed` when `config.training.enable_augmentation` is `true` and `prepare_eval_batch_indexed` when `false`, derive `targets` directly from `batch_indices` without cloning samples, and preserve skipping trailing `B == 1` batches when `splits.train.len() > 1` (depends on T013, T014)
- [ ] T017 [P] [US2] Export `compute_delta_on_device` and `OnDeviceBatchPreparer` explicitly via `pub use batch::{...}` (keeping `expand_and_normalize_3ch` as a method for exact 40 public symbols, 0 `pub mod`, 0 `pub(crate)`, 0 glob exports) and update all 4 mandatory rustdoc sections (`Submodule Responsibility Catalog`, `Public Facade Boundary`, `Acyclic Dependency Hierarchy`, `Placement Guidelines`) in `src/training/mod.rs` (depends on T014)
- [ ] T018 [P] [US2] Update `REQUIRED_PUBLIC_SYMBOLS` from 38 to 40 (adding `"compute_delta_on_device"` and `"OnDeviceBatchPreparer"`) and update comments/docstrings referencing the symbol count in `scripts/verify_training_modules.py` (depends on T014)
- [ ] T040 [US2] [A4] Verify outer-loop acceptance test for `US2-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T017)
- [ ] T041 [US2] [A5] Verify outer-loop acceptance test for `US2-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T017)
- [ ] T042 [US2] [A6] Verify outer-loop acceptance test for `US2-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T015, T017)

**Checkpoint**: User Stories 1 and 2 (full P1 MVP) complete — training and evaluation both execute through the unified single-transfer on-device 3-channel pipeline with zero CPU augmentation or collation stalls and full `verify_training_modules.py` compliance.

---

## Phase 5: User Story 3 - Acoustic Fidelity, Determinism, and Strict Train-Only Isolation (Priority: P2)

**Goal**: Guarantee acoustic signal validity (zero pitch shift or time stretch, preserved resonance peaks), class-independent symmetric augmentation probabilities, deterministic dual-RNG stream isolation (identical batch order when toggling `--no-augment`), immutable pre-Epoch-1 unaugmented `ChannelNormStats`, structured pre-Epoch-1 augmentation status logging for library callers, and strict train-only isolation across all evaluation and cross-platform workflows.

**Independent Test**: Run `cargo test augment::tests`, `cargo test training::trainer::tests`, and `cargo test training::pipeline::tests` verifying statistical activation rates within `±3%` of 50%/40%/30%, resonance-peak preservation, cross-device (`CPU` vs `GPU`) drift `<= 1e-4`, identical same-device seeded multi-epoch loss trajectories, identical batch ordering under `--no-augment`, and strict unaugmented evaluation across `iphone`, `android`, `--warm-start`, and `--exclude-target-eval`.

### Tests for User Story 3 (TDD Red Phase — Review Before Green)

- [ ] T043 [US3] [A7] [A8] [A9] [A10] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising `apply_batch_spectrogram_augment`, `BatchAugmentPlan::sample`, `train_model_on_splits`, `evaluate_model`, and `run_platform_training` for `[0.0, 1.0]` finiteness with zero pitch/time distortion (`US3-AC1`), class-independent empirical activation rates (`US3-AC2`), same-device seeded reproducibility and dual-RNG batch ordering (`US3-AC3`), and strictly unaugmented evaluation across workflows (`US3-AC4`) — observe failing first
- [ ] T019 [P] [US3] [U16] [U17] Write failing acoustic-fidelity, statistical symmetry, same-device determinism, and cross-device drift tests in `src/augment.rs`: verify SoftGate preserves high-energy resonance peaks (`v >= gate` keeps exact frequency bin index and `gain = 1.0`, zero pitch shifting or time stretching); verify large seeded sample (`>= 2,000` samples) produces empirical activation rates within `±3%` of target `50%` spectral tilt, `40%` noise-floor (`50/50` SoftGate vs AmbientFloor split), and `30%` SpecAugment structurally independent of class label; verify identical RNG seed + device reproduces byte-identical `BatchAugmentPlan` and numerically identical tensors while different epoch seeds produce varied augmented outputs; and verify cross-device (`CPU Flex` vs `GPU Wgpu`) drift stays `<= 1e-4` on augmented 1-channel outputs (skipping GPU gracefully with diagnostic output if unavailable)
- [ ] T020 [P] [US3] [U30] [U31] Write failing determinism, dual-RNG stream isolation, immutable-stats, train-only isolation, and pre-Epoch-1 status-format tests in `src/training/trainer.rs`: verify two seeded multi-epoch runs with `enable_augmentation = true` on the same device produce identical per-epoch `train_loss` trajectories; verify toggling `enable_augmentation` (`true` vs `false`) preserves identical epoch batch shuffle ordering via independent shuffle and augmentation RNG streams; verify multi-epoch training produces fresh per-epoch augmented inputs (`epoch 1 != epoch 2`); verify `ChannelNormStats` computed before Epoch 1 from unaugmented train samples remains immutable across epochs; verify validation/test evaluation produces identical metrics for frozen model weights regardless of `enable_augmentation`; and verify the pre-Epoch-1 augmentation status message helper returns `"On-the-Fly Augmentation: enabled (on-device)"` / `"On-the-Fly Augmentation: disabled"`
- [ ] T021 [P] [US3] [U32] Write failing cross-workflow integration test in `src/training/pipeline.rs` verifying unified on-device pipeline compatibility and strict unaugmented evaluation across `PlatformTarget::Iphone` / `PlatformTarget::Android`, warm-start checkpoint loading (`--warm-start`), and cross-device anti-leakage evaluation (`--exclude-target-eval`)

### Implementation for User Story 3 (TDD Green Phase)

- [ ] T022 [US3] [U30] [U31] Implement two independent deterministic per-epoch `ChaCha8Rng` streams in `src/training/trainer.rs` (one stream seeded for `train_indices.shuffle(&mut shuffle_rng)` and a second independent stream seeded for `preparer.prepare_train_batch_indexed(..., &mut aug_rng)`), ensure `ChannelNormStats` remains immutable across epochs, and emit `tracing::info!` with the effective augmentation status (`"On-the-Fly Augmentation: enabled (on-device)"` or `"On-the-Fly Augmentation: disabled"`) before Epoch 1 (no duplicate `println!`, leaving CLI stdout banner emission solely to `src/main.rs`) (depends on T016, T020)
- [ ] T023 [US3] [U32] Verify and finalize `src/training/pipeline.rs` so `run_platform_training` propagates `config.training.enable_augmentation` and unaugmented pre-Epoch-1 `ChannelNormStats` identically across `iphone`, `android`, `--warm-start`, and `--exclude-target-eval` workflows while keeping all validation/test evaluations strictly unaugmented (depends on T021, T022)
- [ ] T044 [US3] [A7] Verify outer-loop acceptance test for `US3-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T010)
- [ ] T045 [US3] [A8] Verify outer-loop acceptance test for `US3-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T019)
- [ ] T046 [US3] [A9] Verify outer-loop acceptance test for `US3-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T022)
- [ ] T047 [US3] [A10] Verify outer-loop acceptance test for `US3-AC4` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T015, T022, T023)

**Checkpoint**: User Story 3 complete — acoustic validity, class-independent symmetry, dual-stream RNG determinism, immutable `ChannelNormStats`, structured pre-Epoch-1 logging, and strict train-only isolation across all workflows are verified.

---

## Phase 6: User Story 4 - Seamless Multi-Device Compatibility and Benchmarking Control (Priority: P3)

**Goal**: Provide a clean operator control surface (`--no-augment` / `--augment` CLI overrides on `train`), complete persistence and non-duplicated reporting of the resolved `enable_augmentation` setting across all four required destinations (startup stdout/tracing before Epoch 1, `config_snapshot.toml`, `metrics.json`, `evaluation_report.md`), `--output` isolation guarantees, CPU-only fallback/fail-fast compliance, and automated Criterion `batch_preparation` micro-benchmarks.

**Independent Test**: Run `cargo test --bin durian-sonic`, `cargo test training::reports`, and `cargo bench --bench training_benchmarks -- batch_preparation` verifying CLI flag parsing/conflict rejection, artifact persistence in all 4 destinations, `latest_run.json` preservation under `--output`, CPU-only device fallback/fail-fast behavior, and Criterion micro-benchmark execution on CPU and GPU.

### Tests for User Story 4 (TDD Red Phase — Review Before Green)

- [ ] T048 [US4] [A11] [A12] [A13] Write failing outer-loop acceptance tests in `tests/gpu_augmentation_acceptance.rs` exercising CPU-only unified pipeline execution (`US4-AC1`), `durian-sonic train` CLI `--no-augment`/`--augment` overrides with 4-destination persistence and `--output` `latest_run.json` isolation (`US4-AC2`), and default augmentation on small training splits (`< 32` samples) (`US4-AC3`) — observe failing first
- [ ] T024 [P] [US4] [U34] [U35] [U36] Write failing CLI & artifact-persistence tests in `src/main.rs`: verify `durian-sonic train` inherits `config.training.enable_augmentation` when neither flag is passed, overrides to `false` with `--no-augment`, overrides to `true` with `--augment`, and rejects `--augment --no-augment` together at CLI parse time; verify startup banner formatting (`On-the-Fly Augmentation: enabled (on-device)` vs `On-the-Fly Augmentation: disabled`, emitted once on CLI stdout); verify resolved `enable_augmentation` is persisted in `config_snapshot.toml` and `metrics.json` before/after training; verify custom `--output <PATH>` runs never create or modify `artifacts/<platform>/latest_run.json`; and verify `--device auto` emits CPU fallback announcement when GPU is absent while `--device gpu` fails fast with an actionable error message
- [ ] T025 [P] [US4] [U33] Write failing report tests in `src/training/reports.rs` verifying `export_training_reports` persists `hyperparameters.training.enable_augmentation` in `metrics.json` and includes an explicit on-the-fly augmentation status row in the Section 4 hyperparameters table of `evaluation_report.md` for both `true` and `false`

### Implementation for User Story 4 (TDD Green Phase)

- [ ] T026 [P] [US4] [U34] [U35] [U36] Add mutually exclusive `--no-augment` and `--augment` (`conflicts_with = "no_augment"`) flags to `Commands::Train` in `src/main.rs`, apply the CLI override to `config.training.enable_augmentation` before calling `run_platform_training` (so `config_snapshot.toml` records the exact resolved boolean), print (`println!`) and `tracing::info!` the effective status (`On-the-Fly Augmentation: enabled (on-device)` or `On-the-Fly Augmentation: disabled`) once in the startup banner before Epoch 1, and ensure `--device auto` logs an explicit `tracing::warn!` on CPU fallback when no GPU adapter is found (depends on T024)
- [ ] T027 [P] [US4] [U33] Add the effective on-the-fly augmentation status row (`enabled (on-device)` / `disabled`) to the Section 4 hyperparameters table of `evaluation_report.md` in `src/training/reports.rs` (depends on T025)
- [ ] T028 [US4] Add the `batch_preparation` Criterion micro-benchmark group to `benches/training_benchmarks.rs` benchmarking `B = 32` and `B = 64` across: (a) legacy CPU per-sample augmentation + 3-channel collation baseline, (b) `OnDeviceBatchPreparer::prepare_eval_batch_indexed` (unaugmented), and (c) `OnDeviceBatchPreparer::prepare_train_batch_indexed` (augmented) on CPU (`Flex`) and on GPU (`Wgpu` with explicit `device.sync()`, skipping GPU benches gracefully with diagnostic message when no GPU adapter is present), registering the group in `criterion_group!` without modifying the 4 existing benchmark groups (depends on T006, T014, T017)
- [ ] T049 [US4] [A11] Verify outer-loop acceptance test for `US4-AC1` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T014, T016, T026)
- [ ] T050 [US4] [A12] Verify outer-loop acceptance test for `US4-AC2` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T026, T027)
- [ ] T051 [US4] [A13] Verify outer-loop acceptance test for `US4-AC3` passes green in `tests/gpu_augmentation_acceptance.rs` (depends on T016)

**Checkpoint**: User Story 4 complete — CLI overrides, 4-destination persistence/logging without stdout duplication, CPU-only behavior, and Criterion micro-benchmarks are fully implemented and tested.

---

## Phase 7: Polish, Quality Gates & Live GPU A/B Verification

**Purpose**: Enforce all `Constitution` Pre-Merge Quality Gates (`§I`–`§V`), static hot-path readback and zero-clone audits, architectural audits, automated benchmarks, and live GPU A/B throughput acceptance verification (`SC-001`, `SC-002`, `SC-003`, `SC-007`).

- [ ] T029 [P] Audit all 12 modified files (`src/augment.rs`, `src/config.rs`, `configs/default.toml`, `src/training/{batch,evaluation,trainer,pipeline,reports,mod}.rs`, `src/main.rs`, `benches/training_benchmarks.rs`, `scripts/verify_training_modules.py`) for complete public rustdoc with runnable examples, concise `//` rationale comments, zero decorative separators, zero emojis, zero `unwrap()`/`expect()` in library code without documented invariants, static hot-path readback audit confirming zero `.to_data()` / `.into_data()` calls inside `src/augment.rs` and `src/training/batch.rs` production code, and static zero-clone audit confirming zero per-batch `TapSample` or `Array2` host cloning inside `src/training/trainer.rs`, `src/training/batch.rs`, and `src/training/evaluation.rs` (`FR-002`, `FR-012`, `SC-003`, `Constitution §I, §IV, §V`)
- [ ] T030 [P] Run formatting, lint, rustdoc, and all architectural audit scripts (`cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `python3 scripts/verify_training_modules.py`, `python3 scripts/verify_model_modules.py`, `python3 scripts/verify_dsp_modules.py`) confirming `<= 800` production lines/file, exact 40-symbol facade equality, strict 7-layer DAG, and zero warnings
- [ ] T031 Run the full automated unit, integration, and doc test suites (`cargo test --all && cargo test --doc`) across `src/augment.rs`, `src/config.rs`, `src/training/`, and `src/main.rs` validating 100% pass across CPU (`Flex`) and GPU (`Wgpu` when available) for `SC-003`, `SC-004`, `SC-005`, and `SC-007` (depends on T029, T030)
- [ ] T032 Run Criterion micro-benchmarks (`cargo bench --bench training_benchmarks`) in `benches/training_benchmarks.rs` verifying `>= 5x` GPU speedup over legacy CPU augmentation + 3-channel collation at `B = 64` (`<= 50%` overhead vs unaugmented on-device batch preparation) and zero regression on `model_training/forward_pass` (`< 8.0 ms/tap`) and `dsp_pipeline/dsp_extract_tap_features` (`< 4.0 ms/tap`) (`SC-007`, `Constitution §IV`) (depends on T031)
- [ ] T033 Execute the live 3-epoch GPU A/B acceptance benchmark on the real Android dataset per `specs/009-gpu-accelerated-augmentation/quickstart.md` using a temporary config `/tmp/bench_3ep.toml` (`epochs = 3`, `stage1_epochs = 1`, `batch_size = 64`, keeping `configs/default.toml` unmodified) comparing default augmentation enabled (`--output /tmp/durian_bench_aug_on`) vs `--no-augment` (`--output /tmp/durian_bench_aug_off`): verify `SC-001` (Epochs 2–3 average `< 100s/epoch`), `SC-002` (`<= 25%` overhead), effective `enable_augmentation` recorded in startup logs (once on stdout), `config_snapshot.toml`, `metrics.json`, and `evaluation_report.md`, and `artifacts/durian_android/latest_run.json` untouched (or explicitly record as deferred/blocked if GPU hardware or `data/`/`pretrained/` assets are unavailable) (depends on T031)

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
