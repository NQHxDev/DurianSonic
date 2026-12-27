---
feature: 009-gpu-accelerated-augmentation
loop: outside-in
profile: .specify/memory/tdd-profile.md
spec_criteria: 13
planned_at: 336db78
updated_at: 336db78
suite_baseline: green
---

# Test List: GPU-Accelerated On-the-Fly Augmentation Pipeline

## Outer loop: acceptance behaviors

One per acceptance scenario in `spec.md` (`US1-AC1` through `US4-AC3`, 13 total). Each stays red until the feature works end to end through its real public entry point (`durian_sonic::*` via `cargo test --test gpu_augmentation_acceptance` or the `durian-sonic` CLI binary).

| id  | behavior                                                                                                                                                                                                           | traces                                                  | kind    | state   | test |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- | ------- | ------- | ---- |
| A1  | Launching `run_platform_training` with default config executes on-the-fly spectrogram augmentation automatically on the active device with no manual workarounds (live GPU `< 100s/epoch` gate in `T033`)          | US1-AC1, FR-001, FR-011, SC-001                         | example | PENDING |      |
| A2  | Multi-epoch `train_model_on_splits` with augmentation enabled produces distinct augmented training batches on epoch 2 compared to epoch 1                                                                          | US1-AC2, FR-009                                         | example | PENDING |      |
| A3  | `OnDeviceBatchPreparer::prepare_train_batch_indexed` applies spectral tilt, noise-floor simulation, and SpecAugment masking in batched on-device form without mutating host `TapSample` buffers                    | US1-AC3, FR-001, FR-012                                 | example | PENDING |      |
| A4  | Preparing a batch via `OnDeviceBatchPreparer` uploads compact 1-channel `[B, 1, F, T]` spectrograms once per batch with zero host `TapSample` mutation and zero intermediate D2H readback                          | US2-AC1, FR-002, FR-012, SC-003                         | example | PENDING |      |
| A5  | `OnDeviceBatchPreparer::prepare_train_batch_indexed` executes augmentation, 3-channel temporal derivative expansion, and Z-score normalization in strict physical order without gradient tracking                  | US2-AC2, FR-002, FR-010                                 | example | PENDING |      |
| A6  | Unaugmented 3-channel expansion and Z-score normalization via `collate_tap_batch_3ch` and `OnDeviceBatchPreparer::prepare_eval_batch` agree within `1e-4` max absolute error against CPU DSP references            | US2-AC3, FR-008, SC-004                                 | example | PENDING |      |
| A7  | Applying any combination of spectral tilt, noise-floor simulation, and SpecAugment via `apply_batch_spectrogram_augment` keeps every output finite in `[0.0, 1.0]` with zero pitch shift or time stretch           | US3-AC1, FR-003, FR-004, FR-005, FR-006, FR-013, SC-004 | example | PENDING |      |
| A8  | `BatchAugmentPlan::sample` over a large seeded batch exhibits empirical activation rates within `+-3%` of 50% tilt, 40% noise-floor (50/50 SoftGate vs AmbientFloor), and 30% SpecAugment class-independently      | US3-AC2, FR-007                                         | example | PENDING |      |
| A9  | Repeating `train_model_on_splits` with the same seed and device reproduces identical per-epoch losses while toggling `enable_augmentation` preserves identical epoch batch ordering                                | US3-AC3, FR-009, SC-005                                 | example | PENDING |      |
| A10 | Validation and test evaluation via `evaluate_model` and `run_platform_training` run strictly unaugmented on the unified on-device 3-channel pipeline across `iphone`, `android`, warm-start, and exclude           | US3-AC4, FR-007, FR-008, FR-011                         | example | PENDING |      |
| A11 | Executing the unified augmentation and batch-preparation pipeline on CPU (`Device::flex()`) runs all transforms and training end to end without GPU hardware or errors                                             | US4-AC1, FR-012, SC-007                                 | example | PENDING |      |
| A12 | Invoking `durian-sonic train` with `--no-augment` or `--augment` overrides config cleanly, rejects conflicts, logs once before Epoch 1, persists all 4 destinations, and preserves `latest_run.json` on `--output` | US4-AC2, FR-011                                         | example | PENDING |      |
| A13 | Launching `train_model_on_splits` with default `Config` applies on-the-fly augmentation even on small training splits (`< 32` samples) with no hidden dataset-size threshold                                       | US4-AC3, FR-011                                         | example | PENDING |      |

## Inner loop: unit behaviors

Grouped by component from `plan.md`. Note: no property-based testing library is installed (`property: null` in `.specify/memory/tdd-profile.md`), so mathematical invariants (bounds, finiteness, round-trips, determinism) are sampled explicitly at boundaries as `kind: example`.

### `src/config.rs` (and `configs/default.toml`)

| id  | behavior                                                                                                          | traces          | kind    | state | test                                                                                               |
| --- | ----------------------------------------------------------------------------------------------------------------- | --------------- | ------- | ----- | -------------------------------------------------------------------------------------------------- |
| U1  | `Config::default()` and `configs/default.toml` initialize `training.enable_augmentation` to `true`                | US4-AC3, FR-011 | example | DONE  | `src/config.rs::config::tests::test_training_config_enable_augmentation_default`                   |
| U2  | Deserializing a legacy TOML file omitting `enable_augmentation` defaults `training.enable_augmentation` to `true` | FR-011          | example | DONE  | `src/config.rs::config::tests::test_training_config_enable_augmentation_legacy_toml_defaults_true` |
| U3  | Saving and reloading `Config` round-trips both `enable_augmentation = true` and `enable_augmentation = false`     | FR-011          | example | DONE  | `src/config.rs::config::tests::test_training_config_enable_augmentation_roundtrip_true`            |

### `src/augment.rs`

| id  | behavior                                                                                                                                                                                                                | traces                                  | kind    | state | test                                                                                                           |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ------- | ----- | -------------------------------------------------------------------------------------------------------------- |
| U4  | `SpecAugmentParams::training_defaults(80.0)` populates validated physical defaults (50% +-3.0 dB tilt, 40% SoftGate/AmbientFloor, 30% freq <= 8 / time <= 10, floor 0.0, zero pitch/time fields)                        | FR-003, FR-004, FR-005, FR-006, FR-011  | example | DONE  | `src/augment.rs::augment::tests::test_spec_augment_params_training_defaults`                                   |
| U5  | `BatchAugmentPlan::identity` produces an all-inactive no-op plan with neutral parameters (`tilt = 0.0`, `gate = 1.0`, `atten = 1.0`, `ambient_active = 0.0`, zero mask widths)                                          | FR-009                                  | example | DONE  | `src/augment.rs::augment::tests::test_batch_augment_plan_identity`                                             |
| U6  | `BatchAugmentPlan::sample` bounds tilts within `[-max_tilt_db, +max_tilt_db]`, enforces per-sample SoftGate vs AmbientFloor mutual exclusion, and bounds SpecAugment masks to `start + width <= dim`                    | FR-003, FR-004, FR-005                  | example | DONE  | `src/augment.rs::augment::tests::test_batch_augment_plan_sample_noise_floor_mutual_exclusion`                  |
| U7  | `build_spectral_tilt_ramp` builds `[1, 1, F, 1]` computing `2.0 * m / (F - 1) - 1.0` for `F >= 2` and degrades to zeros for `F <= 1`                                                                                    | FR-003, FR-013                          | example | DONE  | `src/augment.rs::augment::tests::test_build_spectral_tilt_ramp_values`                                         |
| U8  | `BatchAugmentPlan::sample` safely degrades degenerate parameters: swaps inverted `min > max` ranges into valid sampled bounds, caps probabilities `> 100` to 100% activation, and disables tilt for `top_db <= 0 / NaN` | FR-013                                  | example | DONE  | `src/augment.rs::augment::tests::test_batch_augment_plan_sample_safe_degradation_*` (5 tests)                  |
| U9  | `apply_spectral_tilt_batch` matches `apply_spectral_tilt_with_rng` within `<= 1e-4` max absolute error given identical tilts on CPU (`Flex`) and GPU (`Wgpu`, skipping GPU gracefully if unavailable)                   | US1-AC3, FR-001, FR-003, SC-004         | example | GREEN | `src/augment.rs::augment::tests::test_apply_spectral_tilt_batch_parity_vs_cpu_reference`                       |
| U10 | `apply_spectral_tilt_batch` handles generalized `[B, 1, F, T]` shapes (`F != 128` dynamic ramp fallback, `F == 1` clamp no-op, `F == 2` exact `-1.0/+1.0` endpoints) and degrades `top_db <= 0.0 / NaN` to clamp        | FR-003, FR-012, FR-013                  | example | GREEN | `src/augment.rs::augment::tests::test_apply_spectral_tilt_batch_generalized_shapes`                            |
| U11 | `apply_noise_floor_batch` matches `apply_noise_floor_augment_with_rng` within `<= 1e-4` max absolute error for mixed SoftGate, AmbientFloor, and inactive samples in one batch on CPU (`Flex`) and GPU (`Wgpu`)         | US1-AC3, FR-001, FR-004, SC-004         | example | GREEN | `src/augment.rs::augment::tests::test_apply_noise_floor_batch_parity_vs_cpu_reference`                         |
| U12 | `apply_noise_floor_batch` SoftGate preserves peaks at or above threshold (`v >= gate` -> `gain = 1.0`) while attenuating `v < gate`, and AmbientFloor degrades safely to clamp when `top_db <= 0.0 / NaN`               | US3-AC1, FR-004, FR-006, FR-013         | example | DONE  | `src/augment.rs::augment::tests::test_apply_noise_floor_batch_softgate_peak_preservation_and_safe_degradation` |
| U13 | `apply_spec_augment_batch` matches `apply_spec_augment_with_rng` within `<= 1e-4` max absolute error for zero-width, boundary (`start = 0`, `start = dim - width`), and interior masks with zero and non-zero fills     | US1-AC3, FR-001, FR-005, SC-004         | example | DONE  | `src/augment.rs::augment::tests::test_apply_spec_augment_batch_parity_vs_cpu_reference`                        |
| U14 | `apply_spec_augment_batch` skips masking on tiny dimensions (`F < 4` or `T < 4`), activates at `F == 4, T == 4`, and keeps combined `BatchAugmentPlan` plus 1D keep-mask host allocations `<= 128 KB` at `B = 64`       | FR-005, FR-012, FR-013, SC-003          | example | DONE  | `src/augment.rs::augment::tests::test_apply_spec_augment_batch_edge_cases_and_allocation_bounds`               |
| U15 | `apply_batch_spectrogram_augment` sanitizes pre-existing `NaN`, `+Inf`, `-Inf`, and out-of-range inputs to `0.0` before `[0.0, 1.0]` clamping, running `tilt -> noise-floor -> SpecAugment` without grad tracking       | US3-AC1, FR-001, FR-010, FR-013, SC-004 | example | DONE  | `src/augment.rs::augment::tests::test_apply_batch_spectrogram_augment_sanitizes_inputs_and_runs_pipeline`      |
| U16 | `BatchAugmentPlan::sample` over `>= 2,000` seeded samples produces empirical activation rates within `+-3%` of 50% tilt, 40% noise-floor (50/50 SoftGate vs AmbientFloor), and 30% SpecAugment class-independently      | US3-AC2, FR-007                         | example | DONE  | `src/augment.rs::augment::tests::test_batch_augment_plan_sample_statistical_activation_rates`                  |
| U17 | Identical seed and device reproduce bit-identical `BatchAugmentPlan` and numerically identical augmented tensors, distinct seeds produce varied outputs, and CPU-vs-GPU augmented 1-channel drift stays `<= 1e-4`       | US1-AC2, US3-AC3, FR-009, SC-005        | example | DONE  | `src/augment.rs::augment::tests::test_batch_augment_plan_and_augmentation_determinism_and_cross_device_drift`  |

### `src/training/batch.rs`

| id  | behavior                                                                                                                                                                                                                   | traces                                          | kind    | state   | test                                                                                                               |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------- | ------- | ------------------------------------------------------------------------------------------------------------------ |
| U18 | `compute_channel_norm_stats` computes Train-only statistics and floors zero-variance channel standard deviations to `STD_FLOOR = 1e-6`                                                                                     | FR-002, FR-008                                  | example | DONE    | `src/training/batch.rs::training::batch::tests::test_compute_channel_norm_stats_std_floor_protection`              |
| U19 | `collate_tap_batch_3ch` preserves compact 1-channel `TapSample.mel_data` (`16,384` floats unmutated) while outputting `[B, 3, 128, 128]` normalized tensors                                                                | US2-AC1, FR-008                                 | example | DONE    | `src/training/batch.rs::training::batch::tests::test_collate_tap_batch_3ch_preserves_compact_tap_sample`           |
| U20 | `compute_delta_on_device` matches `dsp::compute_delta` within `<= 1e-4` max absolute error across dynamic shapes `[B, 1, F, T]` (`B = 1, 2, 7, 32`; `T >= 2`; non-128 `F/T`) using edge replication and `width = 2`        | US2-AC3, FR-008, FR-012, SC-004                 | example | DONE    | `src/training/batch.rs::training::batch::tests::test_compute_delta_on_device_parity_vs_cpu_reference`              |
| U21 | `compute_delta_on_device` returns an all-zero tensor of identical shape for `T == 1` or `width == 0` while returning non-zero derivatives at the boundary `T == 2, width == 1`                                             | FR-008, FR-013                                  | example | DONE    | `src/training/batch.rs::training::batch::tests::test_compute_delta_on_device_degenerate_and_boundary_cases`        |
| U22 | `OnDeviceBatchPreparer::new` floors zero, negative, and non-finite `ChannelNormStats.std` entries to `STD_FLOOR = 1e-6` and maps non-finite `mean` entries to `0.0` so normalized outputs remain finite                    | FR-008, FR-013                                  | example | DONE    | `src/training/batch.rs::training::batch::tests::test_on_device_batch_preparer_new_sanitizes_degenerate_norm_stats` |
| U23 | `OnDeviceBatchPreparer` eval methods, `expand_and_normalize_3ch` (including `F != 128`), and upgraded unaugmented `collate_tap_batch_3ch` match CPU references within `<= 1e-4` on CPU/GPU with CPU-vs-GPU drift `<= 1e-4` | US2-AC3, FR-002, FR-008, FR-012, SC-004, SC-005 | example | DONE    | `src/training/batch.rs::training::batch::tests::test_on_device_batch_preparer_eval_parity_vs_cpu_reference`        |
| U24 | `OnDeviceBatchPreparer::prepare_train_batch_indexed` runs `augment -> 3-ch expansion -> Z-score` in strict order without mutating host `TapSample` buffers and sanitizes `NaN`/`Inf` inputs to finite outputs              | US2-AC1, US2-AC2, FR-002, FR-012, FR-013        | example | PENDING |                                                                                                                    |
| U25 | `OnDeviceBatchPreparer` runs preprocessing on `device.without_autodiff()` and restores autodiff context with `!mel_specs.is_tracked() && !mel_specs.is_require_grad()` while `loss.backward()` updates parameters          | FR-010                                          | example | PENDING |                                                                                                                    |

### `src/training/evaluation.rs`

`src/training/evaluation.rs` currently has 0 unit tests (`tdd-profile.md`). Capture characterization baseline `U26` green against untouched code before migrating it in `U27`.

| id  | behavior                                                                                                                                                                               | traces                          | kind             | state   | test |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ---------------- | ------- | ---- |
| U26 | Existing `evaluate_model` and `evaluate_model_with_details` behavior on synthetic multi-recording `TapSample` splits across `B = 1`, partial trailing, and full batch sizes            | US3-AC4, FR-008                 | characterization | PENDING |      |
| U27 | Migrated `evaluate_model` and `evaluate_model_with_details` use unaugmented `OnDeviceBatchPreparer::prepare_eval_batch`, yielding finite probabilities and unchanged host `TapSample`s | US3-AC4, FR-002, FR-007, FR-008 | example          | PENDING |      |

### `src/training/trainer.rs`

| id  | behavior                                                                                                                                                                                            | traces                                   | kind    | state   | test |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------- | ------- | ---- |
| U28 | `train_model_on_splits_internal` strictly obeys `config.training.enable_augmentation` even on small splits (`< 32` samples) with distinct losses for `true` vs `false` and immutable host samples   | US1-AC1, US4-AC3, FR-001, FR-011, FR-012 | example | PENDING |      |
| U29 | `train_model_on_splits_internal` skips trailing `B == 1` batches when `N_train > 1` (`N_train % batch_size == 1`) while processing full and partial `B >= 2` batches cleanly on CPU and GPU         | FR-012                                   | example | PENDING |      |
| U30 | `train_model_on_splits_internal` uses two independent per-epoch `ChaCha8Rng` streams so seeded runs match per-epoch `train_loss`, epoch 2 != epoch 1, and toggling augmentation keeps batch order   | US1-AC2, US3-AC3, FR-009, SC-005         | example | PENDING |      |
| U31 | `train_model_on_splits_internal` keeps pre-Epoch-1 unaugmented `ChannelNormStats` immutable, leaves validation/test evaluation unaugmented, and formats the pre-Epoch-1 augmentation status message | US3-AC4, FR-002, FR-007, FR-011          | example | PENDING |      |

### `src/training/pipeline.rs`

| id  | behavior                                                                                                                                                                                                       | traces                  | kind    | state   | test |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------- | ------- | ---- |
| U32 | `run_platform_training` propagates `enable_augmentation` and immutable unaugmented `ChannelNormStats` with strictly unaugmented evaluation across `iphone`, `android`, warm-start, and `--exclude-target-eval` | US3-AC4, FR-007, FR-011 | example | PENDING |      |

### `src/training/reports.rs`

| id  | behavior                                                                                                                                                                           | traces          | kind    | state   | test |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------- | ------- | ---- |
| U33 | `export_training_reports` persists `hyperparameters.training.enable_augmentation` in `metrics.json` and renders the augmentation status row in Section 4 of `evaluation_report.md` | US4-AC2, FR-011 | example | PENDING |      |

### `src/main.rs`

| id  | behavior                                                                                                                                                                                                | traces          | kind    | state   | test |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------- | ------- | ---- |
| U34 | CLI `durian-sonic train` inherits config `enable_augmentation` by default, overrides to `false` on `--no-augment`, overrides to `true` on `--augment`, and rejects `--augment --no-augment`             | US4-AC2, FR-011 | example | PENDING |      |
| U35 | CLI `train` formats the augmentation startup banner once before Epoch 1, persists the resolved toggle in `config_snapshot.toml` and `metrics.json`, and keeps `latest_run.json` untouched on `--output` | US4-AC2, FR-011 | example | PENDING |      |
| U36 | `select_compute_device` in CPU-only environments falls back to CPU with an explicit warning announcement under `--device auto` and fails fast with an actionable error under `--device gpu`             | US4-AC1, FR-012 | example | PENDING |      |

## Invariants and edge cases still to place

None — all specification edge cases and invariants have been assigned to concrete components above.

## Out of scope

- Waveform-level augmentations (`apply_onset_jitter`, `add_background_noise`) and one-time pre-epoch audio decoding / Mel extraction: explicitly outside feature scope per `spec.md` Assumptions (unchanged and covered by existing unit tests).
- Full 80-epoch Macro F1 non-regression comparison (`SC-006`): deferred to a post-implementation training run per `spec.md` Clarifications 5 & 6 rather than blocking feature completion.
- Live 3-epoch GPU A/B wall-clock benchmark on real Android `data/` and `pretrained/` assets (`SC-001`, `SC-002`) and Criterion micro-benchmarks (`SC-007`): hardware- and external-asset-dependent performance gates verified in `T032` and `T033`, not wall-clock unit assertions.
- Native `Vulkan` (Linux) and `DX12` (Windows) GPU driver execution: verified opportunistically on Linux/Windows GPU hosts per `spec.md` Clarification 15; macOS validation covers CPU `flex` plus native `wgpu` (`Metal`) with explicit portable `NaN`/`Inf` sanitization.
- Property-based (`proptest`/`quickcheck`), approval (`insta`), and contract-testing frameworks: not present in `Cargo.toml` (`tdd-profile.md`); invariants are tested via explicit boundary examples.
- Static hot-path readback audit (zero `.to_data()` / `.into_data()` inside `src/augment.rs` and `src/training/batch.rs` production code) and `scripts/verify_training_modules.py` 40-symbol governance check: verified as non-behavioral static audit tasks (`T018`, `T029`, `T030`).

## Verification commands

Copied verbatim from `.specify/memory/tdd-profile.md` at planning time, so this file is readable on its own:

- Single test: `cargo test {name} -- --exact` (must confirm `running 1 test` in stdout; `cargo test` exits 0 when 0 tests match)
- Module / file filter: `cargo test {file}` (pass Rust module path, e.g. `augment::tests` or `training::batch::tests`)
- Acceptance / integration target: `cargo test --test {file}` (pass integration test target stem in `tests/`, e.g. `gpu_augmentation_acceptance`)
- Full suite: `cargo test --all-targets`
- Coverage: `null` (not installed locally; audit falls back to acceptance-criteria trace checking)
- Mutation: `null` (not installed locally; audit falls back to deliberate-mutant spot checks on high-risk behaviors)
