# Phase 0 Research: Training Module Refactoring

**Feature**: `005-training-module-refactoring`
**Date**: 2026-12-17
**Input**: [spec.md](./spec.md)

## Research Summary

All technical unknowns from inspecting `src/training.rs` (5,963 total lines: 3,856 production lines + 2,107 test lines containing 35 `#[test]` functions, 27 `pub` items, and 6 private top-level helpers) have been resolved directly against the live codebase (`rustc 1.100.1`, Rust Edition 2021, `burn 0.22.1`, `durian-sonic` single crate). Zero `NEEDS CLARIFICATION` items remain.

---

## R-001: Module Decomposition & Strict <= 800-Line Production Budget

### Findings from Codebase Audit

Exact production line counts (total physical lines — including blank lines, inline `//` comments, doc comments, and attributes — outside `#[cfg(test)]` blocks) in `src/training.rs` (lines 1–3856):

| Item Group                                                                                                                                                                                             | Original Line Span       | Production Lines | Visibility                |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------- | ---------------: | :------------------------ |
| Domain structs & options (`TapSample`, `DataSplits`, `DurianBatch`, `TrainingOptions`, `EvaluationReport`, `DualLevelEvaluation`, `EpochHistoryEntry`, `RecordingPredictionDetail`, `TrainingOutcome`) | Scattered L26–L1202      |             ~155 | `pub` (9 structs)         |
| Optimizers, schedules & early stopping (`GradientDescent`, `LearningRateSchedule`, `EarlyStoppingAction`, `EarlyStopping`, `split_gradients_by_backbone`, `compute_stage_learning_rates`)              | L1013–L1177, L2768–L2842 |             ~195 | 4 `pub`, 2 `pub(super)`   |
| Loss function (`weighted_cross_entropy_loss`)                                                                                                                                                          | L689–L785                |              ~97 | `pub` (1 fn)              |
| Entropy aggregation (`aggregate_recording_probas`, `aggregate_recording_probabilities`)                                                                                                                | L901–L997, L1203–L1254   |             ~149 | `pub` (2 fns)             |
| Confusion matrix & metrics (`ConfusionMatrix3x3` + `impl` + `Default`)                                                                                                                                 | L786–L900                |             ~115 | `pub` (1 struct)          |
| DSP tap extraction (`extract_tap_samples_from_waveform`, `extract_dataset_tap_samples`)                                                                                                                | L95–L355                 |             ~261 | `pub` (2 fns)             |
| Batch collation & channel norm (`collate_tap_batch`, `compute_channel_norm_stats`, `collate_tap_batch_3ch`)                                                                                            | L356–L507, L597–L688     |             ~244 | `pub` (3 fns)             |
| Model evaluation (`evaluate_model_with_details`, `evaluate_model`)                                                                                                                                     | L1255–L1368              |             ~114 | 1 `pub`, 1 `pub(super)`   |
| Report generation (`export_training_reports`)                                                                                                                                                          | L1369–L1879              |             ~511 | `pub` (1 fn)              |
| SVG confusion matrix renderer (`render_confusion_matrix_svg`)                                                                                                                                          | L1880–L2129              |             ~250 | `pub(super)` (1 fn)       |
| PNG confusion matrix renderer (`render_confusion_matrix_png` minus `glyph_5x7`, plus `encode_rgb_png`)                                                                                                 | L2130–L2767              |             ~498 | 1 `pub(super)`, 1 private |
| 5x7 ASCII bitmap font table (`glyph_5x7` extracted from inside `render_confusion_matrix_png`)                                                                                                          | L2197–L2336              |             ~140 | `pub(super)` (1 fn)       |
| Core epoch training loop (`train_model_on_splits`)                                                                                                                                                     | L2843–L3385              |             ~543 | `pub` (1 fn)              |
| Platform orchestration & transfer gate (`verify_cross_platform_anti_leakage`, `run_platform_training`)                                                                                                 | L508–L596, L3386–L3856   |             ~560 | `pub` (2 fns)             |

**Critical Sizing Finding**: Placing `train_model_on_splits` (~543 lines) and `run_platform_training` (~471 lines) into a single `trainer.rs` would produce ~1,040 production lines, violating `FR-001` and `SC-006` (`<= 800` lines). Similarly, keeping `glyph_5x7` (~140 lines) inside `render_confusion_matrix_png` + `encode_rgb_png` (~638 lines) reduces readability and mixes data definitions with raster rendering logic.

### Decision

Split `src/training.rs` into **16 files** under `src/training/` (11 domain submodules + 4 files under `visualization/` + 1 facade `mod.rs`):

- `mod.rs` (~95 prod lines): architecture documentation, private `mod` declarations, explicit `pub use` facade for all 27 public items.
- `types.rs` (~175 prod lines): all 9 training domain structs/data carriers.
- `optim.rs` (~220 prod lines): `GradientDescent`, `LearningRateSchedule`, `EarlyStoppingAction`, `EarlyStopping`, `split_gradients_by_backbone`, `compute_stage_learning_rates`.
- `loss.rs` (~110 prod lines): `weighted_cross_entropy_loss`.
- `aggregation.rs` (~165 prod lines): `aggregate_recording_probas`, `aggregate_recording_probabilities`.
- `metrics.rs` (~135 prod lines): `ConfusionMatrix3x3` and metric calculations.
- `extraction.rs` (~280 prod lines): `extract_tap_samples_from_waveform`, `extract_dataset_tap_samples`.
- `batch.rs` (~265 prod lines): `collate_tap_batch`, `compute_channel_norm_stats`, `collate_tap_batch_3ch`.
- `evaluation.rs` (~135 prod lines): `evaluate_model_with_details`, `evaluate_model`.
- `reports.rs` (~530 prod lines): `export_training_reports`.
- `trainer.rs` (~565 prod lines): `train_model_on_splits`.
- `pipeline.rs` (~585 prod lines): `verify_cross_platform_anti_leakage`, `run_platform_training`.
- `visualization/mod.rs` (~30 prod lines): private `mod fonts; mod png; mod svg;` with `pub(super)` re-exports to `src/training/`.
- `visualization/fonts.rs` (~160 prod lines): pure data-only `glyph_5x7` 5x7 ASCII bitmap glyph table.
- `visualization/svg.rs` (~265 prod lines): `render_confusion_matrix_svg`.
- `visualization/png.rs` (~505 prod lines): `render_confusion_matrix_png` + private `encode_rgb_png`.

### Rationale

- Every single file stays well below the strict `<= 800` production-line cap (largest file is `pipeline.rs` at ~585 lines, leaving >210 lines of headroom).
- Every responsibility aligns naturally with `FR-006`, `FR-009`, and the spec edge cases (`visualization/fonts.rs` as data-only module).
- Separating `trainer.rs` (pure split-based epoch loop) from `pipeline.rs` (filesystem metadata loading, dataset splitting, DSP extraction orchestration, cross-platform warm-start anti-leakage gate, and `.meta.json` persistence) creates a crisp architectural boundary between in-memory training mechanics and end-to-end platform I/O.

### Alternatives Considered

1. **Single `trainer.rs` holding both `train_model_on_splits` and `run_platform_training`**: Rejected because it reaches ~1,040 production lines, violating `SC-006` (`<= 800` lines), and conflates pure training loop mechanics with dataset I/O and transfer-learning orchestration.
2. **Splitting `verify_cross_platform_anti_leakage` into a separate `anti_leakage.rs` (~95 lines)**: Rejected as unnecessary fragmentation because `verify_cross_platform_anti_leakage` is only invoked by `run_platform_training` during cross-platform warm-start setup, and co-locating it in `pipeline.rs` keeps `pipeline.rs` at ~585 lines (`<= 800`).
3. **Splitting `src/training/` into Cargo workspace sub-crates**: Explicitly rejected in Spec Clarification #1 — adds workspace maintenance overhead without meaningful compile-time benefits for a single binary/library crate.

---

## R-002: Facade Encapsulation & Internal Visibility Rules

### Findings from Codebase Audit

External references across the entire repository (`src/`, `benches/`, `tests/`, `examples/`):

- `src/lib.rs:7`: `pub mod training;`
- `src/main.rs:313`: `use durian_sonic::training::{run_platform_training, TrainingOptions};`
- `benches/training_benchmarks.rs:10`: `use durian_sonic::training::{GradientDescent, LearningRateSchedule};`
- Doctests in `src/training.rs` reference `durian_sonic::training::*` across multiple public functions/types.
- Total public items exported by `src/training.rs`: **27** (12 structs, 2 enums, 13 functions).
- Total private items shared across proposed submodule boundaries: **6** (`split_gradients_by_backbone`, `compute_stage_learning_rates`, `evaluate_model_with_details`, `render_confusion_matrix_svg`, `render_confusion_matrix_png`, `glyph_5x7`). `encode_rgb_png` remains module-private (`fn`) inside `visualization/png.rs`.

### Decision

- Declare all 12 child modules in `src/training/mod.rs` as strictly private (`mod aggregation;`, `mod batch;`, etc. — zero `pub mod`).
- Re-export all 27 public symbols explicitly by name in `src/training/mod.rs` using `pub use` (no glob `pub use foo::*;` re-exports so the public API surface is audited at a glance and adheres to Constitution §I Explicit Over Implicit).
- Use `pub(super)` for internal cross-submodule helpers:
    - `optim.rs`: `pub(super) fn split_gradients_by_backbone`, `pub(super) fn compute_stage_learning_rates`
    - `evaluation.rs`: `pub(super) fn evaluate_model_with_details`
    - `visualization/fonts.rs`: `pub(super) fn glyph_5x7`
    - `visualization/svg.rs`: `pub(super) fn render_confusion_matrix_svg`
    - `visualization/png.rs`: `pub(super) fn render_confusion_matrix_png`
    - `visualization/mod.rs`: `pub(super) use png::render_confusion_matrix_png; pub(super) use svg::render_confusion_matrix_svg;`
- Inside every production submodule, use explicit sibling paths (`use super::types::{TapSample, DurianBatch};`) rather than `use super::*;` so static dependency analysis has an unambiguous, exact import graph.

### Rationale

- Guarantees 100% backward compatibility for all external crates, `src/main.rs`, `benches/training_benchmarks.rs`, integration tests, and rustdoc examples (`FR-002`, `SC-004`).
- Prevents external callers from coupling to internal file layout (`durian_sonic::training::batch::...` will fail to compile, enforcing facade encapsulation).
- Explicit sibling imports make every architectural dependency self-documenting and trivially verifiable by static analysis without macro expansion.

### Alternatives Considered

1. **`pub use submodule::*;` glob re-exports in `mod.rs`**: Rejected because it hides the exact public API surface, risks accidentally leaking newly added `pub` items, and makes `US-4` ("see all public exports in under 2 minutes") less explicit.
2. **`pub(crate)` visibility for internal helpers**: Rejected because no module outside `src/training/` needs access to internal helpers; `pub(super)` (or `pub(in crate::training)` for `visualization/` internals if needed, though `visualization/mod.rs` re-exporting via `pub(super)` keeps it clean) strictly minimizes visibility scope.

---

## R-003: Acyclic Dependency Verification Without External Cargo Dependencies

### Findings from Codebase Audit

- `cargo-modules` is not installed in the local toolchain environment (`which cargo-modules` -> not found).
- Spec Assumptions state: "No external dependencies are added - refactoring uses only existing crates from Cargo.toml."
- Rust permits cyclic imports between submodules in the same crate, so `cargo check` alone cannot enforce `FR-005` / `SC-007`.
- Static dependency analysis of the actual production code in `src/training.rs` proves the proposed decomposition forms a strictly acyclic 7-layer DAG (`Layers 0..=6`, where `visualization/mod.rs` is Layer 2 and `reports.rs` is Layer 3 so `layer(src) > layer(dst)` holds strictly on every edge) with 0 cycles.

### Decision

Create a zero-dependency Python 3 architectural audit script (`scripts/verify_training_modules.py`) — wired permanently into CI / pre-merge quality gates (`FR-005`, `SC-007`) — that parses `src/training/**/*.rs` (and detects if `src/training.rs` still exists) and asserts all 5 structural invariants:

1. **Acyclic Graph & Layer Enforcement (`FR-005`, `FR-009`, `SC-007`)**: Strips comments/string literals, parses multi-line/nested grouped `use` statements, resolves `super::` and `super::super::` paths by module depth, scans inline fully-qualified module paths, and distinguishes `mod` ownership declarations from `use` edges across production code (outside `#[cfg(test)]` blocks). Builds the directed adjacency list, runs cycle detection (Kahn's topological sort), asserts `layer(src) > layer(dst)` across Layers `0..=6`, and enforces the `visualization/` import boundary (`types` and internal `visualization/*` only). Test-only imports inside `#[cfg(test)]` blocks are excluded from strict upward-layer checks while remaining cycle-free.
2. **Production Line Budget (`FR-001`, `SC-006`)**: Strips trailing and any mid-file `#[cfg(test)]` blocks via brace-depth tracking and asserts every `.rs` file under `src/training/` has `<= 800` total physical production lines (including blank lines, inline comments, and doc comments).
3. **Facade Encapsulation & Docs (`FR-002`, `FR-010`, `SC-004`)**: Asserts `src/training/mod.rs` contains zero `pub mod` declarations, zero glob `pub use` re-exports, achieves **exact set equality** with the 27 baseline public symbols (zero missing and zero unintended extra public exports), prohibits `pub(crate)` widening on internal helpers, and contains all 4 mandatory architectural overview sections in `//!` rustdoc.
4. **No Wildcard Sibling Imports & Clean Code Hygiene (`Constitution §I & §V`)**: Verifies no `use super::*;` in production code, no decorative separators (`// ====`, `// ----`), and zero emojis across `src/training/**/*.rs`.
5. **Actionable Diagnostics (`FR-011`)**: Prints violating file path, rule ID, measured vs. expected value, and remediation hint on exit code `1`.

Optionally document `cargo-modules dependencies --lib --no-externs --no-sysroot` in `quickstart.md` as a secondary cross-check for developers who have it installed.

### Rationale

- Runs in `< 100 ms` with Python 3 (standard on macOS/Linux CI), requires zero Cargo dependencies or network downloads, and enforces exact structural compliance deterministically.
- Enables strict TDD Red-Green-Refactor (Constitution §II): running `scripts/verify_training_modules.py` before refactoring FAILS (Red — monolith exceeds 800 lines and lacks modular layout), and PASSES (Green) once refactoring is complete.
- Keeps `cargo test --all` test count strictly equal to the pre-refactoring baseline as required by `SC-002`.

### Alternatives Considered

1. **Requiring `cargo-modules` installation**: Rejected because it is not pre-installed locally, requires network compilation (`cargo install cargo-modules`), and does not check `<= 800` production lines or `pub mod` encapsulation.
2. **Adding an integration test in `tests/` for architectural checks**: Rejected because `SC-002` explicitly requires that external tests remain unmodified and total passing `cargo test --all` count equals the pre-refactoring baseline.

---

## R-004: Bit-Identical 1-Epoch CPU Training Validation Protocol (`FR-003`, `SC-003`)

### Findings from Codebase Audit (Critical Determinism Analysis)

Inspecting every source of randomness in the training pipeline revealed a crucial distinction between `run_platform_training` and `train_model_on_splits`:

1. **Deterministic components**:
    - `stratified_group_split_by_fruit` uses `StdRng::seed_from_u64(config.dataset.split_seed)` — 100% deterministic.
    - `train_model_on_splits` epoch shuffling and on-the-fly augmentations (`spectral_tilt`, `noise_floor`, `spec_augment`) use `ChaCha8Rng::seed_from_u64(config.dataset.split_seed + epoch * 1009)` — 100% deterministic.
    - `extract_tap_samples_from_waveform(..., is_train=false)` and replica 0 (`replica_idx == 0`) — 100% deterministic.
2. **Non-deterministic sources in existing pre-refactoring code** (which MUST NOT be altered during a behavior-preserving refactoring):
    - `extract_tap_samples_from_waveform(..., is_train=true)` calls `augment::apply_onset_jitter` and `augment::add_background_noise` for minority replicas (`replica_idx > 0`), both of which call `rand::rng()` (OS-seeded thread-local RNG in `src/augment.rs`).
    - `DurianMobileNetV4::new` / `AcousticFusionHead::new` and `Dropout` layers in `src/model.rs` draw from Burn's `Flex` backend RNG unless the backend is seeded or `dropout = 0.0` with a saved initial checkpoint.
3. **Volatile vs. Non-Volatile fields in `metrics.json` and `evaluation_report.md`** (`src/training.rs:1567-1629`):
    - Neither `metrics.json` nor `evaluation_report.md` contains wall-clock timestamps.
    - Both files embed `outcome.artifact_path` (`metrics.json` at L1572 via `"artifact_path"`, and `evaluation_report.md` at L1626 via `outcome.artifact_path.display()`). Running baseline and refactored passes into the **same canonical `--out-dir` path** (`/tmp/durian_005_run`, archiving baseline hashes and `metrics.json` before clearing for the refactored run) guarantees identical `outcome.artifact_path` so raw SHA-256 parity holds for `evaluation_report.md` and all other 5 non-JSON reports, while `metrics.json` diff still defensively excludes `"artifact_path"`.
    - All numeric metrics (`best_epoch`, `epochs_run`, `best_val_recording_macro_f1`, `artifact_size_bytes`, `class_weights`, `dataset_tap_windows`, `validation_evaluation`, `test_evaluation`, `epoch_history`, `test_predictions`) are strictly deterministic when inputs, initial weights, and RNG are fixed.

### Decision

For `FR-003` and `SC-003` bit-identical validation on the CPU backend (`Device::flex().autodiff()`):

1. **Deterministic 1-Epoch Validation Harness (exact SHA-256 + `metrics.json` + 6 report files parity)**:
    - Use a standalone temporary Cargo example (`examples/durian_005_parity_driver.rs`, auto-discovered by Cargo with zero modifications to `Cargo.toml`, `Cargo.lock`, or `tests/`, and deleted immediately after verification) invoked via `cargo run --release --example durian_005_parity_driver -- --fixture-dir <fixture_dir> --out-dir /tmp/durian_005_run` that:
        - Seeds the Burn CPU device (`<burn::backend::Flex as burn::tensor::backend::Backend>::seed(&device, 42)`) and persists/reloads a fixed initial model checkpoint (`init_model.mpk`) across baseline and refactored runs,
        - Deterministically regenerates identical synthetic `DataSplits` in-memory from fixed `ChaCha8Rng::seed_from_u64(42)` on both runs (avoiding any `serde::Serialize`/`Deserialize` addition to `TapSample`, whose derives are frozen by `FR-002`, and avoiding unseeded `rand::rng()` in untouched `src/augment.rs`) with `config.training.epochs = 1`, `config.model.dropout = 0.0`, `config.dataset.split_seed = 42`,
        - Executes `train_model_on_splits` (which internally calls `export_training_reports(..., checkpoint_dir)` at `src/training.rs:3374-3381`) into the **same canonical `--out-dir` (`/tmp/durian_005_run`)** before refactoring (archiving baseline SHA-256 hashes + `metrics.json`, then clearing `/tmp/durian_005_run`) and after refactoring.
    - Compares (via cross-platform Python 3 `hashlib.sha256` and `json`):
        - `best_model.mpk` vs baseline hash — MUST match bit-for-bit (0 diff).
        - `metrics.json` vs `/tmp/durian_005_baseline_metrics.json` after excluding volatile key `"artifact_path"` — MUST match with 0 differences across every metric, confusion matrix, epoch history entry, and recording prediction.
        - All 6 non-JSON report artifacts (`confusion_matrix.csv`, `training_history.csv`, `test_predictions.csv`, `evaluation_report.md`, `confusion_matrix.svg`, `confusion_matrix.png`) — MUST exist, be non-empty, AND match bit-for-bit via SHA-256 (directly verifying `reports.rs` and `visualization/{fonts,svg,png}.rs`).
2. **CLI Smoke Verification (`--device cpu`)**:
    - In addition to the bit-identical seeded harness, execute `cargo run --release -- train --platform iphone --device cpu --config <1-epoch-config> --output <dir>` to verify the full CLI + `run_platform_training` path executes cleanly end-to-end and generates all 7 report files (`confusion_matrix.csv`, `training_history.csv`, `test_predictions.csv`, `metrics.json`, `evaluation_report.md`, `confusion_matrix.svg`, `confusion_matrix.png`) plus `.mpk` and `.meta.json`.

### Rationale

- Avoids false negatives from unseeded `rand::rng()` calls in untouched `src/augment.rs` while guaranteeing 100% genuine bit-for-bit verification of the refactored `training` module (`batch`, `loss`, `optim`, `evaluation`, `metrics`, `aggregation`, `reports`, `trainer`).
- Preserves zero behavioral modifications to `src/augment.rs`, `src/model.rs`, or `src/training/` production algorithms.

### Alternatives Considered

1. **Seeding `src/augment.rs` (`apply_onset_jitter`, `add_background_noise`)**: Rejected because modifying `src/augment.rs` is out of scope for `005-training-module-refactoring` and would alter pre-refactoring training behavior.
2. **Running unseeded CLI twice and using float tolerance**: Rejected because `FR-003` and `SC-003` require exact checkpoint SHA-256 identity and 0 differences in non-volatile `metrics.json` fields.

---

## R-005: Unit Test Relocation & Build-Time Non-Regression Protocol

### Findings from Codebase Audit

- `src/training.rs` contains exactly **35 `#[test]` functions** (lines 3857–5963, 2,107 lines, 0 shared helper functions).
- External tests: `tests/integration_test.rs` (3 tests), `src/lib.rs` (8 tests), `src/main.rs` (2 tests), plus unit tests in `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, `src/model.rs`, and rustdoc doctests.
- Benchmarks: `benches/training_benchmarks.rs` (152 lines, imports `durian_sonic::training::{GradientDescent, LearningRateSchedule}`).

### Decision

1. **Test Relocation (100% Logic Preservation, `FR-007`, `SC-002`)**:
    - Relocate all 35 inline `#[test]` functions verbatim (updating `use` imports only) into `#[cfg(test)] mod tests` blocks inside their owning submodules:
        - `types.rs` (3 tests): `test_tap_sample_construction_and_field_invariants`, `test_tap_sample_clone_and_equality`, `test_durian_batch_tensor_construction`
        - `optim.rs` (6 tests): `test_gradient_descent_basic`, `test_constant_schedule`, `test_exponential_decay`, `test_step_decay`, `test_two_stage_config_fields_exist`, `test_compute_stage_learning_rates_schedule`
        - `extraction.rs` (2 tests): `test_extract_tap_samples_train_vs_eval_mode`, `test_extract_tap_samples_zero_onset_fallback`
        - `batch.rs` (5 tests): `test_collate_tap_batch_dynamic_shapes`, `test_compute_channel_norm_stats_train_only_computation`, `test_compute_channel_norm_stats_std_floor_protection`, `test_collate_tap_batch_3ch_shape`, `test_collate_tap_batch_3ch_preserves_compact_tap_sample`
        - `loss.rs` (3 tests): `test_weighted_cross_entropy_loss_formula_and_class_weight_ratio`, `test_weighted_cross_entropy_extreme_logits_stability`, `test_weighted_cross_entropy_loss_adamw_gradient_convergence`
        - `metrics.rs` (2 tests): `test_confusion_matrix_3x3_basic_operations`, `test_confusion_matrix_zero_denominator_guards`
        - `aggregation.rs` (3 tests): `test_recording_level_aggregation_entropy_weighting`, `test_recording_level_aggregation_fallback_uniform`, `test_recording_level_aggregation_single_tap`
        - `reports.rs` (1 test): `test_export_training_reports_generates_png_and_svg_images`
        - `trainer.rs` (5 tests): `test_train_model_on_splits_end_to_end_checkpoint_restore`, `test_durian_mobilenetv4_freeze_unfreeze_and_gradient_split`, `test_stage2_differential_lr_scales_backbone_step_size`, `test_train_model_on_splits_two_stage_and_trailing_b1_skip`, `test_train_model_on_splits_random_init_runs_end_to_end`
        - `pipeline.rs` (5 tests): `test_run_platform_training_end_to_end_synthetic_dataset`, `test_verify_cross_platform_anti_leakage_pass`, `test_verify_cross_platform_anti_leakage_fail_val_overlap`, `test_verify_cross_platform_anti_leakage_fail_test_overlap`, `test_verify_cross_platform_anti_leakage_fail_multiple_overlaps`
    - Verification sum: `3 + 6 + 2 + 5 + 3 + 2 + 3 + 1 + 5 + 5 = 35` tests (100% of baseline).
    - Placing `test_durian_mobilenetv4_freeze_unfreeze_and_gradient_split` and `test_stage2_differential_lr_scales_backbone_step_size` in `trainer.rs` keeps relocated test imports cleanly aligned with downward layering (`trainer` -> `optim`, `loss`); per `FR-005`, `GATE-ACYCLIC` enforces strict upward-layer checks on production code only (while verifying test imports remain cycle-free).
    - Zero-test submodules (`evaluation.rs`, `visualization/{mod,fonts,svg,png}.rs`) remain indirectly covered by `reports.rs`, `trainer.rs`, and `pipeline.rs` tests under the strict `== BASELINE_TEST_COUNT` freeze (`SC-002`), with dedicated direct unit tests deferred to post-refactoring follow-up per `Constitution §Governance`.
2. **Build-Time & Benchmark Non-Regression Protocol (`FR-004`, `FR-008`, `SC-001`, `SC-008`)**:
    - Measure 3 warm-cache iterations each (median wall-clock time via cross-platform Python `time.perf_counter()` on the same host machine) before and after refactoring after making a **minimal functional edit** inside `weighted_cross_entropy_loss` (in `src/training.rs` pre-refactor vs `src/training/loss.rs` post-refactor, reverted via `git checkout` between iterations so incremental HIR/MIR recompilation is genuinely exercised rather than skipped by comment fingerprinting):
        - Incremental `cargo check --all-targets`
        - Incremental `cargo build --release`
    - Pass criterion: refactored median time `<= 1.05 * baseline median time` (no >5% regression; clean-build gating explicitly excluded from `FR-004`).
    - Criterion benchmarks (`Constitution §IV`, `SC-008`): execute `cargo bench --bench training_benchmarks -- --save-baseline durian005_pre` before refactoring and `cargo bench --bench training_benchmarks -- --baseline durian005_pre` after refactoring to confirm clean compilation and zero statistically significant regression (zero benchmarks flagged `Performance has regressed`, or median delta `<= +5%` on idle-host confirmation).

### Rationale

- Every relocated test remains right next to the production code it validates (`US-3`), runs individually via `cargo test training::<submodule>::tests::`, and preserves 100% of assertions (`SC-002`).
- Median-of-3 warm incremental timing eliminates filesystem-cache noise and provides objective evidence for `SC-001`.

### Alternatives Considered

1. **Keeping a single `src/training/tests.rs` file (2,107 lines)**: Rejected by Spec Clarification #2 ("Co-locate each unit test group into its corresponding submodule") and `US-3`.
2. **Placing gradient-split tests in `optim.rs`**: Rejected because those two tests also depend on `weighted_cross_entropy_loss`; placing them in `trainer.rs` keeps both production and test imports strictly layered.
