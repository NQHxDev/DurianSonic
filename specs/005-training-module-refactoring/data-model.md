# Phase 1 Data Model & Module Architecture: Training Module Refactoring

**Feature**: `005-training-module-refactoring`
**Date**: 2026-12-17
**Input**: [spec.md](./spec.md), [research.md](./research.md)

## Overview

This refactoring transforms `src/training.rs` (5,963 lines: 3,856 production lines + 2,107 test lines) into a strictly layered, facade-encapsulated module tree `src/training/` inside the existing `durian-sonic` crate. Because this is a pure structural refactoring, all runtime domain structs (`TapSample`, `DataSplits`, `DurianBatch`, `TrainingOptions`, `ConfusionMatrix3x3`, `EvaluationReport`, `DualLevelEvaluation`, `EpochHistoryEntry`, `RecordingPredictionDetail`, `GradientDescent`, `LearningRateSchedule`, `EarlyStoppingAction`, `EarlyStopping`, `TrainingOutcome`) retain identical fields, derives, serialization formats, and semantics.

---

## Core Architectural Entities

### 1. Training Submodule (`src/training/*.rs`, `src/training/visualization/*.rs`)

Each submodule is a private Rust source file (`mod <name>;`) with a single responsibility, an explicit layer assignment, and a strict production size limit.

| Field / Attribute  | Constraint / Validation Rule                                                                                                                          |
| :----------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `path`             | Project-relative path under `src/training/` (`*.rs` or `visualization/*.rs`)                                                                          |
| `visibility`       | Strictly private (`mod`), never `pub mod` (`FR-002`, `SC-004`)                                                                                        |
| `layer`            | Integer in `0..=6` (7-layer strict DAG); production imports may only target strictly lower layers (`dst.layer < src.layer`)                           |
| `production_lines` | Total physical lines (including blank lines, inline comments, and doc comments) outside `#[cfg(test)]` blocks, strictly `<= 800` (`FR-001`, `SC-006`) |
| `internal_exports` | Cross-submodule helpers marked `pub(super)` only (minimum visibility)                                                                                 |
| `colocated_tests`  | Inline `#[cfg(test)] mod tests` containing relocated unit tests with 100% preserved assertions (`FR-007`)                                             |

#### Complete Module Inventory & Line Budget

| Submodule Path                        | Layer | Responsibility                                                                   | Est. Prod Lines |   Cap (`<= 800`)   | Co-located Tests |
| :------------------------------------ | :---: | :------------------------------------------------------------------------------- | --------------: | :----------------: | ---------------: |
| `src/training/types.rs`               |   0   | Pure training data structures & option structs                                   |            ~175 |        PASS        |                3 |
| `src/training/optim.rs`               |   0   | Optimizers, LR schedules, early stopping, gradient split                         |            ~220 |        PASS        |                6 |
| `src/training/loss.rs`                |   0   | Weighted label-smoothed cross-entropy loss                                       |            ~110 |        PASS        |                3 |
| `src/training/aggregation.rs`         |   0   | Recording-level Shannon entropy probability voting                               |            ~165 |        PASS        |                3 |
| `src/training/visualization/fonts.rs` |   0   | Pure data-only 5x7 ASCII bitmap font glyph table                                 |            ~160 |        PASS        |                0 |
| `src/training/metrics.rs`             |   1   | `ConfusionMatrix3x3` & classification metric formulas                            |            ~135 |        PASS        |                2 |
| `src/training/extraction.rs`          |   1   | Waveform/dataset DSP tap extraction & oversampling                               |            ~280 |        PASS        |                2 |
| `src/training/batch.rs`               |   1   | 1ch/3ch batch collation & train-only Z-score stats                               |            ~265 |        PASS        |                5 |
| `src/training/visualization/svg.rs`   |   1   | Vector SVG confusion matrix & metrics dashboard                                  |            ~265 |        PASS        |                0 |
| `src/training/visualization/png.rs`   |   1   | Raster PNG heatmap renderer & pure-Rust RGB PNG encoder                          |            ~505 |        PASS        |                0 |
| `src/training/visualization/mod.rs`   |   2   | Private visualization facade (`fonts`, `svg`, `png`)                             |             ~30 |        PASS        |              0\* |
| `src/training/evaluation.rs`          |   2   | Tap-level & recording-level inference evaluation                                 |            ~135 |        PASS        |              0\* |
| `src/training/reports.rs`             |   3   | CSV, JSON, Markdown export & SVG/PNG dispatch                                    |            ~530 |        PASS        |                1 |
| `src/training/trainer.rs`             |   4   | Core Two-Stage AdamW epoch loop, checkpointing, early stop                       |            ~565 |        PASS        |                5 |
| `src/training/pipeline.rs`            |   5   | End-to-end platform orchestration & transfer anti-leakage gate                   |            ~585 |        PASS        |                5 |
| `src/training/mod.rs`                 |   6   | Module docs, private `mod` decls, 27 explicit `pub use` re-exports               |             ~95 |        PASS        |                0 |
| **Total**                             |   —   | **16 files (11 domain submodules + 1 4-file visualization sub-area + 1 facade)** |      **~4,220** | **Max 585 <= 800** |      **35 / 35** |

_(Total production lines increase slightly from 3,856 to ~4,220 due to per-file module headers, explicit imports, and `mod.rs` architectural documentation. File count reconciliation (`FR-001`): 12 logical sub-components—11 domain submodules plus 1 isolated visualization sub-area—spanning 16 physical `.rs` files including `mod.rs` and the 4 files under `visualization/`.)_

_\* **Zero-Test Submodule Justification (`FR-007`, `SC-002`, `Constitution §II & §Governance`)**: `evaluation.rs` (owning public `evaluate_model`) and `visualization/{mod,fonts,svg,png}.rs` have `0` direct co-located unit tests because this structural refactoring strictly freezes `total_tests == BASELINE_TEST_COUNT` (35/35 relocated verbatim, 0 tests added). Both areas remain indirectly exercised by existing tests in `reports.rs` (`test_export_training_reports_generates_png_and_svg_images`), `trainer.rs`, and `pipeline.rs`. Adding direct unit tests for `evaluate_model` and `visualization/*` is explicitly documented and tracked as a post-refactoring follow-up per `Constitution §Governance`._

---

### 2. Public API Surface (`src/training/mod.rs`)

The facade entity exposes all 27 baseline public symbols via explicit `pub use` statements while keeping all 12 top-level submodules private.

| Category                 | Count  | Exported Symbols                                                                                                                                                            | Owning Submodule |
| :----------------------- | :----: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------- |
| Domain Types             |   9    | `TapSample`, `DataSplits`, `DurianBatch`, `TrainingOptions`, `EvaluationReport`, `DualLevelEvaluation`, `EpochHistoryEntry`, `RecordingPredictionDetail`, `TrainingOutcome` | `types.rs`       |
| Optimizers & Control     |   4    | `GradientDescent`, `LearningRateSchedule`, `EarlyStoppingAction`, `EarlyStopping`                                                                                           | `optim.rs`       |
| Metrics                  |   1    | `ConfusionMatrix3x3`                                                                                                                                                        | `metrics.rs`     |
| DSP Extraction           |   2    | `extract_tap_samples_from_waveform`, `extract_dataset_tap_samples`                                                                                                          | `extraction.rs`  |
| Batch & Normalization    |   3    | `collate_tap_batch`, `compute_channel_norm_stats`, `collate_tap_batch_3ch`                                                                                                  | `batch.rs`       |
| Loss                     |   1    | `weighted_cross_entropy_loss`                                                                                                                                               | `loss.rs`        |
| Aggregation              |   2    | `aggregate_recording_probas`, `aggregate_recording_probabilities`                                                                                                           | `aggregation.rs` |
| Evaluation               |   1    | `evaluate_model`                                                                                                                                                            | `evaluation.rs`  |
| Reports                  |   1    | `export_training_reports`                                                                                                                                                   | `reports.rs`     |
| Training Loop            |   1    | `train_model_on_splits`                                                                                                                                                     | `trainer.rs`     |
| Pipeline & Anti-Leakage  |   2    | `verify_cross_platform_anti_leakage`, `run_platform_training`                                                                                                               | `pipeline.rs`    |
| **Total Public Surface** | **27** | **100% Parity with `src/training.rs`**                                                                                                                                      | —                |

#### Internal Cross-Submodule Symbols (`pub(super)`)

| Symbol                         | Defined In               | Consumed By                           | Rationale                                                 |
| :----------------------------- | :----------------------- | :------------------------------------ | :-------------------------------------------------------- |
| `split_gradients_by_backbone`  | `optim.rs`               | `trainer.rs`                          | Stage 2 differential-LR gradient partitioning             |
| `compute_stage_learning_rates` | `optim.rs`               | `trainer.rs`                          | Two-Stage cosine warmup/decay LR calculation              |
| `evaluate_model_with_details`  | `evaluation.rs`          | `trainer.rs`                          | Final test evaluation returning per-recording predictions |
| `glyph_5x7`                    | `visualization/fonts.rs` | `visualization/png.rs`                | Data-only 5x7 ASCII bitmap glyph lookup                   |
| `render_confusion_matrix_svg`  | `visualization/svg.rs`   | `visualization/mod.rs` → `reports.rs` | Vector SVG dashboard generation                           |
| `render_confusion_matrix_png`  | `visualization/png.rs`   | `visualization/mod.rs` → `reports.rs` | Raster PNG heatmap generation                             |
| `encode_rgb_png`               | `visualization/png.rs`   | Private (`fn`) inside `png.rs`        | Zero-dependency PNG byte encoder                          |

---

### 3. Acyclic Dependency Graph

Verified directly against all symbol cross-references in `src/training.rs` (zero cycles; every arrow points strictly downward in layer order):

```mermaid
flowchart TD
    MOD["Layer 6: mod.rs (Public Facade)"]
    PIPE["Layer 5: pipeline.rs"]
    TRAIN["Layer 4: trainer.rs"]
    REP["Layer 3: reports.rs"]
    EVAL["Layer 2: evaluation.rs"]
    VIZ["Layer 2: visualization/mod.rs"]
    MET["Layer 1: metrics.rs"]
    EXT["Layer 1: extraction.rs"]
    BAT["Layer 1: batch.rs"]
    SVG["Layer 1: visualization/svg.rs"]
    PNG["Layer 1: visualization/png.rs"]
    TYP["Layer 0: types.rs"]
    OPT["Layer 0: optim.rs"]
    LOS["Layer 0: loss.rs"]
    AGG["Layer 0: aggregation.rs"]
    FNT["Layer 0: visualization/fonts.rs"]

    MOD --> PIPE
    MOD --> TRAIN
    MOD --> EVAL
    MOD --> REP
    MOD --> VIZ
    MOD --> MET
    MOD --> EXT
    MOD --> BAT
    MOD --> TYP
    MOD --> OPT
    MOD --> LOS
    MOD --> AGG

    PIPE --> TRAIN
    PIPE --> EXT
    PIPE --> BAT
    PIPE --> REP
    PIPE --> TYP

    TRAIN --> EVAL
    TRAIN --> REP
    TRAIN --> BAT
    TRAIN --> LOS
    TRAIN --> OPT
    TRAIN --> TYP

    EVAL --> BAT
    EVAL --> MET
    EVAL --> AGG
    EVAL --> TYP

    REP --> VIZ
    REP --> TYP

    VIZ --> SVG
    VIZ --> PNG
    VIZ --> FNT

    MET --> TYP
    EXT --> TYP
    BAT --> TYP
    SVG --> TYP
    PNG --> TYP
    PNG --> FNT
```

#### Layering Invariant

For every **production** import edge `(source_module -> target_module)` inside `src/training/` (outside `#[cfg(test)]` blocks):

- `layer(source_module) > layer(target_module)` MUST hold across all 7 layers (`0..=6`; strict partial order guarantees 0 cycles — note that `reports.rs` at Layer 3 strictly dominates `visualization/mod.rs` at Layer 2).
- No submodule may import from `mod.rs` via `use super::*;` (all sibling imports must be explicit, e.g., `use super::types::TapSample;`).
- **Visualization Import Boundary (`FR-009`)**: `visualization/` submodules are strictly restricted to importing from `super::super::types` (for `EvaluationReport`, `TrainingOutcome`) and internal `visualization/` siblings (`super::fonts` inside `png.rs`, plus `mod` ownership declarations inside `visualization/mod.rs`). Importing from `evaluation`, `reports`, `trainer`, `pipeline`, `optim`, `loss`, `batch`, `extraction`, `metrics`, or `aggregation` is prohibited.
- **Test Import Scope (`FR-005`)**: `#[cfg(test)]` blocks are excluded from the strict upward-layering check in `GATE-ACYCLIC` so unit tests can ergonomically build fixtures, while test-only imports MUST remain free of circular dependencies (and already follow downward layering in all relocated tests, including `trainer.rs`).

---

### 4. Relocated Unit Test Mapping (35 / 35 Tests Preserved)

Every `#[test]` from `src/training.rs` (lines 3857–5963) moves to its target submodule with 100% preserved logic and assertions (import path updates only):

| Target Submodule | Relocated `#[test]` Functions                                                                                                                                                                                                                                                                            | Count  |
| :--------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----: |
| `types.rs`       | `test_tap_sample_construction_and_field_invariants`, `test_tap_sample_clone_and_equality`, `test_durian_batch_tensor_construction`                                                                                                                                                                       |   3    |
| `optim.rs`       | `test_gradient_descent_basic`, `test_constant_schedule`, `test_exponential_decay`, `test_step_decay`, `test_two_stage_config_fields_exist`, `test_compute_stage_learning_rates_schedule`                                                                                                                 |   6    |
| `extraction.rs`  | `test_extract_tap_samples_train_vs_eval_mode`, `test_extract_tap_samples_zero_onset_fallback`                                                                                                                                                                                                            |   2    |
| `batch.rs`       | `test_collate_tap_batch_dynamic_shapes`, `test_compute_channel_norm_stats_train_only_computation`, `test_compute_channel_norm_stats_std_floor_protection`, `test_collate_tap_batch_3ch_shape`, `test_collate_tap_batch_3ch_preserves_compact_tap_sample`                                                 |   5    |
| `loss.rs`        | `test_weighted_cross_entropy_loss_formula_and_class_weight_ratio`, `test_weighted_cross_entropy_extreme_logits_stability`, `test_weighted_cross_entropy_loss_adamw_gradient_convergence`                                                                                                                 |   3    |
| `metrics.rs`     | `test_confusion_matrix_3x3_basic_operations`, `test_confusion_matrix_zero_denominator_guards`                                                                                                                                                                                                            |   2    |
| `aggregation.rs` | `test_recording_level_aggregation_entropy_weighting`, `test_recording_level_aggregation_fallback_uniform`, `test_recording_level_aggregation_single_tap`                                                                                                                                                 |   3    |
| `reports.rs`     | `test_export_training_reports_generates_png_and_svg_images`                                                                                                                                                                                                                                              |   1    |
| `trainer.rs`     | `test_train_model_on_splits_end_to_end_checkpoint_restore`, `test_durian_mobilenetv4_freeze_unfreeze_and_gradient_split`, `test_stage2_differential_lr_scales_backbone_step_size`, `test_train_model_on_splits_two_stage_and_trailing_b1_skip`, `test_train_model_on_splits_random_init_runs_end_to_end` |   5    |
| `pipeline.rs`    | `test_run_platform_training_end_to_end_synthetic_dataset`, `test_verify_cross_platform_anti_leakage_pass`, `test_verify_cross_platform_anti_leakage_fail_val_overlap`, `test_verify_cross_platform_anti_leakage_fail_test_overlap`, `test_verify_cross_platform_anti_leakage_fail_multiple_overlaps`     |   5    |
| **Total**        | **Exact parity with pre-refactoring `src/training.rs`**                                                                                                                                                                                                                                                  | **35** |

---

### 5. Validation Baseline Entity

Captured prior to deleting `src/training.rs` and compared after completing `src/training/` refactoring:

| Field                        | Type / Format                                                                                                                                               | Comparison Rule                                                                                                                                     |
| :--------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `baseline_test_count`        | Integer (from `cargo test --all`)                                                                                                                           | `refactored == baseline` (`0` failures, `0` tests added/removed) (`SC-002`)                                                                         |
| `baseline_check_median_ms`   | Float (median of 3 warm incremental `cargo check --all-targets` after a minimal functional edit)                                                            | `refactored <= baseline * 1.05` (`SC-001`)                                                                                                          |
| `baseline_release_median_ms` | Float (median of 3 warm incremental `cargo build --release` after a minimal functional edit)                                                                | `refactored <= baseline * 1.05` (`SC-001`)                                                                                                          |
| `baseline_bench_results`     | Criterion benchmark baseline `durian005_pre` from `cargo bench --bench training_benchmarks`                                                                 | Clean build & execution; zero benchmarks flagged `Performance has regressed` (or median delta `<= +5%` on idle host) (`SC-008`, `Constitution §IV`) |
| `baseline_checkpoint_sha256` | 64-char hex SHA-256 of 1-epoch CPU deterministic `best_model.mpk` (from canonical `--out-dir /tmp/durian_005_run`)                                          | Exact byte-for-byte string equality (`SC-003`)                                                                                                      |
| `baseline_metrics_json`      | Parsed JSON snapshot of `metrics.json` excluding volatile `"artifact_path"`                                                                                 | Deep structural equality (`0` diff) (`SC-003`)                                                                                                      |
| `baseline_report_sha256s`    | Map of 64-char hex SHA-256 hashes for all 6 non-JSON report files (`.csv` ×3, `.md`, `.svg`, `.png`) generated in canonical `--out-dir /tmp/durian_005_run` | Exact byte-for-byte hash equality for every file (`SC-003`)                                                                                         |

---

## State Transitions (Refactoring Lifecycle)

```mermaid
stateDiagram-v2
    [*] --> BaselineCaptured: Capture test count, build timings, 1-epoch CPU baseline
    BaselineCaptured --> AuditRed: Add scripts/verify_training_modules.py (fails on monolith)
    AuditRed --> LeafModulesExtracted: Extract Layer 0-1 modules + tests
    LeafModulesExtracted --> ServiceModulesExtracted: Extract Layer 2-3 visualization/evaluation/reports + tests
    ServiceModulesExtracted --> OrchestrationExtracted: Extract Layer 4-5 trainer/pipeline + Layer 6 facade mod.rs
    OrchestrationExtracted --> MonolithRemoved: Delete src/training.rs (Rust resolves src/training/mod.rs)
    MonolithRemoved --> AuditGreen: verify_training_modules.py + cargo test + clippy + fmt + bench pass
    AuditGreen --> ParityVerified: Bit-identical CPU SHA256/metrics.json + build non-regression pass
    ParityVerified --> [*]
```
