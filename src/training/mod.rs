//! Training Module: Stratified Split-Based Two-Stage AdamW Training Pipeline
//!
//! This module provides end-to-end training capabilities for the DurianSonic acoustic
//! ripeness classifier, from DSP tap extraction through model training to report generation.
//! It is decomposed into 16 focused, single-responsibility submodules (across 17 files
//! including `mod.rs`) organized in a strict 7-layer acyclic dependency graph to enable safe
//! modification, rapid navigation, and isolated unit testing.
//!
//! # Submodule Responsibility Catalog
//!
//! This section maps every training capability to its owning submodule, enabling engineers
//! to locate any functionality in under 10 seconds.
//!
//! ## Layer 0: Foundational (Zero Intra-Training Dependencies)
//!
//! - **types**: Core domain data structures (`TapSample`, `DataSplits`, `DurianBatch`,
//!   `TrainingOptions`, `EvaluationReport`, `DualLevelEvaluation`, `EpochHistoryEntry`,
//!   `RecordingPredictionDetail`, `TrainingOutcome`, `RunOutputMode`, `ResolvedRunDir`,
//!   `RunInvocationContext`, `LatestRunMetricsSummary`, `LatestRunReference`, `ResolvedWarmStart`)
//! - **optim**: Gradient descent optimizers, learning rate schedules, early stopping,
//!   and Stage 2 differential-LR helpers (`GradientDescent`, `LearningRateSchedule`,
//!   `EarlyStoppingAction`, `EarlyStopping`, plus internal `split_gradients_by_backbone`
//!   and `compute_stage_learning_rates`)
//! - **loss**: Weighted label-smoothed cross-entropy loss function
//! - **aggregation**: Recording-level Shannon-entropy probability voting
//! - **visualization::fonts**: Pure data-only 5×7 ASCII bitmap glyph table for PNG rendering
//!
//! ## Layer 1: Primitive Operations (Depend Only on Layer 0)
//!
//! - **run_dir**: Timestamped run directory lifecycle, config/context snapshot persistence,
//!   atomic latest_run.json tracking, and 3-mode warm-start checkpoint resolution
//! - **metrics**: Classification metrics and confusion matrix (`ConfusionMatrix3x3`)
//! - **extraction**: Waveform DSP tap extraction and minority-class oversampling
//! - **batch**: 1-channel and 3-channel batch collation, on-device temporal delta computation
//!   (`compute_delta_on_device`), and unified single-transfer on-device batch preparation
//!   (`OnDeviceBatchPreparer`) with train-only Z-score normalization
//! - **visualization::svg**: Vector SVG confusion matrix dashboard renderer
//! - **visualization::png**: Raster PNG heatmap renderer with pure-Rust encoding
//!
//! ## Layer 2: Evaluation & Visualization Facade
//!
//! - **evaluation**: Tap-level and recording-level model inference evaluation
//! - **visualization**: Private facade re-exporting SVG and PNG renderers to parent module
//!
//! ## Layer 3: Reporting
//!
//! - **reports**: CSV, JSON, Markdown export and visualization dispatch
//!
//! ## Layer 4: Core Training Loop
//!
//! - **trainer**: Two-Stage AdamW epoch loop, checkpointing, and early stopping
//!
//! ## Layer 5: Platform Orchestration
//!
//! - **pipeline**: End-to-end training orchestration and cross-platform warm-start
//!   anti-leakage validation
//!
//! # Public Facade Boundary & Internal Visibility Rules
//!
//! This module strictly encapsulates its internal file layout to prevent external callers
//! from coupling to implementation details:
//!
//! - **All submodules are declared private** (`mod <name>;`, never `pub mod`)
//! - **40 public symbols are re-exported explicitly** via individual `pub use` statements
//!   (zero glob re-exports like `pub use submodule::*;`)
//! - **Internal cross-submodule helpers use `pub(super)` visibility** (never `pub(crate)`)
//!   and are never re-exported publicly:
//!   - `optim::split_gradients_by_backbone`
//!   - `optim::compute_stage_learning_rates`
//!   - `batch::OnDeviceBatchPreparer::for_eval`
//!   - `evaluation::evaluate_model_with_preparer`
//!   - `evaluation::evaluate_model_with_details`
//!   - `visualization::fonts::glyph_5x7`
//!   - `visualization::svg::render_confusion_matrix_svg`
//!   - `visualization::render_confusion_matrix_png` (re-exported as `pub(super)` from `visualization::png`)
//!   - `run_dir::platform_slug`
//!   - `run_dir::format_run_timestamp`
//!   - `run_dir::format_local_rfc3339`
//!   - `run_dir::normalize_path_slashes`
//!   - `run_dir::write_file_atomic`
//!   - `run_dir::create_timestamped_run_dir_at`
//!   - `run_dir::write_run_initialization_artifacts`
//!   - `run_dir::write_latest_run_reference`
//!   - `trainer::SplitTrainingParams`
//!   - `trainer::train_model_on_splits_internal`
//!
//! External callers (including `src/main.rs`, `benches/`, and `tests/`) access training
//! functionality exclusively through the public facade `durian_sonic::training::*`. Attempting
//! to import internal paths like `durian_sonic::training::batch::collate_tap_batch` will
//! fail to compile.
//!
//! # Strict 7-Layer Acyclic Dependency Hierarchy
//!
//! All production imports (outside `#[cfg(test)]` blocks) obey a strict directed acyclic
//! graph (DAG) where every import edge flows downward in layer order:
//!
//! ```text
//! Layer 6: mod (this file)
//!   ↓
//! Layer 5: pipeline
//!   ↓
//! Layer 4: trainer
//!   ↓
//! Layer 3: reports
//!   ↓
//! Layer 2: evaluation, visualization (facade)
//!   ↓
//! Layer 1: run_dir, metrics, extraction, batch, visualization::{svg, png}
//!   ↓
//! Layer 0: types, optim, loss, aggregation, visualization::fonts
//! ```
//!
//! **Layering Invariant**: For every production import edge `(source → target)`, the condition
//! `layer(source) > layer(target)` MUST hold strictly. This guarantees zero circular dependencies.
//!
//! **Visualization Import Boundary**: Submodules under `visualization/` are restricted to
//! importing only from `super::super::types` (for domain types like `EvaluationReport` and
//! `TrainingOutcome`) and internal `visualization/*` siblings (e.g., `super::fonts` inside
//! `png.rs`). They may NOT import from `evaluation`, `reports`, `trainer`, `pipeline`, `optim`,
//! `loss`, `batch`, `extraction`, `metrics`, or `aggregation`.
//!
//! **Test Import Scope**: Imports inside `#[cfg(test)]` blocks are excluded from the strict
//! upward-layer check, allowing tests to ergonomically build fixtures, while remaining
//! cycle-free.
//!
//! **Sibling Imports**: Production code uses explicit sibling imports (`use super::types::TapSample;`),
//! never wildcard imports (`use super::*;`), so every dependency is self-documenting.
//!
//! **Static Verification**: The script `scripts/verify_training_modules.py` enforces this
//! hierarchy in CI and local pre-merge checks, failing on any cycle or upward production edge.
//!
//! # Placement Guidelines for Future Extensions
//!
//! When adding new training capabilities:
//!
//! ## For New Pure-Logic Helpers (e.g., gradient clipping, weight decay variants)
//!
//! - If the helper is a **pure function with zero side effects** and **depends only on Layer 0
//!   types**, place it in the appropriate Layer 0 submodule (`optim.rs`, `loss.rs`, etc.)
//! - If it **depends on Layer 1 primitives** (e.g., needs batch collation), place it in a new
//!   Layer 1 submodule or extend an existing one
//! - **Mark visibility `pub(super)` if used by higher layers**, `pub` if part of the public API
//!
//! ## For New Visualization Formats (e.g., HTML reports, interactive plots)
//!
//! - Add new submodules under `visualization/` at Layer 1 (e.g., `visualization/html.rs`)
//! - Import only from `super::super::types` and other `visualization/*` siblings
//! - Re-export via `visualization/mod.rs` with `pub(super)` visibility
//! - Dispatch from `reports.rs` at Layer 3
//!
//! ## For Cross-Cutting Shared Helpers (e.g., tensor shape validation, logging utilities)
//!
//! If a helper genuinely spans multiple layers and does not fit cleanly into the fixed
//! submodule inventory:
//!
//! - **Prefer co-location**: Place it in the lowest layer that uses it
//! - **If truly shared**: Create a dedicated private `helpers.rs` at Layer 0 or Layer 1
//! - **Document the exception**: Update this catalog and the architectural verification script
//!
//! ## For New Orchestration Patterns (e.g., distributed training, hyperparameter search)
//!
//! - Place high-level orchestration in Layer 5 (`pipeline.rs` or a new sibling like `distributed.rs`)
//! - Delegate execution to Layer 4 (`trainer.rs`) or lower
//! - Never call upward from lower layers to orchestration layers
//!
//! ## File Size Limit
//!
//! Every `.rs` file under `src/training/` MUST contain **≤ 800 physical production lines**
//! (including blank lines, inline comments, and doc comments outside `#[cfg(test)]` blocks).
//! When a submodule approaches this limit:
//!
//! - **Split by responsibility** into multiple Layer N submodules
//! - **Extract nested visualization areas** (like `visualization/`) if cohesive
//! - **Never split arbitrarily** (e.g., "part1.rs", "part2.rs")
//!
//! The architectural audit script (`scripts/verify_training_modules.py`) enforces this limit
//! in CI.

// Layer 0-1 leaf and primitive submodules
mod aggregation;
mod batch;
mod extraction;
mod loss;
mod metrics;
mod optim;
mod run_dir;
mod types;

// Layer 2-5 service and orchestration submodules
mod evaluation;
mod pipeline;
mod reports;
mod trainer;

// Nested visualization sub-area (Layers 0-2)
mod visualization;

// Public API: Domain Types (15 items)
pub use types::{
    DataSplits, DualLevelEvaluation, DurianBatch, EpochHistoryEntry, EvaluationReport,
    LatestRunMetricsSummary, LatestRunReference, RecordingPredictionDetail, ResolvedRunDir,
    ResolvedWarmStart, RunInvocationContext, RunOutputMode, TapSample, TrainingOptions,
    TrainingOutcome,
};

// Public API: Optimizers & Control (4 items)
pub use optim::{EarlyStopping, EarlyStoppingAction, GradientDescent, LearningRateSchedule};

// Public API: Metrics (1 item)
pub use metrics::ConfusionMatrix3x3;

// Public API: DSP Extraction (2 items)
pub use extraction::{extract_dataset_tap_samples, extract_tap_samples_from_waveform};

// Public API: Batch & Normalization (5 items)
pub use batch::{
    collate_tap_batch, collate_tap_batch_3ch, compute_channel_norm_stats, compute_delta_on_device,
    OnDeviceBatchPreparer,
};

// Public API: Loss (1 item)
pub use loss::weighted_cross_entropy_loss;

// Public API: Aggregation (2 items)
pub use aggregation::{aggregate_recording_probabilities, aggregate_recording_probas};

// Public API: Evaluation (1 item)
pub use evaluation::evaluate_model;

// Public API: Reports (1 item)
pub use reports::export_training_reports;

// Public API: Training Loop (1 item)
pub use trainer::train_model_on_splits;

// Public API: Run Directory Lifecycle (5 items)
pub use run_dir::{
    default_platform_artifact_root, prepare_training_run_dir, prepare_training_run_dir_under,
    read_latest_run_reference, resolve_warm_start_checkpoint,
};

// Public API: Pipeline & Anti-Leakage (2 items)
pub use pipeline::{run_platform_training, verify_cross_platform_anti_leakage};
