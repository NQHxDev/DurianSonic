# Interface Contracts: Training Module Public API & Architectural Audit

**Feature**: `005-training-module-refactoring`
**Date**: 2026-12-17
**Input**: [spec.md](../spec.md), [data-model.md](../data-model.md)

## 1. Rust Public Facade Contract (`durian_sonic::training`)

External consumers (`src/main.rs`, `benches/training_benchmarks.rs`, `tests/`, rustdoc doctests, and downstream Phase 4 crates) MUST observe zero breaking changes. Every public item previously defined in `src/training.rs` MUST remain importable at `durian_sonic::training::<Item>` with an identical type definition, generics, lifetime parameters, trait derives, method signatures, and return types.

### 1.1 Encapsulation Contract

- `src/lib.rs` MUST remain unchanged (`pub mod training;`).
- `src/training/mod.rs` MUST declare all child modules privately (`mod <name>;`) — **zero `pub mod`** declarations.
- Importing any internal submodule path externally (e.g., `use durian_sonic::training::batch::collate_tap_batch;`) MUST NOT compile, preserving refactorability of internal module boundaries (`FR-002`, `SC-004`).

### 1.2 Mandatory Public Re-Export Checklist (Exact 27-Item Set Equality)

`src/training/mod.rs` MUST explicitly re-export **exactly** the 27 baseline public items via `pub use` — **zero missing items AND zero unintended extra `pub` exports** (exact set equality verified by `GATE-FACADE`):

```rust
// Types (src/training/types.rs)
pub use types::{
    DataSplits, DualLevelEvaluation, DurianBatch, EpochHistoryEntry, EvaluationReport,
    RecordingPredictionDetail, TapSample, TrainingOptions, TrainingOutcome,
};

// Optimizers, LR Schedules & Early Stopping (src/training/optim.rs)
pub use optim::{EarlyStopping, EarlyStoppingAction, GradientDescent, LearningRateSchedule};

// Loss (src/training/loss.rs)
pub use loss::weighted_cross_entropy_loss;

// Recording Aggregation (src/training/aggregation.rs)
pub use aggregation::{aggregate_recording_probas, aggregate_recording_probabilities};

// Confusion Matrix & Metrics (src/training/metrics.rs)
pub use metrics::ConfusionMatrix3x3;

// DSP Tap Extraction (src/training/extraction.rs)
pub use extraction::{extract_dataset_tap_samples, extract_tap_samples_from_waveform};

// Batch Collation & Channel Normalization (src/training/batch.rs)
pub use batch::{collate_tap_batch, collate_tap_batch_3ch, compute_channel_norm_stats};

// Model Evaluation (src/training/evaluation.rs)
pub use evaluation::evaluate_model;

// Report Export (src/training/reports.rs)
pub use reports::export_training_reports;

// Core Training Loop (src/training/trainer.rs)
pub use trainer::train_model_on_splits;

// Platform Pipeline & Cross-Platform Anti-Leakage (src/training/pipeline.rs)
pub use pipeline::{run_platform_training, verify_cross_platform_anti_leakage};
```

### 1.3 Frozen Public Types, Internals & Function Signatures

1. **Frozen Public Type Internals (12 Structs + 2 Enums)**: Every public struct and enum listed in Section 1.2 (`TapSample`, `DataSplits<'a>`, `DurianBatch`, `TrainingOptions`, `EvaluationReport`, `DualLevelEvaluation`, `EpochHistoryEntry`, `RecordingPredictionDetail`, `TrainingOutcome`, `GradientDescent`, `LearningRateSchedule`, `EarlyStoppingAction`, `EarlyStopping`, `ConfusionMatrix3x3`) MUST preserve verbatim:
    - All struct field names, field types, and field visibilities (`pub` vs private).
    - All enum variant names, payload types, and discriminants.
    - All generic parameters, trait bounds, and `#[derive(...)]` implementations (including `Clone`, `Debug`, `PartialEq`, `Serialize`, `Deserialize`, `Default`, etc.).
    - All inherent `impl` methods and trait `impl` blocks (signatures, receivers, generics, and return types).
2. **Frozen Public Function Signatures (13 Functions)**: All 13 public functions MUST keep exact parameter types, generic bounds, and return types:

| Function                             | Exact Signature                                                                                                                                                                                                                           |
| :----------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `extract_tap_samples_from_waveform`  | `pub fn extract_tap_samples_from_waveform(samples: &[f32], fruit_id: u32, sample_num: u32, label: RipenessLabel, dsp_config: &crate::config::DspConfig, mel_basis: &ndarray::Array2<f32>, is_train: bool) -> Vec<TapSample>`              |
| `extract_dataset_tap_samples`        | `pub fn extract_dataset_tap_samples(records: &[AudioMetadataRecord], audio_dir: &Path, dsp_config: &crate::config::DspConfig, is_train: bool) -> Result<Vec<TapSample>>`                                                                  |
| `collate_tap_batch`                  | `pub fn collate_tap_batch(samples: &[TapSample], device: &Device) -> DurianBatch`                                                                                                                                                         |
| `compute_channel_norm_stats`         | `pub fn compute_channel_norm_stats(train_samples: &[TapSample]) -> ChannelNormStats`                                                                                                                                                      |
| `collate_tap_batch_3ch`              | `pub fn collate_tap_batch_3ch(samples: &[TapSample], norm_stats: &ChannelNormStats, device: &Device) -> DurianBatch`                                                                                                                      |
| `weighted_cross_entropy_loss`        | `pub fn weighted_cross_entropy_loss(logits: Tensor<2>, targets: &[usize], class_weights: &[f32; 3], label_smoothing: f32, device: &Device) -> Tensor<1>`                                                                                  |
| `aggregate_recording_probas`         | `pub fn aggregate_recording_probas(tap_probas: &[Vec<f32>]) -> Vec<f32>`                                                                                                                                                                  |
| `aggregate_recording_probabilities`  | `pub fn aggregate_recording_probabilities(tap_probs: &[[f32; 3]]) -> [f32; 3]`                                                                                                                                                            |
| `evaluate_model`                     | `pub fn evaluate_model(model: &DurianMobileNetV4, samples: &[TapSample], norm_stats: &ChannelNormStats, batch_size: usize, device: &Device) -> DualLevelEvaluation`                                                                       |
| `export_training_reports`            | `pub fn export_training_reports(outcome: &TrainingOutcome, config: &crate::config::Config, split_tap_counts: (usize, usize, usize), report_dir: &Path) -> Result<Vec<PathBuf>>`                                                           |
| `train_model_on_splits`              | `pub fn train_model_on_splits(model: DurianMobileNetV4, splits: &DataSplits, norm_stats: &ChannelNormStats, class_weights: &[f32; 3], config: &crate::config::Config, checkpoint_dir: &Path, device: &Device) -> Result<TrainingOutcome>` |
| `verify_cross_platform_anti_leakage` | `pub fn verify_cross_platform_anti_leakage(source_meta: &crate::model::ModelBundleMetadata, target_val_fruit_ids: &[u32], target_test_fruit_ids: &[u32]) -> Result<()>`                                                                   |
| `run_platform_training`              | `pub fn run_platform_training(config: &crate::config::Config, platform: PlatformTarget, output_path: &Path, device: &Device, options: &TrainingOptions) -> Result<TrainingOutcome>`                                                       |

### 1.4 Unmodified External Consumers Contract

The following files MUST have **zero git diff** after refactoring (`FR-007`, `FR-008`, `SC-002`, `SC-004`, `SC-008`):

- `src/lib.rs`
- `src/main.rs`
- `benches/training_benchmarks.rs`
- `tests/integration_test.rs`
- `Cargo.toml` and `Cargo.lock` (zero added or upgraded dependencies)

### 1.5 Public Rustdoc, Doctests & Intra-Doc Links Contract (`FR-002`, `Constitution §V`)

- Every existing `///` and `//!` public rustdoc comment from `src/training.rs` MUST be relocated verbatim with its owning type, enum, or function.
- All runnable rustdoc examples (doctests) MUST continue to pass via `cargo test --doc` with zero edits to external import paths (`durian_sonic::training::...`).
- Building documentation with `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` MUST exit `0` with zero broken intra-doc links or missing-link warnings.
- `src/training/mod.rs` MUST include an overview `//!` module header containing four mandatory sections (`FR-010`):
    1. **Submodule Responsibility Catalog** (all 11 domain submodules + `visualization/` sub-area).
    2. **Public Facade Boundary & Internal Visibility Rules** (private `mod` declarations, exact 27 `pub use` exports, `pub(super)` internal-only policy).
    3. **Strict 7-Layer Acyclic Dependency Hierarchy** (`Layers 0..=6` table/diagram).
    4. **Placement Guidelines** for future cross-cutting shared helpers and visualization additions.

---

## 2. Internal Module Boundary Contract (`pub(super)`)

Internal cross-submodule helpers MUST remain strictly inside the `src/training/` boundary using the narrowest required visibility (`pub(super)` — never `pub` and never widened to `pub(crate)`), consistent with `spec.md §FR-002`:

| Submodule                             | Internal Function              | Visibility     | Allowed Callers                         |
| :------------------------------------ | :----------------------------- | :------------- | :-------------------------------------- |
| `src/training/optim.rs`               | `split_gradients_by_backbone`  | `pub(super)`   | `trainer.rs` (prod + tests)             |
| `src/training/optim.rs`               | `compute_stage_learning_rates` | `pub(super)`   | `trainer.rs` (prod), `optim.rs` (tests) |
| `src/training/evaluation.rs`          | `evaluate_model_with_details`  | `pub(super)`   | `trainer.rs` (prod)                     |
| `src/training/visualization/fonts.rs` | `glyph_5x7`                    | `pub(super)`   | `visualization/png.rs`                  |
| `src/training/visualization/svg.rs`   | `render_confusion_matrix_svg`  | `pub(super)`   | `visualization/mod.rs` → `reports.rs`   |
| `src/training/visualization/png.rs`   | `render_confusion_matrix_png`  | `pub(super)`   | `visualization/mod.rs` → `reports.rs`   |
| `src/training/visualization/png.rs`   | `encode_rgb_png`               | private (`fn`) | `visualization/png.rs` only             |

---

## 3. Static Architectural Audit CLI Contract (`scripts/verify_training_modules.py`)

To verify `FR-001`, `FR-002`, `FR-005`, `FR-010`, `SC-004`, `SC-006`, and `SC-007` deterministically without external Cargo dependencies, `scripts/verify_training_modules.py` exposes the following CLI contract:

### Command Interface

```bash
python3 scripts/verify_training_modules.py [--root <repo_root>] [--max-lines 800] [--json]
```

### Exit Codes

| Exit Code | Meaning                                                                                                                                                                                                                                                                                                                                               |
| :-------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|    `0`    | All architectural gates PASS (modular directory exists, monolith removed, all files `<= 800` physical prod lines, 0 `pub mod`, exact 27/27 `pub use` set equality, 4 required `mod.rs` doc sections, 0 dependency cycles, 0 upward layer violations, 0 visualization boundary violations, 0 wildcard sibling imports, 0 emojis/decorative separators) |
|    `1`    | One or more architectural gates FAILED (prints exact violating file path, rule ID, measured vs. expected value, and remediation action to stderr/stdout; fails closed)                                                                                                                                                                                |

### Checked Invariants

1. **GATE-LAYOUT**: `src/training/mod.rs` exists AND `src/training.rs` does not exist.
2. **GATE-SIZE (`FR-001`, `SC-006`)**: Every `.rs` file under `src/training/` has production line count `<= max_lines` (default `800`).
    - **Exact Line-Counting Rule**: Count **all physical lines** (including blank lines, `//!`/`///` doc comments, and `//` inline comments) outside `#[cfg(test)]` blocks. The parser tracks brace depth starting at any `#[cfg(test)]` attribute (whether a trailing `mod tests { ... }` block or any mid-file `#[cfg(test)]` item/module block) and excludes every line inside those test spans from the production line count.
3. **GATE-FACADE (`FR-002`, `FR-010`, `SC-004`)**:
    - `src/training/mod.rs` has `0` `pub mod` declarations and `0` glob `pub use ...::*;` exports.
    - The set of public symbols exported from `src/training/mod.rs` (`pub use`, `pub fn`, `pub struct`, `pub enum`, `pub type`, `pub const`) achieves **exact set equality** with the 27 baseline symbols listed in Section 1.2 (neither missing symbols nor unintended extra public exports).
    - No internal helper in `src/training/**/*.rs` widens visibility to `pub(crate)` or leaks `visualization/` internals outside `src/training/`.
    - `src/training/mod.rs` header `//!` rustdoc contains all 4 mandatory architectural documentation sections (`FR-010`).
4. **GATE-ACYCLIC (`FR-005`, `FR-009`, `SC-007`)**:
    - **Scope**: Audits all **production** code (lines outside `#[cfg(test)]` blocks). Co-located `#[cfg(test)]` blocks are excluded from strict upward-layer checks so tests can construct fixtures cleanly, while test-only dependency graphs are still checked to be cycle-free.
    - **Parser Edge-Case Rules**:
        - Strips line/block comments and string/raw-string literals before dependency extraction to prevent false positives.
        - Collects complete semicolon-terminated `use ...;` statements across multiple lines and recursively expands nested grouped import trees (e.g., `use super::{types::{TapSample, DataSplits}, batch::collate_tap_batch};`).
        - Resolves relative `super::` and `super::super::` paths according to each file's directory depth (e.g., `visualization/svg.rs` resolving `super::super::types::EvaluationReport` → `types`, `visualization/png.rs` resolving `super::fonts::glyph_5x7` → `visualization/fonts`).
        - Scans inline fully-qualified module references outside `use` statements (`super::<mod>::<sym>`, `super::super::<mod>::<sym>`, `crate::training::<mod>::<sym>`).
        - Distinguishes module ownership declarations (`mod <child>;` inside `mod.rs` / `visualization/mod.rs`) from symbol import edges (`use` / inline paths) so ownership declarations are validated only on parent facade files and mapped cleanly in the DAG.
    - **Invariants**: Directed production dependency graph has `0` cycles (verified via Kahn's topological sort), `0` upward or same-layer violations (`layer(source) > layer(target)` against the 7-layer `0..=6` table in [data-model.md](../data-model.md)), and enforces the `FR-009` visualization import boundary (files under `visualization/` may only import `types` and internal `visualization/*` siblings).
5. **GATE-HYGIENE (`Constitution §I & §V`)**: Zero `use super::*;` in production code, zero decorative separators (`// ====`, `// ----`), and zero emoji characters across `src/training/**/*.rs`.

### Ongoing CI Governance (`FR-005`, `SC-007`)

- `python3 scripts/verify_training_modules.py` is NOT a one-time script: it MUST be wired permanently into both `.github/workflows/ci.yml` (adding `'scripts/**'` path triggers and a `training-arch-audit` job required by `build.needs`, alongside existing `check`, `test`, `coverage`, `fmt`, and `clippy` jobs) and local `Makefile` (`arch-audit` phony target included in `ci:` alongside `fmt-check`, `clippy`, `test`, and `bench`), paired with pre-merge `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc` verification (`Constitution §V`) so future PRs cannot regress module sizes, facade encapsulation, or layering rules.

---

## 4. Bit-Identical Validation Contract (`FR-003`, `SC-003`)

### 4.1 Deterministic Validation Scope & Standalone Temporary Driver

- **Scope**: Targets `train_model_on_splits` (which internally calls `export_training_reports(..., checkpoint_dir)` to emit all 7 report files alongside `best_model.mpk`) on CPU (`Device::flex().autodiff()`) with fixed seed `42`, `epochs = 1`, `dropout = 0.0`, deterministic synthetic `DataSplits` (`is_train = false`, excluding unseeded `rand::rng()` calls in untouched `src/augment.rs`), and a frozen initial model checkpoint (`init_model.mpk`).
- **Driver Contract**: Executed via a temporary standalone Cargo example (`examples/durian_005_parity_driver.rs`, auto-discovered by Cargo with **zero edits** to `Cargo.toml`, `Cargo.lock`, or `tests/`) invoked as:

    ```bash
    cargo run --release --example durian_005_parity_driver -- --fixture-dir <fixture_dir> --out-dir /tmp/durian_005_run
    ```

    - **Deterministic Splits Without Widening `TapSample` Derives**: Because `TapSample` only derives `#[derive(Debug, Clone, PartialEq)]` (no `serde::Serialize`/`Deserialize`, frozen by `FR-002`), the driver regenerates the exact same synthetic `DataSplits` in-memory on both runs from fixed `ChaCha8Rng::seed_from_u64(42)` (or via a driver-local DTO struct), while persisting/reloading only the initial weights at `<fixture_dir>/init_model.mpk`.
    - **Canonical Output Directory Rule**: Both baseline (pre-refactoring) and refactored (post-refactoring) runs MUST target the **same canonical `--out-dir` path** (`/tmp/durian_005_run`), archiving baseline SHA-256 digests (`/tmp/durian_005_baseline_hashes.json`) and `/tmp/durian_005_baseline_metrics.json` before clearing `/tmp/durian_005_run` for the refactored run. This ensures `outcome.artifact_path` embedded in `evaluation_report.md` (`src/training.rs:1626`) is identical across both runs so literal raw SHA-256 parity holds for all 6 non-JSON report files without modifying `export_training_reports`.
    - **Mandatory Cleanup Rule**: Delete `examples/durian_005_parity_driver.rs` (and temporary `/tmp/durian_005_*` outputs) after verification; confirm `git status --porcelain` shows zero untracked driver files and zero modifications to `Cargo.toml`, `Cargo.lock`, or `tests/`.

### 4.2 Artifact Comparison Matrix

Comparison between pre-refactoring (`baseline`) and post-refactoring (`refactored`) runs:

| Artifact                                                                                                                                                                     | Comparison Method                                             | Pass Condition                                                                                                                                                                 |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `best_model.mpk`                                                                                                                                                             | Cross-platform Python `hashlib.sha256`                        | `baseline_sha256 == refactored_sha256` (exact byte match)                                                                                                                      |
| `metrics.json`                                                                                                                                                               | JSON structural diff excluding volatile key `"artifact_path"` | `0` differences across all numeric metrics, confusion matrices, `epoch_history`, and `test_predictions`                                                                        |
| 6 Non-JSON Report Artifacts (`confusion_matrix.csv`, `training_history.csv`, `test_predictions.csv`, `evaluation_report.md`, `confusion_matrix.svg`, `confusion_matrix.png`) | Cross-platform Python `hashlib.sha256` per file               | Every file exists, is non-empty, AND `baseline_sha256 == refactored_sha256` (exact bit-for-bit content parity, validating `reports.rs` and `visualization/{fonts,svg,png}.rs`) |

---

## 5. Gate Failure Diagnostics & Remediation Contract (`FR-011`)

Every automated verification gate MUST fail closed (non-zero exit code) with actionable diagnostics and explicit remediation:

| Gate                                                                                 | Required Failure Diagnostic Output                                                                                                             | Required Remediation                                                                                                                                                                                                 |
| :----------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `verify_training_modules.py` (`GATE-LAYOUT`, `SIZE`, `FACADE`, `ACYCLIC`, `HYGIENE`) | Rule ID, violating file path(s), exact line count / missing or extra symbol / cycle path or layer edge `(src:L -> dst:L)`                      | Fix the offending module split, visibility, import direction, or doc section and re-run until exit `0`                                                                                                               |
| Deterministic Parity (`best_model.mpk`, `metrics.json`, 6 report files)              | Exact mismatched file name, baseline vs. refactored SHA-256 hashes (or exact JSON key path + before/after values for `metrics.json`)           | Block merge immediately; diff the refactored submodule logic against pre-refactoring `src/training.rs` (e.g., FP op ordering, RNG seeding, or `glyph_5x7` pixel indexing), fix root cause, and re-verify exact match |
| Incremental Build Time (`SC-001`, `> +5%`)                                           | Baseline vs. refactored median seconds (`check` and `release`) and exact percentage delta                                                      | Re-run on an idle machine to confirm signal; if genuine regression persists, inspect unnecessary cross-module coupling or duplicate generic instantiations and resolve before merge                                  |
| Criterion Benchmarks (`SC-008`, `Constitution §IV`)                                  | Benchmark suite name, baseline (`durian005_pre`) vs. refactored Criterion change report (`Performance has regressed` / median `% delta > +5%`) | Re-run on an idle machine to confirm signal; investigate unexpected codegen or inlining differences (never weaken benchmarks) and resolve regression before merge                                                    |
| `cargo clippy --all-targets -- -D warnings` / `cargo fmt` / `cargo doc`              | Exact compiler/lint diagnostic, file, and line number (including newly surfaced `dead_code` or visibility lints after splitting)               | Adjust `pub(super)` visibility, fix formatting/broken intra-doc links without altering runtime logic, and re-verify `0` warnings                                                                                     |
