# Contracts: Timestamped Training Run Artifacts, CLI, and Public API

**Feature**: `008-timestamped-training-runs`
**Date**: 2026-12-26

## 1. CLI Interface Contract (`durian-sonic train`)

### 1.1 Command & Flags

All existing flags remain backward-compatible; semantics are upgraded as follows:

| Flag                    | Default / Behavior                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| :---------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--platform <p>`        | Required: `iphone` or `android` (case-insensitive). Determines default artifact root `artifacts/durian_<p>`.                                                                                                                                                                                                                                                                                                                                                                                               |
| `--config <path>`       | Default `configs/default.toml`. Source path recorded in `run_context.json`; effective config (with `--data-dir` applied) saved to `config_snapshot.toml`.                                                                                                                                                                                                                                                                                                                                                  |
| `--data-dir <path>`     | Optional override applied to `config.dataset.data_dir` prior to saving `config_snapshot.toml`.                                                                                                                                                                                                                                                                                                                                                                                                             |
| `--output <path>`       | **Omitted**: creates unique `artifacts/durian_<platform>/<YYYY-MM-DD_HH-MM-SS[_NN]>` (`_01`..`_99`) and updates `latest_run.json` on completion. **Provided**: writes directly to `<path>` without timestamp subfolder—overwriting existing `config_snapshot.toml`, `run_context.json`, evaluation reports, and any same-epoch `model_epoch_<N>.mpk` written by the current run while preserving differently named checkpoints from prior runs—and NEVER creates or modifies `latest_run.json` (`FR-006`). |
| `--device <mode>`       | `auto` (default), `gpu`, or `cpu`. Effective resolved device recorded in `run_context.json`.                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--warm-start <path>`   | Accepts (a) direct `.mpk` file, (b) platform artifact root directory containing `latest_run.json`, or (c) `latest_run.json` file (`FR-013`).                                                                                                                                                                                                                                                                                                                                                               |
| `--exclude-target-eval` | Optional `iphone` or `android`. Recorded in `run_context.json`.                                                                                                                                                                                                                                                                                                                                                                                                                                            |

### 1.2 User-Facing Console Output & Programmatic Logging Contract (`FR-001`, `FR-004`, `FR-013`)

**Output Stream Conventions**:

- All user-facing status/path announcements MUST be written to **`stdout`** AND emitted via **`tracing::info!`**.
- All CLI failures MUST be written to **`stderr`** with a non-zero exit code.

Before dataset feature loading or epoch training starts, `durian-sonic train` MUST print to `stdout` (and log via `tracing::info!`):

- Target platform
- Source configuration path
- Resolved run directory (`Run Directory: <path>`) and output mode (`default timestamped` or `custom output`)
- Effective compute device
- If `--warm-start` is set: exact resolved checkpoint path (`Warm-Start Checkpoint: <resolved_path>`) and, when resolved via `latest_run.json`, the source reference path

**Direct Programmatic Callers (`run_platform_training`)**:

- When called with `options.resolved_run == None` (such as `TrainingOptions::default()`), `run_platform_training` ensures `output_path` exists directly (`CustomOutput` semantics; never creates or modifies `latest_run.json`), prints `Run Directory: <path>` to `stdout` paired with `tracing::info!` before dataset loading, and records `compute_device = "unspecified"` (if `None`/blank) and `source_config_path = null` in `run_context.json`.
- When called with `options.resolved_run == Some(resolved)` (for example, from `main.rs` or a programmatic caller that invoked `prepare_training_run_dir` first), the caller owns the user-facing `stdout` run-directory announcement and `run_platform_training` emits `tracing::info!` without duplicating `stdout`; `run_platform_training` prints `Warm-Start Checkpoint:` to `stdout` + `tracing::info!` only when it performs warm-start resolution itself (`options.resolved_warm_start == None`).

Upon successful completion of a default timestamped run, `durian-sonic train` MUST also print the updated `latest_run.json` path to `stdout` (paired with `tracing::info!`) alongside the saved best checkpoint and exported report files.

### 1.3 Exit & Actionable Error Contract (`FR-004`, `FR-010`, `FR-012`, `FR-013`)

**Actionable Error Criteria**: Every error returned by library functions or printed to `stderr` by the CLI MUST include: (1) the exact failing path or input identifier, (2) the concrete failure reason (OS I/O cause, parse error, unsupported `schema_version`, non-finite metric name, platform mismatch, or missing required artifact), and (3) explicit corrective guidance stating the user's next step.

- Invalid `--warm-start` (missing `latest_run.json` including pre-upgrade legacy roots containing root-level `.mpk` files, malformed JSON, missing required fields, unsupported `schema_version`, non-finite metrics, `latest_run.json.platform` vs `.meta.json.trained_platform` mismatch, path traversal, `.meta.json` or unrecognized extension input, or missing referenced `.mpk` or `.meta.json`): fail immediately with non-zero exit to `stderr` and actionable error before run directory creation or training begins.
- Unwritable, invalid, or collision-exhausted (`_99` limit reached) target run directory: fail immediately with non-zero exit to `stderr` and actionable error naming the target path before dataset loading begins.
- Unexpected I/O failure while removing a superseded earlier-epoch checkpoint (anything other than `ErrorKind::NotFound`): abort training strictly with non-zero exit to `stderr` and actionable error naming the stale checkpoint path, preserving the newly saved best `.mpk` and leaving `latest_run.json` unchanged (`FR-012`).
- Report export, `.meta.json` persistence, or non-finite metric validation failure: fail with non-zero exit to `stderr` and actionable error (never silently ignored), clean up any temporary `.tmp` file, preserve any already-saved best `.mpk` checkpoint inside `run_dir`, and leave `latest_run.json` unchanged (`FR-010`).

---

## 2. Public Rust API Facade Contract (`src/training/mod.rs`)

### 2.1 Existing Public Symbols (27 — Preserved 100% Unchanged)

All 27 existing public symbols in `durian_sonic::training` remain exported with backward-compatible signatures:

- `DataSplits`, `DualLevelEvaluation`, `DurianBatch`, `EpochHistoryEntry`, `EvaluationReport`, `RecordingPredictionDetail`, `TapSample`, `TrainingOptions` (extended with 4 defaulted `Option` fields: `source_config_path`, `compute_device`, `resolved_run`, `resolved_warm_start`), `TrainingOutcome` (unchanged)
- `EarlyStopping`, `EarlyStoppingAction`, `GradientDescent`, `LearningRateSchedule`
- `weighted_cross_entropy_loss`
- `aggregate_recording_probas`, `aggregate_recording_probabilities`
- `ConfusionMatrix3x3`
- `extract_dataset_tap_samples`, `extract_tap_samples_from_waveform`
- `collate_tap_batch`, `collate_tap_batch_3ch`, `compute_channel_norm_stats`
- `evaluate_model`
- `export_training_reports`
- `train_model_on_splits` (signature unchanged for `SC-003`; retains path-based platform inference for direct legacy callers while CLI and `run_platform_training` enforce explicit `PlatformTarget` per `FR-011`)
- `run_platform_training`, `verify_cross_platform_anti_leakage`

### 2.2 New Public Symbols (11 — Explicit `pub use`, Total = 38)

From Layer 0 (`src/training/types.rs`, 6 types):

1. `RunOutputMode`
2. `ResolvedRunDir`
3. `RunInvocationContext`
4. `LatestRunMetricsSummary`
5. `LatestRunReference`
6. `ResolvedWarmStart`

From Layer 1 (`src/training/run_dir.rs`, 5 functions): 7. `default_platform_artifact_root(platform: PlatformTarget) -> PathBuf` 8. `prepare_training_run_dir(platform: PlatformTarget, explicit_output: Option<&Path>) -> Result<ResolvedRunDir>` 9. `prepare_training_run_dir_under(artifact_root: &Path, explicit_output: Option<&Path>) -> Result<ResolvedRunDir>` 10. `resolve_warm_start_checkpoint(input: &Path) -> Result<ResolvedWarmStart>` 11. `read_latest_run_reference(path: &Path) -> Result<LatestRunReference>`

### 2.3 Internal `pub(super)` Helpers (Never Re-Exported)

In `src/training/run_dir.rs`:

- `pub(super) fn write_run_initialization_artifacts(run_dir: &Path, config: &Config, context: &RunInvocationContext) -> Result<(PathBuf, PathBuf)>` (sole enforcement point that normalizes persisted path fields to forward slashes via `normalize_path_slashes` and applies the `"unspecified"` fallback for empty/whitespace `compute_device` on a normalized copy of `context` before atomic persistence)
- `pub(super) fn write_latest_run_reference(artifact_root: &Path, reference: &LatestRunReference) -> Result<PathBuf>`
- `pub(super) fn write_file_atomic(target: &Path, bytes: &[u8], label: &str) -> Result<()>`
- `pub(super) fn normalize_path_slashes(path: &Path) -> String`
- `pub(super) fn format_local_rfc3339(dt: DateTime<Local>) -> String`
- `pub(super) fn format_run_timestamp(dt: DateTime<Local>) -> String`
- `pub(super) fn create_timestamped_run_dir_at(artifact_root: &Path, now: DateTime<Local>) -> Result<ResolvedRunDir>`
- `pub(super) fn platform_slug(platform: PlatformTarget) -> &'static str`

In `src/training/trainer.rs`:

- `pub(super) fn train_model_on_splits_internal(model, splits, norm_stats, class_weights, config, checkpoint_dir, device, platform: PlatformTarget, export_reports: bool) -> Result<TrainingOutcome>`

### 2.4 Architectural Audit Gate Updates (`scripts/verify_training_modules.py`)

- `LAYER_MAP`: add `"run_dir.rs": 1` (Layer 1, imports only `types.rs` at Layer 0).
- `REQUIRED_PUBLIC_SYMBOLS`: add the exact 11 new symbols above (38 total).
- All 5 gates MUST continue to pass with exit code `0`:
    - `GATE-LAYOUT`: 0 `pub mod`, private `mod run_dir;`
    - `GATE-SIZE`: every `.rs` file under `src/training/` `<= 800` physical production lines
    - `GATE-FACADE`: 0 `pub(crate)`, 0 glob `pub use`, exact 38-symbol equality, all 4 doc sections in `src/training/mod.rs` updated
    - `GATE-ACYCLIC`: 0 cycles, strict `layer(src) > layer(dst)`, visualization boundary preserved
    - `GATE-HYGIENE`: 0 `use super::*` in production code, 0 decorative separators, 0 emojis

---

## 3. On-Disk File Format Contracts

### 3.1 `config_snapshot.toml`

- Location: `<run_dir>/config_snapshot.toml` (overwritten in place in custom `--output` mode).
- Format: Pretty-printed TOML produced by `toml::to_string_pretty(&effective_config)`, persisted atomically via `write_file_atomic`.
- Contract: MUST round-trip cleanly via `Config::from_file("<run_dir>/config_snapshot.toml")` yielding `reloaded == effective_config` (`Config: PartialEq`, exact equality on integer/bool/enum/`String` path fields and lossless IEEE-754 float round-trip) and be directly usable as `--config <run_dir>/config_snapshot.toml`. Relative paths (such as `dataset.data_dir = "data"`) resolve against the caller's working directory upon reuse (matching `configs/default.toml`); callers running from another working directory pass `--data-dir <path>` or absolute paths.

### 3.2 `run_context.json`

- Location: `<run_dir>/run_context.json` (overwritten in place in custom `--output` mode).
- Format: Pretty-printed UTF-8 JSON (`schema_version = 1`), persisted atomically via `write_file_atomic`.
- Path Portability Contract: `run_dir`, `source_config_path`, `warm_start_input`, and `resolved_warm_start_checkpoint` (when present) MUST normalize backslashes (`\`) to forward slashes (`/`) for consistent cross-OS representation.
- Fallback Contract: When invoked via `TrainingOptions::default()`, `compute_device` MUST fall back to `"unspecified"` (non-empty) and `source_config_path` serializes as `null`.
- Example:

```json
{
    "schema_version": 1,
    "run_id": "2026-12-26_17-13-42",
    "target_platform": "android",
    "started_at": "2026-12-26T17:13:42+07:00",
    "output_mode": "default_timestamped",
    "run_dir": "artifacts/durian_android/2026-12-26_17-13-42",
    "source_config_path": "configs/default.toml",
    "compute_device": "gpu (auto)",
    "warm_start_input": null,
    "resolved_warm_start_checkpoint": null,
    "exclude_target_eval_platform": null
}
```

### 3.3 `latest_run.json`

- Location: `<platform_artifact_root>/latest_run.json` (e.g., `artifacts/durian_android/latest_run.json`).
- Format: Pretty-printed UTF-8 JSON (`schema_version = 1`), written atomically via unique sibling `.tmp` file + flush + `sync_all()` + cross-platform replacement (atomic `fs::rename` on Unix; overwrite-safe replace on Windows when target exists), with best-effort `.tmp` cleanup on any error.
- Validation Contract:
    - Before writing: all 8 `f32` fields in `metrics` MUST satisfy `is_finite()`; non-finite (`NaN`/`Infinity`) values fail strictly without modifying any existing `latest_run.json`.
    - On read: malformed JSON, missing required fields, unsupported `schema_version != 1`, non-finite metric values, or unsafe relative paths fail immediately with an actionable error.
- Path Portability Contract: `checkpoint_rel_path`, `metadata_rel_path`, `config_snapshot_rel_path`, and `run_context_rel_path` MUST use forward slashes (`/`), MUST be relative (no leading `/` or Windows drive prefix), and MUST NOT contain `..` segments.
- Example:

```json
{
    "schema_version": 1,
    "platform": "android",
    "run_id": "2026-12-26_17-13-42",
    "started_at": "2026-12-26T17:13:42+07:00",
    "completed_at": "2026-12-26T17:21:09+07:00",
    "best_epoch": 45,
    "epochs_run": 60,
    "checkpoint_rel_path": "2026-12-26_17-13-42/model_epoch_45.mpk",
    "metadata_rel_path": "2026-12-26_17-13-42/model_epoch_45.meta.json",
    "config_snapshot_rel_path": "2026-12-26_17-13-42/config_snapshot.toml",
    "run_context_rel_path": "2026-12-26_17-13-42/run_context.json",
    "metrics": {
        "val_recording_macro_f1": 0.9125,
        "val_recording_balanced_accuracy": 0.908,
        "val_recording_overall_accuracy": 0.9167,
        "test_recording_macro_f1": 0.894,
        "test_recording_balanced_accuracy": 0.8895,
        "test_recording_overall_accuracy": 0.9,
        "test_recording_critical_fp_ripe_rate": 0.0333,
        "test_tap_macro_f1": 0.871,
        "artifact_size_bytes": 11043852
    }
}
```

### 3.4 Evaluation Reports & Model Metadata Platform Identity Contract (`FR-011`)

For all CLI and `run_platform_training` runs, platform identity and artifact links MUST match the true `PlatformTarget` across every platform-bearing output file:

| File                                           | Platform Field / Location                  | Expected Format & Artifact Link                                                                                                                    |
| :--------------------------------------------- | :----------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------- |
| `confusion_matrix.csv`                         | Line 1 comment header                      | `# DurianSonic Evaluation Confusion Matrix & Classification Report (<display>)` where `<display>` is `"Android (WAV PCM)"` or `"iPhone (iOS M4A)"` |
| `metrics.json`                                 | Top-level `"platform"` & `"artifact_path"` | `"platform": "<display>"`; `"artifact_path"` points to the saved `model_epoch_<best>.mpk`                                                          |
| `evaluation_report.md`                         | Metadata bullets & heatmap link            | `- **Nền tảng (Platform):** <display>`; best checkpoint bullet naming `model_epoch_<best>.mpk`; embedded `![...](confusion_matrix.png)`            |
| `confusion_matrix.svg`, `confusion_matrix.png` | Rendered chart title                       | Includes `<display>` (`"Android (WAV PCM)"` or `"iPhone (iOS M4A)"`)                                                                               |
| `model_epoch_<best>.meta.json`                 | `"trained_platform"`                       | `"Android"` or `"Iphone"` (`format!("{:?}", outcome.platform)`)                                                                                    |
| `run_context.json`                             | `"target_platform"`, `"run_dir"`           | Canonical lowercase `"android"` or `"iphone"`; forward-slash normalized `run_dir`                                                                  |
| `latest_run.json`                              | `"platform"`, 4 `*_rel_path` fields        | Canonical lowercase `"android"` or `"iphone"`; portable forward-slash relative paths                                                               |
| `training_history.csv`, `test_predictions.csv` | N/A                                        | Per-epoch / per-recording numeric tables (no platform header)                                                                                      |

---

## 4. Warm-Start Resolution Contract (`FR-013`)

Given `--warm-start <input>`:

| Input Type                                                                                                     | Resolution Behavior                                                                                                                                                                                                                                                                                        |
| :------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Existing directory (`<root>`) with `latest_run.json`                                                           | Read `<root>/latest_run.json`, validate schema (`== 1`), finite metrics, & safe relative paths, resolve `checkpoint_path = <root>/<checkpoint_rel_path>` and `metadata_path = <root>/<metadata_rel_path>`, and verify `latest_run.json.platform` matches `.meta.json.trained_platform` (case-insensitive). |
| Existing directory (`<root>`) without `latest_run.json` (including pre-upgrade legacy roots with `.mpk` files) | Fail immediately before run dir creation with an actionable error naming `<root>/latest_run.json` and advising the user to either complete a default timestamped run or pass a specific `.mpk` checkpoint path directly.                                                                                   |
| Existing `.json` file (not `.meta.json`), including bare `"latest_run.json"` in CWD                            | Parse as `LatestRunReference`, resolve relative paths against `base_dir` (`input.parent()` when non-empty, otherwise `Path::new(".")`), and verify `platform` matches `.meta.json.trained_platform` (case-insensitive).                                                                                    |
| Existing `.meta.json` file                                                                                     | Fail immediately with an actionable error advising to pass the `.mpk` checkpoint, platform root, or `latest_run.json`.                                                                                                                                                                                     |
| Direct `.mpk` file (or stem whose `<stem>.mpk` exists)                                                         | Use normalized `.mpk` path and derive `metadata_path = checkpoint_path.with_extension("meta.json")`; fail with actionable error if either `.mpk` or paired `.meta.json` is missing.                                                                                                                        |
| Non-`.json` / non-`.mpk` file (no matching `<input>.mpk`)                                                      | Fail immediately with an actionable error naming the unsupported input path/extension and listing accepted input forms (platform root, `latest_run.json`, or `.mpk` checkpoint/stem).                                                                                                                      |
| Missing / malformed / broken / platform-mismatched targets                                                     | Fail immediately before run dir creation or training with an actionable error naming the failing path, concrete cause, and corrective guidance.                                                                                                                                                            |

In all successful cases, the resolved checkpoint path is printed to `stdout` paired with `tracing::info!` and `verify_cross_platform_anti_leakage` executes against the resolved `.meta.json` before loading backbone weights.
