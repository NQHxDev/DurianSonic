# Data Model: Timestamped Training Run Isolation

**Feature**: `008-timestamped-training-runs`
**Date**: 2026-12-26

## 1. Filesystem Hierarchy Model

```text
artifacts/
├── durian_android/                            # Platform Artifact Root (Android)
│   ├── <legacy root-level files...>           # Preserved untouched (FR-007)
│   ├── latest_run.json                        # Latest Completed Run Reference (FR-009; atomic)
│   ├── 2026-12-26_17-13-42/                   # Training Run Directory (Default Timestamped)
│   │   ├── config_snapshot.toml               # Reusable effective Config snapshot (FR-008)
│   │   ├── run_context.json                   # Companion launch metadata (FR-008)
│   │   ├── model_epoch_45.mpk                 # Single best model checkpoint for this run (FR-012)
│   │   ├── model_epoch_45.meta.json           # ModelBundleMetadata for best checkpoint
│   │   ├── confusion_matrix.csv               # Evaluation reports (7 files, FR-005)
│   │   ├── confusion_matrix.png
│   │   ├── confusion_matrix.svg
│   │   ├── evaluation_report.md
│   │   ├── metrics.json
│   │   ├── test_predictions.csv
│   │   └── training_history.csv
│   └── 2026-12-26_17-13-42_01/                # Same-second collision suffix (FR-003)
│       └── ...
└── durian_iphone/                             # Platform Artifact Root (iPhone)
    ├── <legacy root-level files...>           # Preserved untouched (FR-007)
    ├── latest_run.json
    └── 2026-12-26_18-05-10/
        └── ...
```

**Explicit Custom Output Mode (`--output <path>`)**:
Writes all run artifacts (`config_snapshot.toml`, `run_context.json`, single best `model_epoch_<best>.mpk`, `model_epoch_<best>.meta.json`, and 7 evaluation report files) directly into `<path>` without appending a timestamp subfolder and without creating or modifying any `latest_run.json` file (`FR-006`). If `<path>` already contains files from an earlier run, `config_snapshot.toml`, `run_context.json`, the 7 evaluation reports, and any identically named `model_epoch_<N>.mpk` written by the current run are overwritten in place while differently named checkpoints from prior runs remain completely untouched.

**Artifact Inventory by Run State (`FR-005`, `FR-010`)**:

| Run State                                                                                 | Files Present in `run_dir`                                                                                                                                    | `latest_run.json` State                      |
| :---------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------- |
| Completed (all stages succeeded)                                                          | All 11 files: `config_snapshot.toml`, `run_context.json`, single best `model_epoch_<best>.mpk`, `model_epoch_<best>.meta.json`, and all 7 evaluation reports  | Updated atomically (if `DefaultTimestamped`) |
| Interrupted / failed before first saved epoch (Steps 3–5)                                 | 2 files: `config_snapshot.toml`, `run_context.json` (no `.mpk`, no `.meta.json`, no reports)                                                                  | Unchanged                                    |
| Interrupted / failed during training or test eval after `>= 1` improved epoch (Steps 5–6) | 3 files: `config_snapshot.toml`, `run_context.json`, single latest best `model_epoch_<best>.mpk`                                                              | Unchanged                                    |
| Failed during report export (Step 7)                                                      | `config_snapshot.toml`, `run_context.json`, single best `model_epoch_<best>.mpk`, plus any subset of the 7 reports written prior to failure (no `.meta.json`) | Unchanged                                    |
| Failed during `.meta.json` persistence (Step 8)                                           | `config_snapshot.toml`, `run_context.json`, single best `model_epoch_<best>.mpk`, all 7 reports (no `.meta.json`; `.tmp` file cleaned up)                     | Unchanged                                    |

**Platform Identity & Artifact Links Across Persisted Files (`FR-011`)**:

- `confusion_matrix.csv`: header line `# DurianSonic Evaluation Confusion Matrix & Classification Report (<display_name>)` (`"Android (WAV PCM)"` or `"iPhone (iOS M4A)"`).
- `metrics.json`: `"platform": "<display_name>"`, `"artifact_path": "<best_mpk_path>"`.
- `evaluation_report.md`: platform bullet (`<display_name>`), best checkpoint path bullet (`<best_mpk_path>`), and `confusion_matrix.png` link.
- `confusion_matrix.svg` & `confusion_matrix.png`: chart title displaying `<display_name>`.
- `model_epoch_<best>.meta.json`: `"trained_platform": "Android"` or `"Iphone"`.
- `run_context.json`: `"target_platform": "android"` or `"iphone"` (canonical lowercase slug) and forward-slash normalized paths.
- `latest_run.json`: `"platform": "android"` or `"iphone"` (canonical lowercase slug) and 4 forward-slash relative artifact paths.
- `training_history.csv` & `test_predictions.csv`: tabular per-epoch / per-fruit metrics (no platform header).

---

## 2. Domain Entities & Rust Data Structures

All new domain structs/enums reside in Layer 0 (`src/training/types.rs`) with zero intra-training dependencies.

### 2.1 `RunOutputMode`

Distinguishes default timestamped runs from explicit custom-output runs.

| Variant              | Serde Value             | Updates `latest_run.json`? |
| :------------------- | :---------------------- | :------------------------: |
| `DefaultTimestamped` | `"default_timestamped"` | Yes (only on full success) |
| `CustomOutput`       | `"custom_output"`       |      Never (`FR-006`)      |

### 2.2 `ResolvedRunDir`

Represents the pre-created, validated destination for a single training execution.

| Field           | Rust Type         | Validation / Invariants                                                                   |
| :-------------- | :---------------- | :---------------------------------------------------------------------------------------- |
| `run_dir`       | `PathBuf`         | Existing writable directory created before dataset loading (`FR-004`).                    |
| `run_id`        | `Option<String>`  | `Some("YYYY-MM-DD_HH-MM-SS[_NN]")` when `DefaultTimestamped`; `None` when `CustomOutput`. |
| `artifact_root` | `Option<PathBuf>` | `Some(<platform_root>)` when `DefaultTimestamped`; `None` when `CustomOutput`.            |
| `output_mode`   | `RunOutputMode`   | Must agree with `run_id.is_some()` and `artifact_root.is_some()`.                         |
| `started_at`    | `String`          | RFC 3339 local timestamp with timezone offset (e.g. `"2026-12-26T17:13:42+07:00"`).       |

**Folder Name Format Rules (`FR-002`, `FR-003`)**:

- Base pattern: `^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$` (local calendar date + 24-hour clock).
- Collision pattern: `^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{2}$` (`_01` through `_99`, capped strictly at `_99` so 2-digit suffixes preserve 100% lexicographical = chronological ordering without `_100` sorting before `_99`).
- Exhaustion behavior: If the base timestamp directory and all `_01`..`_99` suffixes already exist in the same local second, return an actionable error naming the artifact root and base timestamp, explaining that all 100 same-second slots are exhausted, and advising the user to retry in the next second or pass `--output <path>`.
- DST fallback behavior: Duplicate local wall-clock seconds during DST fallback are isolated via `_01`..`_99`, while `started_at` preserves the unambiguous RFC 3339 instant with numeric local UTC offset.
- Character set restricted strictly to ASCII `[0-9_-]` for macOS, Linux, and Windows portability.

### 2.3 `RunInvocationContext` (`run_context.json`)

Persisted inside `<run_dir>/run_context.json` before epoch training starts (`FR-008`).

| Field                            | Rust Type        | JSON Example                                                                  | Required / Rules                                                                                                                        |
| :------------------------------- | :--------------- | :---------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`                 | `u32`            | `1`                                                                           | Always `1`.                                                                                                                             |
| `run_id`                         | `Option<String>` | `"2026-12-26_17-13-42"`                                                       | `null` for custom output runs.                                                                                                          |
| `target_platform`                | `String`         | `"android"`                                                                   | Canonical lowercase: `"iphone"` or `"android"` (`FR-011`).                                                                              |
| `started_at`                     | `String`         | `"2026-12-26T17:13:42+07:00"`                                                 | RFC 3339 local timestamp with numeric UTC offset.                                                                                       |
| `output_mode`                    | `RunOutputMode`  | `"default_timestamped"`                                                       | `"default_timestamped"` or `"custom_output"`.                                                                                           |
| `run_dir`                        | `String`         | `"artifacts/durian_android/2026-12-26_17-13-42"`                              | Forward-slash (`/`) normalized path of resolved run directory.                                                                          |
| `source_config_path`             | `Option<String>` | `"configs/default.toml"`                                                      | Forward-slash normalized CLI `--config` path; `null` if omitted programmatically (`TrainingOptions::default()`).                        |
| `compute_device`                 | `String`         | `"gpu (auto)"` / `"cpu (forced)"` / `"cpu (auto-fallback)"` / `"unspecified"` | Non-empty descriptive compute backend identifier; defaults to `"unspecified"` when `TrainingOptions.compute_device` is `None` or blank. |
| `warm_start_input`               | `Option<String>` | `"artifacts/durian_android"`                                                  | Forward-slash normalized raw `--warm-start` argument if provided; `null` otherwise.                                                     |
| `resolved_warm_start_checkpoint` | `Option<String>` | `"artifacts/durian_android/2026-12-25_09-10-00/model_epoch_58.mpk"`           | Forward-slash normalized exact resolved `.mpk` path if warm-start used; `null` otherwise.                                               |
| `exclude_target_eval_platform`   | `Option<String>` | `"iphone"`                                                                    | Canonical lowercase target platform if `--exclude-target-eval` set.                                                                     |

### 2.4 Run Configuration Snapshot (`config_snapshot.toml`)

Direct TOML serialization (`toml::to_string_pretty`) of the effective `crate::config::Config` struct after applying runtime CLI overrides (`--data-dir`).

**Validation Invariant & Working-Directory Semantics**:

- Loading `<run_dir>/config_snapshot.toml` via `Config::from_file(...)` MUST succeed and yield a reloaded `Config` satisfying Rust `PartialEq` (`reloaded == effective_config`) — exact equality across all integer, boolean, enum, and `String` path fields, and lossless IEEE-754 float round-trip (`US-3`, `FR-008`).
- Relative paths serialized inside `config_snapshot.toml` (such as `dataset.data_dir = "data"` and metadata CSV paths) remain relative and resolve against the caller's current working directory when reused (typically the repository root, matching `configs/default.toml`); callers invoking from a different working directory pass `--data-dir <path>` or configure absolute paths.

### 2.5 `LatestRunMetricsSummary` & `LatestRunReference` (`latest_run.json`)

Persisted atomically at `<platform_artifact_root>/latest_run.json` only after a default timestamped run completes all stages (`FR-009`, `FR-010`).

**`LatestRunReference` fields**:

| Field                      | Rust Type                 | Validation / Rules                                                                                                                                                                                                         |
| :------------------------- | :------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`           | `u32`                     | Must equal `1`. Unsupported versions, malformed JSON, or missing required fields fail validation on read with an actionable error.                                                                                         |
| `platform`                 | `String`                  | Canonical lowercase `"iphone"` or `"android"`. On warm-start read, MUST match referenced `.meta.json.trained_platform` (case-insensitive).                                                                                 |
| `run_id`                   | `String`                  | Non-empty timestamped folder name (e.g., `"2026-12-26_17-13-42"`).                                                                                                                                                         |
| `started_at`               | `String`                  | RFC 3339 local start timestamp with explicit numeric UTC offset.                                                                                                                                                           |
| `completed_at`             | `String`                  | RFC 3339 local completion timestamp with explicit numeric UTC offset; if host wall clock stepped backward (NTP), recorded as observed without failing the run.                                                             |
| `best_epoch`               | `usize`                   | `>= 1` and `<= epochs_run`.                                                                                                                                                                                                |
| `epochs_run`               | `usize`                   | `>= 1`.                                                                                                                                                                                                                    |
| `checkpoint_rel_path`      | `String`                  | Portable forward-slash relative path from artifact root (no leading `/`, no Windows prefix, no `..`).                                                                                                                      |
| `metadata_rel_path`        | `String`                  | Portable forward-slash relative path from artifact root (no leading `/`, no Windows prefix, no `..`).                                                                                                                      |
| `config_snapshot_rel_path` | `String`                  | `"<run_id>/config_snapshot.toml"`.                                                                                                                                                                                         |
| `run_context_rel_path`     | `String`                  | `"<run_id>/run_context.json"`.                                                                                                                                                                                             |
| `metrics`                  | `LatestRunMetricsSummary` | Closed set of 9 validation/test summary metrics + artifact byte size; all 8 `f32` fields MUST satisfy `is_finite()` before writing (non-finite `NaN`/`Infinity` fails strictly without modifying prior `latest_run.json`). |

**Atomic Persistence & Cleanup Semantics**: Written via unique sibling temp file + flush + `sync_all()` + cross-platform replace (atomic `fs::rename` on Unix; overwrite-safe replace on Windows when destination exists), with best-effort `.tmp` removal on any error so failed writes never corrupt the existing target or leave orphan `.tmp` files.

**`LatestRunMetricsSummary` fields**:

| Field                                  | Rust Type | Source                                                          |
| :------------------------------------- | :-------- | :-------------------------------------------------------------- |
| `val_recording_macro_f1`               | `f32`     | `outcome.val_evaluation.recording_level.macro_f1`               |
| `val_recording_balanced_accuracy`      | `f32`     | `outcome.val_evaluation.recording_level.balanced_accuracy`      |
| `val_recording_overall_accuracy`       | `f32`     | `outcome.val_evaluation.recording_level.overall_accuracy`       |
| `test_recording_macro_f1`              | `f32`     | `outcome.test_evaluation.recording_level.macro_f1`              |
| `test_recording_balanced_accuracy`     | `f32`     | `outcome.test_evaluation.recording_level.balanced_accuracy`     |
| `test_recording_overall_accuracy`      | `f32`     | `outcome.test_evaluation.recording_level.overall_accuracy`      |
| `test_recording_critical_fp_ripe_rate` | `f32`     | `outcome.test_evaluation.recording_level.critical_fp_ripe_rate` |
| `test_tap_macro_f1`                    | `f32`     | `outcome.test_evaluation.tap_level.macro_f1`                    |
| `artifact_size_bytes`                  | `u64`     | `outcome.artifact_size_bytes`                                   |

### 2.6 `ResolvedWarmStart`

Result of resolving `--warm-start` (platform root, `latest_run.json`, or direct `.mpk` file).

| Field                      | Rust Type         | Description                                                                |
| :------------------------- | :---------------- | :------------------------------------------------------------------------- |
| `input_path`               | `PathBuf`         | Original path supplied by the user or caller.                              |
| `checkpoint_path`          | `PathBuf`         | Verified existing `.mpk` checkpoint file path.                             |
| `metadata_path`            | `PathBuf`         | Verified existing `.meta.json` file path for anti-leakage verification.    |
| `resolved_from_latest_ref` | `Option<PathBuf>` | `Some(<path/to/latest_run.json>)` if auto-resolved; `None` if direct file. |

### 2.7 `TrainingOptions` (Extended Backward-Compatibly)

| Field                          | Rust Type                   | Default | Purpose                                                                                                                                                                                                     |
| :----------------------------- | :-------------------------- | :------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `warm_start_checkpoint`        | `Option<PathBuf>`           | `None`  | Existing: direct `.mpk`, platform root, or `latest_run.json` (resolved by `run_platform_training` when `resolved_warm_start` is `None`).                                                                    |
| `exclude_target_eval_platform` | `Option<PlatformTarget>`    | `None`  | Existing: target platform whose Val/Test fruits are excluded.                                                                                                                                               |
| `source_config_path`           | `Option<PathBuf>`           | `None`  | New: CLI `--config` path recorded in `run_context.json` (`null` when `None`).                                                                                                                               |
| `compute_device`               | `Option<String>`            | `None`  | New: resolved compute device label recorded in `run_context.json` (defaults to `"unspecified"` when `None` or blank).                                                                                       |
| `resolved_run`                 | `Option<ResolvedRunDir>`    | `None`  | New: run directory & mode (`DefaultTimestamped` updates latest; when `None`, `run_platform_training` uses `output_path` in `CustomOutput` mode and prints `Run Directory:` to `stdout` + `tracing::info!`). |
| `resolved_warm_start`          | `Option<ResolvedWarmStart>` | `None`  | New: pre-resolved warm-start descriptor populated by `main.rs` so both raw `warm_start_input` and `resolved_warm_start_checkpoint` are preserved cleanly in `run_context.json` without double resolution.   |

---

## 3. Training Run Lifecycle State Machine

```text
[Launch]
   │
   ├─(1) Resolve & validate --warm-start (if provided), including platform match (`latest_run.json.platform` vs `.meta.json.trained_platform`, case-insensitive)
   │      └─ error -> [Aborted Before Run Dir Creation] (no empty folder, latest_run.json untouched)
   │
   ├─(2) Prepare run_dir (atomic create_dir w/ `_01`..`_99` suffix for default; create_dir_all for custom)
   │      └─ error -> [Aborted Before Data Loading] (actionable error naming path, cause, and guidance)
   │
   ├─(3) Atomically persist config_snapshot.toml + run_context.json inside run_dir (overwriting in custom `--output`)
   │      └─ error -> [Failed: Init] (.tmp cleaned up; latest_run.json untouched)
   │
   ├─(4) Load dataset, anti-leakage check, DSP extraction, model init / warm-start load
   │      └─ error -> [Failed: Setup] (2 init files in run_dir; latest_run.json untouched)
   │
   ├─(5) Epoch Training Loop
   │      ├─ Improved epoch (strictly higher val recording Macro F1, OR tie within `1e-5` with strictly higher val tap Macro F1; exact ties keep earlier epoch):
   │      │    save model_epoch_<E>.mpk -> remove prior run-owned best .mpk (ignore NotFound; unexpected IO error fails strictly)
   │      └─ SIGINT / error -> [Interrupted / Failed: Training]
   │                           (config_snapshot.toml + run_context.json + latest saved best .mpk if any; latest_run.json untouched)
   │
   ├─(6) Restore best .mpk -> Held-out Test Evaluation
   │      └─ error -> [Failed: Eval] (best .mpk preserved; latest_run.json untouched)
   │
   ├─(7) Export all 7 evaluation reports (strict ?; zero error swallowing)
   │      └─ error -> [Failed: Report Export] (best .mpk + partial reports preserved; no .meta.json; latest_run.json untouched)
   │
   ├─(8) Atomically persist model_epoch_<best>.meta.json (strict ?, .tmp cleanup on failure)
   │      └─ error -> [Failed: Metadata Export] (best .mpk + 7 reports preserved; latest_run.json untouched)
   │
   └─(9) If output_mode == DefaultTimestamped: validate finite metrics & atomically write <artifact_root>/latest_run.json
          └─ ok -> [Completed] (all 11 files in run_dir + updated latest_run.json)
```

### Invariants Across All State Transitions

1. **Zero cross-run overwrite**: Two default runs never resolve to the same `run_dir`.
2. **Single best checkpoint per run**: At the end of any epoch step (or completion), at most one run-created `model_epoch_*.mpk` exists in `run_dir`, and no pre-existing foreign checkpoint is ever deleted.
3. **Monotonic `latest_run.json` safety**: `latest_run.json` is written exclusively in Step (9) for `DefaultTimestamped` runs; any failure or interruption in Steps (1)-(8), or any `CustomOutput` run, leaves `latest_run.json` byte-for-byte unchanged.
4. **Platform fidelity**: `outcome.platform`, `ModelBundleMetadata.trained_platform`, `run_context.json.target_platform`, `latest_run.json.platform`, and all evaluation reports always record the true `PlatformTarget`.
