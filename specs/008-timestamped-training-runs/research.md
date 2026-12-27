# Phase 0 Research: Timestamped Training Run Isolation

**Feature**: `008-timestamped-training-runs`
**Date**: 2026-12-26
**Status**: Complete (all `NEEDS CLARIFICATION` items resolved)

## Codebase Audit Findings

An audit of `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/model/checkpoint.rs`, `src/training/` (16 files), `Cargo.toml`, `Cargo.lock`, `deny.toml`, and `scripts/verify_training_modules.py` established the following baseline facts:

1. **Current output behavior (`src/main.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`)**:
    - `durian-sonic train --platform <iphone|android>` defaults `--output` to `artifacts/durian_<platform>` (a flat directory).
    - `train_model_on_splits` saves every improved epoch checkpoint to `<checkpoint_dir>/model_epoch_<epoch>.mpk` without removing earlier checkpoints from the same run (for example, `artifacts/durian_android/` currently contains 26 `.mpk` files from epochs 1..58).
    - `train_model_on_splits` guesses `inferred_platform` from whether `checkpoint_dir` contains `"android"` and calls `export_training_reports(...)` with `if let Ok(files) = ...` (silently swallowing errors).
    - `run_platform_training` then sets `outcome.platform = platform` and calls `export_training_reports(...)` a second time, again swallowing errors with `.unwrap_or_default()`.
    - `src/training/reports.rs` also swallows errors when rendering `confusion_matrix.svg` and `confusion_matrix.png` via `if render_...(...).is_ok()`.
    - `artifacts/durian_android/` and `artifacts/durian_iphone/` already contain pre-upgrade legacy checkpoints, metadata, and reports that must remain untouched (`FR-007`).
2. **Architectural governance (`scripts/verify_training_modules.py`)**:
    - `src/training/` is strictly audited in CI (`make arch-audit`) across 5 fail-closed gates:
        - `GATE-LAYOUT`: modular `src/training/` directory with private submodules (`0 pub mod`).
        - `GATE-SIZE`: every `.rs` file in `src/training/` MUST be `<= 800` physical production lines (currently `pipeline.rs` is 571 lines, `trainer.rs` is 563 lines, `reports.rs` is 525 lines, `types.rs` is 161 lines).
        - `GATE-FACADE`: zero `pub(crate)` widening, zero glob `pub use`, exact public symbol set equality in `REQUIRED_PUBLIC_SYMBOLS`, and 4 mandatory rustdoc sections in `src/training/mod.rs`.
        - `GATE-ACYCLIC`: strict DAG (`layer(source) > layer(target)`) across `LAYER_MAP` (`Layers 0..=6`) and strict `visualization/` import isolation.
        - `GATE-HYGIENE`: zero `use super::*` in production code, zero decorative separators, zero emojis.
3. **Existing dependency graph (`Cargo.lock`, `deny.toml`)**:
    - `chrono 0.4.45` (license `MIT OR Apache-2.0`, permitted by `deny.toml`) and `iana-time-zone 0.1.65` are already present in `Cargo.lock` as transitive dependencies.
    - `toml 1.2.3`, `serde 1.0.230`, `serde_json 1.0.157`, `anyhow 1.0.105`, and `tempfile 3.27.0` (dev-dependency) are already direct dependencies in `Cargo.toml`.
4. **Existing test suite compatibility audit (`SC-003`)**:
    - Grepping `src/` and `tests/` for `run_platform_training`, `train_model_on_splits`, and `read_dir` confirmed zero existing tests assert exact file counts or exact directory listings in training output folders.
    - `src/training/pipeline.rs::tests::test_run_platform_training_end_to_end_synthetic_dataset` passes a non-existent custom path `artifacts_dir.join("model_test.mpk")` with `TrainingOptions::default()`; `run_platform_training` creates that path as a directory via `fs::create_dir_all` and writes checkpoints, reports, `config_snapshot.toml`, and `run_context.json` inside it, so all existing tests pass unmodified.
    - `src/training/pipeline.rs` currently writes `ModelBundleMetadata.trained_platform` via `format!("{:?}", outcome.platform)` (`"Android"` / `"Iphone"`), so platform consistency validation against `latest_run.json.platform` (`"android"` / `"iphone"`) uses case-insensitive matching.

---

## Technical Decisions

### Decision 1: Local Wall-Clock Timestamp Source (`chrono 0.4.45`)

- **Decision**: Add `chrono = { version = "0.4.45", default-features = false, features = ["clock", "std"] }` as a direct dependency in `Cargo.toml` and use `chrono::Local::now()` for host local date/time formatting (`%Y-%m-%d_%H-%M-%S` for folder names, RFC 3339 with local offset for JSON timestamps).
- **Rationale**:
    - `chrono 0.4.45` is already locked in `Cargo.lock`, so declaring it directly introduces zero new transitive crates, zero duplicate dependency versions under `cargo deny`, and zero license risk (`MIT OR Apache-2.0`).
    - `chrono::Local::now()` handles local timezone offsets and DST transitions reliably across macOS, Linux, and Windows with safe Rust (no `unsafe` libc `localtime_r` FFI or OS-specific conditional compilation). During DST fallback repeated local seconds, collision suffixes (`_01`..`_99`) isolate directories while RFC 3339 numeric UTC offsets disambiguate exact instants; if the host clock steps backward (NTP) during training so `completed_at < started_at`, both observed timestamps are recorded as-is without failing the run.
    - Accepting `chrono::DateTime<chrono::Local>` in internal helpers allows deterministic unit tests without sleeping or mutating process clocks.
- **Alternatives considered**:
    - _Raw `std::time::SystemTime` + manual civil-date math_: `std::time::SystemTime` only provides UTC epoch seconds; obtaining host local time (`FR-002`) without a timezone crate requires `unsafe` platform FFI (`localtime_r` on Unix, `GetLocalTime` on Windows). Rejected due to unnecessary `unsafe` code and cross-platform maintenance risk.
    - _`time` crate_: Also in `Cargo.lock` (`0.3.x`), but local offset lookup on multi-threaded Unix processes in `time` fails with `IndeterminateOffset` unless explicitly opting into unsoundness flags. Rejected in favor of `chrono`.
    - _`jiff` crate_: Would add a brand-new crate tree not currently in `Cargo.lock`. Rejected to minimize dependency churn.

### Decision 2: Race-Safe Atomic Directory Creation & Collision Suffixing (`FR-001`..`FR-004`)

- **Decision**: Create the platform artifact root via `fs::create_dir_all(&artifact_root)`, then claim the timestamped folder atomically by calling `fs::create_dir(&candidate)` in a deterministic loop starting with `YYYY-MM-DD_HH-MM-SS`, falling back to strict two-digit suffixes `YYYY-MM-DD_HH-MM-SS_01` through `YYYY-MM-DD_HH-MM-SS_99` whenever `io::ErrorKind::AlreadyExists` is returned. Capping strictly at `_99` (100 runs/second) guarantees 100% lexicographical = chronological ordering (avoiding `_100` sorting before `_99`); if `_99` is also exhausted, return an actionable error naming the artifact root and base timestamp and advising the user to retry in the next second or pass `--output <path>`. Any other IO error (`PermissionDenied`, invalid path, non-directory parent) fails immediately before dataset loading with an actionable error naming the target path, underlying cause, and corrective guidance.
- **Rationale**:
    - Using `fs::create_dir` as the atomic probe-and-create primitive eliminates TOCTOU race conditions when two training invocations launch within the same second (`SC-005`).
    - Folder names contain only ASCII digits, `-`, and `_`, ensuring 100% cross-platform filename safety across macOS, Linux, and Windows (no `:` characters) and exact lexicographical = chronological ordering (`US-1`).
    - Calling `fs::create_dir_all` on custom `--output` paths before dataset loading ensures fail-fast behavior for unwritable or invalid custom paths (`FR-004`, `FR-006`) without appending a timestamp subfolder.
- **Alternatives considered**:
    - _Check `!path.exists()` then `create_dir_all`_: Vulnerable to concurrent same-second race conditions where two processes both see `!exists()` and write into the same directory. Rejected.
    - _Include milliseconds or random UUID in every folder name_: Violates `FR-002`'s exact `YYYY-MM-DD_HH-MM-SS` default format and adds visual noise for normal human usage. Rejected.

### Decision 3: Dedicated Layer 1 Submodule `src/training/run_dir.rs` & Audit Gate Update

- **Decision**: Add a single-responsibility private submodule `src/training/run_dir.rs` at **Layer 1** of `src/training/` (depending only on Layer 0 `types.rs` plus `crate::config` and `crate::dataset`), define new shared data structs (`RunOutputMode`, `ResolvedRunDir`, `RunInvocationContext`, `LatestRunMetricsSummary`, `LatestRunReference`, `ResolvedWarmStart`) in Layer 0 `src/training/types.rs`, re-export the minimal public facade symbols explicitly in `src/training/mod.rs`, update `src/training/mod.rs` documentation sections, and update `LAYER_MAP` and `REQUIRED_PUBLIC_SYMBOLS` in `scripts/verify_training_modules.py`.
- **Rationale**:
    - `pipeline.rs` is already at 571 production lines (800-line ceiling under `GATE-SIZE`). Extracting run-directory lifecycle, snapshot persistence, atomic `latest_run.json` I/O, and warm-start resolution into `run_dir.rs` (~300-380 lines) keeps every file comfortably below 650 lines and adheres to Single Responsibility (`Constitution §I`) and `src/training/mod.rs` Placement Guidelines.
    - Placing `run_dir.rs` at Layer 1 (`types.rs` at Layer 0 -> `run_dir.rs` at Layer 1 -> `pipeline.rs` at Layer 5 -> `mod.rs` at Layer 6) preserves the strict 7-layer acyclic DAG (`layer(src) > layer(dst)`) and leaves `visualization/*` completely untouched.
- **Alternatives considered**:
    - _Putting all run-dir and latest-run logic into `pipeline.rs`_: Pushes `pipeline.rs` over or dangerously close to the 800-line `GATE-SIZE` limit and tangles filesystem persistence with dataset/model orchestration. Rejected.
    - _Creating a new top-level crate module `src/run_dir.rs`_: Scatters training artifact management outside `src/training/` and widens crate top-level surface area unnecessarily. Rejected.

### Decision 4: Single-Best-Checkpoint Retention Strategy (`FR-012`)

- **Decision**: Inside `trainer.rs`, track `best_checkpoint_path: Option<PathBuf>` solely for checkpoints created by the current run. Whenever a newer epoch improves the best validation score (strictly higher validation recording-level Macro F1, or a tie within `1e-5` broken by strictly higher validation tap-level Macro F1; exact ties retain the earlier epoch checkpoint):
    1. Persist the new checkpoint first (`model.save_mpk(&new_path)?`).
    2. Only after `save_mpk` succeeds, if `let Some(prev_path) = best_checkpoint_path.as_ref()` and `prev_path != &new_path`, remove `prev_path` via `fs::remove_file(prev_path)`: ignore `ErrorKind::NotFound`, and on any other unexpected I/O error abort training immediately (`Err`) with an actionable error naming `prev_path`, preserving the newly saved `new_path` and leaving `latest_run.json` untouched.
    3. Update `best_checkpoint_path = Some(new_path)`.
    In custom `--output` directories containing prior files, writing `model_epoch_<E>.mpk` may overwrite a same-epoch checkpoint file, but differently named foreign checkpoints from prior runs are never deleted.
- **Rationale**:
    - Because `model_epoch_<epoch>.mpk` uses a distinct filename per epoch, saving the new checkpoint first never clobbers the prior best checkpoint if disk space or IO fails mid-write (`FR-010`, `FR-012`).
    - Tracking only run-owned paths guarantees pre-existing checkpoints from earlier runs (for example, when writing into a reused custom `--output` directory) are never deleted (`FR-007`, `FR-012`).
    - Eliminates multi-hundred-megabyte accumulation of superseded epoch checkpoints within each timestamped run directory while keeping the epoch number visible in the surviving filename (`model_epoch_<best>.mpk`).
- **Alternatives considered**:
    - _Fixed filename `best_model.mpk` overwritten in place_: Breaks existing `model_epoch_<N>.mpk` conventions, loses the best epoch number in the filename, and risks clobbering the previous best if `save_module_mpk` deletes the target before writing. Rejected.
    - _Directory glob deletion of `model*epoch*_.mpk`*: Dangerous when `--output`targets a directory containing pre-existing checkpoints from other runs, violating`FR-012` ("without modifying pre-existing checkpoints from other runs"). Rejected.

### Decision 5: Effective Config Snapshot (`config_snapshot.toml`) & Run Context (`run_context.json`) (`FR-008`)

- **Decision**: Immediately after initializing the run directory (and resolving any warm-start input) and strictly before epoch training begins, atomically write two companion files into `run_dir` (overwriting in place when reusing a custom `--output` directory):
    1. `config_snapshot.toml`: serialized directly from the effective `Config` struct (already incorporating `--data-dir` overrides) using `toml::to_string_pretty`, so `durian-sonic train --config <run_dir>/config_snapshot.toml` works directly with zero transformation and `Config::from_file` round-trips with exact `PartialEq` equivalence (`reloaded == effective_config`). Relative paths (such as `data_dir = "data"`) resolve against the caller's working directory upon reuse.
    2. `run_context.json`: pretty-printed JSON (`RunInvocationContext`, `schema_version = 1`) recording `run_id`, `target_platform`, `started_at`, `output_mode`, `run_dir`, `source_config_path`, `compute_device` (defaulting to `"unspecified"` when omitted programmatically), `warm_start_input`, `resolved_warm_start_checkpoint`, and `exclude_target_eval_platform`, with all path strings normalized to forward slashes (`/`). Both `warm_start_input` and `resolved_warm_start_checkpoint` are preserved cleanly via `TrainingOptions.resolved_warm_start: Option<ResolvedWarmStart>`.
- **Rationale**:
    - Keeps `config_snapshot.toml` 100% conformant with `Config::from_file` validation rules (no extra unknown TOML sections that might break strict deserialization or confuse users), while capturing all CLI/runtime invocation context in a clean, machine- and human-readable JSON sidecar (`Clarification #3`).
    - Resolving warm-start prior to writing `run_context.json` ensures `resolved_warm_start_checkpoint` is recorded accurately on initial write with no second pass needed.
- **Alternatives considered**:
    - _Embedding run context as comments in `config_snapshot.toml`_: Hard to parse programmatically and fragile if re-saved. Rejected.
    - _Adding optional run-context fields to `Config` struct_: Pollutes the core configuration schema with runtime-only invocation fields. Rejected.

### Decision 6: Portable Atomic Latest-Completed-Run Reference (`latest_run.json`) (`FR-009`, `FR-010`, `FR-006`)

- **Decision**: Store the latest completed run pointer as `<platform_artifact_root>/latest_run.json` (`LatestRunReference`, `schema_version = 1`), written atomically via unique sibling temporary file (`.latest_run.json.<pid>.<nanos>.tmp`) + flush + `sync_all()` + cross-platform replace (atomic `fs::rename` on Unix; on Windows, attempt `fs::rename` and if the target already exists remove the old destination only after the temp file is flushed/synced and rename into place), with best-effort `fs::remove_file(&tmp)` cleanup on any write/sync/rename error. Before serialization, validate all 8 `f32` metric fields in `LatestRunMetricsSummary` via `is_finite()`, failing strictly on `NaN`/`Infinity` without modifying any prior `latest_run.json`. Persist `latest_run.json` ONLY at the very end of `run_platform_training` after best-checkpoint restore, test evaluation, all 7 report files, and `.meta.json` persistence all succeed — and ONLY when `output_mode == RunOutputMode::DefaultTimestamped`. Store paths inside `latest_run.json` as portable forward-slash relative paths from `<platform_artifact_root>` (e.g. `"2026-12-26_17-13-42/model_epoch_45.mpk"`).
- **Rationale**:
    - Plain JSON works identically on macOS, Linux, and Windows without symlink privilege issues (`Assumptions`).
    - Forward-slash relative paths remain valid if the repository or `artifacts/` directory is moved or synced across OSes.
    - Writing only at the final step after all post-training persistence succeeds guarantees interrupted, failed, or report-export-failed runs never corrupt or advance `latest_run.json` (`FR-010`, `SC-004`).
    - Gating strictly on `RunOutputMode::DefaultTimestamped` ensures explicit `--output` runs (even when pointing inside `artifacts/durian_<platform>/...`) never touch `latest_run.json` (`FR-006`, `Clarification #4`).
- **Alternatives considered**:
    - _Filesystem symlinks (`latest -> 2026-12-26_17-13-42`)_: Requires elevated/Developer Mode privileges on Windows and creates portability friction in archives/sync tools. Rejected.
    - _Absolute paths in `latest_run.json`_: Breaks when moving the workspace or sharing artifacts across machines. Rejected.

### Decision 7: Warm-Start Auto-Resolution & Path Validation (`FR-013`)

- **Decision**: Implement `resolve_warm_start_checkpoint(input: &Path) -> Result<ResolvedWarmStart>` handling all input forms deterministically:
    1. `input.is_dir()` -> read `input.join("latest_run.json")` as `LatestRunReference` and resolve relative paths against `input`. If `latest_run.json` does not exist (including pre-upgrade legacy roots containing root-level `.mpk` files), fail immediately without scanning legacy `.mpk` files, naming `<input>/latest_run.json` and advising the user to either complete a default timestamped run or pass a specific `.mpk` path directly.
    2. `input.is_file()` with `.json` extension -> reject `.meta.json` with a targeted hint; otherwise read `input` as `LatestRunReference` and resolve relative paths against `base_dir` (`input.parent()` when non-empty, otherwise `Path::new(".")` for bare relative `"latest_run.json"` in CWD).
    3. Direct checkpoint path (existing `.mpk` file or stem whose `<stem>.mpk` exists) -> resolve directly and derive `metadata_path = checkpoint_path.with_extension("meta.json")`.
    4. Any other non-directory path with an unrecognized extension (where `<input>.mpk` does not exist) -> fail immediately with an actionable error listing accepted input forms.
       In all JSON-reference cases, validate malformed JSON / missing required fields, `schema_version == 1`, finite metric fields (`is_finite()`), reject any relative path containing `..`, root, or Windows prefix components, verify both `checkpoint_path.is_file()` and `metadata_path.is_file()`, and verify `latest_run.json.platform.eq_ignore_ascii_case(&meta.trained_platform)`. In all successful cases, print the exact resolved checkpoint path to `stdout` paired with `tracing::info!` before loading weights and execute `verify_cross_platform_anti_leakage` against the resolved `.meta.json`.
- **Rationale**:
    - Resolves warm-start immediately before training (and in `main.rs`, before creating a new empty run directory), failing fast with actionable diagnostics if no completed run exists, `latest_run.json` is malformed, or referenced files were moved/deleted.
    - Idempotent when called on an already-resolved `.mpk` path, so both CLI (`main.rs`) and direct library callers (`run_platform_training`) get identical guarantees.
    - Strict component validation prevents path traversal through malformed `latest_run.json` files.
- **Alternatives considered**:
    - _Directory scanning for the newest `model*epoch*_.mpk`*: Violates `US-4` because it could accidentally pick up an interrupted or failed run that never finished evaluation or metadata export. Rejected.

### Decision 8: Strict Error Propagation & Single-Pass Report Export (`FR-010`, `FR-011`)

- **Decision**:
    - Introduce internal `pub(super) fn train_model_on_splits_internal(...)` in `trainer.rs` taking explicit `platform: PlatformTarget` and `export_reports: bool`.
    - Keep public `train_model_on_splits(...)` signature 100% unchanged (delegating with path-based `inferred_platform` and `export_reports = true`, and propagating `export_training_reports(...)?` instead of swallowing errors) strictly for `SC-003` backward compatibility; `FR-011`'s path-independent platform identity guarantee governs all CLI and `run_platform_training` invocations.
    - Have `run_platform_training` call `train_model_on_splits_internal(..., platform, false)`, populate transfer metadata on `outcome`, then invoke `export_training_reports(...)?` exactly once with exact `outcome.platform`, followed by atomic `.meta.json` write via `?`.
    - Update `src/training/reports.rs` to propagate SVG and PNG rendering/write errors via `?` instead of silently ignoring failures with `.is_ok()`.
- **Rationale**:
    - Fixes two pre-existing latent bugs simultaneously: (a) duplicate report generation during `run_platform_training`, and (b) silent swallowing of report/SVG/PNG failures.
    - Guarantees `FR-010` (strict error surfacing, `latest_run.json` left unchanged, saved best checkpoint preserved) and `FR-011` (exact platform accuracy regardless of nested timestamped or arbitrary custom output paths).
    - Preserves 100% API compatibility for direct callers and existing unit tests of `train_model_on_splits` (`SC-003`).
- **Alternatives considered**:
    - _Changing the public signature of `train_model_on_splits`_: Breaks backward compatibility with external callers and existing tests (`SC-003`). Rejected.
    - _Best-effort warning on SVG/PNG or report failure_: Explicitly rejected in Clarification #5 (`FR-010`).

### Decision 9: Backward-Compatible `TrainingOptions` & Unchanged `TrainingOutcome` (`FR-006`, `SC-003`)

- **Decision**: Extend `TrainingOptions` with four `Option<...>` fields (all defaulting to `None` in `TrainingOptions::default()`): `source_config_path: Option<PathBuf>`, `compute_device: Option<String>`, `resolved_run: Option<ResolvedRunDir>`, and `resolved_warm_start: Option<ResolvedWarmStart>`. Leave `TrainingOutcome` completely unchanged.
- **Rationale**:
    - All existing tests and doctests use `TrainingOptions::default()` and continue to compile and pass with zero modifications (`SC-003`).
    - Only `src/main.rs` constructs `TrainingOptions` via struct literal, and `src/main.rs` is already being updated for CLI default timestamped run orchestration.
    - Passing `resolved_warm_start: Some(resolved)` from `main.rs` preserves both `warm_start_input` (`resolved.input_path`) and `resolved_warm_start_checkpoint` (`resolved.checkpoint_path`) in `run_context.json` without resolving warm-start twice (while direct library callers setting only `warm_start_checkpoint: Some(path)` are resolved inside `run_platform_training`).
    - When a direct library caller passes `TrainingOptions::default()` to `run_platform_training`, `resolved_run` is `None`, so `run_platform_training` treats `output_path` as a custom output directory, prints `Run Directory: <path>` to `stdout` paired with `tracing::info!`, records `compute_device = "unspecified"` and `source_config_path = null` in `run_context.json`, persists `config_snapshot.toml` and `run_context.json` inside `output_path`, and never touches any `latest_run.json`.
    - Leaving `TrainingOutcome` unchanged avoids churn across `reports.rs`, `visualization/*`, and existing tests, and keeps the public facade at exactly 38 symbols.
- **Alternatives considered**:
    - _Adding a new `run_platform_training_v2` function_: Duplicates orchestration logic and creates a bypass/parallel API contrary to `Constitution §I`. Rejected.

---

## Resolution Summary

All technical questions and ambiguities have been resolved with zero remaining `NEEDS CLARIFICATION` items. The design adds zero new transitive crates, preserves all existing tests and benchmark hot paths, complies strictly with all 5 constitutional principles, and satisfies all 5 architectural gates of `scripts/verify_training_modules.py`.
