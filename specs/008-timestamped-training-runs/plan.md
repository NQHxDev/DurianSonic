# Implementation Plan: Timestamped Training Run Isolation

**Branch**: `008-timestamped-training-runs` | **Date**: 2026-12-26 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/008-timestamped-training-runs/spec.md`

## Summary

Upgrade DurianSonic's training pipeline so every default platform training run (`durian-sonic train --platform <iphone|android>`) automatically isolates all artifacts inside a unique, chronologically sortable local-time directory (`artifacts/durian_<platform>/<YYYY-MM-DD_HH-MM-SS>` with deterministic `_01`/`_02` collision suffixes), retains only the single best checkpoint per run, snapshots both the effective configuration (`config_snapshot.toml`) and launch context (`run_context.json`), atomically tracks the latest completed run (`latest_run.json`) only after full completion, and supports warm-start auto-resolution from a platform artifact root or `latest_run.json` while preserving 100% backward compatibility for explicit `--output` paths, existing tests, and pre-upgrade legacy files:

1. **Dedicated Layer 1 Run-Artifact Module (`src/training/run_dir.rs`) & Domain Types (`src/training/types.rs`)**: Encapsulate race-safe atomic timestamped directory creation (`fs::create_dir` loop with `chrono 0.4.45` host local wall-clock time), `config_snapshot.toml` + `run_context.json` persistence, atomic `latest_run.json` writing with portable forward-slash relative paths, and 3-mode warm-start resolution (platform root, `latest_run.json`, direct `.mpk`) with path-traversal validation.
2. **Single-Best-Checkpoint Retention & Platform-Accurate Reporting (`src/training/trainer.rs`, `src/training/reports.rs`, `src/training/pipeline.rs`)**: Persist each improved epoch checkpoint before deleting the prior run-owned checkpoint (never touching foreign checkpoints), eliminate duplicate report generation, accurately propagate `PlatformTarget` regardless of output path shape, and strictly propagate all report/SVG/PNG/metadata export errors without silent swallowing so `latest_run.json` is never advanced on incomplete or failed runs.
3. **CLI Integration & Architectural Gate Governance (`src/main.rs`, `src/training/mod.rs`, `scripts/verify_training_modules.py`)**: Print resolved run directory and resolved warm-start checkpoint before training starts, never update `latest_run.json` for explicit `--output` runs, update the `src/training/mod.rs` facade and documentation sections, and keep all 5 architectural gates in `scripts/verify_training_modules.py` passing (`<= 800` production lines/file, strict 7-layer DAG, exact 38-symbol public facade).

## Technical Context

**Language/Version**: Rust Edition 2021 (verified toolchain: `rustc 1.100.1`, `cargo 1.100.1`) + Python 3 (for architectural audit script `scripts/verify_training_modules.py`)

**Primary Dependencies**: Existing `Cargo.toml` dependencies (`clap 4.6.10`, `toml 1.2.3`, `serde 1.0.230`, `serde_json 1.0.157`, `anyhow 1.0.105`, `burn 0.22.1`, `tracing 0.1.45`, `tempfile 3.27.0` dev-dep) + direct declaration of `chrono = { version = "0.4.45", default-features = false, features = ["clock", "std"] }` (already locked in `Cargo.lock`, license `MIT OR Apache-2.0`, zero new transitive crates added)

**Storage**: Local filesystem only — per-platform artifact roots (`artifacts/durian_android/`, `artifacts/durian_iphone/`), isolated timestamped run directories (`YYYY-MM-DD_HH-MM-SS[_NN]/`), reusable `config_snapshot.toml`, companion `run_context.json`, atomic `latest_run.json` with portable POSIX relative paths, single best `model_epoch_<best>.mpk` + `.meta.json`, and 7 evaluation report files

**Testing**: `cargo test --all` (unit tests in `src/training/run_dir.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`, `src/training/reports.rs`, `src/main.rs`, integration tests in `tests/integration_test.rs`, and rustdoc doctests), `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `python3 scripts/verify_training_modules.py`

**Target Platform**: Cross-platform developer workstations and CI (macOS, Linux, Windows); strictly portable folder names (`0-9`, `-`, `_`) and JSON metadata references (no OS symlinks)

**Project Type**: Single-crate Rust library + CLI binary + Criterion benchmark suite (`durian-sonic`)

**Performance Goals**:

- **Zero Hot-Path Overhead (`Constitution §IV`)**: Strictly **0 added heap allocations** and **0 added filesystem I/O syscalls** inside audio DSP extraction (`extract_tap_impulses`, `extract_tap_features`), batch collation (`collate_tap_batch_3ch`), epoch forward/backward loops, and validation/test inference passes. Run-directory creation, config/context snapshot persistence, superseded checkpoint pruning, and `latest_run.json` updates occur strictly outside hot loops (at run init, improved-epoch checkpoint boundary, and post-training completion).
- **Criterion Benchmark Non-Regression**: Running `cargo bench --bench training_benchmarks` across all 4 benchmark groups (`gradient_descent`, `learning_rate_schedules`, `model_training/forward_pass` target `< 8.0 ms/tap`, and `dsp_pipeline/dsp_extract_tap_features` target `< 4.0 ms/tap` + `dsp_pipeline/dsp_extract_tap_impulses`) MUST show zero statistically significant regression.
- Same-second directory collision resolution executes in O(k) atomic `mkdir` syscalls (`k <= 100`, `< 1 ms` for typical `k`).

**Constraints**:

- **Zero Breaking Changes (`FR-006`, `SC-003`)**: Existing public APIs (`train_model_on_splits`, `run_platform_training`, `TrainingOutcome`, `TrainingOptions::default()`), explicit `--output` workflows, and all existing tests must continue passing unmodified.
- **Legacy Artifact Safety (`FR-007`)**: Pre-existing files in `artifacts/durian_android/` and `artifacts/durian_iphone/` must never be modified, moved, or deleted.
- **Architectural Audit Compliance**: Every `.rs` file in `src/training/` must remain `<= 800` physical production lines, obey strict `Layers 0..=6` DAG (`layer(src) > layer(dst)`), keep all submodules private (`0 pub mod`, `0 pub(crate)`), and match exact public symbol set equality in `scripts/verify_training_modules.py`.
- **Constitutional Compliance**: Clean Code with no bypass patterns and zero emojis (`§I`), strict TDD Red-Green-Refactor (`§II`), unchanged audio/DSP signal semantics (`§III`), zero hot-path overhead (`§IV`), concise `//` comments without decorative separators and complete rustdoc (`§V`).

**Scale/Scope**: Add 1 new submodule (`src/training/run_dir.rs`, ~340 production lines), update 6 existing Rust files (`src/training/types.rs`, `src/training/trainer.rs`, `src/training/reports.rs`, `src/training/pipeline.rs`, `src/training/mod.rs`, `src/main.rs`), update `Cargo.toml` (direct `chrono` declaration already in `Cargo.lock`), and update `scripts/verify_training_modules.py`.

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle               | Pre-Research Status | Post-Design Status | Compliance Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| :------------------------------------- | :-----------------: | :----------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I. Clean Code Excellence**           |        PASS         |        PASS        | Single-responsibility Layer 1 `src/training/run_dir.rs` separates artifact lifecycle from pipeline orchestration; no bypass shims or silent error swallowing (`unwrap_or_default` / `.is_ok()` removed from report export); explicit `Result<T, E>` with actionable context; zero emojis.                                                                                                                                                                                                                                                     |
| **II. Test-First Development**         |        PASS         |        PASS        | Every new public API and requirement (`FR-001`..`FR-013`) has explicit TDD unit and pipeline tests written before implementation (timestamp formatting, `_01`/`_02` collisions, unwritable roots, snapshot round-trip, checkpoint pruning, atomic `latest_run.json`, warm-start resolution).                                                                                                                                                                                                                                                  |
| **III. Audio Quality Standards**       |        PASS         |        PASS        | Zero changes to DSP decoding, resampling, onset detection, STFT/Log-Mel computation, or acoustic physics extraction (`src/dsp/`, `src/training/extraction.rs`, `src/training/batch.rs` untouched).                                                                                                                                                                                                                                                                                                                                            |
| **IV. Performance Requirements**       |        PASS         |        PASS        | Quantified hot-path isolation: 0 added allocations and 0 added filesystem I/O in DSP (`extract_tap_impulses`, `extract_tap_features`), batch collation, and epoch forward/backward loops; only O(1) filesystem operations at run init, improved-epoch checkpoint boundary, and completion; verified via `cargo bench --bench training_benchmarks` (`gradient_descent`, `learning_rate_schedules`, `model_training/forward_pass < 8.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_features < 4.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_impulses`). |
| **V. Documentation & Maintainability** |        PASS         |        PASS        | All new public types and functions include rustdoc with examples; `src/training/mod.rs` catalog, facade boundary, and DAG sections updated; `RUSTDOCFLAGS="-D warnings" cargo doc` and `cargo test --doc` gated; concise `//` comments with zero decorative separators.                                                                                                                                                                                                                                                                       |

**Gate Evaluation**: All 5 constitutional gates PASS both pre-research and post-design with zero violations.

## Project Structure

### Documentation (this feature)

```text
specs/008-timestamped-training-runs/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 codebase audit & technical decisions
├── data-model.md                        # Phase 1 entities, schemas, directory layout, state machine
├── quickstart.md                        # Phase 1 runnable validation & quality gate guide
├── contracts/
│   └── training-run-artifacts.md        # Phase 1 CLI, Rust facade, JSON/TOML & warm-start contracts
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root)

```text
Cargo.toml                               # MODIFIED: add direct chrono 0.4.45 dependency (already in Cargo.lock)
scripts/
└── verify_training_modules.py           # MODIFIED: add run_dir.rs (Layer 1) + 11 public symbols (38 total)
src/
├── main.rs                              # MODIFIED: resolve warm-start & default timestamped run dir, print paths, pass TrainingOptions
└── training/
    ├── mod.rs                           # MODIFIED: Layer 6 — private `mod run_dir;`, 11 explicit `pub use`, updated 4 doc sections
    ├── types.rs                         # MODIFIED: Layer 0 — add RunOutputMode, ResolvedRunDir, RunInvocationContext, LatestRun*, ResolvedWarmStart; extend TrainingOptions
    ├── run_dir.rs                       # NEW: Layer 1 — timestamped dir creation, collision suffixes, atomic config/context/latest_run persistence, warm-start resolution
    ├── reports.rs                       # MODIFIED: Layer 3 — propagate SVG/PNG export errors strictly via `?` (FR-010)
    ├── trainer.rs                       # MODIFIED: Layer 4 — single-best-checkpoint pruning (FR-012), internal platform-explicit helper, strict report error propagation
    └── pipeline.rs                      # MODIFIED: Layer 5 — warm-start auto-resolution, init snapshot/context persistence, single-pass report + atomic meta export, atomic latest_run.json update
```

**Structure Decision**: Stay strictly inside the existing single `durian-sonic` crate and `src/training/` 7-layer modular hierarchy. Placing run-directory lifecycle, snapshot/reference persistence, and warm-start resolution in a new Layer 1 submodule (`src/training/run_dir.rs`) keeps `pipeline.rs` (~640 lines) and `trainer.rs` (~585 lines) well under the 800-line `GATE-SIZE` ceiling, preserves the strict acyclic dependency graph (`types.rs` Layer 0 -> `run_dir.rs` Layer 1 -> `pipeline.rs` Layer 5 -> `mod.rs` Layer 6), and leaves all DSP, model, visualization, benchmark, and integration test files untouched.

## Implementation Phases

### Phase A: Dependency & Domain Type Foundations (TDD Red -> Green)

Covers `FR-001`..`FR-009`, `FR-013`, `SC-003`.

1. Add `chrono = { version = "0.4.45", default-features = false, features = ["clock", "std"] }` to `Cargo.toml` (reusing the already-locked version in `Cargo.lock`).
2. Extend `src/training/types.rs` (Layer 0) with `RunOutputMode`, `ResolvedRunDir`, `RunInvocationContext`, `LatestRunMetricsSummary`, `LatestRunReference`, `ResolvedWarmStart`, and the four defaulted `Option` fields on `TrainingOptions` (`source_config_path`, `compute_device`, `resolved_run`, `resolved_warm_start`), leaving `TrainingOutcome` unchanged, and add `..TrainingOptions::default()` to the struct literal in `src/main.rs` so all targets compile cleanly immediately after Phase A.
3. Declare private `mod run_dir;` in `src/training/mod.rs` before implementing Layer 1 tests/helpers in `src/training/run_dir.rs`, re-export the 6 new Layer 0 types and `default_platform_artifact_root` (adding the remaining 4 `run_dir` function re-exports as they are implemented in Phases B–C, and updating the 4 mandatory rustdoc sections in `src/training/mod.rs` and `scripts/verify_training_modules.py` once all 38 public symbols are in place in Phase D).

### Phase B: Run Directory, Snapshot, Latest Reference & Warm-Start Module (`src/training/run_dir.rs`)

Covers `FR-001`, `FR-002`, `FR-003`, `FR-004`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `FR-013`, `SC-001`, `SC-004`, `SC-005`.

1. Write failing unit tests first (`Constitution §II`) in `src/training/run_dir.rs` covering:
    - Default platform artifact root mapping (`artifacts/durian_iphone`, `artifacts/durian_android`).
    - Local `YYYY-MM-DD_HH-MM-SS` formatting and character-set safety (`[0-9_-]`).
    - Deterministic same-second collision resolution (`_01`..`_99`) using fixed `DateTime<Local>`, plus actionable exhaustion error after `_99` and DST fallback offset preservation.
    - Explicit custom output path (no timestamp subfolder, `CustomOutput` mode, `artifact_root == None`, overwrite of `config_snapshot.toml`/`run_context.json` while preserving foreign `.mpk` files).
    - Fail-fast actionable error (naming path, failure cause, and corrective guidance) on unwritable or file-occupied target paths.
    - Pre-existing legacy files in artifact root left completely untouched.
    - `config_snapshot.toml` round-trip via `Config::from_file` yielding `reloaded == effective_config` (including overridden `data_dir`) and `run_context.json` schema fidelity (including `"unspecified"` fallback for `compute_device` and forward-slash path normalization).
    - Atomic `latest_run.json` write/read round-trip with forward-slash relative path portability, non-finite (`NaN`/`Infinity`) metric rejection, and `.tmp` cleanup on write/replace failure.
    - Warm-start resolution across all 3 input forms (platform root, `latest_run.json` including bare relative `"latest_run.json"` in CWD, direct `.mpk`/stem) plus actionable failures on missing reference (including pre-upgrade legacy root containing `.mpk` files without `latest_run.json`), malformed JSON, missing fields, unsupported `schema_version`, `latest_run.json.platform` vs `.meta.json.trained_platform` mismatch, path traversal (`..` / absolute / Windows prefix paths), `.meta.json` or unrecognized extension input, and missing checkpoint or `.meta.json` targets.
2. Implement `src/training/run_dir.rs` to turn all unit tests green cleanly.

### Phase C: Single-Best-Checkpoint Retention & Strict Pipeline Orchestration

Covers `FR-004`, `FR-005`, `FR-006`, `FR-008`, `FR-009`, `FR-010`, `FR-011`, `FR-012`, `FR-013`, `SC-001`, `SC-003`, `SC-004`.

1. Write failing tests first (`Constitution §II`) in:
    - `src/training/trainer.rs`: multi-epoch improvement (recording Macro F1 primary, `1e-5` tie-break by strictly higher tap Macro F1, exact ties keeping earlier epoch) retains only the single best run-owned `.mpk`, fails strictly on unexpected deletion I/O errors while preserving the new best `.mpk`, and never removes pre-existing foreign `.mpk` files in the same directory (`FR-012`).
    - `src/training/reports.rs`: unwritable target path returns `Err` instead of silently omitting SVG/PNG files (`FR-010`).
    - `src/training/pipeline.rs`:
        - Default timestamped run populates all 11 artifacts (`config_snapshot.toml`, `run_context.json`, single best `.mpk`, `.meta.json`, 7 reports) plus `latest_run.json`, leaving pre-existing legacy root files untouched.
        - Explicit custom output run (including inside a platform artifact root) writes directly without timestamp subfolder, overwrites `config_snapshot.toml`/`run_context.json` without deleting foreign `.mpk` files, and leaves `latest_run.json` untouched (`FR-006`).
        - Direct programmatic call with `TrainingOptions::default()` records `compute_device = "unspecified"`, `source_config_path = null`, prints `Run Directory:` to `stdout` + `tracing::info!`, and does not touch `latest_run.json`.
        - Post-training report/metadata failure surfaces an error, cleans up `.tmp` files, preserves the saved best `.mpk`, and leaves existing `latest_run.json` unchanged (`FR-010`).
        - Warm-start from platform root / `latest_run.json` resolves checkpoint, verifies `latest_run.json.platform` matches `.meta.json.trained_platform` (case-insensitive), prints resolved path to `stdout` + `tracing::info!`, enforces anti-leakage gate, and records both `warm_start_input` and `resolved_warm_start_checkpoint` in `run_context.json` (`FR-013`).
        - Platform identity across reports, `.meta.json`, `run_context.json`, and `latest_run.json` matches the actual `PlatformTarget` even for custom paths not containing `"android"` (`FR-011`; legacy low-level `train_model_on_splits` retains path inference solely for `SC-003`).
2. Update `src/training/reports.rs` to propagate SVG/PNG errors via `?`.
3. Update `src/training/trainer.rs` to:
    - Remove superseded run-owned best checkpoint strictly after the new best `.mpk` is persisted (`FR-012`).
    - Provide `pub(super) fn train_model_on_splits_internal(..., platform, export_reports)` and propagate `export_training_reports(...)?` cleanly while preserving public `train_model_on_splits` unchanged.
4. Update `src/training/pipeline.rs` to:
    - Resolve warm-start checkpoint upfront (if provided) and print the resolved path.
    - Ensure `output_path` exists and persist `config_snapshot.toml` + `run_context.json` before dataset loading / epoch training.
    - Call `train_model_on_splits_internal(..., platform, false)`, invoke `export_training_reports(...)?` once with exact `outcome.platform`, atomically write `.meta.json`, and atomically update `latest_run.json` ONLY when `resolved_run` is `DefaultTimestamped`.

### Phase D: CLI Integration & Full Quality Gate Verification

Covers `FR-001`..`FR-013`, `SC-001`..`SC-005`, and all Constitution Pre-Merge Quality Gates.

1. Update `src/main.rs`:
    - Resolve `--warm-start` (if provided) before creating the run directory so invalid warm-start inputs fail fast without creating empty timestamped folders.
    - Call `prepare_training_run_dir(platform, output_override.as_deref())` to resolve/create the run destination.
    - Print target platform, config path, resolved `Run Directory`, compute device, and resolved warm-start path (when applicable) to `stdout` paired with `tracing::info!` before training begins (`FR-004`, `FR-013`).
    - Populate `TrainingOptions` (`warm_start_checkpoint`, `resolved_warm_start`, `exclude_target_eval_platform`, `source_config_path`, `compute_device`, `resolved_run`) so both raw `warm_start_input` and `resolved_warm_start_checkpoint` are preserved cleanly without double resolution, and invoke `run_platform_training`.
    - Print updated `latest_run.json` path to `stdout` paired with `tracing::info!` upon completion of default timestamped runs (and emit errors to `stderr` with non-zero exit code on failure).
    - Update CLI help strings and add CLI unit tests in `src/main.rs`.
2. Update all 4 mandatory rustdoc sections in `src/training/mod.rs` and synchronize `scripts/verify_training_modules.py` (`LAYER_MAP` + exact 38 `REQUIRED_PUBLIC_SYMBOLS`), then run all verification and pre-merge quality gates per [quickstart.md](./quickstart.md):
    - `cargo fmt --all -- --check`
    - `cargo clippy --all-targets -- -D warnings`
    - `cargo test --all`
    - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`
    - `cargo test --doc`
    - `python3 scripts/verify_training_modules.py` (and model/DSP audit scripts)
    - `cargo bench --bench training_benchmarks` (verify zero regression across `gradient_descent`, `learning_rate_schedules`, `model_training/forward_pass < 8.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_features < 4.0 ms/tap`, and `dsp_pipeline/dsp_extract_tap_impulses`)

## Complexity Tracking

> No Constitution Check violations exist. All design decisions stay within the single crate, reuse an already-locked dependency (`chrono 0.4.45`), keep every `src/training/` file well under the 800-line ceiling, and maintain strict DAG layering with zero bypass patterns.
