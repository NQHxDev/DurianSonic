# Implementation Plan: Training Module Refactoring

**Branch**: `005-training-module-refactoring` | **Date**: 2026-12-17 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/005-training-module-refactoring/spec.md`

## Summary

Refactor the monolithic `src/training.rs` (5,963 lines: 3,856 production lines + 2,107 test lines containing 35 unit tests, 27 public symbols, and 6 private helpers) into a cohesive, strictly layered, facade-encapsulated `src/training/` directory (16 files) inside the existing single `durian-sonic` Rust crate, with zero breaking API changes, zero added Cargo dependencies, and bit-identical CPU training outputs:

1. **Strict Layered Submodule Architecture (`FR-001`, `FR-005`, `FR-006`, `FR-009`)**: Split responsibilities naturally across 11 domain submodules (`types.rs`, `optim.rs`, `loss.rs`, `aggregation.rs`, `metrics.rs`, `extraction.rs`, `batch.rs`, `evaluation.rs`, `reports.rs`, `trainer.rs`, `pipeline.rs`), a nested `visualization/` sub-area (`mod.rs`, `fonts.rs`, `svg.rs`, `png.rs`), and a facade `mod.rs` (12 logical sub-components across 16 physical `.rs` files). Every file contains `<= 800` physical production lines (including blank lines and comments outside `#[cfg(test)]` blocks; largest is `pipeline.rs` at ~585 lines, with >210 lines of margin), and all production imports obey a strict 7-layer acyclic DAG (`Layers 0..=6`, 0 cycles, `layer(src) > layer(dst)` strictly enforced).
2. **100% Public API Facade Encapsulation (`FR-002`, `FR-010`, `SC-004`)**: Declare all 12 submodules privately (`mod ...;`, zero `pub mod`) inside `src/training/mod.rs`, document the 4 required architectural sections in `src/training/mod.rs` header rustdoc, restrict internal helpers strictly to `pub(super)` within `src/training/` (never `pub(crate)`), preserve all public type internals/derives/methods/rustdoc/doctests verbatim, and enforce exact 27-symbol set equality via explicit `pub use` re-exports so `src/lib.rs`, `src/main.rs`, `benches/training_benchmarks.rs`, `tests/integration_test.rs`, and all rustdoc doctests remain 100% unmodified.
3. **Co-Located Unit Tests with Zero Logic Drift (`FR-007`, `FR-008`, `SC-002`, `SC-008`)**: Relocate all 35 inline `#[test]` functions from `src/training.rs` verbatim (updating `use` imports only, adding 0 new tests) into `#[cfg(test)] mod tests` blocks inside their owning submodules, preserving exact baseline test count parity (`== BASELINE_TEST_COUNT`) while enabling fast isolated pure-logic submodule testing (`US-3`). Indirect-only baseline coverage of `evaluation.rs` and `visualization/*` is explicitly documented and deferred to post-refactoring follow-up per `Constitution §Governance`.
4. **Automated Architectural Verification, CI Governance, Benchmarks & Bit-Identical CPU Parity (`FR-003`, `FR-004`, `FR-008`, `FR-011`, `SC-001`, `SC-003`, `SC-007`, `SC-008`)**: Add a zero-dependency static architectural audit script (`scripts/verify_training_modules.py`) wired permanently into CI/pre-merge checks, paired with pre/post baseline verification for warm incremental build times after a minimal functional edit (`<= +5%`), actual Criterion benchmark execution (`cargo bench --bench training_benchmarks`), and 1-epoch fixed-seed CPU (`Device::flex().autodiff()`) bit-for-bit parity across `best_model.mpk`, non-volatile `metrics.json`, and all 6 non-JSON report artifacts.

## Technical Context

**Language/Version**: Rust Edition 2021 (verified toolchain: `rustc 1.100.1`, `cargo 1.100.1`; compatible with stable Rust 1.70+) + Python 3 (for zero-dependency static architectural audit script)

**Primary Dependencies**: Locked existing crates in `Cargo.toml` — `burn 0.22.1` (`std`, `optim`, `wgpu`, `flex`, `autodiff`, `store`), `ndarray 0.17.2`, `rand 0.10.4`, `rand_chacha 0.10.0`, `serde 1.0.229`, `serde_json 1.0.154`, `anyhow 1.0.105`, `tracing 0.1.44`, plus dev-dependencies `criterion 0.8.2`, `approx 0.5.1`, `tempfile 3.27.0` (**zero new dependencies added**)

**Storage**: Local filesystem only — unchanged read/write formats for audio datasets (`data/`), pretrained weights (`pretrained/`), checkpoints (`.mpk` + `.meta.json`), and training report artifacts (`confusion_matrix.csv`, `training_history.csv`, `test_predictions.csv`, `metrics.json`, `evaluation_report.md`, `confusion_matrix.svg`, `confusion_matrix.png`)

**Testing**: `cargo test --all` (unit tests across all crate modules including 35 relocated training tests, integration tests in `tests/integration_test.rs`, CLI tests in `src/main.rs`, and rustdoc doctests), `cargo bench --bench training_benchmarks` (full compile + Criterion execution regression check), `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, plus `scripts/verify_training_modules.py` (wired into CI/pre-merge gates) for static dependency/size/facade verification

**Target Platform**: Cross-platform developer workstations and CI (macOS Apple Silicon/Intel, Linux, Windows); deterministic validation executed on CPU backend (`--device cpu` / `Device::flex().autodiff()`); all timing, SHA-256 hashing, and JSON parity commands use cross-platform Python 3 scripts (zero POSIX-only shell dependencies).

**Project Type**: Single-crate Rust library + CLI binary + Criterion benchmark suite (`durian-sonic`)

**Performance Goals**:

- **Build-Time Non-Regression (`SC-001`)**: Warm incremental `cargo check --all-targets` and `cargo build --release` median times (measured on the same host via cross-platform Python `time.perf_counter()` after a minimal functional edit inside `weighted_cross_entropy_loss`, reverted between runs) must not regress by more than `5%` compared to the pre-refactoring monolith baseline (clean-build gating excluded from `FR-004`).
- **Zero Runtime Overhead & Benchmark Non-Regression (`SC-008`, `Constitution §IV`)**: Pure compile-time module decomposition within the same crate preserves identical codegen, monomorphization, and runtime performance, verified by executing `cargo bench --bench training_benchmarks` pre/post refactoring against baseline `durian005_pre` (zero benchmarks flagged `Performance has regressed` beyond Criterion's statistical noise threshold, or confirmed median delta `<= +5%` on idle host).
- **Isolated Unit Test Speed (`US-3`)**: In-harness execution duration (as reported by `cargo test`'s `finished in 0.XXs` line, excluding compilation and process startup overhead) for pure-logic submodules (`types`, `optim`, `loss`, `aggregation`, `metrics`, `batch`) executes in `< 100 ms` without initializing models or loading audio datasets.
- **Qualitative Non-Gating Outcomes (`SC-005`, `US-1 AS-3`, `US-4 AS-1`)**: `< 10s` code navigation, `< 2m` overview comprehension, and reduced merge conflicts are explicitly classified as qualitative non-gating outcomes verified via structural proxies (`<= 800` lines/file, 1-to-1 responsibility mapping, and 4-section `mod.rs` overview header).

**Constraints**:

- **Single Crate Only (`FR-004`)**: Keep all training submodules inside `src/training/` within `durian-sonic` (no Cargo workspace split, no `Cargo.toml` dependency changes).
- **Strict Submodule Size (`FR-001`, `SC-006`)**: Every `.rs` file under `src/training/` MUST contain `<= 800` physical production lines (including blank lines, inline comments, and doc comments outside `#[cfg(test)]` blocks).
- **Zero Breaking API Changes & Encapsulated Internals (`FR-002`, `SC-004`)**: Exact 27-symbol set equality via explicit `pub use` in `src/training/mod.rs` (zero missing and zero unintended extra `pub` exports); zero `pub mod` declarations; internal helpers strictly `pub(super)` (never `pub(crate)`); frozen struct internals/derives/methods and verbatim rustdoc/doctests; zero modifications to `src/lib.rs`, `src/main.rs`, `benches/`, or `tests/`.
- **Bit-Identical CPU Training & Reports (`FR-003`, `SC-003`)**: 1-epoch fixed-seed deterministic CPU `train_model_on_splits` run (which internally calls `export_training_reports(..., checkpoint_dir)`), executed with `is_train = false`, `dropout = 0.0`, `seed = 42` via temporary `examples/durian_005_parity_driver.rs` targeting the **same canonical `--out-dir` (`/tmp/durian_005_run`)** for both baseline and refactored runs (cleaned up after verification), produces identical SHA-256 for `best_model.mpk` AND all 6 non-JSON report files (`.csv` ×3, `.md`, `.svg`, `.png`), plus `0` differences across all non-volatile `metrics.json` fields (excluding `"artifact_path"`).
- **Strictly Acyclic 7-Layer Intra-Module Graph (`FR-005`, `FR-009`, `SC-007`)**: 0 intra-module dependency cycles, 0 upward or same-layer production imports (`layer(src) > layer(dst)` across Layers `0..=6`), strict `visualization/` import isolation (`types` + internal `visualization/*` only), and permanent CI enforcement via `scripts/verify_training_modules.py`.
- **Constitutional Compliance & Legacy Error-Handling Policy**: Clean Code (`§I` — no bypasses, no emojis, explicit imports/re-exports; pre-existing error-handling and any legacy `unwrap()`/`expect()` calls in `src/training.rs` are moved verbatim without altering runtime behavior to protect bit-identical parity, with zero new unannotated `unwrap()`/`expect()` introduced and any pre-existing gaps logged for follow-up per `Constitution §Governance`), TDD Red-Green-Refactor (`§II` — with documented refactoring-scope deferral for adding direct unit tests to zero-test `evaluation.rs` and `visualization/*` modules per `Constitution §Governance`), unchanged DSP/audio numerical semantics (`§III`), incremental build & Criterion benchmark non-regression (`§IV`), concise `//` comments without decorative separators (`§V`), clean `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`.

**Scale/Scope**: Replace 1 file (`src/training.rs`, 5,963 lines) with 16 files under `src/training/` (~4,220 production lines + ~2,140 co-located test lines, max 585 production lines/file) and add 1 architectural verification script (`scripts/verify_training_modules.py`); zero modifications to any other Rust source, test, benchmark, or Cargo manifest file.

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle               | Pre-Research Status | Post-Design Status | Compliance Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| :------------------------------------- | :-----------------: | :----------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I. Clean Code Excellence**           |        PASS         |        PASS        | Monolith replaced cleanly by single-responsibility private submodules + explicit `pub use` facade (exact 27-symbol set equality, no bypass shims, no glob `use super::*;` in production code, no `pub mod` leaks, internal helpers strictly `pub(super)`); zero emojis; pre-existing error handling (including any legacy `unwrap()`/`expect()` calls) moved verbatim to preserve bit-identical behavior, zero new unannotated `unwrap()`/`expect()` added, and any pre-existing unannotated calls logged for follow-up per `Constitution §Governance`.                                                                           |
| **II. Test-First Development**         |        PASS         |        PASS        | Red-Green-Refactor enforced via pre-refactoring baseline capture + `scripts/verify_training_modules.py` architectural gate (fails Red on 5,963-line monolith, passes Green once modularized `<= 800` lines/file with 0 cycles and exact 27/27 re-exports), while preserving 100% of all 35 existing unit tests and assertions (`SC-002`, `== BASELINE_TEST_COUNT`) plus external integration/doc tests. Pre-existing indirect-only coverage of `evaluation.rs` (`evaluate_model`) and `visualization/*` (0 direct unit tests) is explicitly documented and tracked for post-refactoring follow-up per `Constitution §Governance`. |
| **III. Audio Quality Standards**       |        PASS         |        PASS        | DSP tap extraction (`extraction.rs`) and 3-channel Delta/Delta-Delta + Z-score normalization (`batch.rs`) are moved without altering any DSP formula, windowing logic, or floating-point operation order; verified by existing DSP/batch tests and bit-identical checkpoint SHA-256 (`SC-003`).                                                                                                                                                                                                                                                                                                                                   |
| **IV. Performance Requirements**       |        PASS         |        PASS        | Compile-time-only module restructuring inside the single `durian-sonic` crate incurs zero runtime overhead; incremental `cargo check` and `cargo build --release` non-regression (`<= +5%` via minimal functional edit, `SC-001`) and actual Criterion benchmark execution (`cargo bench --bench training_benchmarks`, `SC-008`) are explicitly gated with zero constitutional exemptions.                                                                                                                                                                                                                                        |
| **V. Documentation & Maintainability** |        PASS         |        PASS        | `src/training/mod.rs` documents all 4 required architectural sections (responsibility catalog, facade boundary, strict 7-layer DAG, placement guidelines, `FR-010`); all existing public rustdoc comments and runnable doctests are preserved verbatim and verified with `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`; zero decorative comment separators (`===`, `---`) and zero emojis enforced by `scripts/verify_training_modules.py` in CI.                                                                                                                                                     |

**Gate Evaluation**: All 5 constitutional gates PASS both pre-research and post-design (with documented `Constitution §Governance` tracking for pre-existing indirect-only unit test coverage of `evaluation.rs`/`visualization/*` and any pre-existing unannotated `unwrap()`/`expect()` calls preserved verbatim during structural move).

## Project Structure

### Documentation (this feature)

```text
specs/005-training-module-refactoring/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 codebase audit & technical decisions
├── data-model.md                        # Phase 1 module inventory, DAG, test & baseline models
├── quickstart.md                        # Phase 1 runnable baseline & post-refactor validation guide
├── contracts/
│   └── training-public-api.md           # Phase 1 27-item public API, pub(super), audit & parity contracts
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root)

```text
Cargo.toml                               # UNCHANGED (zero new dependencies)
Cargo.lock                               # UNCHANGED
.github/workflows/ci.yml                 # MODIFIED: add scripts/** path triggers & training-arch-audit job
Makefile                                 # MODIFIED: add arch-audit target wired into ci:
scripts/
├── prepare_mobilenetv4_weights.sh       # UNCHANGED
└── verify_training_modules.py           # NEW: zero-dependency static audit (size, facade, DAG, hygiene)
src/
├── lib.rs                               # UNCHANGED (`pub mod training;`)
├── main.rs                              # UNCHANGED (`use durian_sonic::training::{...};`)
├── config.rs                            # UNCHANGED
├── dataset.rs                           # UNCHANGED
├── dsp.rs                               # UNCHANGED
├── augment.rs                           # UNCHANGED
├── model.rs                             # UNCHANGED
└── training/                            # REPLACES src/training.rs (monolith deleted)
    ├── mod.rs                           # Layer 6: Docs (4 sections), private `mod` decls, exact 27 `pub use` re-exports (~95L)
    ├── types.rs                         # Layer 0: TapSample, DataSplits, DurianBatch, TrainingOptions, reports/outcome structs (~175L, 3 tests)
    ├── optim.rs                         # Layer 0: GradientDescent, LearningRateSchedule, EarlyStopping*, gradient split & stage LR (~220L, 6 tests)
    ├── loss.rs                          # Layer 0: weighted_cross_entropy_loss (~110L, 3 tests)
    ├── aggregation.rs                   # Layer 0: aggregate_recording_probas, aggregate_recording_probabilities (~165L, 3 tests)
    ├── metrics.rs                       # Layer 1: ConfusionMatrix3x3 & metric calculations (~135L, 2 tests)
    ├── extraction.rs                    # Layer 1: extract_tap_samples_from_waveform, extract_dataset_tap_samples (~280L, 2 tests)
    ├── batch.rs                         # Layer 1: collate_tap_batch, compute_channel_norm_stats, collate_tap_batch_3ch (~265L, 5 tests)
    ├── evaluation.rs                    # Layer 2: evaluate_model_with_details, evaluate_model (~135L, 0 direct tests*)
    ├── reports.rs                       # Layer 3: export_training_reports (~530L, 1 test)
    ├── trainer.rs                       # Layer 4: train_model_on_splits (~565L, 5 tests)
    ├── pipeline.rs                      # Layer 5: verify_cross_platform_anti_leakage, run_platform_training (~585L, 5 tests)
    └── visualization/
        ├── mod.rs                       # Layer 2: Private facade re-exporting svg & png renderers via pub(super) (~30L, 0 direct tests*)
        ├── fonts.rs                     # Layer 0: Pure data-only 5x7 ASCII bitmap glyph definitions (~160L, 0 direct tests*)
        ├── svg.rs                       # Layer 1: render_confusion_matrix_svg (~265L, 0 direct tests*)
        └── png.rs                       # Layer 1: render_confusion_matrix_png & private encode_rgb_png (~505L, 0 direct tests*)
benches/
└── training_benchmarks.rs               # UNCHANGED
tests/
└── integration_test.rs                  # UNCHANGED
```

**Structure Decision**: Replace `src/training.rs` directly with the `src/training/` module directory inside the single `durian-sonic` crate (no Cargo workspace split). Rust's module resolution seamlessly maps `pub mod training;` in `src/lib.rs` to `src/training/mod.rs` once `src/training.rs` is removed. Splitting the core training loop (`trainer.rs`, Layer 4, ~565 lines) from platform orchestration and cross-platform transfer anti-leakage (`pipeline.rs`, Layer 5, ~585 lines), placing `reports.rs` at Layer 3 above `visualization/mod.rs` at Layer 2, and extracting bitmap font data into `visualization/fonts.rs` (~160 lines), keeps every submodule well under the strict `<= 800` physical production-line limit while maintaining a clean, strictly acyclic 7-layer dependency graph (`Layers 0..=6`).

## Implementation Phases

### Phase A: Pre-Refactoring Baseline & Architectural Audit Gate (Red Phase)

Covers `SC-001`, `SC-002`, `SC-003`, `SC-006`, `SC-007`, `SC-008`, `Constitution §II`.

1. Capture pre-refactoring baselines before editing `src/training.rs`:
    - `cargo test --all` exact passing test count (`BASELINE_TEST_COUNT`) and 0 failures.
    - `cargo bench --bench training_benchmarks -- --save-baseline durian005_pre` (compile + execute Criterion benchmarks).
    - Median-of-3 warm incremental `cargo check --all-targets` and `cargo build --release` timings after a minimal functional edit inside `weighted_cross_entropy_loss` (reverted between runs, timed via cross-platform Python).
    - Deterministic 1-epoch CPU (`Device::flex().autodiff()`) baseline checkpoint SHA-256, `metrics.json` snapshot, and SHA-256 hashes of all 6 non-JSON report files via temporary `examples/durian_005_parity_driver.rs` writing to canonical `--out-dir /tmp/durian_005_run` (see [quickstart.md](./quickstart.md) Step 1.4 & [contracts/training-public-api.md](./contracts/training-public-api.md) §4).
2. Create `scripts/verify_training_modules.py` implementing all 5 gates in [contracts/training-public-api.md](./contracts/training-public-api.md) Section 3.
3. Run `python3 scripts/verify_training_modules.py` against the current codebase and confirm it FAILS (Red — monolith exists and exceeds 800 lines).

### Phase B: Extract Layer 0 & Layer 1 Submodules + Co-Located Unit Tests

Covers `FR-001`, `FR-005`, `FR-006`, `FR-007`, `FR-009`.

1. Create Layer 0 leaf submodules (0 intra-`training` production dependencies):
    - `src/training/types.rs` (9 structs + 3 unit tests)
    - `src/training/optim.rs` (4 public items + 2 `pub(super)` helpers + 6 unit tests)
    - `src/training/loss.rs` (`weighted_cross_entropy_loss` + 3 unit tests)
    - `src/training/aggregation.rs` (`aggregate_recording_probas`, `aggregate_recording_probabilities` + 3 unit tests)
    - `src/training/visualization/fonts.rs` (`pub(super) fn glyph_5x7` extracted from `render_confusion_matrix_png`)
2. Create Layer 1 primitive submodules (depending only on Layer 0 via explicit `super::` imports):
    - `src/training/metrics.rs` (`ConfusionMatrix3x3` + 2 unit tests)
    - `src/training/extraction.rs` (`extract_tap_samples_from_waveform`, `extract_dataset_tap_samples` + 2 unit tests)
    - `src/training/batch.rs` (`collate_tap_batch`, `compute_channel_norm_stats`, `collate_tap_batch_3ch` + 5 unit tests)
    - `src/training/visualization/svg.rs` (`pub(super) fn render_confusion_matrix_svg`)
    - `src/training/visualization/png.rs` (`pub(super) fn render_confusion_matrix_png` calling `super::fonts::glyph_5x7`, plus private `encode_rgb_png`)

### Phase C: Extract Layer 2–5 Submodules & Switch Over Public Facade (Layer 6)

Covers `FR-001`, `FR-002`, `FR-005`, `FR-006`, `FR-007`, `FR-009`, `FR-010`.

1. Create Layer 2–3 composite service submodules:
    - Layer 2: `src/training/visualization/mod.rs` (private `mod fonts; mod png; mod svg;` + `pub(super)` re-exports) and `src/training/evaluation.rs` (`pub(super) fn evaluate_model_with_details`, `pub fn evaluate_model`)
    - Layer 3: `src/training/reports.rs` (`export_training_reports` + 1 unit test)
2. Create Layer 4 & Layer 5 orchestration submodules:
    - Layer 4: `src/training/trainer.rs` (`train_model_on_splits` + 5 unit tests)
    - Layer 5: `src/training/pipeline.rs` (`verify_cross_platform_anti_leakage`, `run_platform_training` + 5 unit tests)
3. Create Layer 6 facade `src/training/mod.rs`:
    - Comprehensive module-level `//!` rustdoc containing all 4 mandatory architectural documentation sections (`FR-010`).
    - 12 private `mod` declarations (zero `pub mod`).
    - Explicit `pub use` re-exports achieving exact set equality with all 27 public symbols per [contracts/training-public-api.md](./contracts/training-public-api.md) Section 1.2.
4. Remove `src/training.rs` so Rust resolves `pub mod training;` from `src/training/mod.rs`.

### Phase D: Verification, Parity, CI Wiring & Non-Regression Gates (Green Phase)

Covers `SC-001` through `SC-008`, `FR-011`, and all Constitution Pre-Merge Quality Gates.

1. Run `python3 scripts/verify_training_modules.py` — verify exit code `0` (Green: 16 files, max `<= 800` physical prod lines, 0 `pub mod`, exact 27/27 `pub use` set equality, 4 required `mod.rs` doc sections, 0 cycles, 0 upward/same-layer violations across Layers `0..=6`, 0 visualization boundary violations, 0 emojis/decorative separators) and wire the script into the CI/pre-merge workflow (`FR-005`, `SC-007`).
2. Run `cargo test --all` — verify 0 failures and exact parity with `BASELINE_TEST_COUNT` (all 35 relocated unit tests + external tests + doctests passing).
3. Run isolated pure-logic submodule test commands (`types`, `optim`, `loss`, `aggregation`, `metrics`, `batch`) and verify in-harness execution duration `< 100 ms` (`US-3`).
4. Run `cargo bench --bench training_benchmarks -- --baseline durian005_pre` (asserting zero benchmarks flagged `Performance has regressed` / median delta `<= +5%` on idle host, `SC-008`, `Constitution §IV`), `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`.
5. Verify `git diff --name-only -- src/lib.rs src/main.rs benches/ tests/ Cargo.toml Cargo.lock` is empty and no untracked temporary parity driver remains.
6. Run the deterministic 1-epoch CPU training validation via temporary `examples/durian_005_parity_driver.rs` targeting the same canonical `--out-dir /tmp/durian_005_run`, assert identical SHA-256 for `best_model.mpk` AND all 6 non-JSON report files plus `0` differences in non-volatile `metrics.json` fields (`SC-003`), then delete `examples/durian_005_parity_driver.rs`.
7. Measure post-refactoring median-of-3 warm incremental `cargo check --all-targets` and `cargo build --release` timings after applying/reverting the identical minimal functional edit in `src/training/loss.rs` and assert `<= 1.05 * baseline` (`SC-001`).

## Complexity Tracking

> No Constitution Check violations exist. All design choices simplify the codebase, strictly adhere to the single-crate constraint, and add zero external dependencies.
