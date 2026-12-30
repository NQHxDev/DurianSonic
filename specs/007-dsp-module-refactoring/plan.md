# Implementation Plan: DSP Module Refactoring

**Branch**: `007-dsp-module-refactoring` | **Date**: 2026-12-21 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/007-dsp-module-refactoring/spec.md`

## Summary

Decompose the monolithic `src/dsp.rs` (2,518 total physical lines: 1,295 production lines + 1,223 co-located unit-test lines containing 68 `#[test]` functions, 20 top-level public items [4 structs + 16 functions], 6 public inherent methods, 1 associated constant, and 22 rustdoc examples [21 runnable + 1 `no_run`]) into a cohesive, flat, strictly layered, facade-encapsulated `src/dsp/` module directory (6 `.rs` files; zero nested subdirectories and zero non-`.rs` files) inside the existing single `durian-sonic` Rust crate, with zero breaking public API changes, zero added Cargo dependencies, consolidated single-pass Log-Mel projection, explicit allowed-edge base-stage isolation, and verified deterministic numerical and 3-class bidirectional serialization parity:

1. **Strict 3-Layer Flat Submodule Architecture with Explicit Allowed-Edge Isolation (`FR-001`, `FR-003`, `FR-007`, `SC-005`, `SC-006`)**: Split responsibilities 1-to-1 across 5 focused domain submodules (`audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs`, `physics.rs`) plus 1 unified facade `mod.rs` (6 physical `.rs` files; zero nested subdirectories, zero non-`.rs` files, zero unmapped `.rs` test-helper files). Every file stays well below the strict `<= 500` physical production-line ceiling (counted outside every simple or compound test-gated block/item; largest is `spectrogram.rs` at ~320 lines with ~180 lines of margin). All four standalone Layer 0 stages (`audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs`) remain completely mutually isolated (`ALLOWED_PROD_EDGES = set()`), and Layer 1 composed extraction (`physics.rs`) may depend exclusively on `spectrogram.rs` in production code (catching indirect facade-re-export bypasses via `super::<sym>`, `crate::dsp::<sym>`, and `durian_sonic::dsp::<sym>`).
2. **100% Public Facade Encapsulation & Consolidated Log-Mel Projection (`FR-002`, `FR-004`, `FR-010`, `SC-004`)**: Declare all 5 child submodules strictly private (`mod <name>;`, zero `pub mod` or `pub(...) mod`) inside `src/dsp/mod.rs`; document all 4 mandatory case- and level-sensitive level-2 Markdown overview sections plus all 5 domain submodule filenames in `src/dsp/mod.rs`; ban `pub(self)`, `pub(crate)`, `pub(in ...)`, non-baseline bare `pub` items, and `pub` fields/methods on private internal structs; consolidate duplicated Log-Mel projection and dynamic-range dB compression logic into a single `pub(super) fn project_power_to_log_mel` helper in `src/dsp/spectrogram.rs` preserving single-pass STFT execution and exact baseline degenerate-input semantics; and enforce exact 20-symbol public interface set equality via explicit named `pub use` re-exports (assigning non-name API attributes to compiler checks, unmodified callers/tests/parity driver, and contract review) so `src/lib.rs`, `src/augment.rs`, `src/training/*`, `benches/`, and `tests/` remain 100% unmodified.
3. **Verbatim Unit Test Relocation, Normalized Equivalence & Strict Baseline Freeze (`FR-008`, `SC-002`)**: Relocate all 68 existing `#[test]` functions from `src/dsp.rs` verbatim into `#[cfg(test)] mod tests` blocks inside all 5 owning submodules (`audio_io.rs`: 13, `onset.rs`: 17, `spectrogram.rs`: 13, `physics.rs`: 10, `dynamic.rs`: 15), verified objectively by normalized test-body equivalence inspection (`GATE-TEST-EQUIV`, permitting only internal sibling-reference updates and decorative comment separator removal). Add 0 new unit tests or runnable doctests and remove 0 tests; execute final `cargo test --all`, `cargo clippy`, `cargo doc`, and `cargo test --doc` strictly **after** deleting the temporary parity driver (`post_total_tests == BASELINE_TEST_COUNT`, `0` failures, `0` ignored drift, with early-return real-audio skips reporting as passing).
4. **Permanent CI Governance & Cross-Platform Pre-Merge Acceptance Gates (`FR-005`, `FR-006`, `FR-009`, `FR-011`, `SC-001`, `SC-003`, `SC-006`, `SC-008`)**: Add a cross-platform, zero-dependency 5-gate (+ `GATE-TOOLING`) static architectural audit script (`scripts/verify_dsp_modules.py`, supporting both 4-field text with `delta=n/a` and `--json` with `"metric_delta": null`, POSIX path normalization, and explicit UTF-8 fail-closed decoding) wired permanently into `.github/workflows/ci.yml` (`dsp-arch-audit` job added to `build.needs`) and `Makefile` (`arch-audit`). Pair with cross-platform pre-merge acceptance gates using OS-provided temporary directories (`tempfile.gettempdir()`), clean-tree pre-check, guaranteed `try ... finally` recovery/cleanup, full 16-function + 2-conversion + edge-case numerical parity + per-file SHA-256 real-audio drift check + 3-class LF-normalized bidirectional `ChannelNormStats` parity (`pre -> post` and `post -> pre` with 4-stage diagnostic isolation), fail-closed warm incremental build-time comparison (`<= +5%` and fail-closed if retry spread `> 10%`), fail-closed Criterion `dsp_pipeline` benchmark gating (`<= +5%` median delta and `< 4.0 ms`, failing closed on non-zero suite exits or missing/stale/malformed estimate JSON), and fail-closed pre-merge workspace hygiene guard (`GATE-HYGIENE-PREMERGE`).

## Technical Context

**Language/Version**: Rust Edition 2021 (verified toolchain: `rustc 1.100.1`, `cargo 1.100.1`; compatible with stable Rust 1.70+) + Python 3 (verified `Python 3.14.5`, standard library only for cross-platform `scripts/verify_dsp_modules.py` and pre-merge validation commands)

**Primary Dependencies**: Existing locked crates in `Cargo.toml` — `symphonia 0.6.1` (`aac`, `alac`, `isomp4`, `pcm`, `wav`), `rubato 5.1.1`, `realfft 3.5.1`, `ndarray 0.17.2`, `serde 1.0.230`, `serde_json 1.0.157` (locked deterministic `ryu` float serialization), `sha2 0.11.3` (optional real-audio SHA-256 drift verification in temporary parity driver), `anyhow 1.0.105`, plus dev-dependencies `criterion 0.8.2`, `approx 0.7.0`, `tempfile 3.27.0` (**zero new dependencies added**)

**Storage**: Local filesystem read-only audio inputs (`.m4a` AAC-LC and `.wav` PCM via `symphonia`), JSON serialization schema for `ChannelNormStats` (`mean: [f32; 3]`, `std: [f32; 3]`, 100% unchanged), and transient OS-provided temporary directory (`tempfile.gettempdir()`) for pre-merge validation artifacts

**Testing**: `cargo test --all` (library unit tests including all 68 relocated DSP tests, CLI binary tests in `src/main.rs`, integration tests in `tests/integration_test.rs`, and all rustdoc doctests including 22 DSP doctests — executed strictly after deleting the temporary parity driver), normalized test-body equivalence inspection (`GATE-TEST-EQUIV`), `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `cargo test --doc`, `cargo bench --bench training_benchmarks`, and permanent 5-gate `python3 scripts/verify_dsp_modules.py`

**Target Platform**: Cross-platform developer workstations and CI (macOS Apple Silicon/Intel, Linux `ubuntu-latest`, Windows) — enforced via POSIX forward-slash path normalization (`Path.as_posix()`), explicit UTF-8 decoding, portable `time.perf_counter()` timing, and OS-provided temp directories (`tempfile.gettempdir()`)

**Project Type**: Single-crate Rust library + CLI binary + Criterion benchmark suite (`durian-sonic`)

**Performance Goals**:

- **Incremental Build-Time Non-Regression (`FR-006`, `SC-001`)**: Under mandatory comparability preconditions (identical `rustc`/`cargo` version, identical profile flags, same idle AC-powered host, zero unrelated code/dependency changes) and independent cache warmup for both profiles, the median of 3 warm incremental `cargo check --all-targets` and `cargo build --release` runs (after a minimal functional edit inside Layer 1 leaf `src/dsp/physics.rs`, reverted in `try ... finally`) MUST NOT exceed the pre-refactoring monolith baseline by more than `5%`. At most 1 clean idle-host retry is permitted if single-run spread exceeds `10%`, and persistent retry spread `> 10%` **fails closed**.
- **Single-Pass DSP Latency & Benchmark Non-Regression (`FR-004`, `FR-009`, `SC-008`, `Constitution §IV`)**: Under identical comparability preconditions, all 4 workspace benchmark suites in `benches/training_benchmarks.rs` MUST build and execute cleanly without modification (failing closed on any non-zero exit or missing/stale/malformed Criterion estimate JSON). The `dsp_pipeline` benchmark group (`dsp_extract_tap_features`, `dsp_extract_tap_impulses`) passes when `median delta <= +5.0%` vs `durian007_pre` AND `dsp_pipeline/dsp_extract_tap_features` median latency is strictly `< 4.0 ms` (`< 4_000_000 ns`). Trigger at most 1 clean idle AC-powered confirmation run **only** when either quantitative threshold (`median delta > +5.0%` or `>= 4.0 ms`) is exceeded (ignoring sub-5% `p < 0.05` statistical-significance noise flags).
- **Qualitative Non-Gating Outcomes (`SC-007`, `US-1 AS-3`, `US-5 AS-1`)**: `< 10s` responsibility lookup, `< 2m` subsystem comprehension, and reduced parallel merge conflicts are tracked via structural proxies (`<= 500` prod lines/file, 1-to-1 responsibility catalog, and 4-section `src/dsp/mod.rs` overview header).

**Constraints**:

- **Single Crate Only (`FR-006`)**: Keep all DSP submodules inside `src/dsp/` within `durian-sonic` (zero Cargo workspace split, zero `Cargo.toml` / `Cargo.lock` changes).
- **Strict Flat Layout & Submodule Size (`FR-001`, `SC-005`)**: Flat `src/dsp/` directory (zero nested subdirs, zero non-`.rs` files, zero unmapped `.rs` files); every `.rs` file MUST contain `<= 500` physical production lines outside simple (`#[cfg(test)]`) or compound (`#[cfg(all(test, ...))]`) test-gated blocks and standalone test-gated helper items (multiple per file supported).
- **Zero Breaking API Changes & Strict Encapsulation (`FR-002`, `SC-004`)**: Exact 20-symbol set equality via explicit named `pub use` in `src/dsp/mod.rs` (zero missing, zero extra, zero glob `pub use ...::*`); zero `pub mod` / `pub(...) mod`; zero `pub(self)`, `pub(crate)`, or `pub(in ...)`; zero non-baseline bare `pub` items; zero `pub` fields/methods on private internal structs (`pub` members ONLY on the 4 baseline public structs); consolidated `project_power_to_log_mel` strictly `pub(super)` in `src/dsp/spectrogram.rs`; exact case- and level-sensitive 4 overview headings & 5 catalog entries; frozen fields/order/derives/traits/constants/methods/signatures/error-contexts/rustdoc/22 doctests; zero diffs on all unmodified external files.
- **Deterministic Numerical & 3-Class Bidirectional Serialization Parity (`FR-005`, `SC-003`)**: Clean-tree pre-check before capturing `BASELINE_COMMIT`; temporary standalone driver (`examples/durian_007_dsp_parity_driver.rs`, zero unit tests, zero runnable doctests, deleted before final tests/lint/doc, verified absent by `GATE-HYGIENE-PREMERGE`); covers all 16 public operations, both `From<&DspConfig>` conversions, happy-path + edge-case inputs, exact shape/length + non-vacuous empty-output + finiteness + `<= 1e-6` + exact onset indices, independent per-file optional real-audio evaluation with fail-closed presence/SHA-256 drift checks, and 3-class (`identity`, `trained_near_floor`, `invalid_validation_equivalence`) bidirectional `ChannelNormStats` verification with LF-normalized pretty-JSON byte equality, 4-stage diagnostic isolation, and guaranteed `try ... finally` rollback/worktree cleanup.
- **Strictly Acyclic 3-Layer DAG, Bypass Detection & Source Hygiene (`FR-007`, `SC-006`)**: `0` cycles in `prod_graph` and independent `test_graph`; strict downward production layering `layer(src) > layer(dst)` across Layers `0..=2`; mutual isolation among all four Layer 0 stages; Layer 1 `physics.rs` restricted exclusively to `spectrogram.rs` in production code; catches `super::<sym>`, `crate::dsp::<sym>`, and `durian_sonic::dsp::<sym>` bypasses via `SYMBOL_OWNER_MAP`; `0` intra-DSP production wildcard imports of any form; `0` decorative separators on non-doc line (`//`) or non-doc block (`/* */`) comments (exempting doc comments `//!`, `///`, `/*! */`, `/** */`); `0` banned Unicode emojis (permitting non-emoji mathematical/prose symbols such as `→`); fail-closed `GATE-TOOLING` on unreadable/non-UTF-8 files, invalid CLI flags, or `--max-lines <= 0`.

**Scale/Scope**: Replace 1 monolithic file (`src/dsp.rs`, 2,518 lines) with 6 files under `src/dsp/` (~1,472 production lines + ~1,260 co-located test lines, max ~320 production lines/file), add 1 permanent cross-platform static audit script (`scripts/verify_dsp_modules.py`), and wire it into `.github/workflows/ci.yml` and `Makefile`. Zero modifications to any other Rust source, test, benchmark, or Cargo manifest file.

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle               | Pre-Research Status | Post-Design Status | Compliance Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| :------------------------------------- | :-----------------: | :----------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I. Clean Code Excellence**           |        PASS         |        PASS        | Monolith replaced cleanly by 5 single-responsibility private submodules + explicit 20-symbol `pub use` facade (`mod.rs`), zero bypass shims, zero `pub mod`, zero `pub(self)`/`pub(crate)`/`pub(in ...)` widening (`pub(super)` only for `project_power_to_log_mel`), zero `pub` members on private internal structs, zero intra-DSP production wildcard imports, zero emojis, and consolidated Log-Mel compression eliminating duplicated projection logic (`FR-004`). Pre-existing `anyhow::Result` return types on audio I/O and `ChannelNormStats::validate` are preserved verbatim per `FR-002` & `Assumptions` and tracked in Complexity Tracking below per `Constitution §Governance`.                                        |
| **II. Test-First Development**         |        PASS         |        PASS        | Red-Green-Refactor enforced via pre-refactoring baseline capture + `scripts/verify_dsp_modules.py` architectural gate (written first, fails Red on monolith & invalid CLI flags, passes Green once modularized `<= 500` lines/file with 0 cycles, explicit allowed-edge isolation, and exact 20-symbol parity). All 68 existing unit tests are relocated verbatim across all 5 domain submodules (`audio_io`: 13, `onset`: 17, `spectrogram`: 13, `physics`: 10, `dynamic`: 15) and verified by `GATE-TEST-EQUIV` + `GATE-TESTS` strictly after deleting the temporary parity driver (`post_total_tests == BASELINE_TEST_COUNT`, `0` ignored drift). Deferred direct tests for private `project_power_to_log_mel` are tracked below. |
| **III. Audio Quality Standards**       |        PASS         |        PASS        | Zero changes to DSP math, sample-rate conversion (`rubato` anti-aliasing), Mel filterbank Slaney normalization, epsilon floors, degenerate-input semantics, or numerical clamping; explicit numerical precision (`<= 1e-6`, `0` `NaN`/`Inf`, exact shapes, non-vacuous empty outputs, exact onset sample indices) is verified across all 16 public operations, both config conversions, edge-case synthetic inputs, and independently validated optional `.m4a`/`.wav` recordings with SHA-256 drift guards (`FR-005`, `SC-003`).                                                                                                                                                                                                    |
| **IV. Performance Requirements**       |        PASS         |        PASS        | Compile-time-only module restructuring inside the single `durian-sonic` crate plus single-pass STFT preservation via `project_power_to_log_mel` (`FR-004`) incurs zero runtime overhead; Criterion `dsp_pipeline` benchmark non-regression (`<= +5.0%` median delta and `dsp_extract_tap_features < 4.0 ms`, fail-closed on non-zero suite exits or missing/stale/malformed artifacts, `FR-009`, `SC-008`) and warm incremental build-time non-regression (`<= +5.0%` and fail-closed on retry spread `> 10.0%`, `FR-006`, `SC-001`) are explicitly gated under verified toolchain/host comparability preconditions.                                                                                                                 |
| **V. Documentation & Maintainability** |        PASS         |        PASS        | `src/dsp/mod.rs` includes all 4 mandatory case- and level-sensitive overview documentation sections plus all 5 domain submodule catalog entries (`FR-010`); all existing public rustdoc comments and all 22 doctests (21 runnable + 1 `no_run`) are preserved verbatim with zero warnings (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`); `0` non-doc line/block decorative separators and `0` Unicode emojis are enforced permanently in CI; architectural rationale is documented in `specs/007-dsp-module-refactoring/` and `src/dsp/mod.rs`, with legacy `docs/` path updates explicitly excluded in `spec.md` `Assumptions` and tracked below per `Constitution §Governance`.                      |

**Gate Evaluation**: All 5 constitutional gates PASS both pre-research and post-design, with all 3 approved scope deferrals explicitly reconciled between `spec.md` (`Assumptions`) and Complexity Tracking below per `Constitution §Governance`.

## Project Structure

### Documentation (this feature)

```text
specs/007-dsp-module-refactoring/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 codebase audit & design decisions
├── data-model.md                        # Phase 1 module inventory, 3-layer DAG, test & baseline models
├── quickstart.md                        # Phase 1 cross-platform runnable validation guide
├── contracts/
│   └── dsp-public-api.md                # Phase 1 20-item public API, helper, audit & pre-merge gate contracts
├── checklists/
│   ├── requirements.md                  # Spec quality checklist
│   └── release-gate.md                  # Reviewer-owned release-gate requirements-quality checklist
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root)

```text
Cargo.toml                               # UNCHANGED (zero new dependencies)
Cargo.lock                               # UNCHANGED
.github/workflows/ci.yml                 # MODIFIED: add dsp-arch-audit job (actions/setup-python@v7) and include it in build.needs
Makefile                                 # MODIFIED: run verify_dsp_modules.py in arch-audit target & update help text
scripts/
├── prepare_mobilenetv4_weights.sh       # UNCHANGED
├── verify_training_modules.py           # UNCHANGED
├── verify_model_modules.py              # UNCHANGED
└── verify_dsp_modules.py                # NEW: cross-platform zero-dependency 5-gate (+ GATE-TOOLING) static audit
src/
├── lib.rs                               # UNCHANGED (`pub mod dsp;`)
├── main.rs                              # UNCHANGED
├── config.rs                            # UNCHANGED
├── dataset.rs                           # UNCHANGED
├── augment.rs                           # UNCHANGED (imports via crate::dsp::*)
├── model/                               # UNCHANGED
├── training/                            # UNCHANGED (imports via crate::dsp::*)
└── dsp/                                 # REPLACES src/dsp.rs (flat dir: 0 subdirs, 0 non-.rs files; monolith deleted)
    ├── mod.rs                           # Layer 2: 4 case/level-sensitive overview doc sections, 5 private `mod` decls, exact 20 explicit `pub use` (~130L, 0 tests)
    ├── audio_io.rs                      # Layer 0: resample_mono, decode_audio_to_mono (~196L, 13 tests)
    ├── onset.rs                         # Layer 0: ImpulseConfig, normalize_peak, detect_onset_centers, extract_tap_impulses (~254L, 17 tests)
    ├── spectrogram.rs                   # Layer 0: SpectrogramConfig, compute_power_spectrogram, hz_to_mel, mel_to_hz, build_mel_filterbank, pub(super) project_power_to_log_mel, compute_log_mel_spectrogram (~320L, 13 tests)
    ├── dynamic.rs                       # Layer 0: compute_delta, build_3ch_spectrogram, normalize_3ch_spectrogram, ChannelNormStats (~268L, 15 tests)
    └── physics.rs                       # Layer 1: TapFeatures, extract_physics_features_from_power_spec, extract_physics_features, extract_tap_features (~304L, 10 tests)
benches/
└── training_benchmarks.rs               # UNCHANGED (imports via durian_sonic::dsp::*)
tests/
└── integration_test.rs                  # UNCHANGED
```

**Structure Decision**: Replace `src/dsp.rs` directly with the flat `src/dsp/` directory inside the single `durian-sonic` crate (no Cargo workspace split, no nested subdirectories, no non-`.rs` files). Rust resolves `pub mod dsp;` in `src/lib.rs` seamlessly to `src/dsp/mod.rs` once `src/dsp.rs` is deleted. Organizing the 5 domain submodules across 2 production layers (`Layer 0`: mutually isolated `audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs`; `Layer 1`: composed `physics.rs` depending solely on `spectrogram.rs`) behind `Layer 2` unified facade `mod.rs` maps 1-to-1 to `FR-003`, consolidates Log-Mel projection cleanly into `spectrogram.rs` (`pub(super) fn project_power_to_log_mel`), keeps every file at most ~320 physical production lines (~180+ lines below the 500-line ceiling), and gives every domain submodule its own co-located unit test suite.

## Implementation Phases

### Phase A: Pre-Refactoring Baseline & Permanent Audit Gate (Red Phase)

Covers `FR-005`, `FR-006`, `FR-008`, `FR-009`, `FR-011`, `SC-001`, `SC-002`, `SC-003`, `SC-005`, `SC-006`, `SC-008`, `Constitution §II`.

1. Capture pre-refactoring baselines into the OS-provided temporary directory (`Path(tempfile.gettempdir()) / "durian_007_validation"`) before modifying `src/dsp.rs` (see [quickstart.md](./quickstart.md) Step 1):
    - Run fail-closed clean working tree check (`git status --porcelain`), then record `baseline_commit`, `rustc --version`, `cargo --version`, and exact `BASELINE_TEST_COUNT` (`passed`, `failed`, `ignored`) from `cargo test --all` with zero temporary drivers present.
    - Save Criterion benchmark baseline `durian007_pre` via `cargo bench --bench training_benchmarks -- --save-baseline durian007_pre`.
    - Record median-of-3 warm incremental `cargo check --all-targets` and `cargo build --release` build times after independent cache warmups and a minimal functional edit inside `extract_physics_features_from_power_spec` (reverted via `try ... finally`, max 1 retry if spread `> 10%`, failing closed if retry spread still `> 10%`).
    - Create temporary `examples/durian_007_dsp_parity_driver.rs` (zero `#[test]` functions, zero runnable doctests) and run `--mode export` to capture deterministic reference outputs across all 16 public operations, both `From<&DspConfig>` conversions, edge-case inputs, 3-class `ChannelNormStats` fixtures, and independent per-file optional real-audio manifests with SHA-256 digests.
2. Implement cross-platform, zero-dependency `scripts/verify_dsp_modules.py` enforcing all 5 gates + `GATE-TOOLING` defined in [contracts/dsp-public-api.md](./contracts/dsp-public-api.md) §3 (`GATE-TOOLING`, `GATE-LAYOUT`, `GATE-SIZE`, `GATE-FACADE`, `GATE-ACYCLIC`, `GATE-HYGIENE`), emitting 4-field text (`delta=n/a` when non-numeric) and `--json` (`"metric_delta": null` when non-numeric) diagnostics with POSIX-normalized paths.
3. Run `python3 scripts/verify_dsp_modules.py` (against monolith) and `python3 scripts/verify_dsp_modules.py --max-lines 0 --json` and confirm both FAIL closed with exit code `1` (Red).

### Phase B: Extract Layer 0 Standalone Base Submodules + Co-Located Unit Tests

Covers `FR-001`, `FR-003`, `FR-004`, `FR-007`, `FR-008`.

1. Create all four Layer 0 mutually isolated base submodules (zero intra-`dsp` production dependencies):
    - `src/dsp/audio_io.rs`: `resample_mono`, `decode_audio_to_mono` + 13 relocated unit tests.
    - `src/dsp/onset.rs`: `ImpulseConfig` (with `Default`, `From<&DspConfig>`, `window_samples`, `pre_onset_samples`, `min_gap_samples`), `normalize_peak`, `detect_onset_centers`, `extract_tap_impulses` + 17 relocated unit tests (importing `super::super::audio_io::decode_audio_to_mono` inside `#[cfg(test)]` only for the 2 real-audio tests).
    - `src/dsp/spectrogram.rs`: `SpectrogramConfig` (with `Default`, `From<&DspConfig>`, `num_freq_bins`), `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz`, `build_mel_filterbank`, consolidated `pub(super) fn project_power_to_log_mel` (preserving exact `f32` operation order and degenerate-input semantics), `compute_log_mel_spectrogram` delegating to `project_power_to_log_mel` + 13 relocated unit tests.
    - `src/dsp/dynamic.rs`: `compute_delta`, `build_3ch_spectrogram`, `normalize_3ch_spectrogram`, `ChannelNormStats` (with `STD_FLOOR`, `identity`, `validate`) + 15 relocated unit tests.

### Phase C: Extract Layer 1 Composed Submodule & Switch Over Layer 2 Unified Facade

Covers `FR-001`, `FR-002`, `FR-003`, `FR-004`, `FR-007`, `FR-008`, `FR-010`.

1. Create Layer 1 composed physics/dual-branch submodule:
    - `src/dsp/physics.rs`: imports exclusively `super::spectrogram::{compute_power_spectrogram, project_power_to_log_mel, SpectrogramConfig}` in production code; defines `TapFeatures`, `extract_physics_features_from_power_spec`, `extract_physics_features`, and single-pass `extract_tap_features` (calling `compute_power_spectrogram` once, then `project_power_to_log_mel` and `extract_physics_features_from_power_spec`) + 10 relocated unit tests (importing sibling test utilities inside `#[cfg(test)]` only).
2. Create Layer 2 unified public facade `src/dsp/mod.rs` containing all 4 mandatory case- and level-sensitive level-2 Markdown overview documentation sections + all 5 domain submodule catalog entries (`FR-010`), 5 strictly private `mod` declarations, and exact 20 explicit named `pub use` re-exports; delete `src/dsp.rs`.

### Phase D: Permanent CI Wiring & Full Pre-Merge Verification (Green Phase)

Covers `FR-005`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `FR-011`, `SC-001`–`SC-008`.

1. Wire permanent CI checks into `.github/workflows/ci.yml` and `Makefile`:
    - Add `dsp-arch-audit` job to `.github/workflows/ci.yml` using `actions/checkout@v7` and `actions/setup-python@v7` (`python-version: '3.x'`, matching `training-arch-audit` and `model-arch-audit`) running `python3 scripts/verify_dsp_modules.py`, and add `dsp-arch-audit` to `build.needs`.
    - Add `python3 scripts/verify_dsp_modules.py` to `Makefile`'s `arch-audit` target and update `help`.
2. Run permanent architectural audit (`quickstart.md` Step 3.1):
    - `python3 scripts/verify_dsp_modules.py`, `python3 scripts/verify_dsp_modules.py --json`, and `make arch-audit` -> exit `0` (Green).
3. Run deterministic numerical & 3-class bidirectional serialization parity gate, THEN delete temporary driver (`quickstart.md` Step 3.2):
    - Forward (`pre -> post`, `--mode verify-and-export`) AND true reverse (`post -> pre`, `--mode verify-reverse` inside temporary detached `git worktree` at `BASELINE_COMMIT`), wrapped in `try ... finally` guaranteeing forced worktree removal/pruning AND deleting `examples/durian_007_dsp_parity_driver.rs` **strictly before** Step 4 below.
4. Run final full test suite, normalized test-body equivalence, formatting, lint, and documentation checks (`quickstart.md` Step 3.3, strictly after driver deletion):
    - `cargo fmt --all -- --check`
    - `cargo clippy --all-targets -- -D warnings`
    - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`
    - `GATE-TESTS`: `cargo test --all` (exact summed `BASELINE_TEST_COUNT` match, `0` failures, `0` ignored drift)
    - `GATE-TEST-EQUIV`: normalized test-body equivalence across all `68 / 68` relocated unit tests against `BASELINE_COMMIT:src/dsp.rs`
    - Isolated per-submodule `cargo test --lib dsp::<submod>::tests` runs across all 5 submodules (`13 + 17 + 13 + 10 + 15 = 68`).
5. Run warm incremental build-time comparison, fail-closed Criterion benchmark gate, and pre-merge hygiene guard (`quickstart.md` Steps 3.4–3.6):
    - `GATE-BUILD-TIME`: identical toolchain check, independent warmups, `try ... finally` edit reversion on Layer 1 leaf `src/dsp/physics.rs`, fail-closed if retry spread `> 10.0%` or median delta `> +5.0%`.
    - `GATE-BENCH`: identical toolchain check, all 4 workspace benchmark suites exit `0`, fail-closed on missing/stale/malformed estimate JSON, quantitative-only confirmation trigger (`median delta > +5.0%` or `dsp_extract_tap_features >= 4.0 ms`), ignoring sub-5% `p < 0.05` noise flags.
    - `GATE-HYGIENE-PREMERGE`: confirm zero tracked/untracked temporary parity drivers, zero temporary-path references outside `specs/`, zero unintended diffs on all external files, and clean up OS temp workspace.

## Requirements & Success Criteria Traceability Matrix

| Spec ID  | Implementation Phase(s)    | Contract Reference                                                        | Data Model Reference                      | Quickstart Verification Step                                      |
| :------- | :------------------------- | :------------------------------------------------------------------------ | :---------------------------------------- | :---------------------------------------------------------------- |
| `FR-001` | Phases A, B, C             | [contracts/dsp-public-api.md §3.2](./contracts/dsp-public-api.md)         | [data-model.md §1](./data-model.md)       | Steps 2, 3.1 (`GATE-LAYOUT`, `GATE-SIZE`)                         |
| `FR-002` | Phases A, C, D             | [contracts/dsp-public-api.md §1, §3.2](./contracts/dsp-public-api.md)     | [data-model.md §2](./data-model.md)       | Steps 3.1, 3.2, 3.3, 3.6                                          |
| `FR-003` | Phases B, C                | [contracts/dsp-public-api.md §1.2–1.3](./contracts/dsp-public-api.md)     | [data-model.md §1–2](./data-model.md)     | Steps 3.1, 3.3                                                    |
| `FR-004` | Phases B, C                | [contracts/dsp-public-api.md §2](./contracts/dsp-public-api.md)           | [data-model.md §2, §4.1](./data-model.md) | Steps 3.2, 3.3, 3.5                                               |
| `FR-005` | Phases A, D                | [contracts/dsp-public-api.md §4.1, §4.5](./contracts/dsp-public-api.md)   | [data-model.md §5](./data-model.md)       | Steps 1.1, 1.4, 3.2, 3.6 (`GATE-PARITY`, `GATE-HYGIENE-PREMERGE`) |
| `FR-006` | Phases A, D                | [contracts/dsp-public-api.md §1.4, §4.3](./contracts/dsp-public-api.md)   | [data-model.md §5](./data-model.md)       | Steps 1.3, 3.4, 3.6 (`GATE-BUILD-TIME`)                           |
| `FR-007` | Phases A, B, C, D          | [contracts/dsp-public-api.md §3.2](./contracts/dsp-public-api.md)         | [data-model.md §3](./data-model.md)       | Steps 2, 3.1 (`GATE-ACYCLIC`, `GATE-HYGIENE`)                     |
| `FR-008` | Phases A, B, C, D          | [contracts/dsp-public-api.md §4.1–4.2](./contracts/dsp-public-api.md)     | [data-model.md §4](./data-model.md)       | Steps 1.1, 3.2, 3.3 (`GATE-TESTS`, `GATE-TEST-EQUIV`)             |
| `FR-009` | Phases A, D                | [contracts/dsp-public-api.md §4.4](./contracts/dsp-public-api.md)         | [data-model.md §5](./data-model.md)       | Steps 1.2, 3.5 (`GATE-BENCH`)                                     |
| `FR-010` | Phases C, D                | [contracts/dsp-public-api.md §1.5, §3.2](./contracts/dsp-public-api.md)   | [data-model.md §1–2](./data-model.md)     | Step 3.1 (`GATE-FACADE`)                                          |
| `FR-011` | Phases A, D                | [contracts/dsp-public-api.md §3.1–3.2, §4](./contracts/dsp-public-api.md) | [data-model.md §5](./data-model.md)       | Steps 2, 3.1–3.6 (all 4-field & `--json` gates)                   |
| `SC-001` | Phases A, D                | [contracts/dsp-public-api.md §4.3](./contracts/dsp-public-api.md)         | [data-model.md §5](./data-model.md)       | Steps 1.3, 3.4                                                    |
| `SC-002` | Phases A, D                | [contracts/dsp-public-api.md §4.2](./contracts/dsp-public-api.md)         | [data-model.md §4](./data-model.md)       | Steps 1.1, 3.2, 3.3                                               |
| `SC-003` | Phases A, D                | [contracts/dsp-public-api.md §4.1, §4.5](./contracts/dsp-public-api.md)   | [data-model.md §5](./data-model.md)       | Steps 1.1, 1.4, 3.2, 3.6                                          |
| `SC-004` | Phases C, D                | [contracts/dsp-public-api.md §1](./contracts/dsp-public-api.md)           | [data-model.md §2](./data-model.md)       | Steps 3.1, 3.3, 3.6                                               |
| `SC-005` | Phases B, C, D             | [contracts/dsp-public-api.md §3.2](./contracts/dsp-public-api.md)         | [data-model.md §1](./data-model.md)       | Step 3.1 (`GATE-SIZE`)                                            |
| `SC-006` | Phases A, C, D             | [contracts/dsp-public-api.md §3](./contracts/dsp-public-api.md)           | [data-model.md §3](./data-model.md)       | Steps 2, 3.1 + CI `dsp-arch-audit`                                |
| `SC-007` | Phases B, C _(non-gating)_ | [contracts/dsp-public-api.md §1.5](./contracts/dsp-public-api.md)         | [data-model.md §1](./data-model.md)       | Structural proxies (`<= 500L`, catalog, 4 headings)               |
| `SC-008` | Phases A, D                | [contracts/dsp-public-api.md §4.4](./contracts/dsp-public-api.md)         | [data-model.md §5](./data-model.md)       | Steps 1.2, 3.5 (`GATE-BENCH`)                                     |

## Complexity Tracking

> Approved scope deferrals reconciled with `spec.md` (`Assumptions`) and tracked per `Constitution §Governance` (zero unjustified constitutional violations).

| Tracked Deferral / Exception                                                                                                                                                           | Why Needed During This Pure Structural Refactoring                                                                                                                                                                                                                                                  | Follow-Up Remediation Plan                                                                                                                 |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- |
| Indirect-only unit test coverage for private helper `spectrogram::project_power_to_log_mel` (`Constitution §II`, `FR-008`, `spec.md §Assumptions`)                                     | Strict baseline test-count freeze (`68 / 68` relocated verbatim, `0` tests added/removed) prevents masking behavioral drift; the helper is exercised directly through `compute_log_mel_spectrogram` and `extract_tap_features` tests (`test_extract_tap_features_single_pass_equivalence`, etc.).   | Add focused direct unit tests for `project_power_to_log_mel` edge cases (custom `top_db`, silence floor, zero-frame) in a follow-up PR.    |
| Preserved pre-existing `anyhow::Result` error types on `resample_mono`, `decode_audio_to_mono`, and `ChannelNormStats::validate` (`Constitution §I`, `FR-002`, `spec.md §Assumptions`) | Changing public return types or error signatures would break 100% backward compatibility (`SC-004`) for existing callers (`src/training/extraction.rs`, tests, doctests). Zero new `unwrap()`/`expect()` calls are introduced.                                                                      | Modernize library DSP error types with a dedicated `thiserror` `DspError` enum in a separate API evolution PR.                             |
| Deferring legacy `src/dsp.rs` path updates in `docs/TECHNICAL_DESIGN.md` and `docs/phases/PHASE_*.md` (`Constitution §V`, `spec.md §Assumptions`)                                      | Explicitly excluded out of scope in `spec.md` `Assumptions` so the structural refactoring diff remains tightly scoped to `src/dsp/`, `scripts/verify_dsp_modules.py`, and CI wiring, while authoritative architectural rationale lives in `specs/007-dsp-module-refactoring/` and `src/dsp/mod.rs`. | Update `src/dsp.rs` path references and add a `src/dsp/` module overview note to `docs/TECHNICAL_DESIGN.md` in a post-refactoring docs PR. |
