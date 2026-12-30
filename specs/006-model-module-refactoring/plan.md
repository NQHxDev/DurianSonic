# Implementation Plan: Model Module Refactoring

**Branch**: `006-model-module-refactoring` | **Date**: 2026-12-20 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/006-model-module-refactoring/spec.md`

## Summary

Decompose the monolithic `src/model.rs` (2,852 total physical lines: 1,641 production lines + 1,211 test lines containing 33 unit tests, 14 public items, 39 public inherent methods, 3 rustdoc examples, and 2 private helpers) into a cohesive, strictly layered, facade-encapsulated `src/model/` module directory (8 files) inside the existing single `durian-sonic` Rust crate, with zero breaking public API changes, zero added Cargo dependencies, consolidated internal checkpoint persistence, complete legacy CNN isolation, and verified bidirectional CPU inference/serialization parity:

1. **Strict 5-Layer Submodule Architecture (`FR-001`, `FR-003`, `FR-007`, `SC-005`, `SC-006`)**: Split responsibilities 1-to-1 across 7 focused domain submodules (`types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs`) plus 1 unified facade `mod.rs` (8 physical `.rs` files). Every file stays well under the strict `<= 500` physical production-line ceiling (largest is `mobilenetv4.rs` at ~418 lines with ~82 lines of margin), all production imports obey a strictly acyclic 5-layer DAG (`Layers 0..=4`, `layer(src) > layer(dst)` on every edge, 0 cycles), and `legacy_cnn.rs` is completely isolated from MobileNetV4, building blocks, shared MobileNetV4 types, and pretrained conversion logic.
2. **100% Public Facade Encapsulation & Consolidated Checkpoint Persistence (`FR-002`, `FR-004`, `FR-010`, `SC-004`)**: Declare all 7 child submodules strictly private (`mod <name>;`, zero `pub mod`) inside `src/model/mod.rs`, document all 4 mandatory architectural overview sections in `src/model/mod.rs`, consolidate duplicated `.mpk` save/load and atomic `.burnpack` temp-file persistence helpers into Layer 0 `src/model/checkpoint.rs` with `pub(super)` visibility only (never `pub(crate)`), preserve every existing public type/field/method/error semantics/rustdoc/doctest verbatim (updating `DurianAudioCnn`'s intra-doc link to `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)` for zero-warning rustdoc without coupling), and enforce exact 14-symbol public interface set equality via explicit `pub use` re-exports so `src/lib.rs`, `src/main.rs`, `src/training/*`, `benches/`, and `tests/` remain 100% unmodified.
3. **Verbatim Unit Test Relocation with Strict Baseline Freeze (`FR-008`, `SC-002`)**: Relocate all 33 existing `#[test]` functions from `src/model.rs` verbatim (updating internal `use` paths where needed and stripping only the 2 non-functional decorative comment separators at lines 1738 & 1740) into `#[cfg(test)] mod tests` blocks inside their 5 owning submodules (`blocks.rs`: 5, `backbone.rs`: 4, `legacy_cnn.rs`: 4, `pretrained.rs`: 9, `mobilenetv4.rs`: 11), adding 0 new unit tests or doctests and removing 0 tests (`post_total_tests == BASELINE_TEST_COUNT`). Indirect-only baseline coverage of `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead`, along with deferred public API doctests and library error-type modernization, are explicitly tracked per `Constitution §Governance`.
4. **Permanent CI Governance & Pre-Merge Refactoring Acceptance Gates (`FR-005`, `FR-006`, `FR-009`, `FR-011`, `SC-001`, `SC-003`, `SC-006`, `SC-008`)**: Add a zero-dependency 5-gate static architectural audit script (`scripts/verify_model_modules.py`) wired permanently into `.github/workflows/ci.yml` (`model-arch-audit` job with `actions/setup-python@v5`, alongside a new permanent `doc` CI job running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`, both listed in `build.needs`) and `Makefile` (`arch-audit`, `doc-check`, and `ci`), paired with pre-merge verification of warm incremental build times (`<= +5%`), fail-closed Criterion benchmark non-regression (`GATE-BENCH` wrapper over `cargo bench --bench training_benchmarks`), and deterministic CPU (`Device::flex()`, `dropout = 0.0`, `.freeze()`) bidirectional checkpoint/bundle reload (`pre -> post` AND `post -> pre` via a temporary detached baseline git worktree) plus 230-tensor pretrained conversion parity via a temporary standalone validation driver (`examples/durian_006_model_parity_driver.rs`, deleted before merge).

## Technical Context

**Language/Version**: Rust Edition 2021 (verified toolchain: `rustc 1.100.1`, `cargo 1.100.1`; compatible with stable Rust 1.70+) + Python 3 (for zero-dependency static architectural audit script `scripts/verify_model_modules.py`)

**Primary Dependencies**: Existing locked crates in `Cargo.toml` — `burn 0.22.1` (`std`, `optim`, `wgpu`, `flex`, `autodiff`, `store`), `serde 1.0.230`, `serde_json 1.0.157`, `anyhow 1.0.105`, `tracing 0.1.45`, plus dev-dependencies `criterion 0.8.2`, `approx 0.7.0`, `tempfile 3.27.0` (**zero new dependencies added**)

**Storage**: Local filesystem only — unchanged binary and JSON formats for `.mpk` trained model checkpoints (`BurnpackStore`), `.meta.json` model export bundles (`ModelBundleMetadata`, `schema_version = 2`), `.burnpack` pretrained backbone packages, `.manifest.json` pretrained integrity manifests (`PretrainedManifest`, `format_version = "1"`), and `.safetensors` input checkpoints

**Testing**: `cargo test --all` (library unit tests including all 33 relocated model tests, CLI tests in `src/main.rs`, integration tests in `tests/integration_test.rs`, and rustdoc doctests), `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `cargo bench --bench training_benchmarks`, and permanent 5-gate `python3 scripts/verify_model_modules.py`

**Target Platform**: Cross-platform developer workstations and CI (macOS Apple Silicon/Intel, Linux `ubuntu-latest`, Windows); deterministic inference and bidirectional serialization parity executed on CPU (`Device::flex()`, `dropout = 0.0`, `.freeze()`)

**Project Type**: Single-crate Rust library + CLI binary + Criterion benchmark suite (`durian-sonic`)

**Performance Goals**:

- **Incremental Build-Time Non-Regression (`SC-001`)**: Median of 3 warm incremental `cargo check --all-targets` and `cargo build --release` runs (after a minimal functional edit inside leaf Layer 3 `AcousticFusionHead::new` — chosen to represent the primary day-to-day edit path without cascading recompilation of unrelated lower layers — reverted between runs, measured via cross-platform Python `time.perf_counter()` on the same idle AC-powered host, allowing at most 1 clean idle-host re-run if single-run spread exceeds `10%`) MUST NOT exceed the pre-refactoring monolith baseline by more than `5%`.
- **Zero Runtime Overhead & Benchmark Non-Regression (`SC-008`, `Constitution §IV`)**: Pure compile-time module restructuring within the same crate preserves identical codegen and runtime performance, verified via `cargo bench --bench training_benchmarks -- --baseline durian006_pre` (including `model_training/forward_pass`; passes if `0` benchmarks are flagged as regressed beyond statistical noise, or if a sub-5% shift is flagged on the initial run and 1 clean idle-host confirmation run on AC power with minimal background load confirms median delta `<= +5%`, overriding sub-5% `p < 0.05` noise flags).
- **Qualitative Non-Gating Outcomes (`SC-007`, `US-1 AS-3`, `US-5 AS-1`)**: `< 10s` responsibility lookup, `< 2m` subsystem comprehension, and reduced parallel merge conflicts are tracked via structural proxies (`<= 500` prod lines/file, 1-to-1 responsibility catalog, and 4-section `src/model/mod.rs` overview header).

**Constraints**:

- **Single Crate Only (`FR-006`)**: Keep all model submodules inside `src/model/` within `durian-sonic` (zero Cargo workspace split, zero `Cargo.toml` / `Cargo.lock` changes).
- **Strict Submodule Size (`FR-001`, `SC-005`)**: Every `.rs` file under `src/model/` MUST contain `<= 500` physical production lines (including blank lines, inline comments, and doc comments outside `#[cfg(test)]` blocks).
- **Zero Breaking API Changes & Strict Encapsulation (`FR-002`, `SC-004`)**: Exact 14-symbol set equality via explicit `pub use` in `src/model/mod.rs` (zero missing, zero extra, zero glob `pub use ...::*`); zero `pub mod` declarations; shared helpers strictly `pub(super)` inside `src/model/checkpoint.rs` (banning both `pub(crate)` and `pub(in ...)`); frozen Burn `#[derive(Module)]` struct fields/order/`#[module(skip)]`, enums, derives, 39 inherent methods, exact error-message strings & partial-write semantics, rustdoc, and doctests; zero diffs on `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, `src/training/`, `tests/`, `benches/`, `Cargo.toml`, or `Cargo.lock`.
- **Deterministic CPU Parity & Bidirectional Compatibility (`FR-005`, `SC-003`)**: Temporary standalone validation driver (`examples/durian_006_model_parity_driver.rs`, never committed) verifies `pre -> post` AND `post -> pre` (via detached baseline git worktree) checkpoint/bundle/pretrained reload on CPU (`Device::flex()`, `dropout = 0.0`, `.freeze()`) with explicit finiteness validation (`0` `NaN`/`Inf`), max absolute delta `<= 1e-6` on **both** raw logits and `forward_proba` (plus backbone features), exact un-normalized 22-field `ModelBundleMetadata` equality (including `artifact_size_bytes`), full 230-tensor pretrained conversion parity, and atomic failure cleanup.
- **Strictly Acyclic 5-Layer DAG & Legacy CNN Isolation (`FR-007`, `SC-006`)**: `0` cycles in `prod_graph` and independent `test_graph`, `0` upward or same-layer production edges (`layer(src) > layer(dst)` across Layers `0..=4`), static guard against lower-layer production calls to `pretrained.rs` inherent methods, bidirectional `legacy_cnn.rs` isolation across **both** production and `#[cfg(test)]` code (`legacy_cnn.rs` depends only on `checkpoint.rs`; no MobileNetV4/blocks/types/pretrained submodule imports `legacy_cnn.rs`), and permanent CI enforcement via `scripts/verify_model_modules.py`.
- **Source Hygiene (`FR-007`, `FR-008`, `Constitution §I & §V`)**: `0` `use super::*;` in production code, `0` decorative separator comments (`// ===...` / `// ---...` on non-doc `//` comments, exempting `//!`/`///` rustdoc markdown rules/tables; stripping lines 1738 & 1740 during test relocation), and `0` Unicode emojis (`[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]`, permitting prose arrows like `→`) across `src/model/**/*.rs`.

**Scale/Scope**: Replace 1 monolithic file (`src/model.rs`, 2,852 lines) with 8 files under `src/model/` (~1,841 production lines + ~1,225 co-located test lines, max ~418 production lines/file), add 1 permanent static audit script (`scripts/verify_model_modules.py`), and wire it into `.github/workflows/ci.yml` and `Makefile`. Zero modifications to any other Rust source, test, benchmark, or Cargo manifest file.

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle               | Pre-Research Status | Post-Design Status | Compliance Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| :------------------------------------- | :-----------------: | :----------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I. Clean Code Excellence**           |        PASS         |        PASS        | Monolith replaced cleanly by 7 single-responsibility private submodules + explicit 14-symbol `pub use` facade (`mod.rs`), zero bypass shims, zero `pub mod`, zero `pub(crate)` widening (`pub(super)` only), zero `use super::*;` in production code, zero emojis, and consolidated checkpoint persistence eliminating duplicated `.mpk` save/load logic (`FR-004`). Pre-existing error-handling patterns (including `DurianMobileNetV4::from_config` documented panic wrapper and `Box<dyn std::error::Error>` on `load_pretrained_package*`) are preserved verbatim per `FR-002` & `Clarification #3`, with zero new unannotated `unwrap()`/`expect()` introduced and library error-type modernization tracked in Complexity Tracking below per `Constitution §Governance`.                                                                                                                                                          |
| **II. Test-First Development**         |        PASS         |        PASS        | Red-Green-Refactor enforced via pre-refactoring baseline capture + `scripts/verify_model_modules.py` architectural gate (written first, fails Red on 2,852-line monolith, passes Green once modularized `<= 500` lines/file with 0 cycles, legacy CNN isolation, and exact 14-symbol parity). All 33 existing unit tests are relocated verbatim with 100% identical logic/inputs/assertions (`post_total_tests == BASELINE_TEST_COUNT`, `SC-002`). Indirect-only baseline coverage of `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead` is explicitly justified and tracked for post-refactoring test expansion per `Constitution §Governance`.                                                                                                                                                                                                                                                                         |
| **III. Audio Quality Standards**       |        PASS         |        PASS        | Zero DSP/audio processing code is modified; numerical precision of neural network inference is explicitly specified and verified (`<= 1e-6` deterministic CPU logit tolerance for `DurianMobileNetV4`, `DurianAudioCnn`, and converted `MobileNetV4Backbone` in both serialization directions, `FR-005`, `SC-003`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **IV. Performance Requirements**       |        PASS         |        PASS        | Compile-time-only module restructuring inside the single `durian-sonic` crate incurs zero runtime overhead; Criterion benchmark non-regression (`cargo bench --bench training_benchmarks`, including `model_training/forward_pass`, `SC-008`) and warm incremental build-time non-regression (`<= +5%`, `SC-001`) are explicitly gated with zero exemptions.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **V. Documentation & Maintainability** |        PASS         |        PASS        | `src/model/mod.rs` includes all 4 mandatory overview documentation sections (`FR-010`); all existing public rustdoc comments and 3 doctests are preserved verbatim (with `DurianAudioCnn`'s intra-doc link qualified to `crate::model::DurianMobileNetV4` so `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` passes with 0 warnings); additional runnable API doctests are explicitly deferred per `Clarification #3` to preserve the strict baseline test-count freeze; 2 legacy decorative comment separators (`L1738`, `L1740`) are stripped during test relocation and `0` separators / `0` emojis are enforced permanently in CI; architectural decisions and rationale are recorded in `specs/006-model-module-refactoring/` and `src/model/mod.rs`, with syncing `docs/TECHNICAL_DESIGN.md` tracked as a post-refactoring docs follow-up in Complexity Tracking below per `Constitution §Governance`. |

**Gate Evaluation**: All 5 constitutional gates PASS both pre-research and post-design, with all 3 scope deferrals explicitly documented and tracked below per `Constitution §Governance`.

## Project Structure

### Documentation (this feature)

```text
specs/006-model-module-refactoring/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 codebase audit & design decisions
├── data-model.md                        # Phase 1 module inventory, 5-layer DAG, test & baseline models
├── quickstart.md                        # Phase 1 runnable baseline & post-refactor validation guide
├── contracts/
│   └── model-public-api.md              # Phase 1 14-item public API, checkpoint, audit & parity contracts
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root)

```text
Cargo.toml                               # UNCHANGED (zero new dependencies)
Cargo.lock                               # UNCHANGED
.github/workflows/ci.yml                 # MODIFIED: add model-arch-audit (actions/setup-python@v5) & doc (rustdoc -D warnings + cargo test --doc) jobs to build.needs
Makefile                                 # MODIFIED: run verify_model_modules.py in arch-audit, add strict doc-check target, and wire doc-check into ci
scripts/
├── prepare_mobilenetv4_weights.sh       # UNCHANGED
├── verify_training_modules.py           # UNCHANGED
└── verify_model_modules.py              # NEW: zero-dependency 5-gate static audit (<= 500L, facade, DAG, legacy CNN isolation, hygiene)
src/
├── lib.rs                               # UNCHANGED (`pub mod model;`)
├── main.rs                              # UNCHANGED (`use durian_sonic::model::MobileNetV4Backbone;`)
├── config.rs                            # UNCHANGED
├── dataset.rs                           # UNCHANGED
├── dsp.rs                               # UNCHANGED
├── augment.rs                           # UNCHANGED
├── training/                            # UNCHANGED (imports via crate::model::*)
└── model/                               # REPLACES src/model.rs (monolith deleted)
    ├── mod.rs                           # Layer 4: 4-section overview docs, 7 private `mod` decls, exact 14 `pub use` re-exports (~150L, 0 tests)
    ├── types.rs                         # Layer 0: PoolingMode, BackboneInitMode, PretrainedManifest, ModelBundleMetadata (~75L, 0 direct tests*)
    ├── blocks.rs                        # Layer 0: ConvBnAct, FusedInvertedBottleneck, UniversalInvertedBottleneck (~288L, 5 tests)
    ├── checkpoint.rs                    # Layer 0: Consolidated pub(super) .mpk & atomic .burnpack persistence helpers (~120L, 0 direct tests*)
    ├── backbone.rs                      # Layer 1: MobileNetV4Backbone struct + core impl (new, forward, num_params_count, save_mpk) (~189L, 4 tests)
    ├── legacy_cnn.rs                    # Layer 1: ConvBlock, DurianAudioCnn — isolated from MobileNetV4, depends on checkpoint only (~212L, 4 tests)
    ├── pretrained.rs                    # Layer 2: Pretrained consts, timm_to_burn_remapper, MobileNetV4Backbone pretrained impl (~389L, 9 tests)
    └── mobilenetv4.rs                   # Layer 3: AcousticFusionHead + DurianMobileNetV4 composed model (~418L, 11 tests)
benches/
└── training_benchmarks.rs               # UNCHANGED
tests/
└── integration_test.rs                  # UNCHANGED
```

**Structure Decision**: Replace `src/model.rs` directly with the `src/model/` directory inside the single `durian-sonic` crate (no Cargo workspace split). Rust resolves `pub mod model;` in `src/lib.rs` seamlessly to `src/model/mod.rs` once `src/model.rs` is deleted. Splitting `MobileNetV4Backbone` architecture (`backbone.rs`, Layer 1, ~189 lines) from its pretrained conversion/integrity loading (`pretrained.rs`, Layer 2, ~389 lines) using Rust's cross-module inherent `impl` blocks, consolidating duplicated `.mpk` and atomic `.burnpack` file handling into Layer 0 `checkpoint.rs` (~120 lines), isolating `legacy_cnn.rs` at Layer 1 (~212 lines, depending solely on `checkpoint.rs`), and keeping `AcousticFusionHead` + `DurianMobileNetV4` together in Layer 3 `mobilenetv4.rs` (~418 lines) maps 1-to-1 to `FR-003`, keeps every file well under the strict `<= 500` physical production-line cap, and establishes a clean, cycle-free 5-layer DAG (`Layers 0..=4`).

## Implementation Phases

### Phase A: Pre-Refactoring Baseline & Permanent Audit Gate (Red Phase)

Covers `SC-001`, `SC-002`, `SC-003`, `SC-005`, `SC-006`, `SC-008`, `Constitution §II`.

1. Capture pre-refactoring baselines before modifying `src/model.rs` (see [quickstart.md](./quickstart.md) Step 1):
    - Record `BASELINE_COMMIT` and exact passing test count (`BASELINE_TEST_COUNT`) from `cargo test --all` with `0` failures.
    - Save Criterion benchmark baseline `durian006_pre` via `cargo bench --bench training_benchmarks -- --save-baseline durian006_pre`.
    - Record median-of-3 warm incremental `cargo check --all-targets` and `cargo build --release` build times after a minimal functional edit inside `AcousticFusionHead::new` (reverted cleanly between runs).
    - Run temporary `examples/durian_006_model_parity_driver.rs --mode export --out-dir /tmp/durian_006_pre` on CPU (`Device::flex()`, `dropout = 0.0`, `.freeze()`) to capture pre-refactoring `DurianMobileNetV4` bundle (`.mpk` + `.meta.json`), `DurianAudioCnn` checkpoint (`.mpk`), deterministic synthetic timm `.safetensors` fixture, 230-tensor converted `.burnpack` + `.manifest.json`, and deterministic reference logits.
2. Implement `scripts/verify_model_modules.py` enforcing all 5 fail-closed gates defined in [contracts/model-public-api.md](./contracts/model-public-api.md) §3 (`GATE-LAYOUT`, `GATE-SIZE` `<= 500`, `GATE-FACADE` exact 14 symbols + 4 doc sections + 0 `pub mod` + 0 `pub(crate)`/`pub(in ...)` + 0 bare `pub` in `checkpoint.rs`, `GATE-ACYCLIC` 5-layer DAG + test cycle check + bidirectional `legacy_cnn.rs` isolation, `GATE-HYGIENE`).
3. Run `python3 scripts/verify_model_modules.py` against the monolith and confirm it FAILS (Red).

### Phase B: Extract Layer 0 & Layer 1 Submodules + Co-Located Unit Tests

Covers `FR-001`, `FR-003`, `FR-004`, `FR-007`, `FR-008`.

1. Create Layer 0 foundational submodules (zero intra-`model` production dependencies):
    - `src/model/types.rs` (`PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`).
    - `src/model/blocks.rs` (`ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck` + 5 relocated unit tests).
    - `src/model/checkpoint.rs` (consolidated `pub(super)` helpers: `normalize_mpk_path`, `ensure_parent_dir_io`, `atomic_temp_path`, `save_module_atomic_io`, `save_module_mpk`, `load_module_mpk`).
2. Create Layer 1 independent architecture submodules (explicit `super::` imports only):
    - `src/model/backbone.rs` (`MobileNetV4Backbone` struct + `new`, `forward`, `num_params_count`, `save_mpk` delegating to `checkpoint::save_module_atomic_io`, + 4 relocated unit tests with decorative separators at original L1738 & L1740 stripped).
    - `src/model/legacy_cnn.rs` (`ConvBlock`, `DurianAudioCnn` delegating `save_mpk`/`load_mpk` to `checkpoint::{save_module_mpk, load_module_mpk}`, intra-doc link qualified to `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)`, + 4 relocated unit tests; zero imports from MobileNetV4/blocks/types/pretrained).

### Phase C: Extract Layer 2–3 Submodules & Switch Over Unified Public Facade (Layer 4)

Covers `FR-001`, `FR-002`, `FR-003`, `FR-004`, `FR-007`, `FR-008`, `FR-010`.

1. Create Layer 2 pretrained weight submodule:
    - `src/model/pretrained.rs` (`DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`, private `timm_to_burn_remapper`, inherent `impl MobileNetV4Backbone` methods reusing `checkpoint::{atomic_temp_path, ensure_parent_dir_io}`, + 9 relocated unit tests).
2. Create Layer 3 composed model submodule:
    - `src/model/mobilenetv4.rs` (`AcousticFusionHead`, `DurianMobileNetV4` delegating `save_mpk`/`load_mpk` to `checkpoint::{save_module_mpk, load_module_mpk}`, + 11 relocated unit tests).
3. Create Layer 4 unified public facade `src/model/mod.rs` containing the 4 mandatory overview documentation sections (`FR-010`), 7 private `mod` declarations, and exact 14 explicit `pub use` re-exports; remove `src/model.rs`.

### Phase D: Permanent CI Wiring & Full Pre-Merge Verification (Green Phase)

Covers `FR-005`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `FR-011`, `SC-001`–`SC-008`.

1. Wire permanent CI checks into `.github/workflows/ci.yml` and `Makefile`:
    - Add `model-arch-audit` job using `actions/setup-python@v5` (`python-version: '3.x'`, matching `training-arch-audit`) running `python3 scripts/verify_model_modules.py`.
    - Add dedicated `doc` job (using `./.github/actions/setup-rust`) running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` AND `cargo test --doc` (bridging the gap where CI's existing `test` job runs `cargo test --all-targets`, which skips doctests).
    - Wire both `model-arch-audit` and `doc` into `build.needs` (`build` depends on both jobs, not vice versa) and update `Makefile` (`arch-audit` runs both training and model audits; add `doc-check` running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`; include `doc-check` in `ci`).
2. Run permanent CI checks locally and confirm all PASS (Green):
    - `python3 scripts/verify_model_modules.py` and `make arch-audit`
    - `cargo fmt --all -- --check`
    - `cargo clippy --all-targets -- -D warnings`
    - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`
    - `cargo test --all` (exact summed `BASELINE_TEST_COUNT` match across all suites including compiled `no_run` doctests, `0` failures, unchanged `ignored` count) plus isolated per-submodule `cargo test --lib model::<submod>::tests` runs and indirect-coverage traceability confirmation (`data-model.md` §4.1)
3. Run pre-merge refactoring acceptance gates (see [quickstart.md](./quickstart.md) Steps 3.3–3.6):
    - Bidirectional parity (`pre -> post` via `--mode verify-and-export` AND `post -> pre` via `--mode verify-reverse` inside temporary detached `git worktree` at `BASELINE_COMMIT`), verifying explicit finiteness (`0` `NaN`/`Inf`), max absolute delta `<= 1e-6` on **both** raw logits and `forward_proba` (plus backbone features), exact un-normalized 22-field `ModelBundleMetadata` equality (including `artifact_size_bytes`), 230-tensor pretrained conversion parity, and atomic failure cleanup; then remove worktree and delete temporary `examples/durian_006_model_parity_driver.rs`.
    - Warm incremental build-time comparison (`<= +5%` on `cargo check --all-targets` and `cargo build --release`, allowing at most 1 clean idle-host retry if single-run spread `> 10%`).
    - Criterion benchmark non-regression via fail-closed `GATE-BENCH` Python wrapper over `cargo bench --bench training_benchmarks -- --baseline durian006_pre` (parsing `target/criterion/**/change/estimates.json`; if a `< 5%` shift is flagged as `p < 0.05`, 1 clean idle-host confirmation run with median delta `<= +5%` passes; exits `1` with `FAIL [GATE-BENCH]` otherwise).
    - Confirm zero unintended diffs on `Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, `src/training/`, `tests/`, `benches/`, and `examples/`.

## Complexity Tracking

> Approved scope deferrals tracked per `Constitution §Governance` (no unjustified constitutional violations).

| Tracked Deferral / Exception                                                                                                                                                                                         | Why Needed During This Pure Structural Refactoring                                                                                                                                                                                                             | Follow-Up Remediation Plan                                                                                                                                  |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Indirect-only unit test coverage for `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead` (`Constitution §II`, `FR-008`, `Clarification #3`)                                                             | Strict baseline test-count freeze (`33 / 33` relocated verbatim, `0` tests added/removed) prevents masking behavioral drift during structural split; all three remain indirectly exercised by `backbone`, `pretrained`, `mobilenetv4`, and `legacy_cnn` tests. | Add dedicated unit tests for `checkpoint.rs` helpers, `types.rs` serde round-trips, and standalone `AcousticFusionHead` in a post-refactoring follow-up PR. |
| Deferred runnable rustdoc examples on remaining public model APIs (`Constitution §V`, `FR-002`, `Clarification #3`)                                                                                                  | Adding new runnable doctests would alter the total passing test count reported by `cargo test --all`, violating the strict baseline test-count freeze (`SC-002`). Existing 3 doctests are preserved verbatim.                                                  | Expand rustdoc examples across `PoolingMode`, `MobileNetV4Backbone`, `AcousticFusionHead`, and `DurianMobileNetV4` in a post-refactoring docs PR.           |
| Preserved pre-existing error types & panic wrapper (`Box<dyn std::error::Error>` on `load_pretrained_package*`, panic-on-failure `DurianMobileNetV4::from_config`) (`Constitution §I`, `FR-002`, `Clarification #3`) | Changing public return types or error signatures would break 100% backward compatibility (`SC-004`) for existing callers (`src/main.rs`, `src/training/*`, tests). Zero new unannotated `unwrap()`/`expect()` calls are introduced.                            | Modernize library error types with dedicated `thiserror` error enum in a dedicated API evolution PR.                                                        |
| Syncing `docs/TECHNICAL_DESIGN.md` with the new `src/model/` module tree (`Constitution §V`)                                                                                                                         | Architectural decisions and rationale are documented authoritatively in `specs/006-model-module-refactoring/` and `src/model/mod.rs` (`FR-010`) during this structural refactoring without expanding diff scope into legacy design docs.                       | Add a concise `src/model/` module layout & rationale update to `docs/TECHNICAL_DESIGN.md` in the post-refactoring docs PR.                                  |
