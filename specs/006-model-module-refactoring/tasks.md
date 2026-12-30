---
description: 'Actionable, dependency-ordered task list for Model Module Refactoring'
---

# Tasks: Model Module Refactoring

**Input**: Design documents from `/specs/006-model-module-refactoring/`

**Prerequisites**: `plan.md` (required), `spec.md` (required for user stories), `research.md`, `data-model.md`, `contracts/model-public-api.md`, `quickstart.md`, `.specify/memory/constitution.md`

**Tests**: Per `FR-008`, `SC-002`, and Clarification #3, this pure structural refactoring maintains a strict baseline test-count freeze (**zero new unit tests or runnable documentation examples added, zero removed**; exact summed `passed == BASELINE_TEST_COUNT` across all `cargo test --all` suites including compile-only `no_run` doctests, with `0` failures and `0` change in `ignored` count). All 33 existing `#[test]` functions from `src/model.rs` are relocated verbatim (updating internal `use` paths only and stripping only the 2 non-functional decorative comment separator lines at original L1738 & L1740) into co-located `#[cfg(test)] mod tests` blocks inside their 5 owning submodules (Phase 5 / US4), while external tests (`tests/integration_test.rs`) and benchmarks (`benches/training_benchmarks.rs`) remain completely unmodified. TDD Red-Green-Refactor (`Constitution §II`) is enforced structurally via `scripts/verify_model_modules.py` (written first in Phase 2, fails Red on monolithic `src/model.rs`, passes Green in Phase 7 once modularized).

**Organization**: Tasks are grouped by user story and architectural layer so each increment is independently verifiable and the atomic cutover from `src/model.rs` to `src/model/mod.rs` preserves 100% of unit tests, public APIs, deterministic CPU outputs, and bidirectional serialization compatibility.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`, `[US4]`, `[US5]`) — omitted in Setup, Foundational, and Polish phases
- Every task specifies exact repository file paths and verbatim constraints from `data-model.md` and `contracts/model-public-api.md`

## Path Conventions

- **Single Rust crate (`durian-sonic`)**: `src/`, `tests/`, `benches/`, `examples/`, `scripts/` at repository root
- **Refactored module directory**: `src/model/` (8 `.rs` files replacing monolithic 2,852-line `src/model.rs`)
- **Immutable files (MUST have zero git diff)**: `Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, `src/training/`, `tests/integration_test.rs`, `benches/training_benchmarks.rs`, `examples/config_demo.rs`

---

## Phase 1: Setup (Pre-Refactoring Baseline Capture)

**Purpose**: Capture all quantitative pre-refactoring baselines (`SC-001`, `SC-002`, `SC-003`, `SC-008`) against unmodified `src/model.rs` before any structural edits occur.

- [X] T001 Record `BASELINE_COMMIT` (`git rev-parse HEAD`) to `/tmp/durian_006_baseline_commit.txt` and capture exact summed `BASELINE_TEST_COUNT` (`passed`, `failed == 0`, `ignored`, `suites` across all `test result: ok.` lines from `cargo test --all`, including unit tests, CLI tests, integration tests, and all 3 model doctests) against unmodified `src/model.rs` into `/tmp/durian_006_baseline_tests.json` (`FR-008`, `SC-002`, `quickstart.md` §1.1)
- [X] T002 Compile and execute pre-refactoring Criterion benchmarks via `cargo bench --bench training_benchmarks -- --save-baseline durian006_pre` against unmodified `benches/training_benchmarks.rs` (including `model_training/forward_pass`) on an idle AC-powered host (`FR-009`, `SC-008`, `Constitution §IV`, `quickstart.md` §1.2)
- [X] T003 Measure pre-refactoring warm incremental build baselines (`check_median_sec` via `cargo check --all-targets` and `release_median_sec` via `cargo build --release`, median of 3 warm runs each after cache warmup, allowing at most 1 clean idle-host retry if single-run spread `(max - min) / median > 10%`) by applying a minimal functional edit to `let dropout2 = DropoutConfig::new(dropout * 0.5).init();` inside leaf Layer 3 `AcousticFusionHead::new` in `src/model.rs` (`0.5` → `0.5 + {i}e-9_f64`, reverted cleanly after each run) and save medians to `/tmp/durian_006_baseline_build.json` (`FR-006`, `SC-001`, `quickstart.md` §1.3)
- [X] T004 Create temporary standalone deterministic CPU parity driver in `examples/durian_006_model_parity_driver.rs` (auto-discovered by Cargo; never added to `Cargo.toml`, `Cargo.lock`, or `tests/`) implementing `--mode export`, `--mode verify-and-export`, and `--mode verify-reverse` on `Device::flex()` with `dropout = 0.0`, `.freeze()`, fixed index-derived synthetic inputs (`mel_3ch: [2, 3, 128, 128]`, `mel_1ch: [2, 1, 128, 128]`, `phys: [2, 4]`, backbone `mel_3ch: [1, 3, 128, 128]`), explicit finiteness check (`val.is_finite()`, `0` `NaN`/`Inf`) before delta comparison, max absolute difference `<= 1e-6` on both raw logits and `forward_proba` (plus `MobileNetV4Backbone` features), uniform artifact basenames (`mnv4_bundle.mpk`, `mnv4_bundle.meta.json`, `legacy_cnn.mpk`, `pretrained.burnpack`, `pretrained.manifest.json`) in both `/tmp/durian_006_pre/` and `/tmp/durian_006_post/`, exact un-normalized 22-field `ModelBundleMetadata` equality (including `artifact_size_bytes`, deserialized and re-verified on baseline `save_bundle` in `verify-reverse`), offline 230-tensor (`EXPECTED_BACKBONE_TENSORS`) deterministic synthetic timm `.safetensors` conversion + corrupt-input zero-partial-file check, and fail-closed `FAIL [GATE-PARITY] <subject> | delta=<metric_delta> | remediation=<actionable_fix>` diagnostics (`FR-005`, `FR-011`, `SC-003`, `contracts/model-public-api.md` §4)
- [X] T005 Execute pre-refactoring baseline artifact export via `cargo run --release --example durian_006_model_parity_driver -- --mode export --out-dir /tmp/durian_006_pre` and confirm `/tmp/durian_006_pre/` contains `mnv4_bundle.mpk`, `mnv4_bundle.meta.json`, `mobilenetv4_logits.json`, `mobilenetv4_proba.json`, `legacy_cnn.mpk`, `legacy_cnn_logits.json`, `legacy_cnn_proba.json`, `synthetic_timm.safetensors`, `pretrained.burnpack`, `pretrained.manifest.json` (`package_filename == "pretrained.burnpack"`, `applied_tensors.len() == 230`), and `pretrained_logits.json` (`FR-005`, `SC-003`, `quickstart.md` §1.4)

---

## Phase 2: Foundational (Blocking Prerequisites — TDD Red Audit Gate & Layer 0 Shared Core)

**Purpose**: Establish the permanent 5-gate architectural audit CLI (TDD Red phase), scaffold `src/model/`, and create the Layer 0 shared types (`types.rs`) and consolidated checkpoint persistence layer (`checkpoint.rs`) depended on by all Layer 1–3 model architectures.

**CRITICAL**: No user story work can begin until this phase is complete.

- [X] T006 Implement zero-dependency Python 3 static architectural audit CLI in `scripts/verify_model_modules.py` (modeled on `scripts/verify_training_modules.py`, supporting `--root <repo_root>`, `--max-lines 500`, and `--json`) enforcing all 5 fail-closed gates (`exit 1` with `FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>` and structured JSON `diagnostics` per `FR-011` and `contracts/model-public-api.md` §3): `GATE-LAYOUT` (`src/model/` exists, `src/model.rs` removed, `src/model/mod.rs` exists, every `.rs` file under `src/model/` registered in `LAYER_MAP` rejecting unmapped standalone test-helper files); `GATE-SIZE` (all physical lines including blank lines, inline comments, and doc comments outside brace-delimited `#[cfg(test)]` blocks `<= 500`); `GATE-FACADE` (`0` `pub mod`/`pub(...) mod`, `0` `pub(crate)` AND `0` `pub(in ...)` across `src/model/**/*.rs`, `0` bare `pub` items inside `src/model/checkpoint.rs` requiring `pub(super)` or private exclusively, `0` glob `pub use ...::*;`, exact 14-symbol public interface set equality in `src/model/mod.rs`, all 4 structured headings `//! ## Submodule Responsibility Catalog`, `//! ## Public Facade Boundary`, `//! ## Acyclic Dependency Hierarchy`, `//! ## Placement Guidelines` AND all 7 domain filenames `types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs` present in `src/model/mod.rs`); `GATE-ACYCLIC` (`0` cycles in `prod_graph`, `0` cycles in independent `test_graph`, strict `layer(src) > layer(dst)` across Layers `0..=4`, lower-layer production call guard forbidding `types.rs`/`blocks.rs`/`checkpoint.rs`/`backbone.rs`/`legacy_cnn.rs` from calling `load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, or `prepare_from_safetensors`, and bidirectional `legacy_cnn.rs` isolation across both production and `#[cfg(test)]` code allowing only `checkpoint.rs`); and `GATE-HYGIENE` (`0` `use super::*;` in production code, `0` non-doc decorative separators `//\s*[=]{3,}` or `//\s*[-]{3,}` exempting `//!`/`///` rustdoc lines, and `0` Unicode emojis `[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]` permitting prose arrows like `→`)
- [X] T007 Run `python3 scripts/verify_model_modules.py` against pre-refactoring `src/model.rs` and confirm TDD Red failure (exit code `1`, reporting `GATE-LAYOUT` failure because `src/model/` does not exist and `src/model.rs` is still present), and confirm pre-implementation stakeholder approval of `spec.md` (`Status: Approved`), `contracts/model-public-api.md`, and `scripts/verify_model_modules.py` before creating `src/model/` (`Constitution §II`, `quickstart.md` Step 2)
- [X] T008 Create target module directory `src/model/`
- [X] T009 [P] Extract Layer 0 shared model enums and metadata schemas verbatim from `src/model.rs` (L27–L88) into `src/model/types.rs` (`layer = 0`, `<= 500` physical prod lines, zero intra-`model` imports; depends on T008): `PoolingMode` (`FreqPreserve { freq_bands: usize }`, `GlobalAvg`, `#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]`), `BackboneInitMode` (`ImagenetPretrained`, `CrossPlatformWarmStart`, `RandomInit`, `#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]`), `PretrainedManifest` (exact 9 `pub` fields: `format_version`, `architecture`, `source_repo`, `source_filename`, `source_sha256`, `package_filename`, `package_sha256`, `num_parameters`, `applied_tensors`, `#[derive(Debug, Clone, Serialize, Deserialize)]`), and `ModelBundleMetadata` (exact 22 `pub` fields with `schema_version: u32`, `artifact_size_bytes: u64`, zero timestamp/environment fields, `#[derive(Debug, Clone, Serialize, Deserialize)]`) with verbatim `///` rustdoc (`FR-002`, `FR-003`, `contracts/model-public-api.md` §1.3)
- [X] T010 [P] Implement Layer 0 consolidated checkpoint persistence helpers strictly scoped to `pub(super)` (zero `pub`, zero `pub(crate)`, zero `pub(in ...)`) in `src/model/checkpoint.rs` (`layer = 0`, `<= 500` physical prod lines, zero intra-`model` imports; depends on T008) consolidating `src/model.rs` (L403–L419, L589–L616, L1182–L1237, L1567–L1639): `normalize_mpk_path(path: &Path) -> PathBuf`, `ensure_parent_dir_io(path: &Path) -> std::io::Result<()>` (skipping empty parent `""`), `atomic_temp_path(target: &Path, label: &str) -> PathBuf` (`.{file_name}.{label}.{pid}.{nanos}.tmp`), `save_module_atomic_io<M: ModuleSnapshot>(module: &M, path: &Path, label: &str) -> Result<(), std::io::Error>` (`BurnpackStore::from_file(&tmp).auto_extension(false).overwrite(true)` + cleanup on save/rename failure), `save_module_mpk<M: ModuleSnapshot>(module: &M, output_path: &Path) -> anyhow::Result<PathBuf>` (verbatim `"Failed to create directory: {}"`, `"Failed to remove existing model file: {}"`, `"Failed to save model: {:?}"`, preserving non-atomic post-remove write semantics), and `load_module_mpk<M: ModuleSnapshot>(module: &mut M, input_path: &Path) -> anyhow::Result<()>` (verbatim `"Model file not found: {}"`, `"Failed to load model from {}"`) (`FR-004`, `Clarification #4`, `contracts/model-public-api.md` §2)

**Checkpoint**: Baselines captured, TDD Red architectural audit active, and Layer 0 `types.rs` + `checkpoint.rs` ready — user story extraction can proceed.

---

## Phase 3: User Story 1 - Modify Individual Model Responsibilities Safely (Priority: P1) 🎯 MVP

**Goal**: Decompose all remaining production responsibilities of `src/model.rs` into 5 focused, cohesive, single-responsibility private submodules across Layers 0–3 under `src/model/` (7 domain submodules total including `types.rs` and `checkpoint.rs`), each strictly `<= 500` physical production lines, preserving every Burn `#[derive(Module, Debug)]` struct layout, field order, `#[module(skip)]` attribute, public inherent method signature, error string, and legacy CNN isolation invariant verbatim.

**Independent Test**: Confirm all 7 domain submodules exist under `src/model/` with `<= 500` physical production lines each and strict downward explicit `super::` imports; after Phase 6 cutover, apply a minimal functional edit inside leaf Layer 3 `AcousticFusionHead::new` in `src/model/mobilenetv4.rs` and confirm only `mobilenetv4.rs` changes while incremental `cargo check --all-targets` and `cargo build --release` stay `<= +5%` vs baseline.

- [X] T011 [P] [US1] Extract Layer 0 reusable neural network building blocks verbatim from `src/model.rs` (L90–L362) into `src/model/blocks.rs` (`layer = 0`, `<= 500` physical prod lines, zero intra-`model` imports; depends on T008): `ConvBnAct` (`new`, `forward`), `FusedInvertedBottleneck` (`new`, `forward`), and `UniversalInvertedBottleneck` (`with_kernels`, `new`, `forward`), preserving exact Burn `#[derive(Module, Debug)]` field names, field order, `pub` visibility, `#[module(skip)]` annotations, and `///` rustdoc (`FR-001`, `FR-002`, `FR-003`, `contracts/model-public-api.md` §1.3)
- [X] T012 [P] [US1] Extract Layer 1 legacy baseline acoustic CNN verbatim from `src/model.rs` (L1399–L1640) into `src/model/legacy_cnn.rs` (`layer = 1`, `<= 500` physical prod lines, explicit `super::checkpoint::{load_module_mpk, save_module_mpk}` import ONLY — zero imports from `types`, `blocks`, `backbone`, `pretrained`, or `mobilenetv4`; depends on T010): `ConvBlock` (`new`, `forward`, verbatim runnable doctest) and `DurianAudioCnn` (`new`, `from_config`, `forward`, `forward_proba`, `save_mpk` delegating to `save_module_mpk`, `load_mpk` delegating to `load_module_mpk`, verbatim runnable doctest), preserving exact Burn `#[derive(Module, Debug)]` field names/order/`#[module(skip)]` and rewriting its single intra-doc link to `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)` (`FR-002`, `FR-003`, `FR-004`, `FR-007`)
- [X] T013 [US1] Extract Layer 1 primary backbone architecture verbatim from `src/model.rs` (L421–L616) into `src/model/backbone.rs` (`layer = 1`, `<= 500` physical prod lines, explicit `super::{blocks, checkpoint, types}` imports only, zero calls to `pretrained.rs` inherent methods; depends on T009, T010, T011): `MobileNetV4Backbone` struct with exact Burn `#[derive(Module, Debug)]` field names, field order, `pub` visibility, and `#[module(skip)]` annotations, plus core inherent methods `new`, `forward`, `num_params_count`, and `save_mpk` (delegating to `super::checkpoint::save_module_atomic_io` returning `Result<(), std::io::Error>`) (`FR-001`, `FR-002`, `FR-003`, `FR-004`, `FR-007`)
- [X] T014 [US1] Extract Layer 2 pretrained weight conversion and integrity-verified package loading verbatim from `src/model.rs` (L364–L401, L618–L954) into `src/model/pretrained.rs` (`layer = 2`, `<= 500` physical prod lines, explicit `super::{backbone, checkpoint, types}` imports only; depends on T009, T010, T013): `pub const DEFAULT_PRETRAINED_SOURCE_REPO: &str = "timm/mobilenetv4_conv_small.e2400_r224_in1k"`, `pub const EXPECTED_BACKBONE_TENSORS: usize = 230`, private `fn timm_to_burn_remapper`, and inherent `impl MobileNetV4Backbone` methods (`load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, `prepare_from_safetensors`) reusing `super::checkpoint::{atomic_temp_path, ensure_parent_dir_io}` and preserving exact `Box<dyn std::error::Error>` / `anyhow::Result` return types, exact error-message strings, and two-step rename semantics (`"Failed to move .burnpack into place at {}"`, `"Failed to move .manifest.json into place at {}"`) (`FR-002`, `FR-003`, `FR-004`, `Clarification #4`, `contracts/model-public-api.md` §1.3 & §2)
- [X] T015 [US1] Extract Layer 3 acoustic fusion head and composed primary MobileNetV4 model verbatim from `src/model.rs` (L956–L1397) into `src/model/mobilenetv4.rs` (`layer = 3`, `<= 500` physical prod lines, explicit `super::{backbone, checkpoint, types}` imports only; depends on T009, T010, T013, T014): `AcousticFusionHead` (`new`, `forward`) and `DurianMobileNetV4` (`new`, `from_config_random`, `try_from_config`, `from_config`, `forward`, `forward_proba`, `num_params_count`, `save_mpk` delegating to `save_module_mpk`, `load_mpk` delegating to `load_module_mpk`, `save_bundle`, `freeze_backbone`, `unfreeze_backbone`, `load_backbone_from_checkpoint` preserving verbatim `"Checkpoint file does not exist: {}"` and `"Failed to load checkpoint from {}"` errors + `no_run` doctest, `count_trainable_params`), preserving exact Burn `#[derive(Module, Debug)]` field names, field order, `pub` visibility, and `#[module(skip)]` annotations (`FR-001`, `FR-002`, `FR-003`, `FR-004`, `contracts/model-public-api.md` §1.3 & §2)
- [X] T016 [US1] Scan all 7 extracted production files under `src/model/*.rs` (`types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs`) confirming zero newly introduced unannotated `unwrap()`/`expect()`/`panic!()` calls (while preserving pre-existing `DurianMobileNetV4::from_config` panic wrapper and `Box<dyn std::error::Error>` signatures verbatim per `FR-002` & `Clarification #3`), zero `pub(crate)` or `pub(in ...)` visibility modifiers, zero `use super::*;` in production code, zero non-doc decorative separators, and zero Unicode emojis (`FR-002`, `FR-007`, `Constitution §I`)

**Checkpoint**: All 7 domain submodules extracted across Layers 0–3, each bounded at `<= 500` physical production lines with strict downward explicit imports (`src/model.rs` still intact as source for doc audit and unit test relocation).

---

## Phase 4: User Story 2 - Locate Model Architecture and Persistence Logic Rapidly (Priority: P1)

**Goal**: Provide a clear, 1-to-1 navigable model subsystem entry point in `src/model/mod.rs` containing all 4 mandatory structured architectural documentation headings (`FR-010`) and confirm 100% verbatim preservation of every public `///` rustdoc comment, intra-doc link, and all 3 rustdoc examples across all submodules so engineers locate any capability in `< 10s` and comprehend the architecture in `< 2m`.

**Independent Test**: Inspect `src/model/mod.rs` for all 4 mandatory `//!` overview headings, all 7 domain submodule filenames in the responsibility catalog, and 7 strictly private `mod` declarations; after Phase 6 cutover, verify `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc` exit `0` with zero broken intra-doc links.

- [X] T017 [US2] Create Layer 4 unified entry-point architectural overview and 7 strictly private module declarations (`mod backbone;`, `mod blocks;`, `mod checkpoint;`, `mod legacy_cnn;`, `mod mobilenetv4;`, `mod pretrained;`, `mod types;` — zero `pub mod` or `pub(...) mod`) in `src/model/mod.rs` (`layer = 4`, `<= 500` physical prod lines) containing all 4 mandatory structured `//!` headings per `FR-010` and `contracts/model-public-api.md` §1.5: `//! ## Submodule Responsibility Catalog` (explicitly naming `types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, and `mobilenetv4.rs`), `//! ## Public Facade Boundary` (strict private submodules, exact 14 explicit `pub use` re-exports, `pub(super)` internal-only policy), `//! ## Acyclic Dependency Hierarchy` (5-layer DAG `Layers 0..=4` + bidirectional `legacy_cnn.rs` isolation), and `//! ## Placement Guidelines` (guidance for new architectures, building blocks, persistence helpers, and future `fusion.rs` extraction at Layer 1 if `mobilenetv4.rs` approaches 500 lines)
- [X] T018 [US2] Audit all `///` public API documentation comments, intra-doc links (`[`PoolingMode`]` in `src/model/pretrained.rs` and `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)` in `src/model/legacy_cnn.rs`), and all 3 verbatim rustdoc code examples (`DurianMobileNetV4::load_backbone_from_checkpoint` `no_run` in `src/model/mobilenetv4.rs`, `ConvBlock` and `DurianAudioCnn` runnable examples in `src/model/legacy_cnn.rs`; 0 new doctests added) across `src/model/*.rs` against `src/model.rs` (`FR-002`, `Clarification #3`, `contracts/model-public-api.md` §1.5)

**Checkpoint**: Entry-point 4-section architectural catalog (`FR-010`) and verbatim public API rustdoc/doctest preservation verified across all 8 files.

---

## Phase 5: User Story 4 - Verify Individual Model Sub-Components in Isolation (Priority: P2 — Pre-Cutover Relocation)

**Goal**: Relocate all 33 existing `#[test]` functions from `src/model.rs` (L1642–L2852) verbatim (updating internal `use` paths only, stripping only the 2 non-functional decorative comment separator lines at original L1738 & L1740, adding `0` new tests, removing `0` tests) into trailing `#[cfg(test)] mod tests` blocks inside their 5 owning submodules while `src/model.rs` is still on disk, enabling isolated per-submodule test execution.

> **Ordering Note**: Although US4 carries Priority P2 in product value, relocating all 33 unit tests from `src/model.rs` while the monolith is still on disk is a strict prerequisite for Phase 6 (US3)'s atomic cutover (`rm src/model.rs`) so `cargo test --all` immediately achieves exact `BASELINE_TEST_COUNT` equality (`SC-002`) with zero lost tests. Per `FR-008`, `Clarification #3`, and `data-model.md` §4.1, `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead` intentionally retain `0` direct standalone baseline tests under the strict test-count freeze and remain verified via the indirect-coverage traceability matrix.

**Independent Test**: After Phase 6 cutover, run `cargo test --lib model::blocks::tests` (5), `model::backbone::tests` (4), `model::legacy_cnn::tests` (4), `model::pretrained::tests` (9), and `model::mobilenetv4::tests` (11) in isolation and confirm all 33/33 relocated tests pass with 100% identical logic, inputs, and assertions.

- [X] T019 [P] [US4] Relocate 5 building-block unit tests (`test_conv_bn_act_forward_shape`, `test_fused_inverted_bottleneck_stride1_residual`, `test_fused_inverted_bottleneck_stride2_no_residual`, `test_universal_inverted_bottleneck_extra_dw_variant`, `test_universal_inverted_bottleneck_stride2_downsampling`) verbatim (import updates only, 0 logic/input/assertion changes) from `src/model.rs` into trailing `#[cfg(test)] mod tests` in `src/model/blocks.rs` (`FR-008`, `SC-002`, `data-model.md` §4)
- [X] T020 [P] [US4] Relocate 4 backbone unit tests (`test_mobilenetv4_backbone_freq_preserve_128x128`, `test_mobilenetv4_backbone_freq_preserve_224x224`, `test_mobilenetv4_backbone_global_avg_pooling`, `test_mobilenetv4_backbone_param_count`) verbatim (import updates only, stripping only the 2 non-functional decorative comment separator lines `// ============` from original `src/model.rs` L1738 & L1740 to satisfy `GATE-HYGIENE`) from `src/model.rs` into trailing `#[cfg(test)] mod tests` in `src/model/backbone.rs` (`FR-008`, `SC-002`, `Clarification #3`, `data-model.md` §4)
- [X] T021 [P] [US4] Relocate 4 legacy CNN unit tests (`test_conv_block_spatial_downsampling`, `test_durian_audio_cnn_forward_shape_and_proba_simplex`, `test_durian_audio_cnn_boundary_inputs_stability`, `test_durian_audio_cnn_mpk_save_load_and_size_budget`) verbatim (import updates only, preserving strict bidirectional `legacy_cnn.rs` isolation with zero imports from `types`, `blocks`, `backbone`, `pretrained`, or `mobilenetv4` inside `#[cfg(test)]`) from `src/model.rs` into trailing `#[cfg(test)] mod tests` in `src/model/legacy_cnn.rs` (`FR-007`, `FR-008`, `SC-002`, `data-model.md` §4)
- [X] T022 [P] [US4] Relocate 9 pretrained conversion and integrity validation unit tests (`test_pretrained_manifest_load_and_validate`, `test_load_pretrained_package_missing_file`, `test_load_pretrained_package_missing_manifest`, `test_load_pretrained_package_wrong_architecture`, `test_load_pretrained_package_wrong_format_version`, `test_save_and_load_synthetic_backbone_burnpack`, `test_load_pretrained_package_tampered_sha256_rejected`, `test_prepare_from_safetensors_timm_roundtrip`, `test_prepare_from_safetensors_failure_leaves_no_partial_files`) verbatim (import updates only, keeping co-located test imports cycle-free) from `src/model.rs` into trailing `#[cfg(test)] mod tests` in `src/model/pretrained.rs` (`FR-008`, `SC-002`, `data-model.md` §4)
- [X] T023 [P] [US4] Relocate 11 composed MobileNetV4 unit tests (`test_durian_mobilenetv4_new_and_from_config`, `test_durian_mobilenetv4_forward_proba_simplex`, `test_durian_mobilenetv4_numerical_stability`, `test_durian_mobilenetv4_deterministic_inference`, `test_durian_mobilenetv4_param_count`, `test_durian_mobilenetv4_save_load_bundle`, `test_load_backbone_from_checkpoint_success`, `test_load_backbone_from_checkpoint_missing_file`, `test_load_backbone_from_checkpoint_corrupt_file`, `test_durian_mobilenetv4_try_from_config_loads_pretrained_weights`, `test_durian_mobilenetv4_try_from_config_rejects_missing_pretrained`) verbatim (import updates only, keeping co-located test imports cycle-free) from `src/model.rs` into trailing `#[cfg(test)] mod tests` in `src/model/mobilenetv4.rs` (`FR-008`, `SC-002`, `data-model.md` §4)

**Checkpoint**: All 33/33 unit tests co-located verbatim across the 5 owning submodules (`5 + 4 + 4 + 9 + 11 = 33`, `0` tests added or removed, `0` decorative separators remaining, cycle-free test imports).

---

## Phase 6: User Story 3 - Preserve 100% Backward Compatibility for Existing Consumers (Priority: P1)

**Goal**: Execute the atomic facade cutover (`src/model/mod.rs` exposing exact 14 `pub use` re-exports + removing `src/model.rs`) and prove 100% backward compatibility across compilation, exact baseline test-count equality (`SC-002`), isolated per-submodule test execution (`US4`), zero-warning rustdoc & doctests (`SC-004`), unmodified external callers/tests/benchmarks/manifests, true bidirectional (`pre -> post` AND `post -> pre`) CPU inference/serialization/230-tensor conversion parity (`SC-003`), warm incremental build-time non-regression (`SC-001`), and Criterion benchmark non-regression (`SC-008`).

**Independent Test**: Run `cargo test --all` (`passed == BASELINE_TEST_COUNT`, `0` failures, unchanged `ignored`), isolated submodule tests, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`, `cargo test --doc`, bidirectional parity (`verify-and-export` + `verify-reverse` in detached baseline git worktree), warm incremental build comparison (`<= +5%`), `cargo bench --bench training_benchmarks -- --baseline durian006_pre`, and empty `git diff` across all unmodified external files.

- [X] T024 [US3] Add the exact 14 explicit `pub use` re-exports (`PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`, `ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`, `MobileNetV4Backbone`, `DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`, `AcousticFusionHead`, `DurianMobileNetV4`, `ConvBlock`, `DurianAudioCnn` — zero missing, zero extra, zero glob `pub use ...::*;`) to `src/model/mod.rs` per `contracts/model-public-api.md` §1.2 (`FR-002`, `SC-004`)
- [X] T025 [US3] Remove monolithic `src/model.rs` so Rust resolves `pub mod model;` in `src/lib.rs` seamlessly to `src/model/mod.rs`, and verify clean crate compilation across all targets via `cargo check --all-targets` (adjusting only internal `use` paths or `pub(super)` visibility inside `src/model/` if needed, never editing external files) (`FR-001`, `FR-002`, `FR-006`)
- [X] T026 [US3] Execute `cargo test --doc` and the full automated test suite check (`quickstart.md` §3.2 running `cargo test --all` and comparing against `/tmp/durian_006_baseline_tests.json`) verifying `0` failures, exact summed `passed == BASELINE_TEST_COUNT`, and `0` change in `ignored` count, then remove `/tmp/durian_006_baseline_tests.json` (`FR-008`, `SC-002`)
- [X] T027 [US3] Execute isolated per-submodule unit test runs (`cargo test --lib model::blocks::tests`, `cargo test --lib model::backbone::tests`, `cargo test --lib model::pretrained::tests`, `cargo test --lib model::mobilenetv4::tests`, `cargo test --lib model::legacy_cnn::tests`) against `src/model/{blocks,backbone,pretrained,mobilenetv4,legacy_cnn}.rs` confirming all `5 + 4 + 9 + 11 + 4 = 33` relocated unit tests pass independently (`US4` verification) and confirm every indirect-coverage test listed in `specs/006-model-module-refactoring/data-model.md` §4.1 passes for `src/model/types.rs`, `src/model/checkpoint.rs`, and standalone `AcousticFusionHead` (`FR-008`, `SC-002`, `quickstart.md` §3.2)
- [X] T028 [US3] Verify warning-free documentation build via `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` (exit `0`, zero broken links or warnings; `US2` & `SC-004` verification) and confirm zero unintended modifications across external files via empty output from `git diff --stat -- Cargo.toml Cargo.lock src/lib.rs src/main.rs src/config.rs src/dataset.rs src/dsp.rs src/augment.rs src/training/ tests/ benches/ examples/config_demo.rs` (`FR-002`, `FR-006`, `SC-004`)
- [X] T029 [US3] Execute forward (`pre -> post`) deterministic CPU parity verification and post-refactoring artifact export via `cargo run --release --example durian_006_model_parity_driver -- --mode verify-and-export --baseline-dir /tmp/durian_006_pre --out-dir /tmp/durian_006_post`, confirming `/tmp/durian_006_post/` contains `mnv4_bundle.mpk`, `mnv4_bundle.meta.json`, `legacy_cnn.mpk`, `pretrained.burnpack`, and `pretrained.manifest.json`, with `0` `NaN`/`Inf` values, max absolute delta `<= 1e-6` on both raw logits and `forward_proba` outputs for `DurianMobileNetV4` and `DurianAudioCnn` (plus `MobileNetV4Backbone` feature outputs), exact un-normalized 22-field `ModelBundleMetadata` equality (including `artifact_size_bytes`), matching `PretrainedManifest` fields (including `package_filename == "pretrained.burnpack"` and `applied_tensors.len() == 230`), and zero partial files on corrupt input (`FR-005`, `SC-003`, `quickstart.md` §3.3)
- [X] T030 [US3] Execute true reverse (`post -> pre`) reload verification by creating a temporary detached `git worktree` at `BASELINE_COMMIT` (`git worktree add --detach /tmp/durian_006_baseline_wt "$(cat /tmp/durian_006_baseline_commit.txt)"`), copying `examples/durian_006_model_parity_driver.rs` into `/tmp/durian_006_baseline_wt/examples/`, and running `cargo run --release --example durian_006_model_parity_driver -- --mode verify-reverse --baseline-dir /tmp/durian_006_pre --post-dir /tmp/durian_006_post` inside `/tmp/durian_006_baseline_wt` confirming `0` `NaN`/`Inf` values, max absolute delta `<= 1e-6` on both raw logits and `forward_proba` (plus backbone features), deserializing `/tmp/durian_006_post/mnv4_bundle.meta.json` into baseline `ModelBundleMetadata` for exact un-normalized 22-field equality against `/tmp/durian_006_pre/mnv4_bundle.meta.json` (including `artifact_size_bytes`), and re-exporting via baseline `save_bundle` to confirm identical 22-field metadata (`FR-005`, `SC-003`, `quickstart.md` §3.3)
- [X] T031 [US3] Clean up temporary parity assets by removing the detached worktree (`git worktree remove --force /tmp/durian_006_baseline_wt`), deleting temporary `examples/durian_006_model_parity_driver.rs`, and removing `/tmp/durian_006_pre`, `/tmp/durian_006_post`, and `/tmp/durian_006_baseline_commit.txt`, confirming `git status --short` shows zero untracked driver files under `examples/` (`FR-005`, `contracts/model-public-api.md` §1.4 & §4)
- [X] T032 [US3] Warm the refactored Cargo build cache (`cargo check --all-targets` and `cargo build --release`), measure post-refactoring warm incremental build times (median of 3 warm runs each, allowing at most 1 clean idle-host retry if single-run spread `> 10%`) using the identical minimal functional edit to `let dropout2 = DropoutConfig::new(dropout * 0.5).init();` inside leaf Layer 3 `AcousticFusionHead::new` in `src/model/mobilenetv4.rs` (reverted after each run), verify fail-closed `GATE-BUILD-TIME` delta `<= +5.0%` against `/tmp/durian_006_baseline_build.json`, then delete `/tmp/durian_006_baseline_build.json` (`FR-006`, `FR-011`, `SC-001`, `US1` verification, `quickstart.md` §3.4)
- [X] T033 [US3] Execute Criterion performance benchmark non-regression via the fail-closed `GATE-BENCH` Python wrapper in `quickstart.md` §3.5 over `cargo bench --bench training_benchmarks -- --baseline durian006_pre` against unmodified `benches/training_benchmarks.rs`, parsing `target/criterion/**/change/estimates.json` so exit code `0` requires zero regressions beyond noise (or, when a sub-5% shift is statistically flagged, 1 clean idle-host confirmation run confirming all median deltas `<= +5.0%`, overriding sub-5% noise flags) and any confirmed regression `> +5.0%` or non-zero cargo exit fails closed with exit code `1` and `FAIL [GATE-BENCH] <benchmark_name> | delta=<+X.XX%> (max <= +5.0%) | remediation=...` (`FR-009`, `FR-011`, `SC-008`, `Constitution §IV`, `quickstart.md` §3.5)

**Checkpoint**: User Stories 1, 2, 3, and 4 all verified against live modular `src/model/` with 100% API, test-count, bidirectional parity, build-time, and benchmark non-regression proven.

---

## Phase 7: User Story 5 - Enforce Clear Architectural Boundaries and Consolidate Duplicated Persistence Logic (Priority: P2)

**Goal**: Prove strict architectural boundary compliance (TDD Green on all 5 static audit gates — `<= 500` physical prod lines, exact 14-symbol facade, 0 `pub mod`/`pub(crate)`/`pub(in ...)`, 4 mandatory `mod.rs` doc headings + 7 catalog entries, 0 cycles on prod & test graphs, strict 5-layer DAG + lower-layer pretrained call guard, bidirectional `legacy_cnn.rs` isolation in prod & tests, 0 hygiene violations), verify fail-closed diagnostics (`FR-011`), confirm checkpoint consolidation (`FR-004`), and wire permanent enforcement into CI and `Makefile` (`FR-007`, `FR-011`, `SC-004`, `SC-006`).

**Independent Test**: Run `python3 scripts/verify_model_modules.py` and `--json` (exit `0`), verify fail-closed exit `1` with actionable diagnostics under `--max-lines 10`, and confirm `.github/workflows/ci.yml` (`model-arch-audit` and `doc` jobs in `build.needs`) and `Makefile` (`arch-audit` / `ci`) enforce both permanent checks automatically.

- [X] T034 [US5] Run `python3 scripts/verify_model_modules.py` and `python3 scripts/verify_model_modules.py --json` against `src/model/` and confirm TDD Green exit code `0` across all 5 gates (`GATE-LAYOUT`: 8 files under `src/model/` and `src/model.rs` removed; `GATE-SIZE`: every file `<= 500` physical prod lines; `GATE-FACADE`: `0` `pub mod`/`pub(...) mod`, `0` `pub(crate)`, `0` `pub(in ...)`, `0` bare `pub` items in `src/model/checkpoint.rs`, `0` glob `pub use`, exact 14/14 public symbols, 4 mandatory headings + all 7 filenames in `src/model/mod.rs`; `GATE-ACYCLIC`: `0` prod cycles, `0` test cycles, strict `layer(src) > layer(dst)` across Layers `0..=4`, `0` forbidden lower-layer pretrained calls, bidirectional `legacy_cnn.rs` isolation in prod & tests; `GATE-HYGIENE`: `0` prod `use super::*;`, `0` non-doc decorative separators, `0` Unicode emojis) (`FR-001`, `FR-007`, `SC-005`, `SC-006`, `quickstart.md` §3.1)
- [X] T035 [US5] Verify fail-closed diagnostic output of `scripts/verify_model_modules.py` per `FR-011` by running `python3 scripts/verify_model_modules.py --max-lines 10` and `python3 scripts/verify_model_modules.py --max-lines 10 --json` confirming exit code `1` emits exact `FAIL [GATE-SIZE] <subject> | delta=<metric_delta> | remediation=<actionable_fix>` text lines and structured JSON `diagnostics` array (`gate_id`, `subject`, `metric_delta`, `remediation`), and verify duplicated `.mpk` save/load code is consolidated solely in `src/model/checkpoint.rs` with `src/model/mobilenetv4.rs` and `src/model/legacy_cnn.rs` delegating cleanly (`FR-004`, `FR-011`, `contracts/model-public-api.md` §2 & §3.1)
- [X] T036 [P] [US5] Wire permanent CI governance in `.github/workflows/ci.yml`: add a `model-arch-audit` job (using `actions/checkout@v7` and `actions/setup-python@v5` with `python-version: '3.x'`, running `python3 scripts/verify_model_modules.py`), add a dedicated `doc` job (using `actions/checkout@v7` and `./.github/actions/setup-rust`, running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`), and add both `model-arch-audit` and `doc` to `build.needs` (`FR-007`, `FR-011`, `SC-004`, `SC-006`, `contracts/model-public-api.md` §3)
- [X] T037 [P] [US5] Update `Makefile` for full local CI parity with `.github/workflows/ci.yml`: update `arch-audit` to execute both `python3 scripts/verify_training_modules.py` and `python3 scripts/verify_model_modules.py`, add a `doc-check` target running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`, include `doc-check` in the `ci` target (`fmt-check clippy test doc-check arch-audit bench`), and update the `help` descriptions (`FR-007`, `FR-011`, `SC-004`, `SC-006`)

**Checkpoint**: Automated 5-gate model architectural audit is TDD Green, fail-closed diagnostics verified, checkpoint persistence consolidated, and permanent CI + `Makefile` governance wired.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Final Constitution Pre-Merge Quality Gates, clean repository diff verification, and follow-up remediation tracking.

- [X] T038 Execute all Constitution Pre-Merge Quality Gates locally across `src/model/**/*.rs`, `scripts/verify_model_modules.py`, `.github/workflows/ci.yml`, and `Makefile`: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `make doc-check` (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` + `cargo test --doc`), `make arch-audit`, and `cargo test --all` (resolving any formatting or newly surfaced lint warnings without altering runtime behavior) (`Constitution §Development Workflow & Quality Gates`)
- [X] T039 Run final `git status --short` and `git diff --stat -- Cargo.toml Cargo.lock src/lib.rs src/main.rs src/config.rs src/dataset.rs src/dsp.rs src/augment.rs src/training/ tests/ benches/ examples/` audit confirming zero untracked temporary drivers and zero unintended modifications to external files, and verify the Approved Scope Deferrals & Follow-Up Remediation Tracker below in `specs/006-model-module-refactoring/tasks.md` accurately records all deferred post-refactoring items (`SC-004`, `Constitution §Governance`, `quickstart.md` §3.6)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — MUST run first while monolithic `src/model.rs` is untouched so all baselines (`BASELINE_COMMIT`, `BASELINE_TEST_COUNT`, Criterion `durian006_pre`, incremental build medians, and deterministic CPU artifacts) are authentic.
- **Foundational (Phase 2)**: Depends on Setup (Phase 1) completion — builds the TDD Red audit gate (`scripts/verify_model_modules.py`), creates `src/model/`, and extracts Layer 0 `src/model/types.rs` and `src/model/checkpoint.rs`. BLOCKS all user stories.
- **User Story 1 (Phase 3, P1 🎯 MVP)**: Depends on Foundational (Phase 2). Extracts Layers 0–3 production submodules in strict bottom-up layer order (`T011`, `T012` → `T013` → `T014` → `T015` → `T016`).
- **User Story 2 (Phase 4, P1)**: Depends on US1 (Phase 3) so all 7 domain submodule files and `///` rustdoc comments exist before writing `src/model/mod.rs` header docs (`T017`) and auditing verbatim doc/doctest preservation (`T018`).
- **User Story 4 (Phase 5, P2 — pre-cutover)**: Depends on US1 (Phase 3). Can run in parallel with US2 (Phase 4) since US4 appends `#[cfg(test)] mod tests` to the 5 domain submodules while US2 authors `src/model/mod.rs`. MUST complete before US3 deletes `src/model.rs` (`T025`) so all 33 unit tests are relocated cleanly while `src/model.rs` is still on disk.
- **User Story 3 (Phase 6, P1)**: Depends on US1 (Phase 3), US2 (Phase 4), and US4 (Phase 5). Executes the atomic facade cutover (`T024`–`T025`) and proves exact test-count parity, isolated submodule test execution, zero-warning rustdoc, bidirectional deterministic CPU parity (`pre -> post` & `post -> pre`), warm incremental build non-regression, and Criterion benchmark non-regression (`T026`–`T033`).
- **User Story 5 (Phase 7, P2)**: Depends on US3 (Phase 6) cutover (`src/model.rs` removed and `src/model/mod.rs` complete) to verify TDD Green on `scripts/verify_model_modules.py` (`T034`–`T035`) and wire permanent CI & local governance (`T036`–`T037`).
- **Polish (Phase 8)**: Depends on all User Stories (Phases 3–7) being complete.

### User Story Dependency Graph

```text
Phase 1 (Setup Baselines: T001-T005)
  └─▶ Phase 2 (Foundational: verify_model_modules.py Red + types.rs + checkpoint.rs: T006-T010)
        └─▶ Phase 3 (US1 - P1 MVP: Extract 5 Layer 0-3 production submodules: T011-T016)
              ├─▶ Phase 4 (US2 - P1: mod.rs 4-section docs + verbatim rustdoc audit: T017-T018)
              └─▶ Phase 5 (US4 - P2: Relocate all 33 unit tests verbatim [5 parallel tasks]: T019-T023)
                    └─▶ Phase 6 (US3 - P1: 14 pub use cutover, rm model.rs, bidirectional parity/build/bench: T024-T033)
                          └─▶ Phase 7 (US5 - P2: Audit Green + FR-011 check + CI/Makefile governance: T034-T037)
                                └─▶ Phase 8 (Polish: Pre-Merge Quality Gates & final git audit: T038-T039)
```

### Parallel Opportunities

- **Within Phase 2 (Foundational)**: After `T008` creates `src/model/`, `T009` (`src/model/types.rs`) and `T010` (`src/model/checkpoint.rs`) edit separate Layer 0 files and can run in parallel.
- **Within Phase 3 (US1)**: `T011` (`src/model/blocks.rs`) and `T012` (`src/model/legacy_cnn.rs`) edit separate files with no dependency between them and can run in parallel.
- **Across Phase 4 (US2) & Phase 5 (US4)**: Once Phase 3 completes, `T017` (`src/model/mod.rs`) can run concurrently with all 5 unit-test relocation tasks (`T019`–`T023`).
- **Within Phase 5 (US4)**: All 5 test relocation tasks (`T019`–`T023`) edit 5 distinct submodule files and can execute in parallel.
- **Within Phase 7 (US5)**: `T036` (`.github/workflows/ci.yml`) and `T037` (`Makefile`) edit separate files and can run in parallel.

---

## Parallel Examples

### Parallel Example: Foundational Layer 0 Core (Phase 2)

```bash
# After T008 creates src/model/, create both independent Layer 0 core files together:
Task: "T009 [P] Extract Layer 0 shared enums and metadata schemas into src/model/types.rs"
Task: "T010 [P] Implement Layer 0 consolidated checkpoint persistence helpers in src/model/checkpoint.rs"
```

### Parallel Example: User Story 1 (Blocks & Isolated Legacy CNN)

```bash
# Extract Layer 0 building blocks and Layer 1 isolated legacy CNN simultaneously:
Task: "T011 [P] [US1] Extract ConvBnAct, FusedInvertedBottleneck, UniversalInvertedBottleneck into src/model/blocks.rs"
Task: "T012 [P] [US1] Extract ConvBlock and DurianAudioCnn into src/model/legacy_cnn.rs"
```

### Parallel Example: User Story 4 (All 33 Unit Tests Across 5 Files)

```bash
# Relocate all 5 co-located test blocks simultaneously while src/model.rs is still on disk:
Task: "T019 [P] [US4] Relocate 5 building-block unit tests into src/model/blocks.rs"
Task: "T020 [P] [US4] Relocate 4 backbone unit tests into src/model/backbone.rs"
Task: "T021 [P] [US4] Relocate 4 legacy CNN unit tests into src/model/legacy_cnn.rs"
Task: "T022 [P] [US4] Relocate 9 pretrained conversion & manifest tests into src/model/pretrained.rs"
Task: "T023 [P] [US4] Relocate 11 composed MobileNetV4 unit tests into src/model/mobilenetv4.rs"
```

### Parallel Example: User Story 5 (Permanent CI & Local Governance)

```bash
# Wire permanent model-arch-audit + doc jobs into CI and update Makefile simultaneously:
Task: "T036 [P] [US5] Add model-arch-audit and doc jobs to .github/workflows/ci.yml"
Task: "T037 [P] [US5] Add verify_model_modules.py to arch-audit in Makefile"
```

---

## Implementation Strategy

### MVP First (Core Modular Split + Cutover Parity)

1. Complete **Phase 1: Setup** (`T001`–`T005`) while `src/model.rs` is untouched to capture authentic baselines.
2. Complete **Phase 2: Foundational** (`T006`–`T010`) to activate the TDD Red audit gate and extract Layer 0 `types.rs` + `checkpoint.rs`.
3. Complete **Phase 3: User Story 1** (`T011`–`T016`) to extract the remaining 5 domain submodules across Layers 0–3 (`<= 500` prod lines each).
4. Complete **Phase 4 (US2)** (`T017`–`T018`) and **Phase 5 (US4)** (`T019`–`T023`) in parallel so `src/model/mod.rs` overview docs and all 33 relocated tests are ready before cutover.
5. Complete **Phase 6: User Story 3** (`T024`–`T033`) to switch over to `src/model/mod.rs`, delete `src/model.rs`, and prove 100% test-count, bidirectional CPU parity, incremental build-time, and Criterion benchmark non-regression.
6. **STOP and VALIDATE**: At this checkpoint, the entire modular model refactoring is functionally live and behaviorally verified.

### Incremental Delivery & Governance Hardening

1. Complete **Phase 7: User Story 5** (`T034`–`T037`) to prove TDD Green on all 5 static gates and lock in permanent CI (`model-arch-audit` + `doc`) and `Makefile` governance.
2. Complete **Phase 8: Polish** (`T038`–`T039`) to run final Constitution pre-merge quality gates and confirm zero unintended external diffs.

---

## Approved Scope Deferrals & Follow-Up Remediation Tracker (`Constitution §Governance`)

Tracked per `plan.md` §Complexity Tracking, `spec.md` §Clarifications #3 & #4, and `data-model.md` §4.1 (no unjustified constitutional violations):

| Deferred Item                                                                                                                              | Constitutional / Spec Basis                       | Post-Refactoring Follow-Up Plan                                                                                   |
| :----------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------- |
| Direct standalone unit tests for `src/model/types.rs`, `src/model/checkpoint.rs`, and standalone `AcousticFusionHead`                      | `Constitution §II`, `FR-008`, `Clarification #3`  | Add dedicated unit tests in a post-refactoring PR after strict baseline test-count freeze is lifted.              |
| Additional runnable rustdoc examples on public APIs (`PoolingMode`, `MobileNetV4Backbone`, `AcousticFusionHead`, `DurianMobileNetV4`)      | `Constitution §V`, `FR-002`, `Clarification #3`   | Expand public rustdoc examples in a dedicated docs follow-up PR without violating baseline test-count equality.   |
| Library error-type modernization (`Box<dyn std::error::Error>` on `load_pretrained_package*`, `DurianMobileNetV4::from_config` wrapper)    | `Constitution §I`, `FR-002`, `Clarification #3`   | Replace with dedicated `thiserror` error enum in a planned API evolution PR.                                      |
| Atomic `.mpk` temp-file write hardening (`save_module_mpk`) and two-step manifest rename rollback (`prepare_from_safetensors_with_source`) | `Spec §Edge Cases`, `FR-004`, `Clarification #4`  | Harden trained checkpoint writes to atomic rename and add package rollback in a dedicated reliability PR.         |
| Syncing `docs/TECHNICAL_DESIGN.md` with the refactored `src/model/` module tree & rationale                                                | `Constitution §V`, `plan.md` §Complexity Tracking | Add a concise `src/model/` module layout & rationale update to `docs/TECHNICAL_DESIGN.md` in a docs follow-up PR. |

## Notes

- `[P]` tasks = different files, no dependencies on incomplete tasks.
- `[Story]` labels map every user-story task to `[US1]`–`[US5]` for traceability; Setup, Foundational, and Polish phases omit story labels.
- Do NOT delete `src/model.rs` (`T025`) until all 7 domain submodules (`T009`–`T015`), `src/model/mod.rs` docs (`T017`–`T018`), and all 33 unit test relocations (`T019`–`T023`) are complete.
- Delete temporary `examples/durian_006_model_parity_driver.rs`, detached worktree `/tmp/durian_006_baseline_wt`, and `/tmp/durian_006_*` files before committing (`T031`–`T032`).
