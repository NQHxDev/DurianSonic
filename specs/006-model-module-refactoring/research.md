# Phase 0 Research: Model Module Refactoring

**Feature**: `006-model-module-refactoring`
**Date**: 2026-12-20
**Input**: [spec.md](./spec.md)

## Research Summary

All technical unknowns from auditing `src/model.rs` (2,852 total physical lines: 1,641 production lines + 1,211 co-located test lines containing 33 `#[test]` functions, 14 `pub` items, 39 public inherent methods, 3 rustdoc examples, and 2 private helpers) have been resolved directly against the live codebase (`rustc 1.100.1`, Rust Edition 2021, `burn 0.22.1`, single `durian-sonic` crate, and sibling refactoring `005-training-module-refactoring` conventions). Zero `NEEDS CLARIFICATION` items remain.

---

## R-001: Module Decomposition & Strict <= 500-Line Production Budget

### Findings from Codebase Audit

Exact production line counts (total physical lines — including blank lines, inline `//` comments, doc comments, and attributes — outside `#[cfg(test)]` blocks) in `src/model.rs` (lines 1–1641):

| Item Group                                                                                                       | Original Line Span | Production Lines | Visibility / Kind                    |
| :--------------------------------------------------------------------------------------------------------------- | :----------------- | ---------------: | :----------------------------------- |
| Module header & imports                                                                                          | L1–L26             |               26 | Module header                        |
| Shared types & metadata (`PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`)         | L27–L88            |               62 | 2 `pub enum`, 2 `pub struct`         |
| Reusable building blocks (`ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`)                 | L90–L362           |              273 | 3 `pub struct` (7 `pub fn` methods)  |
| Pretrained constants & timm key remapper (`DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`, helper) | L364–L401          |               38 | 2 `pub const`, 1 private `fn`        |
| Atomic temporary-file path builder (`atomic_temp_path`)                                                          | L403–L419          |               17 | 1 private `fn`                       |
| `MobileNetV4Backbone` struct + core impl (`new`, `forward`, `num_params_count`, `save_mpk`)                      | L421–L616          |              196 | 1 `pub struct` (4 `pub fn` methods)  |
| `MobileNetV4Backbone` pretrained impl (`load_pretrained_package*`, `prepare_from_safetensors*`)                  | L618–L954          |              337 | 4 `pub fn` inherent methods          |
| `AcousticFusionHead` struct + impl (`new`, `forward`)                                                            | L956–L1051         |               96 | 1 `pub struct` (2 `pub fn` methods)  |
| `DurianMobileNetV4` struct + impl (`new`, `*from_config*`, `forward*`, `save_*`, `load_*`, `freeze/unfreeze`)    | L1053–L1397        |              345 | 1 `pub struct` (14 `pub fn` methods) |
| Legacy baseline CNN (`ConvBlock`, `DurianAudioCnn`)                                                              | L1399–L1640        |              242 | 2 `pub struct` (8 `pub fn` methods)  |

**Critical Sizing & Ownership Findings**:

1. Keeping all `impl MobileNetV4Backbone` methods in one file (`backbone.rs`) would yield `196 + 337 + 38 = 571` production lines, violating `FR-001` and `SC-005` (`<= 500` physical production lines) and mixing neural network architecture math with Hugging Face / SafeTensors conversion and SHA-256 manifest verification.
2. In Rust, inherent `impl MobileNetV4Backbone` blocks may reside in separate submodules within the same crate. Separating `MobileNetV4Backbone` architecture (`backbone.rs`, ~189 lines) from its pretrained conversion/integrity loading (`pretrained.rs`, ~389 lines) keeps both well below 500 lines and establishes a clean one-way Layer 2 → Layer 1 boundary.
3. Consolidating duplicated `.mpk` save/load logic from `DurianMobileNetV4` (lines 1182–1237, 56 lines) and `DurianAudioCnn` (lines 1567–1639, 73 lines) plus atomic `.burnpack` persistence helpers (`MobileNetV4Backbone::save_mpk` and `atomic_temp_path`) into `checkpoint.rs` (~120 lines) reduces `mobilenetv4.rs` (`AcousticFusionHead` + `DurianMobileNetV4`) from ~441 lines down to ~418 production lines (~82 lines of margin below 500) and `legacy_cnn.rs` down to ~212 production lines (~288 lines of margin below 500).

### Decision

Replace `src/model.rs` with **8 files** under `src/model/` (7 focused domain submodules matching `FR-003` 1-to-1, plus 1 unified facade `mod.rs`):

- `src/model/types.rs` (Layer 0, ~75 prod lines): `PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`.
- `src/model/blocks.rs` (Layer 0, ~288 prod lines): `ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`.
- `src/model/checkpoint.rs` (Layer 0, ~120 prod lines): private `pub(super)` persistence helpers (`normalize_mpk_path`, `ensure_parent_dir_io`, `atomic_temp_path`, `save_module_atomic_io`, `save_module_mpk`, `load_module_mpk`).
- `src/model/backbone.rs` (Layer 1, ~189 prod lines): `MobileNetV4Backbone` struct + core methods (`new`, `forward`, `num_params_count`, `save_mpk`).
- `src/model/legacy_cnn.rs` (Layer 1, ~212 prod lines): `ConvBlock`, `DurianAudioCnn` (completely isolated from MobileNetV4, `blocks`, `types`, and `pretrained`).
- `src/model/pretrained.rs` (Layer 2, ~389 prod lines): `DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`, private `timm_to_burn_remapper`, and inherent `impl MobileNetV4Backbone` pretrained methods (`load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, `prepare_from_safetensors`).
- `src/model/mobilenetv4.rs` (Layer 3, ~418 prod lines): `AcousticFusionHead` + `DurianMobileNetV4`.
- `src/model/mod.rs` (Layer 4, ~150 prod lines): 4 mandatory overview documentation sections (`FR-010`), 7 private `mod` declarations, and exact 14 explicit `pub use` re-exports.

### Rationale

- Every file stays comfortably under the `<= 500` physical production-line limit (largest is `mobilenetv4.rs` at ~418 lines, leaving ~82 lines of headroom; second largest is `pretrained.rs` at ~389 lines, leaving ~111 lines of headroom).
- Maps 1-to-1 to the 7 responsibilities enumerated in `FR-003` and `User Story 1 / 2`.
- Keeps `AcousticFusionHead` and `DurianMobileNetV4` together as the fusion/composition sub-component (`US-1 AS-1`, `FR-003 #6`) without over-fragmenting into tiny single-struct files.

### Alternatives Considered

1. **Splitting `AcousticFusionHead` into a separate `fusion.rs` (~105 lines)**: Considered, as it would trim `mobilenetv4.rs` to ~325 lines. Rejected because `FR-003 #6` and `US-1 AS-1` explicitly group the acoustic fusion head and composed primary MobileNetV4 model into one fusion/composition sub-component, and `mobilenetv4.rs` already has ~82 lines of headroom below the 500-line cap. If future heads or multi-head variants push `mobilenetv4.rs` toward 500 lines, `mod.rs` Placement Guidelines document extracting `fusion.rs` at Layer 1.
2. **Keeping `MobileNetV4Backbone` pretrained methods in `backbone.rs`**: Rejected because it reaches ~571 production lines (violating `<= 500`) and mixes architecture math with SafeTensors/SHA-256 I/O.
3. **Splitting `src/model/` into a separate Cargo workspace crate**: Explicitly prohibited by `FR-006` ("keep all model sub-components inside the existing single package").

---

## R-002: Public Facade Encapsulation, External Callers & Intra-Doc Links

### Findings from Codebase Audit

All external references to `model` across `src/`, `tests/`, `benches/`, and `examples/`:

- `src/lib.rs:6`: `pub mod model;`
- `src/main.rs:577`: `use durian_sonic::model::MobileNetV4Backbone;`
- `benches/training_benchmarks.rs:9,76`: `DurianMobileNetV4`, `durian_sonic::model::PoolingMode`
- `src/training/evaluation.rs:14`: `use crate::model::DurianMobileNetV4;`
- `src/training/loss.rs:109`: `use crate::model::DurianAudioCnn;` (in unit test)
- `src/training/optim.rs:141`: `crate::model::DurianMobileNetV4`
- `src/training/pipeline.rs:7,35,69,406,537,698,699`: `DurianMobileNetV4`, `ModelBundleMetadata`
- `src/training/trainer.rs:16,569,629,723,833,957,1028`: `DurianMobileNetV4`, `PoolingMode`
- `tests/integration_test.rs`: no direct model imports (uses `durian_sonic::{mean, normalize, relu}`).

Total baseline public symbols in `src/model.rs`: **14** (10 structs, 2 enums, 2 constants).

**Critical Intra-Doc Link Audit**:

Only 2 intra-doc links exist in `src/model.rs`:

1. Line 643 (`MobileNetV4Backbone::load_pretrained_package_with_pooling`): `[`PoolingMode`]` — resolves cleanly inside `pretrained.rs` because `pretrained.rs` imports `super::types::PoolingMode`.
2. Line 1452 (`DurianAudioCnn` struct rustdoc): `/// For production training and inference, prefer [`DurianMobileNetV4`].` — when moved to `legacy_cnn.rs` (which MUST NOT import `mobilenetv4.rs` per `FR-007`), a bare `[`DurianMobileNetV4`]` would fail `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` with an unresolved intra-doc link warning!

### Decision

- Keep `src/lib.rs` untouched (`pub mod model;`).
- Declare all 7 submodules strictly private (`mod <name>;`, zero `pub mod`) in `src/model/mod.rs`.
- Re-export all 14 public symbols explicitly by name via `pub use` in `src/model/mod.rs` (zero glob `pub use ...::*;`).
- Restrict all shared internal helpers in `checkpoint.rs` strictly to `pub(super)` (never `pub` and never `pub(crate)`).
- Rewrite the single intra-doc link on `DurianAudioCnn` in `legacy_cnn.rs` to `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)` so rustdoc resolves it through the public facade with zero warnings while keeping `legacy_cnn.rs` completely free of any `use` or code reference to `mobilenetv4.rs`.
- Preserve all 3 existing rustdoc code examples (`DurianMobileNetV4::load_backbone_from_checkpoint` (`no_run`), `ConvBlock`, `DurianAudioCnn`) verbatim (zero new doctests added per `FR-002` & `FR-008`).

### Rationale

- Guarantees 100% backward compatibility across `src/main.rs`, `src/training/*`, `benches/training_benchmarks.rs`, and doctests with zero edits to any external file.
- Prevents external callers from coupling to internal submodule paths (`durian_sonic::model::backbone::MobileNetV4Backbone` will fail to compile).
- Preserves clean `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` without violating legacy CNN isolation.

### Alternatives Considered

1. **Importing `DurianMobileNetV4` in `legacy_cnn.rs` solely for rustdoc**: Rejected — violates `FR-007` legacy CNN isolation and `GATE-ACYCLIC`.
2. **Dropping the link to `DurianMobileNetV4` from `DurianAudioCnn`'s doc comment**: Rejected — violates `FR-002` ("preserving all existing public API documentation... with zero broken cross-references").

---

## R-003: Shared Checkpoint Persistence Consolidation (`checkpoint.rs`)

### Findings from Codebase Audit

Three distinct checkpoint persistence paths exist in `src/model.rs`:

1. **`DurianMobileNetV4::save_mpk` (L1182–1212) and `DurianAudioCnn::save_mpk` (L1567–1602)** — 100% identical logic:
    - Normalize extension to `.mpk` if not already `.mpk` (`path.with_extension("mpk")`).
    - Create parent directories via `fs::create_dir_all(parent)` with context `"Failed to create directory: {}"`.
    - Remove existing file if `normalized_path.is_file()` with context `"Failed to remove existing model file: {}"`.
    - Save via `BurnpackStore::from_file(&normalized_path)` (default `auto_extension` behavior matching Burn 0.22.1) + `self.save_into(&mut store)` mapping errors to `anyhow::anyhow!("Failed to save model: {:?}", e)`.
    - Return `Ok(normalized_path)`.
2. **`DurianMobileNetV4::load_mpk` (L1214–1237) and `DurianAudioCnn::load_mpk` (L1612–1639)** — 100% identical logic:
    - Normalize extension to `.mpk`.
    - Bail with `"Model file not found: {}"` if `!normalized_path.exists()`.
    - Load via `BurnpackStore::from_file(&normalized_path)` + `self.load_from(&mut store)` with context `"Failed to load model from {}"`.
3. **Atomic `.burnpack` persistence in `MobileNetV4Backbone::save_mpk` (L589–616) and `prepare_from_safetensors_with_source` (L850–933)**:
    - Uses `atomic_temp_path(target, label)` generating `.{file_name}.{label}.{pid}.{nanos}.tmp` in the target's parent directory.
    - Uses `BurnpackStore::from_file(&tmp_path).auto_extension(false).overwrite(true)` to preserve exact caller file extensions (such as `.burnpack` or custom extensions) without appending `.bpk`/`.mpk`.
    - `MobileNetV4Backbone::save_mpk` returns `Result<(), std::io::Error>` and removes `tmp_path` on `save_into` or `fs::rename` failure.
    - `prepare_from_safetensors_with_source` writes `tmp_package`, computes its SHA-256, writes `tmp_manifest`, and then renames `tmp_package` → `output_package` and `tmp_manifest` → `output_manifest` (removing temp files on any failure so zero partial files are ever left at final destinations).

### Decision

Consolidate all shared file-handling and `ModuleSnapshot` serialization helpers into `src/model/checkpoint.rs` (Layer 0, strictly `pub(super)` visibility):

- `pub(super) fn normalize_mpk_path(path: &Path) -> PathBuf`
- `pub(super) fn ensure_parent_dir_io(path: &Path) -> std::io::Result<()>` (safely skips empty parent `""` for bare relative filenames)
- `pub(super) fn atomic_temp_path(target: &Path, label: &str) -> PathBuf`
- `pub(super) fn save_module_atomic_io<M: ModuleSnapshot>(module: &M, path: &Path, label: &str) -> Result<(), std::io::Error>` (used by `MobileNetV4Backbone::save_mpk`)
- `pub(super) fn save_module_mpk<M: ModuleSnapshot>(module: &M, output_path: &Path) -> anyhow::Result<PathBuf>` (used by `DurianMobileNetV4::save_mpk` and `DurianAudioCnn::save_mpk`)
- `pub(super) fn load_module_mpk<M: ModuleSnapshot>(module: &mut M, input_path: &Path) -> anyhow::Result<()>` (used by `DurianMobileNetV4::load_mpk` and `DurianAudioCnn::load_mpk`)

### Rationale

- Eliminates 100% of duplicated `.mpk` save/load and directory/temp-path logic across `backbone.rs`, `pretrained.rs`, `mobilenetv4.rs`, and `legacy_cnn.rs` (`FR-004`).
- Preserves each exact public return type (`std::io::Error` vs `anyhow::Result`), exact error-message wording, exact `.mpk` vs `.auto_extension(false)` BurnpackStore behavior, and exact two-file atomic failure cleanup in `prepare_from_safetensors_with_source` (`Edge Cases`, `FR-004`).
- Keeps `checkpoint.rs` at Layer 0 with zero dependencies on any other model submodule, enabling both `backbone.rs` and `legacy_cnn.rs` to depend on `checkpoint.rs` without creating any cross-architecture coupling.

### Alternatives Considered

1. **Unifying `MobileNetV4Backbone::save_mpk` and `DurianMobileNetV4::save_mpk` into one single function returning `anyhow::Result`**: Rejected — changes the public return type of `MobileNetV4Backbone::save_mpk` (`Result<(), std::io::Error>`) and breaks `FR-002` backward compatibility.
2. **Keeping `atomic_temp_path` inside `pretrained.rs`**: Rejected — `backbone.rs` (Layer 1) needs `atomic_temp_path` for `save_mpk`, which would create an upward Layer 1 → Layer 2 dependency violation. Placing it in Layer 0 `checkpoint.rs` keeps the graph strictly downward.

---

## R-004: Strict 5-Layer Acyclic Dependency Graph & Permanent CI Architectural Audit

### Findings from Codebase Audit

- `scripts/verify_training_modules.py` already provides the established zero-dependency Python 3 architectural audit pattern wired into `.github/workflows/ci.yml` (`training-arch-audit` job) and `Makefile` (`arch-audit` target).
- Analyzing every production symbol reference across the 8 proposed `src/model/` files yields a strictly acyclic 5-layer DAG (`Layers 0..=4`):
    - **Layer 0**: `types.rs`, `blocks.rs`, `checkpoint.rs` (zero intra-model production imports)
    - **Layer 1**: `backbone.rs` → `{types, blocks, checkpoint}`; `legacy_cnn.rs` → `{checkpoint}`
    - **Layer 2**: `pretrained.rs` → `{backbone, types, checkpoint}`
    - **Layer 3**: `mobilenetv4.rs` → `{backbone, types, checkpoint}` (plus inherent call to Layer 2 `MobileNetV4Backbone::load_pretrained_package_with_pooling`)
    - **Layer 4**: `mod.rs` → all 7 private submodules
- Note on inherent method calls across layers: In Rust, `mobilenetv4.rs` (Layer 3) invokes `MobileNetV4Backbone::load_pretrained_package_with_pooling` (implemented in Layer 2 `pretrained.rs`) without an explicit `use super::pretrained::...` statement. Crucially, `backbone.rs` (Layer 1) NEVER calls any method defined in `pretrained.rs` (Layer 2) — verified across lines 470–616 of `src/model.rs` — so both the syntactic import graph AND the semantic call graph strictly flow downward.
- Hygiene scan of `src/model.rs` found:
    - 2 decorative separator comments at lines 1738 and 1740 (`// ============================================================================`) inside `#[cfg(test)] mod tests`.
    - 0 emojis anywhere in `src/model.rs`.
    - 0 `use super::*;` in production code (only inside `#[cfg(test)] mod tests`).

### Decision

Create `scripts/verify_model_modules.py` following the exact 5-gate fail-closed architecture of `scripts/verify_training_modules.py`, tailored to `src/model/` (`--max-lines 500`):

1. **`GATE-LAYOUT`**: `src/model/` exists, `src/model.rs` removed, `src/model/mod.rs` exists, and every `.rs` file under `src/model/` is explicitly registered in `LAYER_MAP`.
2. **`GATE-SIZE`**: Every `.rs` file under `src/model/` has `<= 500` physical production lines (all lines outside `#[cfg(test)]` blocks, including blank lines and comments).
3. **`GATE-FACADE`**: 0 `pub mod` / `pub(...) mod` declarations, 0 `pub(crate)` widening in `src/model/**/*.rs`, 0 glob `pub use ...::*;` statements, exact 14-symbol public interface set equality in `src/model/mod.rs`, and all 4 mandatory overview documentation sections present in `src/model/mod.rs`.
4. **`GATE-ACYCLIC`**: 0 production cycles, 0 test-graph cycles (per `FR-007`), 0 upward or same-layer production edges (`layer(src) > layer(dst)` strictly enforced across Layers `0..=4`), and complete bidirectional `legacy_cnn.rs` isolation (`legacy_cnn.rs` may only import `checkpoint.rs`; no MobileNetV4/blocks/types/pretrained submodule may import `legacy_cnn.rs`).
5. **`GATE-HYGIENE`**: 0 `use super::*;` in production code, 0 decorative separators (`// ===...` / `// ---...`) anywhere in `src/model/**/*.rs`, and 0 emojis anywhere in `src/model/**/*.rs`.

Wire `scripts/verify_model_modules.py` permanently into:

- `.github/workflows/ci.yml`: add `model-arch-audit` job and include it in `build.needs`.
- `Makefile`: run both `verify_training_modules.py` and `verify_model_modules.py` in `arch-audit` (which is already wired into `make ci`).

### Rationale

- Mirrors the battle-tested `005-training-module-refactoring` governance model while enforcing every model-specific constraint (`<= 500` lines, exact 14 public symbols, legacy CNN isolation, cycle-free test imports).
- Zero added Cargo dependencies; runs in `< 1s` in CI on standard Python 3.

### Alternatives Considered

1. **Extending `verify_training_modules.py` into a monolithic multi-module auditor**: Rejected because keeping `scripts/verify_model_modules.py` independent allows each module's layer map, public symbol inventory, isolation boundary, and line cap (`800` vs `500`) to evolve cleanly with dedicated CI job diagnostics (`training-arch-audit` and `model-arch-audit`).
2. **Using `cargo-modules`**: Rejected — not installed in CI/local toolchains and cannot check 500-line caps, doc sections, `pub(crate)` widening, or hygiene rules.

---

## R-005: Unit Test Relocation, Baseline Freeze & Approved Scope Deferrals

### Findings from Codebase Audit

`src/model.rs` contains **33 `#[test]` functions** (lines 1642–2852, 1,211 lines) and **3 rustdoc examples** (lines 1336–1352 `no_run`, lines 1405–1415 runnable, lines 1467–1478 runnable):

| Owning Submodule | Relocated `#[test]` Count | Test Functions                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| :--------------- | ------------------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `blocks.rs`      |                         5 | `test_conv_bn_act_forward_shape`, `test_fused_inverted_bottleneck_stride1_residual`, `test_fused_inverted_bottleneck_stride2_no_residual`, `test_universal_inverted_bottleneck_extra_dw_variant`, `test_universal_inverted_bottleneck_stride2_downsampling`                                                                                                                                                                                                                                                                                                                       |
| `backbone.rs`    |                         4 | `test_mobilenetv4_backbone_freq_preserve_128x128`, `test_mobilenetv4_backbone_freq_preserve_224x224`, `test_mobilenetv4_backbone_global_avg_pooling`, `test_mobilenetv4_backbone_param_count`                                                                                                                                                                                                                                                                                                                                                                                     |
| `legacy_cnn.rs`  |                         4 | `test_conv_block_spatial_downsampling`, `test_durian_audio_cnn_forward_shape_and_proba_simplex`, `test_durian_audio_cnn_boundary_inputs_stability`, `test_durian_audio_cnn_mpk_save_load_and_size_budget`                                                                                                                                                                                                                                                                                                                                                                         |
| `pretrained.rs`  |                         9 | `test_pretrained_manifest_load_and_validate`, `test_load_pretrained_package_missing_file`, `test_load_pretrained_package_missing_manifest`, `test_load_pretrained_package_wrong_architecture`, `test_load_pretrained_package_wrong_format_version`, `test_save_and_load_synthetic_backbone_burnpack`, `test_load_pretrained_package_tampered_sha256_rejected`, `test_prepare_from_safetensors_timm_roundtrip`, `test_prepare_from_safetensors_failure_leaves_no_partial_files`                                                                                                    |
| `mobilenetv4.rs` |                        11 | `test_durian_mobilenetv4_new_and_from_config`, `test_durian_mobilenetv4_forward_proba_simplex`, `test_durian_mobilenetv4_numerical_stability`, `test_durian_mobilenetv4_deterministic_inference`, `test_durian_mobilenetv4_param_count`, `test_durian_mobilenetv4_save_load_bundle`, `test_load_backbone_from_checkpoint_success`, `test_load_backbone_from_checkpoint_missing_file`, `test_load_backbone_from_checkpoint_corrupt_file`, `test_durian_mobilenetv4_try_from_config_loads_pretrained_weights`, `test_durian_mobilenetv4_try_from_config_rejects_missing_pretrained` |
| `types.rs`       |                       0\* | Covered indirectly by `backbone.rs`, `pretrained.rs`, and `mobilenetv4.rs` tests                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `checkpoint.rs`  |                       0\* | Covered indirectly by `backbone.rs`/`pretrained.rs` (`save_mpk`), `mobilenetv4.rs` (`save_mpk`/`load_mpk`), and `legacy_cnn.rs` (`save_mpk`/`load_mpk`) tests                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `mod.rs`         |                         0 | Pure facade + documentation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Total**        |               **33 / 33** | **100% preserved (0 added, 0 removed)**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

### Decision

- Relocate all 33 unit tests verbatim into `#[cfg(test)] mod tests` blocks inside their 5 owning submodules (`blocks.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs`), updating only internal `use` paths where needed and stripping only the 2 non-functional decorative comment separator lines (`L1738`, `L1740`) so `GATE-HYGIENE` passes cleanly.
- Maintain strict baseline test-count parity (`post_total_tests == BASELINE_TEST_COUNT`, including unit tests, integration tests, CLI tests, and doctests).
- Explicitly record the 3 approved scope deferrals from Spec Clarification #3 per `Constitution §Governance`:
    1. Direct standalone unit tests for `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead`.
    2. Additional runnable rustdoc examples on public model APIs that currently lack them.
    3. Library error-type modernization (e.g., replacing `Box<dyn std::error::Error>` on `load_pretrained_package*` or `DurianMobileNetV4::from_config` panic wrapper with typed library errors).

### Rationale

- Satisfies `FR-008`, `SC-002`, and `Clarification #3` without introducing behavioral or API drift during a pure structural refactoring.
- Enables isolated per-submodule test execution (e.g., `cargo test model::blocks`, `cargo test model::pretrained`, `cargo test model::legacy_cnn`).

### Alternatives Considered

1. **Moving `test_pretrained_manifest_load_and_validate` into `types.rs`**: Considered, since it serializes/deserializes `PretrainedManifest`. Kept in `pretrained.rs` alongside the other 8 `T018` pretrained tests so `types.rs` stays purely declarative data schemas matching Spec Clarification #3 ("indirect-only baseline coverage for the shared checkpoint persistence layer, shared model types, and standalone acoustic fusion head").

---

## R-006: Deterministic CPU Parity, Bidirectional Reload & Build/Benchmark Acceptance Gates

### Findings from Codebase Audit

- `DurianMobileNetV4::new` and `DurianAudioCnn::new` initialize weights randomly per call (no seed parameter in constructor), and `Dropout` layers are stochastic during training unless `dropout == 0.0` and `.freeze()` (eval mode) is applied.
- Therefore, deterministic inference parity MUST compare outputs of **identical serialized weights** loaded from a baseline checkpoint on deterministic CPU (`Device::flex()`) with `dropout = 0.0` and `.freeze()` on fixed deterministic synthetic tensors.
- `benches/training_benchmarks.rs` already includes `model_training/forward_pass` benchmarking `DurianMobileNetV4::forward` on `Device::flex()`.
- `Cargo` automatically compiles and runs any file placed temporarily in `examples/*.rs` via `cargo run --release --example <name>` with zero modifications to `Cargo.toml`, `Cargo.lock`, or `tests/`.

### Decision

Execute all 3 pre-merge refactoring acceptance gates (non-CI, run locally before merge per `Clarification #2`):

1. **Deterministic Inference, Bidirectional Checkpoint/Bundle Reload & 230-Tensor Conversion Parity (`FR-005`, `SC-003`)**:
    - Use a temporary standalone Cargo example `examples/durian_006_model_parity_driver.rs` (deleted before commit) plus a temporary detached `git worktree` at the pre-refactoring baseline commit (`/tmp/durian_006_baseline_wt`) to verify:
        - **Pre → Post reload**: Pre-refactoring `DurianMobileNetV4` bundle (`.mpk` + `.meta.json`), `DurianAudioCnn` checkpoint (`.mpk`), and converted pretrained backbone (`.burnpack` + `.manifest.json`) load cleanly in post-refactoring code with logits within `1e-6` and exact field-for-field `ModelBundleMetadata` equality across all 22 fields.
        - **Post → Pre reverse reload**: Post-refactoring `DurianMobileNetV4` bundle, `DurianAudioCnn` checkpoint, and converted pretrained backbone load cleanly against the pre-refactoring `src/model.rs` worktree checkout with logits within `1e-6` and exact field-for-field `ModelBundleMetadata` equality.
        - **230-Tensor Pretrained Conversion Parity & Atomic Failure Safety**: Offline conversion of the deterministic synthetic timm `.safetensors` fixture maps all `230` tensors identically with matching `PretrainedManifest` metadata, finiteness checks, SHA-256 verification, `<= 1e-6` backbone eval output parity, and zero partial files left behind on corrupt input.
2. **Warm Incremental Build-Time Non-Regression (`FR-006`, `SC-001`)**:
    - Measure median of 3 warm incremental runs of `cargo check --all-targets` and `cargo build --release` via Python `time.perf_counter()` after applying a minimal functional edit inside `AcousticFusionHead::new` (`let dropout2 = DropoutConfig::new(dropout * 0.5).init();` → `dropout * (0.5 + {i}e-9_f64)`, reverted cleanly between runs) on the same host before (`src/model.rs`) and after (`src/model/mobilenetv4.rs`). Require `post_median <= pre_median * 1.05`.
3. **Benchmark Non-Regression (`FR-009`, `SC-008`)**:
    - Capture Criterion baseline `durian006_pre` before refactoring via `cargo bench --bench training_benchmarks -- --save-baseline durian006_pre` and compare post-refactoring via `cargo bench --bench training_benchmarks -- --baseline durian006_pre` (0 regressions beyond noise, or median delta `<= +5%` on idle-host confirmation).

### Rationale

- Proves true two-way wire/serialization compatibility (`pre -> post` AND `post -> pre`) using the real pre-refactoring compiler artifact rather than a mocked schema check.
- Keeps `Cargo.toml`, `Cargo.lock`, `tests/`, and `benches/` 100% untouched.
- Separates fast permanent CI checks (`verify_model_modules.py`) from heavier one-time pre-merge refactoring acceptance gates per `Clarification #2`.

### Alternatives Considered

1. **Adding an integration test in `tests/` for parity**: Explicitly forbidden by `Clarification #1` and `FR-008` ("never committed to permanent test suites or package manifests"; zero new tests).
2. **One-way `pre -> post` checkpoint loading only**: Rejected by `Clarification #1` and `FR-005` ("true bidirectional checkpoint/bundle reload... against a pre-refactoring baseline checkout").
