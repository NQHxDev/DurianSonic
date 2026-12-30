# Phase 1 Data Model & Module Architecture: Model Module Refactoring

**Feature**: `006-model-module-refactoring`
**Date**: 2026-12-20
**Input**: [spec.md](./spec.md), [research.md](./research.md)

## Overview

This pure structural refactoring decomposes `src/model.rs` (2,852 total physical lines: 1,641 production lines + 1,211 test lines) into a strictly layered, facade-encapsulated `src/model/` module tree (8 files) inside the existing single `durian-sonic` crate. All 14 public items (`PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`, `ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`, `DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`, `MobileNetV4Backbone`, `AcousticFusionHead`, `DurianMobileNetV4`, `ConvBlock`, `DurianAudioCnn`), their field names/types/visibilities, derives, serialization schemas, and method signatures remain 100% unchanged.

---

## Core Architectural Entities

### 1. Model Sub-Component (`src/model/*.rs`)

Each sub-component is a private Rust module (`mod <name>;`) owning a single well-defined model responsibility, an explicit layer assignment, and a strict physical production line ceiling.

| Field / Attribute  | Constraint / Validation Rule                                                                                                                                                                                                               |
| :----------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `path`             | Project-relative path under `src/model/` (`*.rs`), registered in `LAYER_MAP`                                                                                                                                                               |
| `visibility`       | Strictly private (`mod`), never `pub mod` or `pub(...) mod` (`FR-002`, `SC-004`)                                                                                                                                                           |
| `layer`            | Integer in `0..=4` (5-layer strict DAG); production imports MUST satisfy `dst.layer < src.layer` strictly (`FR-007`, `SC-006`)                                                                                                             |
| `production_lines` | Total physical lines (including blank lines, inline comments, and doc comments) outside brace-delimited `#[cfg(test)]` blocks, strictly `<= 500` (`FR-001`, `SC-005`); no unmapped standalone test-helper files allowed under `src/model/` |
| `internal_exports` | Shared cross-submodule helpers marked `pub(super)` exclusively (never `pub`, never `pub(crate)`, and never `pub(in ...)`) (`FR-002`)                                                                                                       |
| `colocated_tests`  | Inline `#[cfg(test)] mod tests` containing relocated unit tests with 100% preserved logic, inputs, and assertions (`FR-008`, `SC-002`)                                                                                                     |

#### Complete Submodule Inventory & Line Budget

| Submodule Path             | Layer | Responsibility                                                                                                                       | Est. Prod Lines |   Cap (`<= 500`)   | Co-located Tests |
| :------------------------- | :---: | :----------------------------------------------------------------------------------------------------------------------------------- | --------------: | :----------------: | ---------------: |
| `src/model/types.rs`       |   0   | Shared model enums & metadata schemas (`PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`)               |             ~75 |        PASS        |              0\* |
| `src/model/blocks.rs`      |   0   | Reusable neural network building blocks (`ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`)                      |            ~288 |        PASS        |                5 |
| `src/model/checkpoint.rs`  |   0   | Consolidated private low-level `.mpk` & atomic `.burnpack` persistence helpers (`pub(super)` only)                                   |            ~120 |        PASS        |              0\* |
| `src/model/backbone.rs`    |   1   | `MobileNetV4Backbone` architecture (`new`, `forward`, `num_params_count`, `save_mpk`)                                                |            ~189 |        PASS        |                4 |
| `src/model/legacy_cnn.rs`  |   1   | Legacy baseline acoustic CNN (`ConvBlock`, `DurianAudioCnn`), completely isolated from MobileNetV4/blocks/types/pretrained           |            ~212 |        PASS        |                4 |
| `src/model/pretrained.rs`  |   2   | Pretrained constants, private `timm_to_burn_remapper`, and `MobileNetV4Backbone` integrity-verified loading & SafeTensors conversion |            ~389 |        PASS        |                9 |
| `src/model/mobilenetv4.rs` |   3   | `AcousticFusionHead` and composed `DurianMobileNetV4` (constructors, inference, bundle export, freeze/unfreeze, warm-start transfer) |            ~418 |        PASS        |               11 |
| `src/model/mod.rs`         |   4   | Unified facade: 4 mandatory overview doc sections, 7 private `mod` declarations, and exact 14 explicit `pub use` re-exports          |            ~150 |        PASS        |                0 |
| **Total**                  |   —   | **8 files (7 domain submodules + 1 unified facade)**                                                                                 |      **~1,841** | **Max 418 <= 500** |      **33 / 33** |

_(Production lines change from 1,641 to ~1,841 because per-file headers, explicit sibling imports, and the 4-section `mod.rs` architecture overview add ~290 lines while `checkpoint.rs` eliminates ~90 lines of duplicated save/load code. Every file retains at least ~82 lines of headroom below the `<= 500` ceiling.)_

_\* **Approved Indirect-Coverage Scope Deferral (`FR-008`, `SC-002`, `Clarification #3`, `Constitution §Governance`)**: `types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead` (inside `mobilenetv4.rs`) have `0` direct standalone baseline unit tests because this structural refactoring enforces a strict baseline test-count freeze (`33 / 33` unit tests relocated verbatim, `0` tests added or removed). All three remain indirectly covered by relocated unit tests in `backbone.rs`, `pretrained.rs`, `mobilenetv4.rs`, and `legacy_cnn.rs`; direct standalone unit tests are explicitly tracked for post-refactoring follow-up._

---

### 2. Unified Model Entry Point (`src/model/mod.rs`)

The single public boundary exposes **exactly 14** baseline public symbols via explicit `pub use` statements while keeping all 7 child submodules strictly private.

| Category                 | Count  | Exported Symbols                                                               | Owning Submodule |
| :----------------------- | :----: | :----------------------------------------------------------------------------- | :--------------- |
| Shared Types & Schemas   |   4    | `PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata` | `types.rs`       |
| Reusable Building Blocks |   3    | `ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`          | `blocks.rs`      |
| Primary Backbone         |   1    | `MobileNetV4Backbone`                                                          | `backbone.rs`    |
| Pretrained Constants     |   2    | `DEFAULT_PRETRAINED_SOURCE_REPO`, `EXPECTED_BACKBONE_TENSORS`                  | `pretrained.rs`  |
| Primary Composed Model   |   2    | `AcousticFusionHead`, `DurianMobileNetV4`                                      | `mobilenetv4.rs` |
| Legacy Baseline CNN      |   2    | `ConvBlock`, `DurianAudioCnn`                                                  | `legacy_cnn.rs`  |
| **Total Public Surface** | **14** | **Exact 14-Symbol Parity with `src/model.rs` (0 missing, 0 extra)**            | —                |

#### Internal Cross-Submodule Helpers (`pub(super)` Only)

All internal shared helpers live in `src/model/checkpoint.rs` (Layer 0) and are strictly scoped to `pub(super)` (never re-exported publicly and never widened to `pub(crate)`):

| Helper Function         | Defined In      | Visibility     | Consumed By                                 | Responsibility                                                                                                  |
| :---------------------- | :-------------- | :------------- | :------------------------------------------ | :-------------------------------------------------------------------------------------------------------------- |
| `normalize_mpk_path`    | `checkpoint.rs` | `pub(super)`   | `checkpoint.rs` (and available to siblings) | Ensures `.mpk` extension when caller passes a path without `.mpk`                                               |
| `ensure_parent_dir_io`  | `checkpoint.rs` | `pub(super)`   | `checkpoint.rs`, `pretrained.rs`            | Creates non-empty parent directories via `fs::create_dir_all`, preserving exact `io::Error` for caller context  |
| `atomic_temp_path`      | `checkpoint.rs` | `pub(super)`   | `checkpoint.rs`, `pretrained.rs`            | Generates sibling temporary path `.{file_name}.{label}.{pid}.{nanos}.tmp` for atomic rename replacement         |
| `save_module_atomic_io` | `checkpoint.rs` | `pub(super)`   | `backbone.rs`                               | Atomic temp-file `BurnpackStore` write (`.auto_extension(false).overwrite(true)`) + rename with cleanup on fail |
| `save_module_mpk`       | `checkpoint.rs` | `pub(super)`   | `mobilenetv4.rs`, `legacy_cnn.rs`           | `.mpk` normalization, parent dir creation, existing file removal, and `BurnpackStore` save (`anyhow::Result`)   |
| `load_module_mpk`       | `checkpoint.rs` | `pub(super)`   | `mobilenetv4.rs`, `legacy_cnn.rs`           | `.mpk` normalization, existence check, and `BurnpackStore` load (`anyhow::Result`)                              |
| `timm_to_burn_remapper` | `pretrained.rs` | private (`fn`) | `pretrained.rs` only                        | Compiles regex key remapping rules from `timm` SafeTensors keys to `MobileNetV4Backbone` tensor paths           |

---

### 3. Model Dependency Hierarchy (Strict 5-Layer Acyclic DAG)

Every production import edge `(source -> target)` strictly satisfies `layer(source) > layer(target)` across Layers `0..=4`, guaranteeing zero circular dependencies and complete bidirectional isolation between `legacy_cnn.rs` and the MobileNetV4 family:

```mermaid
flowchart TD
    MOD["Layer 4: mod.rs (Public Facade)"]
    MNV4["Layer 3: mobilenetv4.rs"]
    PRE["Layer 2: pretrained.rs"]
    BB["Layer 1: backbone.rs"]
    CNN["Layer 1: legacy_cnn.rs"]
    TYP["Layer 0: types.rs"]
    BLK["Layer 0: blocks.rs"]
    CHK["Layer 0: checkpoint.rs"]

    MOD --> MNV4
    MOD --> PRE
    MOD --> BB
    MOD --> CNN
    MOD --> TYP
    MOD --> BLK
    MOD --> CHK

    MNV4 --> BB
    MNV4 -. "inherent method call" .-> PRE
    MNV4 --> TYP
    MNV4 --> CHK

    PRE --> BB
    PRE --> TYP
    PRE --> CHK

    BB --> TYP
    BB --> BLK
    BB --> CHK

    CNN --> CHK
```

#### Explicit Production Edge Matrix

| Source Submodule | Layer | Allowed Intra-Model Production Imports                                                                                             | Forbidden Intra-Model Imports                                     |
| :--------------- | :---: | :--------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------- |
| `types.rs`       |   0   | None                                                                                                                               | All sibling modules                                               |
| `blocks.rs`      |   0   | None                                                                                                                               | All sibling modules                                               |
| `checkpoint.rs`  |   0   | None                                                                                                                               | All sibling modules                                               |
| `backbone.rs`    |   1   | `types`, `blocks`, `checkpoint`                                                                                                    | `legacy_cnn`, `pretrained`, `mobilenetv4`, `mod`                  |
| `legacy_cnn.rs`  |   1   | `checkpoint` **only**                                                                                                              | `types`, `blocks`, `backbone`, `pretrained`, `mobilenetv4`, `mod` |
| `pretrained.rs`  |   2   | `backbone`, `types`, `checkpoint`                                                                                                  | `legacy_cnn`, `blocks`, `mobilenetv4`, `mod`                      |
| `mobilenetv4.rs` |   3   | `backbone`, `types`, `checkpoint` _(calls inherent `MobileNetV4Backbone::load_pretrained_package_with_pooling` from `pretrained`)_ | `legacy_cnn`, `blocks`, `mod`                                     |
| `mod.rs`         |   4   | Declares all 7 private `mod`s + 14 explicit `pub use` re-exports                                                                   | Glob `pub use ...::*`, `pub mod`                                  |

#### Legacy CNN Isolation Invariant (`FR-007`, `SC-006`)

- **Outbound (Production & `#[cfg(test)]`)**: `legacy_cnn.rs` MUST NOT import or reference any code symbol from `types.rs`, `blocks.rs`, `backbone.rs`, `pretrained.rs`, or `mobilenetv4.rs` in either production code or its `#[cfg(test)]` block. Its only permitted intra-model dependency is `checkpoint.rs`. (Its struct rustdoc links to the public facade `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)`, which is a comment-only documentation cross-reference, not a code import.)
- **Inbound (Production & `#[cfg(test)]`)**: No MobileNetV4, block, type, checkpoint, or pretrained submodule may import from `legacy_cnn.rs` in either production code or its `#[cfg(test)]` block. Only `mod.rs` declares `mod legacy_cnn;` and re-exports `ConvBlock` and `DurianAudioCnn`.
- **Cross-Module Inherent Call Guard**: Production code in Layer 0–1 submodules (`types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`) MUST NOT invoke `MobileNetV4Backbone` pretrained methods defined in Layer 2 `pretrained.rs` (`load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, `prepare_from_safetensors`), even without an explicit sibling `use` import. Only `pretrained.rs` and Layer 3 `mobilenetv4.rs` may call them in production.

---

### 4. Unit Test Relocation Map (33 / 33 Tests Preserved Verbatim)

| Target Submodule | Count | Relocated `#[test]` Functions                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Hygiene Adjustment                                                                    |
| :--------------- | ----: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------ |
| `blocks.rs`      |     5 | `test_conv_bn_act_forward_shape`, `test_fused_inverted_bottleneck_stride1_residual`, `test_fused_inverted_bottleneck_stride2_no_residual`, `test_universal_inverted_bottleneck_extra_dw_variant`, `test_universal_inverted_bottleneck_stride2_downsampling`                                                                                                                                                                                                                                                                                                                       | None                                                                                  |
| `backbone.rs`    |     4 | `test_mobilenetv4_backbone_freq_preserve_128x128`, `test_mobilenetv4_backbone_freq_preserve_224x224`, `test_mobilenetv4_backbone_global_avg_pooling`, `test_mobilenetv4_backbone_param_count`                                                                                                                                                                                                                                                                                                                                                                                     | Strip 2 decorative comment separators (`// ============` from original L1738 & L1740) |
| `legacy_cnn.rs`  |     4 | `test_conv_block_spatial_downsampling`, `test_durian_audio_cnn_forward_shape_and_proba_simplex`, `test_durian_audio_cnn_boundary_inputs_stability`, `test_durian_audio_cnn_mpk_save_load_and_size_budget`                                                                                                                                                                                                                                                                                                                                                                         | None                                                                                  |
| `pretrained.rs`  |     9 | `test_pretrained_manifest_load_and_validate`, `test_load_pretrained_package_missing_file`, `test_load_pretrained_package_missing_manifest`, `test_load_pretrained_package_wrong_architecture`, `test_load_pretrained_package_wrong_format_version`, `test_save_and_load_synthetic_backbone_burnpack`, `test_load_pretrained_package_tampered_sha256_rejected`, `test_prepare_from_safetensors_timm_roundtrip`, `test_prepare_from_safetensors_failure_leaves_no_partial_files`                                                                                                    | None                                                                                  |
| `mobilenetv4.rs` |    11 | `test_durian_mobilenetv4_new_and_from_config`, `test_durian_mobilenetv4_forward_proba_simplex`, `test_durian_mobilenetv4_numerical_stability`, `test_durian_mobilenetv4_deterministic_inference`, `test_durian_mobilenetv4_param_count`, `test_durian_mobilenetv4_save_load_bundle`, `test_load_backbone_from_checkpoint_success`, `test_load_backbone_from_checkpoint_missing_file`, `test_load_backbone_from_checkpoint_corrupt_file`, `test_durian_mobilenetv4_try_from_config_loads_pretrained_weights`, `test_durian_mobilenetv4_try_from_config_rejects_missing_pretrained` | None                                                                                  |

#### 4.1 Indirect-Coverage Traceability Matrix & Reviewer Confirmation (`FR-008`, `SC-002`)

To confirm that all three deferred sub-components/structs (`types.rs`, `checkpoint.rs`, and standalone `AcousticFusionHead`) remain exercised by relocated tests under the strict baseline test-count freeze (`0` tests added/removed):

| Deferred Sub-Component | Symbol / Helper                                                                   | Exercised Indirectly By Relocated `#[test]` Function(s)                                                                                                                                                                                                                           |
| :--------------------- | :-------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `types.rs`             | `PoolingMode` (`FreqPreserve`, `GlobalAvg`)                                       | `backbone::tests::test_mobilenetv4_backbone_freq_preserve_128x128`, `backbone::tests::test_mobilenetv4_backbone_freq_preserve_224x224`, `backbone::tests::test_mobilenetv4_backbone_global_avg_pooling`, `mobilenetv4::tests::test_durian_mobilenetv4_new_and_from_config`        |
| `types.rs`             | `BackboneInitMode` (`ImagenetPretrained`, `CrossPlatformWarmStart`, `RandomInit`) | `mobilenetv4::tests::test_durian_mobilenetv4_new_and_from_config`, `mobilenetv4::tests::test_durian_mobilenetv4_try_from_config_loads_pretrained_weights`, `mobilenetv4::tests::test_durian_mobilenetv4_try_from_config_rejects_missing_pretrained`                               |
| `types.rs`             | `PretrainedManifest`                                                              | `pretrained::tests::test_pretrained_manifest_load_and_validate`, `pretrained::tests::test_load_pretrained_package_wrong_architecture`, `pretrained::tests::test_load_pretrained_package_wrong_format_version`, `pretrained::tests::test_prepare_from_safetensors_timm_roundtrip`  |
| `types.rs`             | `ModelBundleMetadata`                                                             | `mobilenetv4::tests::test_durian_mobilenetv4_save_load_bundle`                                                                                                                                                                                                                    |
| `checkpoint.rs`        | `normalize_mpk_path`                                                              | `mobilenetv4::tests::test_durian_mobilenetv4_save_load_bundle`, `legacy_cnn::tests::test_durian_audio_cnn_mpk_save_load_and_size_budget`                                                                                                                                          |
| `checkpoint.rs`        | `ensure_parent_dir_io`                                                            | `pretrained::tests::test_save_and_load_synthetic_backbone_burnpack`, `pretrained::tests::test_prepare_from_safetensors_timm_roundtrip`                                                                                                                                            |
| `checkpoint.rs`        | `atomic_temp_path`                                                                | `pretrained::tests::test_save_and_load_synthetic_backbone_burnpack`, `pretrained::tests::test_prepare_from_safetensors_timm_roundtrip`, `pretrained::tests::test_prepare_from_safetensors_failure_leaves_no_partial_files`                                                        |
| `checkpoint.rs`        | `save_module_atomic_io`                                                           | `pretrained::tests::test_save_and_load_synthetic_backbone_burnpack`, `pretrained::tests::test_load_pretrained_package_tampered_sha256_rejected`                                                                                                                                   |
| `checkpoint.rs`        | `save_module_mpk`                                                                 | `mobilenetv4::tests::test_durian_mobilenetv4_save_load_bundle`, `mobilenetv4::tests::test_load_backbone_from_checkpoint_success`, `legacy_cnn::tests::test_durian_audio_cnn_mpk_save_load_and_size_budget`                                                                        |
| `checkpoint.rs`        | `load_module_mpk`                                                                 | `mobilenetv4::tests::test_durian_mobilenetv4_save_load_bundle`, `mobilenetv4::tests::test_load_backbone_from_checkpoint_success`, `mobilenetv4::tests::test_load_backbone_from_checkpoint_corrupt_file`, `legacy_cnn::tests::test_durian_audio_cnn_mpk_save_load_and_size_budget` |
| `mobilenetv4.rs`       | `AcousticFusionHead::new`, `AcousticFusionHead::forward`                          | `mobilenetv4::tests::test_durian_mobilenetv4_new_and_from_config`, `mobilenetv4::tests::test_durian_mobilenetv4_forward_proba_simplex`, `mobilenetv4::tests::test_durian_mobilenetv4_numerical_stability`, `mobilenetv4::tests::test_durian_mobilenetv4_deterministic_inference`  |

**Reviewer Confirmation Procedure**: Execute `cargo test --lib model::` and confirm every listed indirect test passes with `0` failures, and verify via `scripts/verify_model_modules.py` that zero dead-code warnings appear under `cargo clippy --all-targets -- -D warnings`.

---

### 5. Model Validation Baseline (Pre-Merge Acceptance Artifact)

Captured before refactoring `src/model.rs` (stored in `/tmp/durian_006_*`, never committed to git):

| Baseline Component               | Format / Location                                                                                                                                                                            | Verification Criterion                                                                                                                                                                                                                                                                                              |
| :------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Baseline Git Commit              | `BASELINE_COMMIT` (detached worktree checkout)                                                                                                                                               | Used to execute true reverse-direction (`post -> pre`) checkpoint, bundle, and package reload                                                                                                                                                                                                                       |
| Baseline Passing Test Count      | `BASELINE_TEST_COUNT` (exact sum of `passed` counts across all `cargo test --all` suites, including compiled `no_run` doctests)                                                              | Exact equality post-refactoring (`0` tests or doctests added/removed, `0` failures, `0` change in `ignored` count)                                                                                                                                                                                                  |
| Baseline Criterion Benchmarks    | Criterion baseline `durian006_pre`                                                                                                                                                           | `0` regressions beyond noise, or `<= +5%` median delta on 1 clean idle-host confirmation run (AC power, minimal background load — overrides sub-5% `p < 0.05` flags)                                                                                                                                                |
| Baseline Incremental Build Times | `/tmp/durian_006_baseline_build.json`                                                                                                                                                        | Median of 3 warm runs on Layer 3 leaf edit (`cargo check --all-targets`, `cargo build --release`) delta `<= +5%` (max 1 clean idle-host retry if single-run spread `> 10%`)                                                                                                                                         |
| Baseline Deterministic Artifacts | `/tmp/durian_006_pre/` (`mnv4_bundle.mpk`, `.meta.json`, `legacy_cnn.mpk`, `synthetic_timm.safetensors`, `pretrained.burnpack`, `pretrained.manifest.json`, `*_logits.json`, `*_proba.json`) | Bidirectional reload (`pre -> post` & `post -> pre`) with `0` `NaN`/`Inf` values, max absolute delta `<= 1e-6` on **both** raw logits and `forward_proba` (plus backbone features), exact un-normalized 22-field `ModelBundleMetadata` equality (including `artifact_size_bytes`), and 230-tensor conversion parity |
