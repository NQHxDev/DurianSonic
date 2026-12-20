# Interface Contracts: Model Module Public API, Architectural Audit & Parity Verification

**Feature**: `006-model-module-refactoring`
**Date**: 2026-12-20
**Input**: [spec.md](../spec.md), [data-model.md](../data-model.md)

## 1. Rust Public Facade Contract (`durian_sonic::model`)

External consumers (`src/lib.rs`, `src/main.rs`, `src/training/*`, `benches/training_benchmarks.rs`, `tests/integration_test.rs`, rustdoc doctests, and downstream Phase 4 consumers) MUST observe zero breaking changes (`FR-002`, `SC-004`). Every public item previously exported by `src/model.rs` MUST remain importable at `durian_sonic::model::<Item>` with identical definitions, field visibilities, derives, attributes, method signatures, and error semantics.

### 1.1 Encapsulation Contract

- `src/lib.rs` MUST remain untouched (`pub mod model;`).
- `src/model/mod.rs` MUST declare all 7 submodules strictly private (`mod <name>;`) — **zero `pub mod` or `pub(...) mod`** declarations.
- Importing any internal submodule path externally (e.g., `use durian_sonic::model::backbone::MobileNetV4Backbone;` or `use durian_sonic::model::checkpoint::save_module_mpk;`) MUST fail to compile.
- No item inside `src/model/**/*.rs` may widen visibility to `pub(crate)` or use path-scoped visibility `pub(in ...)` (including `pub(in crate::model)`). Cross-submodule internal helpers MUST use `pub(super)` exclusively.

### 1.2 Mandatory Public Re-Export Checklist (Exact 14-Symbol Set Equality)

`src/model/mod.rs` MUST explicitly re-export **exactly** the 14 baseline public items via named `pub use` statements — **zero missing items, zero extra items, and zero glob `pub use ...::*;` statements**:

```rust
// Shared model types & metadata schemas (src/model/types.rs)
pub use types::{BackboneInitMode, ModelBundleMetadata, PoolingMode, PretrainedManifest};

// Reusable neural network building blocks (src/model/blocks.rs)
pub use blocks::{ConvBnAct, FusedInvertedBottleneck, UniversalInvertedBottleneck};

// Primary MobileNetV4-Conv-Small backbone (src/model/backbone.rs)
pub use backbone::MobileNetV4Backbone;

// Pretrained weight constants (src/model/pretrained.rs)
pub use pretrained::{DEFAULT_PRETRAINED_SOURCE_REPO, EXPECTED_BACKBONE_TENSORS};

// Acoustic fusion head & composed MobileNetV4 model (src/model/mobilenetv4.rs)
pub use mobilenetv4::{AcousticFusionHead, DurianMobileNetV4};

// Legacy/baseline acoustic CNN architecture (src/model/legacy_cnn.rs)
pub use legacy_cnn::{ConvBlock, DurianAudioCnn};
```

### 1.3 Frozen Public Types, Constants & Inherent Method Signatures

1. **Frozen Public Enums (2, `0` public inherent methods)**:
    - `PoolingMode`: `FreqPreserve { freq_bands: usize }`, `GlobalAvg` (`#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]`).
    - `BackboneInitMode`: `ImagenetPretrained`, `CrossPlatformWarmStart`, `RandomInit` (`#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]`).
2. **Frozen Public Metadata Structs (2, `0` public inherent methods)**:
    - `PretrainedManifest` (9 `pub` fields, `#[derive(Debug, Clone, Serialize, Deserialize)]`).
    - `ModelBundleMetadata` (22 `pub` fields, `schema_version: u32`, `#[derive(Debug, Clone, Serialize, Deserialize)]`; zero timestamp or environment-dependent fields).
3. **Frozen Public Constants (2)**:
    - `pub const DEFAULT_PRETRAINED_SOURCE_REPO: &str = "timm/mobilenetv4_conv_small.e2400_r224_in1k";`
    - `pub const EXPECTED_BACKBONE_TENSORS: usize = 230;`
4. **Frozen Burn `#[derive(Module, Debug)]` Structs (8) & 39 Public Inherent Methods (`FR-002`, `FR-005`, `SC-003`)**:
   Every Burn module struct (`ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`, `MobileNetV4Backbone`, `AcousticFusionHead`, `DurianMobileNetV4`, `ConvBlock`, `DurianAudioCnn`) MUST preserve exact field names, field order, `pub` visibility, and `#[module(skip)]` annotations (traced from `FR-002`, `FR-005`, `SC-003` — critical for binary `.mpk` / `.burnpack` tensor key compatibility!) plus all **39** public inherent methods verbatim (the 4 non-Burn public types `PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, and `ModelBundleMetadata` define `0` inherent methods):

| Type                          | Public Inherent Methods (Exact Count & Names)                                                                                                                                                                                                               |
| :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ConvBnAct`                   | 2: `new(in_ch, out_ch, kernel_size, stride, padding, device)`, `forward(&self, x)`                                                                                                                                                                          |
| `FusedInvertedBottleneck`     | 2: `new(in_ch, out_ch, expand_ratio, stride, device)`, `forward(&self, x)`                                                                                                                                                                                  |
| `UniversalInvertedBottleneck` | 3: `with_kernels(in_ch, out_ch, expand_ratio, stride, start_dw_kernel, mid_dw_kernel, device)`, `new(in_ch, out_ch, expand_ratio, stride, use_extra_dw, use_mid_dw, device)`, `forward(&self, x)`                                                           |
| `MobileNetV4Backbone`         | 8: `new`, `forward`, `num_params_count`, `save_mpk` (in `backbone.rs`); `load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, `prepare_from_safetensors` (in `pretrained.rs`)                          |
| `AcousticFusionHead`          | 2: `new(head_proj_dim, freq_bands, num_classes, dropout, device)`, `forward(&self, backbone_feats, phys_feats)`                                                                                                                                             |
| `DurianMobileNetV4`           | 14: `new`, `from_config_random`, `try_from_config`, `from_config`, `forward`, `forward_proba`, `num_params_count`, `save_mpk`, `load_mpk`, `save_bundle`, `freeze_backbone`, `unfreeze_backbone`, `load_backbone_from_checkpoint`, `count_trainable_params` |
| `ConvBlock`                   | 2: `new(in_ch, out_ch, device)`, `forward(&self, x)`                                                                                                                                                                                                        |
| `DurianAudioCnn`              | 6: `new`, `from_config`, `forward`, `forward_proba`, `save_mpk`, `load_mpk`                                                                                                                                                                                 |

_(Total: 2 + 2 + 3 + 8 + 2 + 14 + 2 + 6 = **39** public inherent methods — all preserved verbatim with identical parameter lists, generic bounds, and return types.)_

### 1.4 Unmodified External Files Contract

The following files MUST have **zero git diff** after refactoring (`FR-002`, `FR-006`, `FR-008`, `FR-009`):

- `Cargo.toml` and `Cargo.lock`
- `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, and all files under `src/training/`
- `tests/integration_test.rs`
- `benches/training_benchmarks.rs`
- `examples/config_demo.rs` (and zero temporary parity driver files committed in `examples/`)

### 1.5 Public Rustdoc, Doctests & Overview Documentation Contract (`FR-002`, `FR-010`)

- All existing `///` doc comments and all 3 rustdoc code blocks (`DurianMobileNetV4::load_backbone_from_checkpoint` (`no_run`), `ConvBlock`, `DurianAudioCnn`) MUST be preserved verbatim (0 new runnable doctests added per `Clarification #3`).
- The intra-doc link on `DurianAudioCnn` in `src/model/legacy_cnn.rs` MUST use `[`DurianMobileNetV4`](crate::model::DurianMobileNetV4)` so `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` succeeds with zero warnings and zero `legacy_cnn -> mobilenetv4` code coupling.
- `src/model/mod.rs` MUST include an overview `//!` header containing all 4 mandatory structured headings (`FR-010`):
    1. `//! ## Submodule Responsibility Catalog` (MUST explicitly list all 7 domain submodule filenames: `types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs`)
    2. `//! ## Public Facade Boundary` (& internal visibility rules)
    3. `//! ## Acyclic Dependency Hierarchy` (strict 5-layer DAG + legacy CNN isolation)
    4. `//! ## Placement Guidelines` (for future architectures, building blocks, and persistence helpers)

---

## 2. Internal Checkpoint Persistence Contract (`src/model/checkpoint.rs`)

All shared persistence helpers live in `src/model/checkpoint.rs` with `pub(super)` visibility. Exact error-message string parity (`FR-002`, `FR-004`) and pre-existing failure semantics are preserved verbatim:

| Helper / Caller Method                                                                                                       | Exact Behavioral & Error-String Contract                                                                                                                                                                                                                                                                                                        |
| :--------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pub(super) fn normalize_mpk_path(path: &Path) -> PathBuf`                                                                   | Returns `path.to_path_buf()` if extension is `Some("mpk")`, otherwise `path.with_extension("mpk")`.                                                                                                                                                                                                                                             |
| `pub(super) fn ensure_parent_dir_io(path: &Path) -> std::io::Result<()>`                                                     | Calls `fs::create_dir_all(parent)` only when `path.parent()` is `Some(parent)` and `!parent.as_os_str().is_empty()`, returning raw `std::io::Error` verbatim.                                                                                                                                                                                   |
| `pub(super) fn atomic_temp_path(target: &Path, label: &str) -> PathBuf`                                                      | Produces `.{file_name}.{label}.{pid}.{nanos}.tmp` in `target.parent()` (matching original `src/model.rs` L404–419).                                                                                                                                                                                                                             |
| `pub(super) fn save_module_atomic_io<M: ModuleSnapshot>(module: &M, path: &Path, label: &str) -> Result<(), std::io::Error>` | Ensures parent dir (`fs::create_dir_all` raw `io::Error`), writes to `atomic_temp_path(path, label)` via `BurnpackStore::from_file(&tmp).auto_extension(false).overwrite(true)`; on save failure removes `tmp` and returns `std::io::Error::other(format!("{:?}", e))`; on `fs::rename` failure removes `tmp` and returns raw `std::io::Error`. |
| `pub(super) fn save_module_mpk<M: ModuleSnapshot>(module: &M, output_path: &Path) -> anyhow::Result<PathBuf>`                | Normalizes `.mpk`, creates parent dir (`"Failed to create directory: {}"`), removes existing file (`"Failed to remove existing model file: {}"`), saves via `BurnpackStore::from_file(&normalized_path)` (`"Failed to save model: {:?}"`), returns `Ok(normalized_path)`.                                                                       |
| `pub(super) fn load_module_mpk<M: ModuleSnapshot>(module: &mut M, input_path: &Path) -> anyhow::Result<()>`                  | Normalizes `.mpk`, bails `"Model file not found: {}"` if missing, loads via `BurnpackStore::from_file(&normalized_path)` (`"Failed to load model from {}"`).                                                                                                                                                                                    |
| `DurianMobileNetV4::load_backbone_from_checkpoint` (`mobilenetv4.rs`)                                                        | Checks `checkpoint_path.exists()` first — bails verbatim `"Checkpoint file does not exist: {}"`; delegates to `load_mpk` with verbatim context `"Failed to load checkpoint from {}"`.                                                                                                                                                           |

**Preserved Pre-Existing Failure-Mode Semantics (`Spec §Edge Cases`, `Clarification #4`)**:

- **Non-atomic `.mpk` write after removal**: In `save_module_mpk`, if `BurnpackStore` fails _after_ `fs::remove_file(&normalized_path)` succeeds, the prior `.mpk` file is not restored (matching pre-refactoring `src/model.rs` verbatim; atomic `.mpk` hardening is deferred to a follow-up PR).
- **Two-step rename in `prepare_from_safetensors_with_source`**: Any failure before final commits cleans up all temporary files leaving zero partial artifacts (`"Failed to move .burnpack into place at {}"` removes both `tmp_package` and `tmp_manifest`). If an OS failure occurs specifically on the second rename (`fs::rename(&tmp_manifest, output_manifest)`), `tmp_manifest` is removed and `"Failed to move .manifest.json into place at {}"` is returned without rolling back the already-committed `output_package` (matching pre-refactoring `src/model.rs` L918–933 verbatim; rollback hardening is deferred to a follow-up PR).

---

## 3. Permanent Architectural Audit CLI Contract (`scripts/verify_model_modules.py`)

Wired permanently into `.github/workflows/ci.yml` (`model-arch-audit` job with `actions/setup-python@v5`, plus a permanent `doc` job running `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc`, both listed in `build.needs`) and `Makefile` (`arch-audit`, `doc-check`, and `ci`).

### 3.1 CLI Interface & Fail-Closed Diagnostic Schema (`FR-011`)

```text
python3 scripts/verify_model_modules.py [--root <repo_root>] [--max-lines 500] [--json]
```

- **Exit Code `0`**: All 5 gates PASS.
- **Exit Code `1`**: One or more gates FAIL; emits structured fail-closed diagnostics (`FR-011`).
- **JSON Output Schema (`--json`)**:

    ```json
    {
        "passed": false,
        "gates": {
            "GATE-LAYOUT": { "passed": true, "violations": [] },
            "GATE-SIZE": { "passed": false, "line_counts": {}, "violations": [] },
            "GATE-FACADE": { "passed": true, "violations": [] },
            "GATE-ACYCLIC": { "passed": true, "prod_edges": {}, "test_edges": {}, "violations": [] },
            "GATE-HYGIENE": { "passed": true, "violations": [] }
        },
        "diagnostics": [
            {
                "gate_id": "GATE-SIZE",
                "subject": "src/model/mobilenetv4.rs",
                "metric_delta": "+12 lines (512 vs <= 500)",
                "remediation": "Split responsibilities so physical production lines outside #[cfg(test)] are <= 500."
            }
        ]
    }
    ```

- **Human-Readable Text Diagnostic Line Format** (used consistently by `scripts/verify_model_modules.py` and pre-merge acceptance gates in §4):
  `FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>`

### 3.2 Mandatory 5-Gate Enforcement Matrix

| Gate ID        | Enforcement Rules                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Failure Condition (Fail-Closed)                                                                                                                                                      |
| :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GATE-LAYOUT`  | `src/model/` exists; `src/model.rs` removed; `src/model/mod.rs` exists; every `.rs` file under `src/model/` is explicitly mapped in `LAYER_MAP` (rejecting any unmapped file, including standalone test-only helper files such as `test_helpers.rs`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Any missing dir/mod, monolith present, or unmapped `.rs` file                                                                                                                        |
| `GATE-SIZE`    | Every `.rs` file under `src/model/` has `<= 500` physical production lines (all physical lines including blank lines, inline comments, and doc comments outside `#[cfg(test)]` blocks; `#[cfg(test)]` boundaries parsed on comment/string-stripped source from the `#[cfg(test)]` attribute until matching brace depth returns to `0`, or `;` for single-statement `#[cfg(test)]` items, matching `verify_training_modules.py`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Any file `> --max-lines` (500)                                                                                                                                                       |
| `GATE-FACADE`  | `0` `pub mod` / `pub(...) mod` declarations; `0` `pub(crate)` AND `0` `pub(in ...)` visibility modifiers across `src/model/**/*.rs` (requiring `pub(super)` exclusively for cross-submodule internal helpers); `0` bare `pub` items inside `src/model/checkpoint.rs` (only `pub(super)` or private allowed); `0` glob `pub use ...::*;`; exact 14-symbol set equality in `mod.rs`; all 4 required structured headings (`//! ## Submodule Responsibility Catalog`, `//! ## Public Facade Boundary`, `//! ## Acyclic Dependency Hierarchy`, `//! ## Placement Guidelines`) AND all 7 domain submodule filenames (`types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`, `pretrained.rs`, `mobilenetv4.rs`) present in `mod.rs`.                                                                                                                                                                      | Any visibility leak (`pub mod`, `pub(crate)`, `pub(in ...)`, bare `pub` in `checkpoint.rs`), missing/extra public symbol, glob re-export, or missing heading/submodule catalog entry |
| `GATE-ACYCLIC` | `0` cycles in production dependency graph (`prod_graph`); `0` cycles in co-located test dependency graph (`test_graph`, evaluated independently from `prod_graph`, matching `verify_training_modules.py`); strict `layer(src) > layer(dst)` for every production edge across Layers `0..=4`; cross-module inherent call guard forbidding lower-layer production code (`types.rs`, `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`) from calling `MobileNetV4Backbone` pretrained methods defined in `pretrained.rs` (`load_pretrained_package`, `load_pretrained_package_with_pooling`, `prepare_from_safetensors_with_source`, `prepare_from_safetensors`); bidirectional `legacy_cnn.rs` isolation enforced across **both** production code AND `#[cfg(test)]` blocks (`legacy_cnn.rs` imports only `checkpoint.rs`; no other submodule imports `legacy_cnn.rs`, ignoring comment-only rustdoc links). | Any production or test cycle, upward/same-layer prod edge, forbidden lower-layer pretrained inherent call, or `legacy_cnn.rs` coupling in production or test code                    |
| `GATE-HYGIENE` | `0` `use super::*;` in production code (allowed inside `#[cfg(test)]` blocks); `0` decorative separators (`//\s*[=]{3,}` or `//\s*[-]{3,}`) on non-doc `//` comments across entire files (explicitly exempting `//!` and `///` rustdoc lines so Markdown rules `//! ---` and tables `//! \| :--- \|` are permitted); `0` Unicode emojis matching `[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]` anywhere across entire files (code, strings, comments, rustdoc, tests — while permitting standard prose arrows such as `→` `U+2192`).                                                                                                                                                                                                                                                                                                                                                                            | Any wildcard prod import, decorative separator on non-doc comments, or Unicode emoji anywhere                                                                                        |
| `GATE-PARITY`  | **(a) Deterministic Parity (Single Source)** `train/src/bin/mobilenetv4.rs` MUST import **only** `../lib/mobilenetv4.rs` as `mod model;` (no other parent modules, no external crates via `extern crate` or `use crate::...`); **(b) Deterministic Reload (Two Sources)** In `train/src/lib.rs`, `mobilenetv4.rs` MUST include the bidirectional `#[cfg(test)] use super::...` guard AND the `#[cfg(test)] impl MobileNetV4Backbone for MobileNetV4BackboneEval {...}` redefinition exactly matching `specs/006-model-module-refactoring/tests/01-pretrained-parity-and-reload.rs`, enabling the test to verify both identical forward `eval()` behavior AND identical weight reload behavior by leveraging the same `mobilenetv4` source across both evaluation contexts.                                                                                                                                            | Any missing `use` remapping, forbidden external crate usage in `train/src/bin/`, or missing `#[cfg(test)]` redeclaration block                                                       |

---

## 4. Pre-Merge Deterministic Parity & Bidirectional Reload Contract (`FR-005`, `SC-003`, `FR-011`)

Executed locally before merge (not a permanent CI job) using a temporary Cargo example `examples/durian_006_model_parity_driver.rs` (deleted before commit; never added to `Cargo.toml` or `tests/`) on CPU (`Device::flex()`). All pre-merge acceptance gates (parity driver, incremental build script, and fail-closed `GATE-BENCH` Python wrapper over Criterion in `quickstart.md` §3.5) MUST fail closed with exit code `1` using the consistent diagnostic line format (`FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>`, with gate IDs `GATE-PARITY`, `GATE-BUILD-TIME`, and `GATE-BENCH`):

1. **Deterministic Evaluation & Numerical Comparison Settings**:
    - `dropout = 0.0` (stochastic dropout disabled) AND `.freeze()` (evaluation mode so BatchNorm running statistics remain fixed).
    - **Explicit Finiteness Check (Mandatory Before Delta)**: Every element of every output tensor (raw logits, `forward_proba` probabilities, and `MobileNetV4Backbone` features) MUST satisfy `val.is_finite()` (explicitly rejecting `NaN`/`Inf` so `f32::max` can never silently ignore `NaN`).
    - **Metric**: Maximum absolute element-wise difference `max_i |post[i] - pre[i]| <= 1e-6` verified on **both** raw logits AND `forward_proba` normalized probability outputs for `DurianMobileNetV4` and `DurianAudioCnn`, and on feature outputs for `MobileNetV4Backbone`.
    - Fixed deterministic synthetic inputs computed purely from element index (identical across baseline and refactored runs):
        - MobileNetV4 inputs: `mel_3ch: [2, 3, 128, 128]`, `phys: [2, 4]`.
        - Legacy CNN inputs: `mel_1ch: [2, 1, 128, 128]`, `phys: [2, 4]`.
        - Pretrained backbone input: `mel_3ch: [1, 3, 128, 128]`.
2. **Bidirectional Checkpoint & Bundle Reload (Uniform Artifact Basenames)**:
    - **Forward (`pre -> post`)**: `--mode verify-and-export --baseline-dir /tmp/durian_006_pre --out-dir /tmp/durian_006_post` loads pre-refactoring `mnv4_bundle.mpk`, `legacy_cnn.mpk`, and `pretrained.burnpack` + `pretrained.manifest.json` in post-refactoring code with `0` non-finite values and max absolute delta `<= 1e-6` on **both** raw logits and `forward_proba` outputs (plus `MobileNetV4Backbone` feature outputs). It then exports post-refactoring artifacts into `/tmp/durian_006_post/` using identical basenames (`mnv4_bundle.mpk`, `mnv4_bundle.meta.json`, `legacy_cnn.mpk`, `pretrained.burnpack`, `pretrained.manifest.json`), verifying that post-refactoring `mnv4_bundle.meta.json` matches pre-refactoring `mnv4_bundle.meta.json` **field-for-field across all 22 fields with zero normalization** (including `artifact_size_bytes`) and that `pretrained.manifest.json` matches across all fields (including `package_filename = "pretrained.burnpack"` and `applied_tensors.len() == 230`).
    - **Reverse (`post -> pre`)**: Inside a temporary detached `git worktree` checked out at `BASELINE_COMMIT` (running pre-refactoring `src/model.rs`), `--mode verify-reverse --baseline-dir /tmp/durian_006_pre --post-dir /tmp/durian_006_post` loads post-refactoring `mnv4_bundle.mpk`, `legacy_cnn.mpk`, and `pretrained.burnpack` + `pretrained.manifest.json` with `0` non-finite values and max absolute delta `<= 1e-6` on both raw logits and `forward_proba` (plus backbone features), deserializes `/tmp/durian_006_post/mnv4_bundle.meta.json` into pre-refactoring `ModelBundleMetadata`, confirms exact un-normalized 22-field equality against `/tmp/durian_006_pre/mnv4_bundle.meta.json` (including `artifact_size_bytes`), and re-exports the reloaded `DurianMobileNetV4` via pre-refactoring `save_bundle` to a scratch path confirming identical 22-field `.meta.json` output.
3. **230-Tensor Pretrained Conversion Parity & Atomic Failure Safety**:
    - Offline conversion of the deterministic synthetic timm `.safetensors` fixture maps all `230` (`EXPECTED_BACKBONE_TENSORS`) tensors identically, passes finiteness (`0` `NaN`/`Inf`) and SHA-256 verification, matches baseline backbone eval feature outputs within max absolute difference `<= 1e-6`, and leaves zero partial `.burnpack` or `.manifest.json` files when given corrupt input.
