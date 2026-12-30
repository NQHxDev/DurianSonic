//! Neural network architecture module for DurianSonic Phase 3.
//!
//! This module provides both the production MobileNetV4-Conv-Small acoustic classifier
//! (`DurianMobileNetV4`, ~2.5M-3.2M parameters) and the isolated legacy baseline 2D
//! Log-Mel Spectrogram CNN (`DurianAudioCnn`, ~408K parameters, < 2.0 MB FP32).
//! It is decomposed into 7 focused, single-responsibility private submodules organized
//! in a strict 5-layer acyclic dependency graph (Layers 0..=4) to enable safe targeted
//! edits, rapid architectural navigation, and isolated per-submodule unit testing.
//!
//! ## Submodule Responsibility Catalog
//!
//! This catalog maps every model responsibility 1-to-1 to its owning private submodule
//! (each bounded at <= 500 physical production lines outside `#[cfg(test)]`):
//!
//! - **Layer 0 — Foundational (Zero Intra-Model Dependencies)**
//!   - `types.rs`: Shared model enums and serialization metadata schemas (`PoolingMode`,
//!     `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`).
//!   - `blocks.rs`: Reusable MobileNetV4 neural network building blocks (`ConvBnAct`,
//!     `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`).
//!   - `checkpoint.rs`: Consolidated private low-level `.mpk` and atomic `.burnpack`
//!     checkpoint persistence helpers (`pub(super)` exclusively; never publicly exported).
//! - **Layer 1 — Independent Architectures**
//!   - `backbone.rs`: Primary MobileNetV4-Conv-Small backbone architecture
//!     (`MobileNetV4Backbone`: `new`, `forward`, `num_params_count`, `save_mpk`).
//!   - `legacy_cnn.rs`: Isolated legacy baseline acoustic CNN (`ConvBlock`,
//!     `DurianAudioCnn`), depending solely on `checkpoint.rs`.
//! - **Layer 2 — Pretrained Weight Conversion & Integrity Verification**
//!   - `pretrained.rs`: Pretrained constants (`DEFAULT_PRETRAINED_SOURCE_REPO`,
//!     `EXPECTED_BACKBONE_TENSORS`), `timm` SafeTensors key remapping, SHA-256 manifest
//!     verification, and inherent `MobileNetV4Backbone` pretrained loading/conversion.
//! - **Layer 3 — Composed Primary Model**
//!   - `mobilenetv4.rs`: Acoustic fusion head (`AcousticFusionHead`) and composed
//!     primary model (`DurianMobileNetV4`: constructors, forward/proba inference, bundle
//!     export, freeze/unfreeze lifecycle, and cross-platform warm-start transfer).
//! - **Layer 4 — Unified Facade**
//!   - `mod.rs`: This entry point, declaring all 7 private submodules and explicitly
//!     re-exporting the exact 14-symbol baseline public interface.
//!
//! ## Public Facade Boundary
//!
//! All internal submodule layout is strictly encapsulated behind `durian_sonic::model`:
//!
//! - **Strictly Private Submodules**: Every child submodule is declared with `mod <name>;`
//!   (zero `pub mod` or `pub(...) mod` declarations). Importing internal paths such as
//!   `durian_sonic::model::backbone::MobileNetV4Backbone` fails to compile.
//! - **Exact 14-Symbol Explicit Re-Exports**: `mod.rs` re-exports exactly the 14 baseline
//!   public items via named `pub use` statements (zero glob `pub use ...::*;` statements).
//! - **Strict `pub(super)` Internal Visibility Policy**: Shared internal persistence
//!   helpers in `checkpoint.rs` use `pub(super)` exclusively — zero bare `pub` items in
//!   `checkpoint.rs`, zero `pub(crate)`, and zero path-scoped `pub(in ...)` modifiers
//!   across `src/model/**/*.rs`.
//!
//! ## Acyclic Dependency Hierarchy
//!
//! All production imports outside `#[cfg(test)]` obey a strict 5-layer directed acyclic
//! graph (DAG) where every edge `(source -> target)` satisfies `layer(source) > layer(target)`:
//!
//! ```text
//! Layer 4: mod.rs (unified public facade)
//!   ↓
//! Layer 3: mobilenetv4.rs (AcousticFusionHead, DurianMobileNetV4)
//!   ↓
//! Layer 2: pretrained.rs (MobileNetV4Backbone pretrained impl & SafeTensors conversion)
//!   ↓
//! Layer 1: backbone.rs (MobileNetV4Backbone) | legacy_cnn.rs (isolated; checkpoint.rs only)
//!   ↓
//! Layer 0: types.rs | blocks.rs | checkpoint.rs
//! ```
//!
//! - **Bidirectional Legacy CNN Isolation**: `legacy_cnn.rs` may import only from
//!   `checkpoint.rs` in both production code and `#[cfg(test)]` blocks, and no other
//!   domain submodule may import from `legacy_cnn.rs`.
//! - **Lower-Layer Pretrained Call Guard**: Layer 0–1 production submodules (`types.rs`,
//!   `blocks.rs`, `checkpoint.rs`, `backbone.rs`, `legacy_cnn.rs`) must never invoke
//!   higher-layer pretrained `MobileNetV4Backbone` methods defined in `pretrained.rs`.
//! - **Automated Enforcement**: `scripts/verify_model_modules.py` enforces layout,
//!   `<= 500` physical production lines/file, facade encapsulation, acyclic layering,
//!   legacy CNN isolation, and code hygiene in CI and local pre-merge checks.
//!
//! ## Placement Guidelines
//!
//! When extending the model subsystem:
//!
//! - **Shared Enums or Metadata Schemas**: Add pure serde data types to Layer 0 `types.rs`
//!   with zero intra-model imports.
//! - **Reusable Neural Network Blocks**: Add stateless or parameterized Burn layers shared
//!   across architectures to Layer 0 `blocks.rs`.
//! - **Checkpoint / Artifact Persistence Helpers**: Consolidate low-level I/O helpers in
//!   Layer 0 `checkpoint.rs` with strictly `pub(super)` visibility.
//! - **New Model Architectures**: Add isolated architectures as new private Layer 1 or
//!   Layer 3 submodules reusing Layer 0 `blocks.rs`/`checkpoint.rs`/`types.rs`, without
//!   coupling to `legacy_cnn.rs`.
//! - **Future Fusion Head Split**: If `mobilenetv4.rs` approaches the 500-line production
//!   ceiling, extract `AcousticFusionHead` into a dedicated Layer 1 `fusion.rs` submodule
//!   and register it in `scripts/verify_model_modules.py`.

mod backbone;
mod blocks;
mod checkpoint;
mod legacy_cnn;
mod mobilenetv4;
mod pretrained;
mod types;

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
