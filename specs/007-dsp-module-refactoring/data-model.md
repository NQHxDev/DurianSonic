# Phase 1 Data Model & Module Architecture: DSP Module Refactoring

**Feature**: `007-dsp-module-refactoring`
**Date**: 2026-12-21
**Input**: [spec.md](./spec.md), [research.md](./research.md)

## Overview

This pure structural refactoring decomposes `src/dsp.rs` (2,518 total physical lines: 1,295 production lines + 1,223 co-located unit-test lines) into a strictly layered, flat, facade-encapsulated `src/dsp/` module tree (6 `.rs` files; zero nested subdirectories and zero non-`.rs` files) inside the existing single `durian-sonic` crate. All 20 top-level public items (4 structs: `ImpulseConfig`, `SpectrogramConfig`, `TapFeatures`, `ChannelNormStats`; 16 functions: `resample_mono`, `decode_audio_to_mono`, `normalize_peak`, `detect_onset_centers`, `extract_tap_impulses`, `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz`, `build_mel_filterbank`, `compute_log_mel_spectrogram`, `extract_physics_features_from_power_spec`, `extract_physics_features`, `extract_tap_features`, `compute_delta`, `build_3ch_spectrogram`, `normalize_3ch_spectrogram`), their field names/types/order/visibilities, derives, trait implementations (`Default`, `From<&DspConfig>`), associated constant (`ChannelNormStats::STD_FLOOR`), 6 inherent methods, JSON serialization schema, error semantics, and 22 rustdoc examples remain 100% unchanged.

---

## Core Architectural Entities

### 1. DSP Sub-Component (`src/dsp/*.rs`)

Each sub-component is a strictly private Rust module (`mod <name>;`) owning a single well-defined acoustic pipeline responsibility, an explicit layer assignment, explicit allowed production edges, and a strict physical production-line ceiling.

| Field / Attribute  | Constraint / Validation Rule                                                                                                                                                                                                                                                                                                                 |
| :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `path`             | POSIX-normalized project-relative path directly under `src/dsp/` (`src/dsp/*.rs`), registered in `LAYER_MAP` and `ALLOWED_PROD_EDGES`; nested subdirectories, non-`.rs` files, and unmapped `.rs` test-helper files are strictly forbidden (`FR-001`, `SC-006`)                                                                              |
| `visibility`       | Strictly private (`mod`), never `pub mod` or `pub(...) mod` (`FR-002`, `SC-004`)                                                                                                                                                                                                                                                             |
| `layer`            | Integer in `0..=2` (3-layer strict DAG); production imports MUST satisfy `dst.layer < src.layer` AND `dst in ALLOWED_PROD_EDGES[src]`, catching `super::<sym>`, `crate::dsp::<sym>`, and `durian_sonic::dsp::<sym>` facade-re-export bypasses (`FR-007`, `SC-006`)                                                                           |
| `production_lines` | Total physical lines (including blank lines, inline comments, and doc comments) outside every brace-delimited test-gated block or standalone test-gated helper item annotated with simple (`#[cfg(test)]`) or compound (`#[cfg(all(test, ...))]`) test-only attributes (multiple per file supported), strictly `<= 500` (`FR-001`, `SC-005`) |
| `internal_exports` | Shared cross-submodule helpers marked `pub(super)` exclusively; `pub(self)`, `pub(crate)`, `pub(in ...)`, non-baseline bare `pub` top-level items, and `pub` fields/methods on private internal structs are strictly forbidden (public members exist ONLY on the 4 baseline public structs) (`FR-002`, `FR-004`)                             |
| `colocated_tests`  | Inline `#[cfg(test)] mod tests` containing relocated unit tests with 100% preserved logic, inputs, and assertions verified by normalized test-body equivalence inspection (permitting only internal sibling-reference updates and decorative comment separator removal) (`FR-008`, `SC-002`)                                                 |

#### Complete Submodule Inventory & Line Budget

| Submodule Path           | Layer | Responsibility                                                                                                                                                                                                                                            | Est. Prod Lines |   Cap (`<= 500`)   | Co-located Tests |
| :----------------------- | :---: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------: | :----------------: | ---------------: |
| `src/dsp/audio_io.rs`    |   0   | Multi-format audio decoding (`symphonia`) & anti-aliased mono resampling (`rubato`): `resample_mono`, `decode_audio_to_mono`                                                                                                                              |            ~196 |        PASS        |               13 |
| `src/dsp/onset.rs`       |   0   | Transient tap onset detection & window extraction: `ImpulseConfig`, `normalize_peak`, `detect_onset_centers`, `extract_tap_impulses`                                                                                                                      |            ~254 |        PASS        |               17 |
| `src/dsp/spectrogram.rs` |   0   | STFT power spectrogram, Mel scale/filterbank & consolidated Log-Mel compression: `SpectrogramConfig`, `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz`, `build_mel_filterbank`, `pub(super) project_power_to_log_mel`, `compute_log_mel_spectrogram` |            ~320 |        PASS        |               13 |
| `src/dsp/dynamic.rs`     |   0   | 3-channel dynamic spectrogram construction & Z-score normalization: `compute_delta`, `build_3ch_spectrogram`, `normalize_3ch_spectrogram`, `ChannelNormStats`                                                                                             |            ~268 |        PASS        |               15 |
| `src/dsp/physics.rs`     |   1   | Acoustic physics feature extraction & single-pass dual-branch tap feature packaging: `TapFeatures`, `extract_physics_features_from_power_spec`, `extract_physics_features`, `extract_tap_features`                                                        |            ~304 |        PASS        |               10 |
| `src/dsp/mod.rs`         |   2   | Unified facade: 4 mandatory case- and level-sensitive overview doc sections, 5 private `mod` declarations, and exact 20 explicit named `pub use` re-exports                                                                                               |            ~130 |        PASS        |                0 |
| **Total**                |   —   | **6 files (5 domain submodules + 1 unified facade; flat directory, 0 subdirs, 0 non-`.rs` files)**                                                                                                                                                        |      **~1,472** | **Max 320 <= 500** |      **68 / 68** |

_(Production lines change from 1,295 to ~1,472 because per-file module headers, explicit sibling imports, and the 4-section `mod.rs` architecture overview add ~195 lines while `project_power_to_log_mel` eliminates duplicated Log-Mel compression code. Every file retains at least ~180 lines of headroom below the `<= 500` ceiling, and every domain submodule owns 10 to 17 co-located unit tests.)_

---

### 2. Unified DSP Entry Point (`src/dsp/mod.rs`)

The single public boundary exposes **exactly 20** baseline top-level public symbols via explicit named `pub use` statements while keeping all 5 child submodules strictly private.

| Category                         | Count  | Exported Symbols                                                                                                                  | Owning Submodule |
| :------------------------------- | :----: | :-------------------------------------------------------------------------------------------------------------------------------- | :--------------- |
| Audio Decoding & Resampling      |   2    | `decode_audio_to_mono`, `resample_mono`                                                                                           | `audio_io.rs`    |
| Onset Detection & Windowing      |   4    | `ImpulseConfig`, `detect_onset_centers`, `extract_tap_impulses`, `normalize_peak`                                                 | `onset.rs`       |
| Spectrogram & Mel Transforms     |   6    | `SpectrogramConfig`, `build_mel_filterbank`, `compute_log_mel_spectrogram`, `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz` | `spectrogram.rs` |
| Acoustic Physics & Tap Features  |   4    | `TapFeatures`, `extract_physics_features`, `extract_physics_features_from_power_spec`, `extract_tap_features`                     | `physics.rs`     |
| 3-Channel Dynamic & Z-Score Norm |   4    | `ChannelNormStats`, `build_3ch_spectrogram`, `compute_delta`, `normalize_3ch_spectrogram`                                         | `dynamic.rs`     |
| **Total Public Surface**         | **20** | **Exact 20-Symbol Parity with `src/dsp.rs` (4 structs + 16 functions; 0 missing, 0 extra)**                                       | —                |

#### Consolidated Internal Cross-Submodule Helper (`pub(super)` Only)

| Helper Function            | Defined In       | Visibility   | Consumed By                                                                             | Responsibility & Degenerate-Input Semantics                                                                                                                                                                                                                                                                                                       |
| :------------------------- | :--------------- | :----------- | :-------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `project_power_to_log_mel` | `spectrogram.rs` | `pub(super)` | `spectrogram.rs` (`compute_log_mel_spectrogram`), `physics.rs` (`extract_tap_features`) | Projects an already-computed raw STFT power spectrogram onto Mel bands, applies `1e-10` floor (`0.0` dB peak-relative on all-zero silent arrays, normalizing to `1.0` for positive `top_db > 0.0`), preserves Mel-band dimension on zero-frame spectrograms `(n_mels, 0)`, and applies verbatim `((x + top_db) / top_db).clamp(0.0, 1.0)` scaling |

---

### 3. DSP Dependency Hierarchy (Strict 3-Layer Acyclic DAG)

Every production import edge `(source -> target)` strictly satisfies `layer(source) > layer(target)` across Layers `0..=2` AND `target in ALLOWED_PROD_EDGES[source]`, guaranteeing zero circular dependencies, complete mutual isolation among all four Layer 0 stages, and exclusive `physics.rs -> spectrogram.rs` upper-layer production coupling (with indirect facade-re-export bypasses via `super::<symbol>`, `crate::dsp::<symbol>`, and `durian_sonic::dsp::<symbol>` mapped back to the symbol's owning submodule via `SYMBOL_OWNER_MAP`):

```mermaid
flowchart TD
    MOD["Layer 2: mod.rs (Unified Public Facade)"]
    PHY["Layer 1: physics.rs (Physics & Dual-Branch Features)"]
    AUD["Layer 0: audio_io.rs (Decoding & Resampling)"]
    ONS["Layer 0: onset.rs (Onset Detection & Windowing)"]
    SPC["Layer 0: spectrogram.rs (STFT, Mel & Log-Mel)"]
    DYN["Layer 0: dynamic.rs (Delta & 3-Ch Z-Score Norm)"]

    MOD --> PHY
    MOD --> AUD
    MOD --> ONS
    MOD --> SPC
    MOD --> DYN

    PHY --> SPC
```

#### Explicit Production Edge Matrix (`ALLOWED_PROD_EDGES`)

| Source Submodule | Layer | Allowed Intra-DSP Production Imports                        | Forbidden Intra-DSP Production Imports                                                  |
| :--------------- | :---: | :---------------------------------------------------------- | :-------------------------------------------------------------------------------------- |
| `audio_io.rs`    |   0   | None (`set()`)                                              | `onset`, `spectrogram`, `dynamic`, `physics`, `mod`, or any indirect facade bypass      |
| `onset.rs`       |   0   | None (`set()`)                                              | `audio_io`, `spectrogram`, `dynamic`, `physics`, `mod`, or any indirect facade bypass   |
| `spectrogram.rs` |   0   | None (`set()`)                                              | `audio_io`, `onset`, `dynamic`, `physics`, `mod`, or any indirect facade bypass         |
| `dynamic.rs`     |   0   | None (`set()`)                                              | `audio_io`, `onset`, `spectrogram`, `physics`, `mod`, or any indirect facade bypass     |
| `physics.rs`     |   1   | `spectrogram.rs` **only**                                   | `audio_io`, `onset`, `dynamic`, `mod`, or any indirect facade bypass to non-spectrogram |
| `mod.rs`         |   2   | Declares all 5 private `mod`s + 20 explicit named `pub use` | Glob `pub use ...::*`, `pub mod`, any intra-DSP wildcard import                         |

#### Independent Co-Located Unit-Test Dependency Graph (`test_graph`)

Co-located test-gated blocks may invoke sibling DSP operations to preserve all real-audio integration-style unit tests verbatim without violating production layering (`FR-007`, `Spec §Edge Cases`). `test_graph` is audited independently for `0` cycles (also resolving `super::<sym>`, `crate::dsp::<sym>`, and `durian_sonic::dsp::<sym>` via `SYMBOL_OWNER_MAP`):

- `audio_io.rs` (`#[cfg(test)]`) -> `{}`
- `spectrogram.rs` (`#[cfg(test)]`) -> `{}`
- `dynamic.rs` (`#[cfg(test)]`) -> `{}`
- `onset.rs` (`#[cfg(test)]`) -> `{"audio_io.rs"}` (`decode_audio_to_mono` for 2 real-audio onset tests)
- `physics.rs` (`#[cfg(test)]`) -> `{"spectrogram.rs", "audio_io.rs", "onset.rs"}` (`build_mel_filterbank`, `compute_log_mel_spectrogram`, plus `decode_audio_to_mono`, `ImpulseConfig`, `extract_tap_impulses` for 2 real-audio tap-feature tests)
- `mod.rs` -> `{}` (no `#[cfg(test)]`)

Topological order of `test_graph`: `audio_io`, `spectrogram`, `dynamic` <- `onset` <- `physics` (**strictly acyclic, 0 cycles**).

---

### 4. Unit Test Relocation Map (68 / 68 Tests Preserved Verbatim)

Every `#[test]` function from `src/dsp.rs` is relocated verbatim into its owning domain submodule with 100% identical logic, inputs, assertions, and graceful early-return skip behavior on optional local audio files (which the Rust test runner reports as `passed` rather than `ignored`, keeping the `ignored` count strictly unchanged) (`FR-008`, `SC-002`). Normalized test-body equivalence inspection verifies zero diff in logic, inputs, or assertions across all 68 tests (permitting ONLY internal sibling-reference updates and decorative separator comment removal):

| Target Submodule | Count | Relocated `#[test]` Functions                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Sibling Test Imports Required (`#[cfg(test)]` only)                                                                                                                                                                     |
| :--------------- | ----: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `audio_io.rs`    |    13 | `test_resample_mono_identity_passthrough`, `test_resample_mono_downsample_48k_to_22k`, `test_resample_mono_downsample_44k_to_22k`, `test_resample_mono_error_empty_input`, `test_resample_mono_error_zero_src_sr`, `test_resample_mono_error_zero_target_sr`, `test_decode_audio_to_mono_error_zero_target_sr`, `test_decode_audio_to_mono_error_nonexistent_file`, `test_decode_audio_to_mono_error_corrupted_file`, `test_decode_audio_to_mono_iphone_m4a`, `test_decode_audio_to_mono_android_wav`, `test_decode_stereo_arithmetic_mean_downmix`, `test_decode_audio_to_mono_zero_sample_stream_error`                                                                                                                                                                        | None                                                                                                                                                                                                                    |
| `onset.rs`       |    17 | `test_impulse_config_default`, `test_impulse_config_from_dsp_config`, `test_impulse_config_derived_samples`, `test_normalize_peak_normal_signal`, `test_normalize_peak_all_zero_silent`, `test_normalize_peak_very_small_signal`, `test_detect_onset_centers_empty_slice`, `test_detect_onset_centers_short_non_empty_slice`, `test_detect_onset_centers_pre_onset_boundary_saturation`, `test_detect_onset_centers_refractory_suppression`, `test_detect_onset_centers_trailing_eof_exclusion`, `test_extract_tap_impulses_empty_slice`, `test_extract_tap_impulses_short_non_empty_slice`, `test_extract_tap_impulses_synthetic_train`, `test_detect_onset_centers_all_zero_silent`, `test_extract_tap_impulses_real_iphone_m4a`, `test_extract_tap_impulses_real_android_wav` | `super::super::audio_io::decode_audio_to_mono` (plus `std::path::Path`)                                                                                                                                                 |
| `spectrogram.rs` |    13 | `test_spectrogram_config_default`, `test_spectrogram_config_from_dsp_config`, `test_spectrogram_config_num_freq_bins`, `test_compute_power_spectrogram_shape`, `test_compute_power_spectrogram_all_positive`, `test_compute_power_spectrogram_empty_input`, `test_build_mel_filterbank_shape`, `test_build_mel_filterbank_slaney_normalized`, `test_mel_projection_shape`, `test_compute_log_mel_spectrogram_shape`, `test_compute_log_mel_spectrogram_normalized_range`, `test_mel_scale_roundtrip_accuracy`, `test_mel_filterbank_slaney_area_normalization`                                                                                                                                                                                                                   | None                                                                                                                                                                                                                    |
| `physics.rs`     |    10 | `test_tap_features_construction`, `test_extract_physics_features_shape`, `test_extract_physics_features_frequency_bounds`, `test_extract_physics_features_decay_rate_non_negative`, `test_extract_tap_features_shape`, `test_extract_tap_features_real_android_wav`, `test_extract_tap_features_real_iphone_m4a`, `test_physics_features_sine_wave_resonance`, `test_physics_features_silent_returns_zeros`, `test_extract_tap_features_single_pass_equivalence`                                                                                                                                                                                                                                                                                                                 | `super::super::spectrogram::{build_mel_filterbank, compute_log_mel_spectrogram}`, `super::super::audio_io::decode_audio_to_mono`, `super::super::onset::{extract_tap_impulses, ImpulseConfig}` (plus `std::path::Path`) |
| `dynamic.rs`     |    15 | `test_channel_norm_stats_std_floor_constant`, `test_channel_norm_stats_identity`, `test_channel_norm_stats_validate_finite_mean`, `test_channel_norm_stats_validate_finite_std`, `test_channel_norm_stats_validate_std_floor`, `test_compute_delta_exact_numerical_output`, `test_compute_delta_zero_on_constant_spectrogram`, `test_compute_delta_zero_on_silent_spectrogram`, `test_compute_delta_degenerate_time_dimension`, `test_compute_delta_width_zero`, `test_build_3ch_spectrogram_shape_and_channels`, `test_build_3ch_spectrogram_silent_input`, `test_normalize_3ch_spectrogram_shape_and_finite`, `test_normalize_3ch_spectrogram_zero_variance_protection`, `test_normalize_3ch_spectrogram_channel_first_layout`                                                 | None                                                                                                                                                                                                                    |

#### 4.1 Indirect-Coverage Traceability for Consolidated Internal Helper (`FR-004`, `FR-008`)

Because strict baseline test-count freezing prohibits adding new unit tests during this structural refactoring (`Assumptions`, `SC-002`), the newly consolidated private helper `spectrogram::project_power_to_log_mel` is indirectly covered by:

- `spectrogram::tests::test_compute_log_mel_spectrogram_shape`
- `spectrogram::tests::test_compute_log_mel_spectrogram_normalized_range`
- `physics::tests::test_extract_tap_features_shape`
- `physics::tests::test_extract_tap_features_single_pass_equivalence` (directly asserts equivalence between `extract_tap_features` and `compute_log_mel_spectrogram` across all `128 x 128` elements)
- `physics::tests::test_extract_tap_features_real_android_wav` & `test_extract_tap_features_real_iphone_m4a` (when local audio files exist)

---

### 5. DSP Validation Baseline (Pre-Merge Acceptance Artifact)

Captured strictly on a verified clean working tree before modifying `src/dsp.rs` and stored inside an OS-provided temporary workspace (`$TEMP_ROOT = Path(tempfile.gettempdir()) / "durian_007_validation"`, never committed to git; deleted upon cleanup):

| Baseline Component               | Format / Location (under `$TEMP_ROOT`)                                                                                                        | Verification Criterion                                                                                                                                                                                                                                                                                                                                                             |
| :------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Baseline Metadata & Commit       | `baseline_meta.json` (`baseline_commit`, `rustc_version`, `cargo_version`, `clean_tree_verified`)                                             | Fail-closed clean working tree verification before commit capture; exact toolchain version parity across baseline & post-refactoring runs; detached `git worktree` checkout at `baseline_commit` for reverse-load verification                                                                                                                                                     |
| Baseline Passing Test Count      | `baseline_tests.json` (exact sum of `passed`, `failed`, `ignored` across all `cargo test --all` suites, captured with zero temporary drivers) | Executed strictly AFTER deleting temporary parity driver; exact equality post-refactoring (`0` tests or doctests added/removed, `0` failures, `0` change in `ignored` count) + normalized test-body equivalence across all 68 relocated unit tests                                                                                                                                 |
| Baseline Criterion Benchmarks    | Criterion baseline `durian007_pre`                                                                                                            | All 4 workspace benchmark suites build & execute cleanly (fail-closed on non-zero exit or missing/stale/malformed estimate JSON); `dsp_pipeline` meets `<= +5%` median delta and `dsp_extract_tap_features < 4.0 ms` (max 1 confirmation run triggered ONLY if a quantitative threshold is exceeded)                                                                               |
| Baseline Incremental Build Times | `baseline_build.json` (`rustc_version`, `cargo_version`, `check_median_sec`, `release_median_sec`)                                            | Identical toolchain/profile/idle AC host; median of 3 warm runs on terminal leaf edit delta `<= +5%`; max 1 clean idle-host retry if single-run spread `> 10%`, **failing closed** if retry spread still `> 10%`                                                                                                                                                                   |
| Baseline Deterministic Artifacts | `pre/` (`dsp_parity_reference.json`, `channel_norm_stats_classes.json`, `real_audio_manifest.json` with per-file presence & SHA-256 digests)  | Covers all 16 public DSP ops + both `From<&DspConfig>` conversions + edge cases + per-file optional real audio (fail-closed on presence/SHA-256 drift); exact shapes, non-vacuous empty outputs, `0` `NaN`/`Inf`, `max_abs_diff <= 1e-6`, exact onset indices; 3-class bidirectional `ChannelNormStats` field + LF-normalized JSON byte equality with 4-stage diagnostic isolation |
