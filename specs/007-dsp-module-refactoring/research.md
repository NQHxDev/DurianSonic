# Phase 0 Research: DSP Module Refactoring

**Feature**: `007-dsp-module-refactoring`
**Date**: 2026-12-21
**Input**: [spec.md](./spec.md)

## Research Summary

All technical unknowns from auditing `src/dsp.rs` (2,518 total physical lines: 1,295 production lines + 1,223 co-located unit-test lines containing 68 `#[test]` functions, 20 top-level `pub` items [4 structs + 16 functions], 6 public inherent methods, 1 associated constant, 22 rustdoc examples [21 runnable + 1 `no_run`], 0 decorative separators, and 0 Unicode emojis) have been resolved directly against the live codebase (`rustc 1.100.1`, `cargo 1.100.1`, Python `3.14.5`, Rust Edition 2021, single `durian-sonic` crate, locked `serde_json 1.0.157` / `sha2 0.11.3`, and sibling refactoring precedents `005-training-module-refactoring` and `006-model-module-refactoring`). Zero `NEEDS CLARIFICATION` items remain.

---

## R-001: Module Decomposition & Strict <= 500-Line Production Budget

### Findings from Codebase Audit

Exact production line counts (total physical lines — including blank lines, inline `//` comments, doc comments, and attributes — outside test-gated blocks/items) in `src/dsp.rs` (lines 1–1295):

| Item Group                                                                                                 | Original Line Span | Production Lines | Visibility / Kind                                                |
| :--------------------------------------------------------------------------------------------------------- | :----------------- | ---------------: | :--------------------------------------------------------------- |
| Module header & imports                                                                                    | L1–L16             |               16 | Module header                                                    |
| `resample_mono`                                                                                            | L17–L83            |               67 | `pub fn`                                                         |
| `decode_audio_to_mono`                                                                                     | L85–L202           |              118 | `pub fn`                                                         |
| `ImpulseConfig` + `Default`, `From<&DspConfig>`, inherent methods (`window_*`, `pre_onset_*`, `min_gap_*`) | L204–L276          |               73 | `pub struct` (5 `pub` fields, 3 `pub fn` methods)                |
| `SpectrogramConfig` + `Default`, `From<&DspConfig>`, inherent method (`num_freq_bins`)                     | L278–L344          |               67 | `pub struct` (7 `pub` fields, 1 `pub fn` method)                 |
| `TapFeatures`                                                                                              | L346–L372          |               27 | `pub struct` (2 `pub` fields)                                    |
| `normalize_peak`                                                                                           | L374–L407          |               34 | `pub fn`                                                         |
| `detect_onset_centers`                                                                                     | L409–L492          |               84 | `pub fn`                                                         |
| `extract_tap_impulses`                                                                                     | L494–L541          |               48 | `pub fn`                                                         |
| `compute_power_spectrogram`                                                                                | L543–L607          |               65 | `pub fn`                                                         |
| `hz_to_mel`                                                                                                | L609–L631          |               23 | `pub fn`                                                         |
| `mel_to_hz`                                                                                                | L633–L657          |               25 | `pub fn`                                                         |
| `build_mel_filterbank`                                                                                     | L659–L726          |               68 | `pub fn`                                                         |
| `compute_log_mel_spectrogram`                                                                              | L728–L770          |               43 | `pub fn`                                                         |
| `extract_physics_features_from_power_spec`                                                                 | L772–L960          |              189 | `pub fn`                                                         |
| `extract_physics_features`                                                                                 | L962–L989          |               28 | `pub fn`                                                         |
| `extract_tap_features`                                                                                     | L991–L1037         |               47 | `pub fn`                                                         |
| `compute_delta`                                                                                            | L1039–L1099        |               61 | `pub fn`                                                         |
| `build_3ch_spectrogram`                                                                                    | L1101–L1140        |               40 | `pub fn`                                                         |
| `normalize_3ch_spectrogram`                                                                                | L1142–L1195        |               54 | `pub fn`                                                         |
| `ChannelNormStats` + `STD_FLOOR`, `identity`, `validate`                                                   | L1197–L1294        |               98 | `pub struct` (2 `pub` fields, 1 `pub const`, 2 `pub fn` methods) |

**Critical Sizing & Ownership Findings**:

1. Grouping `src/dsp.rs` along the exact 5 acoustic pipeline stages in `FR-003` produces naturally balanced submodules between ~196 and ~320 physical production lines — leaving **180 to 370 lines of headroom** below the strict `<= 500` physical production-line ceiling (`FR-001`, `SC-005`).
2. Keeping `ImpulseConfig` with `onset.rs`, `SpectrogramConfig` with `spectrogram.rs`, `TapFeatures` with `physics.rs`, and `ChannelNormStats` with `dynamic.rs` avoids introducing a synthetic `types.rs` file while keeping all four Layer 0 stages completely mutually isolated (`ALLOWED_PROD_EDGES = set()`).
3. Every single domain submodule owns a substantial co-located `#[cfg(test)] mod tests` suite (10 to 17 tests each, summing to `68 / 68` baseline unit tests — zero domain submodules left with zero direct unit tests).
4. Enforcing a flat `src/dsp/` directory layout (forbidding nested subdirectories, non-`.rs` files, and unmapped `.rs` test-helper files) eliminates hidden complexity and guarantees 1-to-1 discoverability.

### Decision

Replace `src/dsp.rs` with **6 files** directly under `src/dsp/` (5 focused domain submodules matching `FR-003` 1-to-1, plus 1 unified facade `mod.rs`; zero nested subdirectories and zero non-`.rs` files):

- `src/dsp/audio_io.rs` (Layer 0, ~196 prod lines, 13 tests): `resample_mono`, `decode_audio_to_mono`.
- `src/dsp/onset.rs` (Layer 0, ~254 prod lines, 17 tests): `ImpulseConfig`, `normalize_peak`, `detect_onset_centers`, `extract_tap_impulses`.
- `src/dsp/spectrogram.rs` (Layer 0, ~320 prod lines, 13 tests): `SpectrogramConfig`, `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz`, `build_mel_filterbank`, `pub(super) fn project_power_to_log_mel`, `compute_log_mel_spectrogram`.
- `src/dsp/dynamic.rs` (Layer 0, ~268 prod lines, 15 tests): `compute_delta`, `build_3ch_spectrogram`, `normalize_3ch_spectrogram`, `ChannelNormStats`.
- `src/dsp/physics.rs` (Layer 1, ~304 prod lines, 10 tests): `TapFeatures`, `extract_physics_features_from_power_spec`, `extract_physics_features`, `extract_tap_features`.
- `src/dsp/mod.rs` (Layer 2, ~130 prod lines, 0 tests): 4 mandatory overview documentation sections (`FR-010`), 5 strictly private `mod` declarations, and exact 20 explicit named `pub use` re-exports.

### Rationale

- Maps 1-to-1 to the 5 responsibilities in `FR-003` and User Stories 1 & 2.
- Every file stays well below the `<= 500` physical production-line ceiling (largest is `spectrogram.rs` at ~320 lines, leaving ~180 lines of margin; second largest is `physics.rs` at ~304 lines, leaving ~196 lines of margin).
- Every config/data type lives directly beside the pipeline stage that consumes it, eliminating unnecessary cross-file indirection while keeping all 4 base stages completely isolated from one another.

### Alternatives Considered

1. **Adding a separate `src/dsp/types.rs` for the 4 public structs**: Rejected — `ImpulseConfig`, `SpectrogramConfig`, `TapFeatures`, and `ChannelNormStats` each belong exclusively to a single pipeline stage (`onset`, `spectrogram`, `physics`, `dynamic`). Splitting them out would artificially couple all 4 base stages to a shared `types.rs` file without reducing any file near 500 lines and would violate `FR-007` mutual isolation of the four base-layer stages.
2. **Merging `spectrogram.rs` and `physics.rs` into one `features.rs` (~610 prod lines)**: Rejected — exceeds the `<= 500` physical production-line ceiling (`FR-001`, `SC-005`) and conflates general STFT/Mel filterbank transforms with durian-specific acoustic resonance heuristics.
3. **Splitting `src/dsp/` into a separate Cargo workspace crate**: Explicitly prohibited by `FR-006`.

---

## R-002: Public Facade Encapsulation, Visibility Rules & Verification Responsibility Split

### Findings from Codebase Audit

All external references to `dsp` across `src/`, `tests/`, `benches/`, and `examples/`:

- `src/lib.rs:5`: `pub mod dsp;`
- `src/augment.rs:14,37,467`: `normalize_peak`, `ImpulseConfig`, `extract_physics_features`, `SpectrogramConfig`
- `src/training/batch.rs:11,186`: `build_3ch_spectrogram`, `normalize_3ch_spectrogram`, `ChannelNormStats`
- `src/training/evaluation.rs:13`: `ChannelNormStats`
- `src/training/extraction.rs:13,38,282`: `build_mel_filterbank`, `decode_audio_to_mono`, `detect_onset_centers`, `extract_tap_features`, `normalize_peak`, `ImpulseConfig`, `SpectrogramConfig`
- `src/training/trainer.rs:15`: `ChannelNormStats`
- `benches/training_benchmarks.rs:5-8`: `build_mel_filterbank`, `extract_tap_features`, `extract_tap_impulses`, `ImpulseConfig`, `SpectrogramConfig`
- `tests/integration_test.rs` & `examples/config_demo.rs`: no direct `dsp` imports.
- `src/dsp.rs` rustdoc examples: **22** code blocks (`21` runnable + `1` `no_run` on `decode_audio_to_mono`), every single one importing via `durian_sonic::dsp::<Item>`.
- Intra-doc links (`[`...`]`): **0** unresolved cross-submodule intra-doc links in `src/dsp.rs`.

Total baseline top-level public items in `src/dsp.rs`: **20** (4 structs + 16 functions).

### Decision

- Keep `src/lib.rs` untouched (`pub mod dsp;`).
- Declare all 5 domain submodules strictly private (`mod audio_io;`, `mod dynamic;`, `mod onset;`, `mod physics;`, `mod spectrogram;`) inside `src/dsp/mod.rs` — zero `pub mod` or `pub(...) mod`.
- Re-export all 20 public symbols explicitly by name via `pub use` in `src/dsp/mod.rs` — zero glob `pub use ...::*;`, zero missing items, zero extra items.
- Enforce strict visibility hygiene across `src/dsp/*.rs`:
    - Ban `pub(self)`, `pub(crate)`, and `pub(in ...)` everywhere under `src/dsp/`.
    - Permit `pub(super)` exclusively for shared internal cross-submodule helpers (such as `project_power_to_log_mel`).
    - Ban `pub` fields, inherent methods, or associated constants on private internal structs — public members are permitted ONLY on the 4 baseline public structs (`ImpulseConfig`, `SpectrogramConfig`, `TapFeatures`, `ChannelNormStats`), and bare `pub` top-level items ONLY on the exact 20 baseline symbols.
- Assign verification responsibilities explicitly (`FR-002`):
    - **Static architectural audit (`scripts/verify_dsp_modules.py` `GATE-FACADE`)**: verifies exact 20-symbol set equality, strict visibility constraints (including nested struct/impl visibility checks), and exact case- and level-sensitive matching of all 4 level-2 Markdown overview headings plus all 5 domain submodule filenames in `src/dsp/mod.rs`.
    - **Rust compiler + unmodified external callers/tests/parity driver + contract review**: verifies non-name public API attributes (struct field names/order/types, `#[derive(...)]`, `Default` and `From<&DspConfig>` impls, inherent methods, `ChannelNormStats::STD_FLOOR`, and verbatim `anyhow` error strings).
- Preserve all 22 existing rustdoc examples (21 runnable + 1 `no_run`) and all doc comments verbatim, ensuring `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc` pass with zero warnings and unchanged doctest count.

### Rationale

- Guarantees 100% backward compatibility for all callers (`src/augment.rs`, `src/training/*`, `benches/training_benchmarks.rs`, and all 22 doctests) with zero modifications to any external file.
- Closes subtle visibility loopholes (`pub(self)`, `pub` fields/methods on private internal types) without duplicating Rust's own type-checker inside Python static analysis.

### Alternatives Considered

1. **Using `pub use audio_io::*;` glob re-exports in `mod.rs`**: Rejected — risks leaking future `pub` items accidentally and violates `FR-002` and sibling audit conventions (`verify_training_modules.py`, `verify_model_modules.py`).
2. **Marking `project_power_to_log_mel` as `pub(crate)` or `pub(in crate::dsp)`**: Explicitly prohibited by `FR-002` ("prohibiting self-scoped, package-wide, and path-scoped visibility modifiers").
3. **Writing a full Rust AST/type-checker in Python to verify struct field types and derives**: Rejected — redundant with `rustc`, brittle across formatting changes, and unnecessary when compiler checks + unmodified callers/tests + temporary parity driver + contract review cover non-name API attributes with 100% accuracy.

---

## R-003: Consolidated Single-Pass Log-Mel Projection Helper & Degenerate Input Semantics (`FR-004`)

### Findings from Codebase Audit

Duplicated Log-Mel projection and dynamic-range dB compression logic exists in two places in `src/dsp.rs`:

1. `compute_log_mel_spectrogram` (L759–L769):

    ```rust
    let power_spec = compute_power_spectrogram(audio, cfg);
    let mel_spec = mel_basis.dot(&power_spec);

    let p_max = mel_spec.iter().cloned().fold(0.0f32, f32::max).max(1e-10);

    let mut log_mel = mel_spec.mapv(|x| 10.0 * (x.max(1e-10) / p_max).log10());

    let top_db = cfg.top_db;
    log_mel.mapv_inplace(|x| ((x + top_db) / top_db).clamp(0.0, 1.0));

    log_mel
    ```

2. `extract_tap_features` (L1023–L1030):

    ```rust
    let power_spec = compute_power_spectrogram(audio, cfg);

    let mel_spec = mel_basis.dot(&power_spec);
    let p_max = mel_spec.iter().cloned().fold(0.0f32, f32::max).max(1e-10);
    let mut log_mel = mel_spec.mapv(|x| 10.0 * (x.max(1e-10) / p_max).log10());
    let top_db = cfg.top_db;
    log_mel.mapv_inplace(|x| ((x + top_db) / top_db).clamp(0.0, 1.0));
    ```

**Exact Baseline Degenerate-Input Analysis (`src/dsp.rs`)**:

- **Zero-frame power spectrogram** (`power_spec` shape `(n_bins, 0)`, `mel_basis` shape `(n_mels, n_bins)`): `mel_basis.dot(power_spec)` returns an empty `Array2<f32>` of shape `(n_mels, 0)`. `p_max` folds over 0 elements and clamps to `1e-10`; `.mapv` and `.mapv_inplace` iterate 0 elements and return a finite empty `Array2<f32>` of shape `(n_mels, 0)` preserving the Mel-band dimension.
- **Empty audio slice to `compute_power_spectrogram(&[], cfg)`**: produces an all-zero finite `Array2<f32>` of shape `(n_fft / 2 + 1, 128)` (all frames zero-padded).
- **All-zero silent input**:
    - `compute_power_spectrogram` yields an all-`0.0` finite array.
    - Inside the Log-Mel formula, `mel_spec` is all `0.0`, `p_max = 1e-10`, peak-relative dB evaluates `10.0 * (1e-10_f32 / 1e-10_f32).log10() == 0.0` dB (no `log10(0)` -> `-inf` or `NaN`), and dynamic-range scaling evaluates `((0.0 + top_db) / top_db).clamp(0.0, 1.0)` (preserving the exact baseline formula output verbatim without altering math — for positive `top_db > 0.0`, every value is strictly finite in `[0.0, 1.0]`).
- **Non-positive dynamic-range ceilings (`top_db <= 0.0`)**: Preserving the baseline formula `((x + top_db) / top_db).clamp(0.0, 1.0)` verbatim without adding new guard branches guarantees zero math changes (`Assumptions`, `FR-004`), while strict finiteness is guaranteed for all positive `top_db > 0.0`.

### Decision

Define a single `pub(super)` helper inside `src/dsp/spectrogram.rs`:

```rust
pub(super) fn project_power_to_log_mel(
    power_spec: &Array2<f32>,
    mel_basis: &Array2<f32>,
    top_db: f32,
) -> Array2<f32>
```

- `compute_log_mel_spectrogram` (in `spectrogram.rs`) computes `let power_spec = compute_power_spectrogram(audio, cfg);` and returns `project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db)`.
- `extract_tap_features` (in `physics.rs`) computes `let power_spec = compute_power_spectrogram(audio, cfg);` **once**, then calls `project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db)` and `extract_physics_features_from_power_spec(&power_spec, cfg)`.

### Rationale

- Eliminates 100% of duplicated Log-Mel projection/dB compression code (`FR-004`).
- Preserves exact `f32` operation order, degenerate-input behavior, zero rounding drift (bit-identical outputs), and single-pass STFT execution (exactly 1 `compute_power_spectrogram` call per tap, zero latency regression on `dsp_extract_tap_features < 4.0 ms`).
- Passing `top_db: f32` instead of `&SpectrogramConfig` keeps the helper's data dependency minimal and explicit.

### Alternatives Considered

1. **Having `extract_tap_features` call `compute_log_mel_spectrogram` directly**: Rejected — would run `compute_power_spectrogram` twice per tap, doubling STFT cost and violating `FR-004` single-pass efficiency and `SC-008` benchmark latency.
2. **Adding new clamping guards for `top_db <= 0.0` or altering silent-array normalization**: Rejected — alters pre-refactoring mathematical behavior, violating pure structural refactoring constraints (`Assumptions`, `FR-004`).

---

## R-004: Strict 3-Layer Acyclic DAG, Facade-Bypass Detection & Audit Edge Rules (`FR-007`)

### Findings from Codebase Audit

Analyzing every intra-`dsp` call across all 20 items in `src/dsp.rs` yields a clean production dependency graph:

- `audio_io.rs`: `decode_audio_to_mono` calls `resample_mono` (same-file call) — **0** intra-DSP sibling dependencies.
- `onset.rs`: `extract_tap_impulses` calls `detect_onset_centers` and `normalize_peak` (same-file calls) — **0** intra-DSP sibling dependencies.
- `spectrogram.rs`: `build_mel_filterbank` calls `hz_to_mel`/`mel_to_hz`, `compute_log_mel_spectrogram` calls `compute_power_spectrogram`/`project_power_to_log_mel` (same-file calls) — **0** intra-DSP sibling dependencies.
- `dynamic.rs`: `build_3ch_spectrogram` calls `compute_delta`, `normalize_3ch_spectrogram` uses `ChannelNormStats` (same-file calls) — **0** intra-DSP sibling dependencies.
- `physics.rs`: `extract_physics_features_from_power_spec`, `extract_physics_features`, and `extract_tap_features` use `SpectrogramConfig`, `compute_power_spectrogram`, and `project_power_to_log_mel` from `spectrogram.rs` — **1** intra-DSP sibling dependency (`spectrogram.rs` exclusively).
- `mod.rs`: Declares all 5 private submodules and re-exports all 20 public symbols.

In co-located `#[cfg(test)]` blocks (68 relocated tests):

- `audio_io.rs`, `spectrogram.rs`, `dynamic.rs` tests have **0** sibling DSP imports.
- `onset.rs` real-audio tests (`test_extract_tap_impulses_real_iphone_m4a`, `test_extract_tap_impulses_real_android_wav`) invoke `decode_audio_to_mono` (`onset.rs -> audio_io.rs`).
- `physics.rs` tests invoke `build_mel_filterbank`/`compute_log_mel_spectrogram` (`spectrogram.rs`), and its 2 real-audio tests (`test_extract_tap_features_real_android_wav`, `test_extract_tap_features_real_iphone_m4a`) invoke `decode_audio_to_mono` (`audio_io.rs`) and `ImpulseConfig`/`extract_tap_impulses` (`onset.rs`).
- The resulting independent test dependency graph (`physics -> {spectrogram, onset, audio_io}`, `onset -> {audio_io}`) is strictly acyclic (`0` cycles).

### Decision

Enforce a 3-layer DAG (`Layers 0..=2`), explicit `ALLOWED_PROD_EDGES`, indirect facade-bypass detection, extended test-block masking, and strict hygiene/tooling rules in `scripts/verify_dsp_modules.py`:

- **Layer 0 (Standalone Base Stages — mutually isolated, `ALLOWED_PROD_EDGES = set()`)**: `audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs`.
- **Layer 1 (Composed Dual-Branch Extraction — `ALLOWED_PROD_EDGES = {"spectrogram.rs"}`)**: `physics.rs`.
- **Layer 2 (Unified Public Facade — `ALLOWED_PROD_EDGES = all 5 domain submodules`)**: `mod.rs`.
- **Indirect Facade-Bypass Guard**: Map all 20 public symbols in `SYMBOL_OWNER_MAP` and resolve ALL three indirect import paths inside `src/dsp/*.rs` (excluding `mod.rs`) to the symbol's owning submodule in both `prod_graph` and `test_graph`:
    - Relative parent facade re-export: `super::<symbol>` (when `<symbol>` is in `SYMBOL_OWNER_MAP`)
    - Internal crate path: `crate::dsp::<symbol>`
    - Full package path: `durian_sonic::dsp::<symbol>`
- **Extended Test-Gated Line Masking (`FR-001`)**: Recognize both simple (`#[cfg(test)]`) and compound (`#[cfg(all(test, ...))]`) test-only attributes on BOTH `mod tests { ... }` blocks and standalone test-gated helper items (supporting multiple blocks/items per file, delimited cleanly from each test attribute through its matching closing `}` or `;` on comment- and string-stripped source).
- **Strict Hygiene (`FR-007`)**:
    - Ban ALL intra-DSP wildcard imports in production code (`use super::*;`, `use super::<mod>::*;`, `use crate::dsp::*;`, `use crate::dsp::<mod>::*;`, `use durian_sonic::dsp::*;`, `use durian_sonic::dsp::<mod>::*;`, including `{..., *}` brace lists), while permitting `use super::*;` inside test-gated blocks.
    - Ban decorative separators (`===` / `---` runs of `>= 3` characters) in non-doc line comments (`//`) AND non-doc block comments (`/* ... */`), while exempting documentation comments (`//!`, `///`, `/*! ... */`, `/** ... */`) so Markdown rules/tables remain valid.
    - Ban Unicode emojis (`[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]`) across files while permitting non-emoji Unicode mathematical and prose symbols outside banned ranges (e.g., `→`, `≤`, `≥`, `×`, `β`, `—`).
- **Fail-Closed Structural & Tooling Errors (`FR-011`)**: Unreadable or non-UTF-8 files (`UnicodeDecodeError`, `OSError`), invalid CLI flags, and non-positive `--max-lines` (`<= 0`) fail closed with exit code `1` and structured 4-field diagnostics in both text (`delta=n/a` when non-numeric) and `--json` (`"metric_delta": null` when non-numeric) formats, using POSIX forward-slash normalized paths (`Path.as_posix()`).

### Rationale

- Satisfies every clarification in `spec.md` (`FR-001`, `FR-002`, `FR-007`, `FR-010`, `FR-011`) verbatim with zero ambiguity.
- Extends sibling `scripts/verify_model_modules.py` patterns to eliminate all edge-case gaps surfaced in release-gate review.

### Alternatives Considered

1. **Enforcing only `layer(src) > layer(dst)` without `ALLOWED_PROD_EDGES`**: Rejected — would allow `physics.rs` (Layer 1) to import from `audio_io.rs`, `onset.rs`, or `dynamic.rs` (all Layer 0), weakening `FR-007` explicit isolation.
2. **Matching only `crate::dsp::<symbol>` for facade bypasses**: Rejected — misses `super::<symbol>` and `durian_sonic::dsp::<symbol>` re-export bypasses.

---

## R-005: CI Integration, Benchmark/Build-Time Gates, Cross-Platform Parity & Recovery (`FR-005`, `FR-006`, `FR-008`, `FR-009`, `FR-011`)

### Findings from Codebase Audit

- `.github/workflows/ci.yml` already uses `actions/checkout@v7`, `actions/setup-python@v7`, and already runs `training-arch-audit`, `model-arch-audit`, and `doc` (`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` + `cargo test --doc`), all wired into `build.needs`.
- `Makefile` has `arch-audit` (currently running `verify_training_modules.py` and `verify_model_modules.py`), `doc-check`, and `ci: fmt-check clippy test doc-check arch-audit bench`.
- `Cargo.toml` already includes `serde_json = "1.0.157"` (which uses the locked deterministic `ryu` shortest-representation float serializer in `Cargo.lock`) and `sha2 = "0.11.3"` (usable by the temporary parity driver to hash optional real audio files without adding any dependency!).
- `benches/training_benchmarks.rs` contains 4 Criterion groups (`gradient_descent`, `learning_rate_schedules`, `model_training`, and `dsp_pipeline`), with `dsp_pipeline` benchmarking:
    - `dsp_pipeline/dsp_extract_tap_features` (target: `< 4.0 ms` = `< 4_000_000 ns` median per tap)
    - `dsp_pipeline/dsp_extract_tap_impulses`
- Local repository checkout currently contains optional real audio files under `data/sound_iphone/` and `data/sound_android/`, while CI runners may omit local audio recordings; both relocated unit tests (early-return skips reporting as `passed`, keeping `ignored` unchanged) and the temporary parity driver must evaluate each file independently.

### Decision

1. **Permanent CI Governance (`FR-007`, `FR-011`)**:
    - Add `scripts/verify_dsp_modules.py` (zero-dependency Python 3 CLI, `--root`, `--max-lines 500`, `--json`, POSIX path normalization, explicit UTF-8 decoding, fail-closed tooling errors).
    - Add `dsp-arch-audit` job to `.github/workflows/ci.yml` (`actions/checkout@v7`, `actions/setup-python@v7`, `python3 scripts/verify_dsp_modules.py`) and add `dsp-arch-audit` to `build.needs`.
    - Add `python3 scripts/verify_dsp_modules.py` to `Makefile`'s `arch-audit` target and update `help` text.
2. **Pre-Merge Deterministic Numerical & Bidirectional Serialization Parity (`FR-005`, `SC-003`)**:
    - Fail-closed clean working tree check before recording `BASELINE_COMMIT` (`git status --porcelain`).
    - Use a temporary standalone Cargo example `examples/durian_007_dsp_parity_driver.rs` containing **zero `#[test]` functions** and **zero runnable rustdoc examples** (never added to `Cargo.toml` or `tests/`, deleted BEFORE final `cargo test --all`, `cargo clippy`, and `cargo doc`, and verified absent via a fail-closed pre-merge workspace hygiene check).
    - Store temporary parity and baseline artifacts in the OS-provided temporary directory (`tempfile.gettempdir()`, never hardcoded `/tmp/...`) for macOS/Linux/Windows portability.
    - Cover all 16 public DSP operations, both `From<&DspConfig>` conversions, happy-path + edge-case inputs (silent, shorter-than-window, zero-frame spectrogram, degenerate time-axis delta with `T <= 1` or `width == 0`, non-identity `ChannelNormStats`), exact shape/dimension/length equality, non-vacuous empty-output assertions, explicit finiteness (`0` `NaN`/`Inf`), `max_abs_diff <= 1e-6`, exact `Vec<usize>` onset indices, and independent per-file evaluation of optional real `.m4a`/`.wav` recordings with fail-closed presence and SHA-256 content-drift detection between baseline and post-refactoring runs.
    - Verify true bidirectional `ChannelNormStats` serialization parity across **3 representative state classes** (identity defaults, trained non-identity values near `STD_FLOOR`, and invalid-statistics `validate()` rejection equivalence) using LF-normalized (`\r\n` -> `\n`) `serde_json::to_string_pretty` byte equality under the locked `serde_json 1.0.157` serializer, with staged diagnostic isolation (Stage 1: deserialization/field-order/serde drift; Stage 2: validation divergence; Stage 3: field-value mismatch; Stage 4: byte-formatting mismatch) and guaranteed `try/finally` worktree removal/pruning on failure or interruption.
3. **Pre-Merge Normalized Unit-Test Equivalence & Test-Count Freeze (`FR-008`, `SC-002`)**:
    - Execute final `cargo test --all`, `cargo clippy --all-targets -- -D warnings`, `cargo doc --no-deps --document-private-items`, and `cargo test --doc` strictly **AFTER** deleting the temporary parity driver and pruning the baseline worktree.
    - Run an automated normalized test-body equivalence check comparing all 68 relocated `#[test]` functions against `BASELINE_COMMIT:src/dsp.rs` (permitting only internal sibling-reference updates and removal of decorative comment separators; zero diff in logic, inputs, or assertions).
4. **Pre-Merge Incremental Build-Time & DSP Benchmark Gating (`FR-006`, `FR-009`, `SC-001`, `SC-008`)**:
    - Formally record and verify identical `rustc --version`, `cargo --version`, identical profile flags, same idle AC-powered host, and zero unrelated code/dependency changes between baseline and post-refactoring measurements.
    - Measure median of 3 warm incremental `cargo check --all-targets` and `cargo build --release` runs using portable `time.perf_counter()` after independent warmup and a minimal functional edit to Layer 1 leaf `src/dsp/physics.rs` (`extract_physics_features_from_power_spec`), with guaranteed `try/finally` edit reversion on error/interrupt, allowing at most 1 clean idle-host retry if single-run spread `> 10%` and **failing closed** if retry spread still exceeds `10%`.
    - Run full `cargo bench --bench training_benchmarks -- --baseline durian007_pre`, failing closed on any non-zero exit in ANY of the 4 benchmark suites OR on missing, stale (`mtime < run_start`), or malformed `estimates.json` artifacts; gate `dsp_pipeline` strictly on quantitative thresholds (`median delta <= +5.0%` AND `dsp_extract_tap_features median < 4.0 ms`), triggering at most 1 clean idle AC-powered confirmation run ONLY when either quantitative threshold is exceeded (ignoring sub-5% `p < 0.05` statistical-significance noise flags).

### Rationale

- Resolves every edge case, recovery path, portability constraint, and diagnostic format requirement across macOS, Linux, and Windows while keeping `Cargo.toml`, `Cargo.lock`, `benches/training_benchmarks.rs`, `tests/integration_test.rs`, and all non-DSP source files 100% unmodified.
