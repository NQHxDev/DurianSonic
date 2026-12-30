# Interface Contracts: DSP Module Public API, Architectural Audit & Parity Verification

**Feature**: `007-dsp-module-refactoring`
**Date**: 2026-12-21
**Input**: [spec.md](../spec.md), [data-model.md](../data-model.md)

## 1. Rust Public Facade Contract (`durian_sonic::dsp`)

External consumers (`src/lib.rs`, `src/augment.rs`, `src/training/batch.rs`, `src/training/evaluation.rs`, `src/training/extraction.rs`, `src/training/trainer.rs`, `benches/training_benchmarks.rs`, rustdoc doctests, and downstream Phase 4 mobile/inference consumers) MUST observe zero breaking changes (`FR-002`, `SC-004`). Every public item previously exported by `src/dsp.rs` MUST remain importable at `durian_sonic::dsp::<Item>` with identical definitions, field visibilities, field ordering, derives, trait implementations, associated constants, method/function signatures, serialized schemas, and error semantics.

### 1.1 Encapsulation & Verification Responsibility Contract (`FR-002`)

- `src/lib.rs` MUST remain untouched (`pub mod dsp;`).
- `src/dsp/mod.rs` MUST declare all 5 domain submodules strictly private (`mod <name>;`) — **zero `pub mod` or `pub(...) mod`** declarations.
- Importing any internal submodule path externally (e.g., `use durian_sonic::dsp::spectrogram::project_power_to_log_mel;` or `use durian_sonic::dsp::onset::ImpulseConfig;`) MUST fail to compile.
- **Strict Scoped Visibility Rules**:
    - `pub(self)`, `pub(crate)`, and path-scoped `pub(in ...)` (including `pub(in crate::dsp)`) are strictly **forbidden** anywhere inside `src/dsp/*.rs`.
    - Cross-submodule internal helpers MUST use `pub(super)` exclusively.
    - Domain submodules MUST NOT declare bare `pub` top-level items outside the exact 20 baseline public symbols (preventing accidental bare `pub` on internal helpers such as `project_power_to_log_mel`).
    - Private internal structs (any struct other than the 4 baseline public structs `ImpulseConfig`, `SpectrogramConfig`, `TapFeatures`, `ChannelNormStats`) MUST NOT expose `pub` fields, `pub` inherent methods, or `pub` associated constants. Public members are permitted ONLY on the 4 baseline public structs.
- **Verification Responsibility Assignment (`FR-002`)**:
    - **Static Architectural Audit (`scripts/verify_dsp_modules.py` `GATE-FACADE`)**: verifies exact 20-symbol set equality in `src/dsp/mod.rs`, strict visibility constraints (`0` `pub mod`, `0` `pub(self)`/`pub(crate)`/`pub(in ...)`, `0` non-baseline bare `pub` top-level items, `0` `pub` members on private internal structs, `0` glob `pub use ...::*`), and exact case- and level-sensitive overview documentation headings + 5-submodule catalog coverage.
    - **Rust Compiler + Unmodified Callers/Tests/Parity Driver + Contract Review**: verifies all non-name public API attributes (struct field names/order/types, `#[derive(...)]` traits, `Default` and `From<&DspConfig>` conversions, inherent methods, `ChannelNormStats::STD_FLOOR`, and verbatim `anyhow` error messages).

### 1.2 Mandatory Public Re-Export Checklist (Exact 20-Symbol Set Equality)

`src/dsp/mod.rs` MUST explicitly re-export **exactly** the 20 baseline top-level public items via named `pub use` statements — **zero missing items, zero extra items, and zero glob `pub use ...::*;` statements**:

```rust
// Multi-format audio decoding & mono resampling (src/dsp/audio_io.rs)
pub use audio_io::{decode_audio_to_mono, resample_mono};

// Transient tap onset detection & window extraction (src/dsp/onset.rs)
pub use onset::{detect_onset_centers, extract_tap_impulses, normalize_peak, ImpulseConfig};

// Time-frequency spectrogram & Mel filterbank transforms (src/dsp/spectrogram.rs)
pub use spectrogram::{
    build_mel_filterbank, compute_log_mel_spectrogram, compute_power_spectrogram, hz_to_mel,
    mel_to_hz, SpectrogramConfig,
};

// Acoustic physics features & single-pass dual-branch extraction (src/dsp/physics.rs)
pub use physics::{
    extract_physics_features, extract_physics_features_from_power_spec, extract_tap_features,
    TapFeatures,
};

// 3-channel dynamic spectrogram construction & Z-score normalization (src/dsp/dynamic.rs)
pub use dynamic::{
    build_3ch_spectrogram, compute_delta, normalize_3ch_spectrogram, ChannelNormStats,
};
```

### 1.3 Frozen Public Types, Fields, Traits, Constants & Signatures

1. **Frozen Public Structs (4), Trait Impls, Associated Constant (1) & Inherent Methods (6)**:

| Struct              | Owning Submodule | Frozen Derives & Trait Impls                                        | Frozen `pub` Fields (Exact Names, Types & Order)                                                                     | Frozen Associated Constant & Public Inherent Methods                                                     |
| :------------------ | :--------------- | :------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| `ImpulseConfig`     | `onset.rs`       | `#[derive(Debug, Clone, PartialEq)]`, `Default`, `From<&DspConfig>` | `target_sr: u32`, `window_sec: f32`, `pre_onset_sec: f32`, `min_interval_sec: f32`, `threshold_ratio: f32`           | `window_samples(&self) -> usize`, `pre_onset_samples(&self) -> usize`, `min_gap_samples(&self) -> usize` |
| `SpectrogramConfig` | `spectrogram.rs` | `#[derive(Debug, Clone, PartialEq)]`, `Default`, `From<&DspConfig>` | `sample_rate: u32`, `n_fft: usize`, `hop_length: usize`, `n_mels: usize`, `fmin: f32`, `fmax: f32`, `top_db: f32`    | `num_freq_bins(&self) -> usize`                                                                          |
| `TapFeatures`       | `physics.rs`     | `#[derive(Debug, Clone, PartialEq)]`                                | `mel_spec: Array2<f32>`, `physics_features: [f32; 4]`                                                                | None                                                                                                     |
| `ChannelNormStats`  | `dynamic.rs`     | `#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]`  | `mean: [f32; 3]`, `std: [f32; 3]` _(exact JSON field names & field ordering frozen for bidirectional compatibility)_ | `pub const STD_FLOOR: f32 = 1e-6;`, `identity() -> Self`, `validate(&self) -> Result<()>`                |

1. **Frozen Public Signal-Processing Functions (16)**:

| Submodule        | Exact Public Function Signature (Verbatim)                                                                           |
| :--------------- | :------------------------------------------------------------------------------------------------------------------- |
| `audio_io.rs`    | `pub fn resample_mono(samples: &[f32], src_sr: u32, target_sr: u32) -> Result<Vec<f32>>`                             |
| `audio_io.rs`    | `pub fn decode_audio_to_mono(path: &Path, target_sr: u32) -> Result<Vec<f32>>`                                       |
| `onset.rs`       | `pub fn normalize_peak(window: &[f32]) -> Vec<f32>`                                                                  |
| `onset.rs`       | `pub fn detect_onset_centers(samples: &[f32], cfg: &ImpulseConfig) -> Vec<usize>`                                    |
| `onset.rs`       | `pub fn extract_tap_impulses(samples: &[f32], cfg: &ImpulseConfig) -> Vec<Vec<f32>>`                                 |
| `spectrogram.rs` | `pub fn compute_power_spectrogram(audio: &[f32], cfg: &SpectrogramConfig) -> Array2<f32>`                            |
| `spectrogram.rs` | `pub fn hz_to_mel(hz: f32) -> f32`                                                                                   |
| `spectrogram.rs` | `pub fn mel_to_hz(mel: f32) -> f32`                                                                                  |
| `spectrogram.rs` | `pub fn build_mel_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize, fmin: f32, fmax: f32) -> Array2<f32>`    |
| `spectrogram.rs` | `pub fn compute_log_mel_spectrogram(audio: &[f32], cfg: &SpectrogramConfig, mel_basis: &Array2<f32>) -> Array2<f32>` |
| `physics.rs`     | `pub fn extract_physics_features_from_power_spec(power_spec: &Array2<f32>, cfg: &SpectrogramConfig) -> [f32; 4]`     |
| `physics.rs`     | `pub fn extract_physics_features(audio: &[f32], cfg: &SpectrogramConfig) -> [f32; 4]`                                |
| `physics.rs`     | `pub fn extract_tap_features(audio: &[f32], cfg: &SpectrogramConfig, mel_basis: &Array2<f32>) -> TapFeatures`        |
| `dynamic.rs`     | `pub fn compute_delta(spec: &Array2<f32>, width: usize) -> Array2<f32>`                                              |
| `dynamic.rs`     | `pub fn build_3ch_spectrogram(log_mel: &Array2<f32>) -> [Array2<f32>; 3]`                                            |
| `dynamic.rs`     | `pub fn normalize_3ch_spectrogram(channels: &[Array2<f32>; 3], stats: &ChannelNormStats) -> Vec<f32>`                |

### 1.4 Unmodified External Files Contract

The following files MUST have **zero git diff** after refactoring (`FR-002`, `FR-006`, `FR-008`, `FR-009`):

- `Cargo.toml` and `Cargo.lock`
- `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/augment.rs`, all files under `src/model/`, and all files under `src/training/`
- `tests/integration_test.rs`
- `benches/training_benchmarks.rs`
- `examples/config_demo.rs` (and zero tracked or untracked temporary parity driver files remaining in `examples/`)

### 1.5 Public Rustdoc, Doctests & Overview Documentation Contract (`FR-002`, `FR-010`)

- All existing `///` doc comments and all **22** rustdoc code examples (`21` runnable + `1` `no_run` on `decode_audio_to_mono`) MUST be preserved verbatim (zero new doctests added, zero broken cross-references; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items` and `cargo test --doc` pass with 0 warnings).
- `src/dsp/mod.rs` MUST include an overview `//!` header containing all 4 mandatory level-2 Markdown section headings matched **case- and level-sensitively** (`##`, exact capitalization) (`FR-010`):
    1. `//! ## Submodule Responsibility Catalog` (MUST explicitly list all 5 domain submodule filenames: `audio_io.rs`, `onset.rs`, `spectrogram.rs`, `physics.rs`, `dynamic.rs`)
    2. `//! ## Public Facade Boundary` (strict private submodules, exact 20-symbol explicit `pub use`, and `pub(super)` internal visibility rules)
    3. `//! ## Acyclic Dependency Hierarchy` (strict 3-layer DAG, mutual isolation of the 4 Layer 0 stages, exclusive `physics.rs -> spectrogram.rs` Layer 1 production dependency, and independent test-graph cycle check)
    4. `//! ## Placement Guidelines` (for future signal-processing stages, feature extractors, and internal DSP helpers)

---

## 2. Internal Consolidated Log-Mel Helper & Numerical Safety Contract (`FR-004`, `Spec §Edge Cases`)

1. **Consolidated Helper Signature (`src/dsp/spectrogram.rs`)**:

    ```rust
    pub(super) fn project_power_to_log_mel(
        power_spec: &Array2<f32>,
        mel_basis: &Array2<f32>,
        top_db: f32,
    ) -> Array2<f32>
    ```

    - Exact `f32` operation order preserved verbatim from baseline `src/dsp.rs`:
        1. `let mel_spec = mel_basis.dot(power_spec);`
        2. `let p_max = mel_spec.iter().cloned().fold(0.0f32, f32::max).max(1e-10);`
        3. `let mut log_mel = mel_spec.mapv(|x| 10.0 * (x.max(1e-10) / p_max).log10());`
        4. `log_mel.mapv_inplace(|x| ((x + top_db) / top_db).clamp(0.0, 1.0));`
        5. `log_mel`

2. **Degenerate-Input Semantics (`FR-004`, `Spec §Edge Cases`)**:
    - **Zero-frame power spectrogram** (`power_spec` shape `(n_bins, 0)`): yields a finite empty `Array2<f32>` of shape `(mel_basis.nrows(), 0)` preserving the Mel-band dimension (`0` `NaN`/`Inf`).
    - **Empty audio slice to `compute_power_spectrogram(&[], cfg)`**: yields an all-`0.0` finite `Array2<f32>` of shape `(cfg.n_fft / 2 + 1, 128)`.
    - **All-zero silent array**: `compute_power_spectrogram` produces all `0.0` finite raw power; `project_power_to_log_mel` preserves the `1e-10` floor (`p_max = 1e-10`, peak-relative dB `10.0 * (1e-10 / 1e-10).log10() == 0.0` dB) and applies `((x + top_db) / top_db).clamp(0.0, 1.0)` verbatim without altering math (yielding `1.0` finite output for all positive `top_db > 0.0`).
    - **Non-positive dynamic-range ceilings (`top_db <= 0.0`)**: preserves baseline `((x + top_db) / top_db).clamp(0.0, 1.0)` formula semantics verbatim without injecting altered math; strict finiteness is required for all positive `top_db > 0.0`.
3. **Single-Pass STFT Guarantee (`FR-004`)**:
    - `compute_log_mel_spectrogram` (in `spectrogram.rs`) calls `compute_power_spectrogram(audio, cfg)` once and delegates to `project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db)`.
    - `extract_tap_features` (in `physics.rs`) calls `compute_power_spectrogram(audio, cfg)` **exactly once**, passing `&power_spec` to both `project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db)` and `extract_physics_features_from_power_spec(&power_spec, cfg)`.
4. **Preserved Numerical Safety Guards & Error Semantics (`FR-002`, `Spec §Edge Cases`)**:
    - `resample_mono` & `decode_audio_to_mono`: all `anyhow::ensure!` and `.context(...)` / `.with_context(...)` messages preserved verbatim.
    - `normalize_peak`: denominator floor `.max(1e-8)`.
    - `detect_onset_centers`: empty/zero-window returns empty, short non-empty returns `vec![0]`, adaptive RMS threshold floor `.max(1e-4)`.
    - `extract_tap_impulses`: empty/zero-window returns empty, short non-empty zero-pads to `win_len` and peak-normalizes.
    - `build_mel_filterbank`: Slaney `enorm = 2.0 / (f_right - f_left).max(1e-8)` and slope denominators `+ 1e-8`.
    - `extract_physics_features_from_power_spec`: total power `<= 1e-10` returns `[0.0, 0.0, 0.0, 0.0]`; `1e-10` / `1e-8` guards on impact energy, peak band power, centroid, roll-off, and OLS decay slope.
    - `compute_delta`: returns `Array2::zeros((n_freq, n_time))` when `n_time <= 1 || width == 0`; boundary clamping via `.min(n_time - 1)` and `.saturating_sub(k)`.
    - `normalize_3ch_spectrogram` & `ChannelNormStats::validate`: `STD_FLOOR = 1e-6`, finiteness checks, exact `anyhow!` error strings preserved verbatim.

---

## 3. Permanent Architectural Audit CLI Contract (`scripts/verify_dsp_modules.py`)

Wired permanently into `.github/workflows/ci.yml` (`dsp-arch-audit` job using `actions/checkout@v7` and `actions/setup-python@v7`, added to `build.needs`) and `Makefile` (`arch-audit` target).

### 3.1 CLI Interface, Cross-Platform Portability & Fail-Closed Diagnostic Schema (`FR-011`)

```text
python3 scripts/verify_dsp_modules.py [--root <repo_root>] [--max-lines 500] [--json]
```

- **Cross-Platform Portability (macOS, Linux, Windows)**:
    - Normalize all emitted paths to POSIX forward-slash format (`Path.as_posix()`).
    - Decode all source files explicitly as UTF-8 (`encoding="utf-8"`), failing closed on `UnicodeDecodeError` or `OSError`.
    - Zero third-party Python dependencies (standard library only).
- **Exit Codes**:
    - `0`: All 5 gates PASS.
    - `1`: One or more gates FAIL, OR structural/tooling error encountered (unreadable/non-UTF-8 file, invalid CLI flag, or non-positive `--max-lines <= 0`).
- **4-Field Diagnostic Representation (`FR-011`)**:
    - Human-readable text line format (emitted to `stderr`/`stdout` on failure):
      `FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>`
        - Non-numeric violations MUST emit `delta=n/a` in text mode.
    - Machine-readable JSON output (`--json`, required strictly for permanent `verify_dsp_modules.py`):
        - Non-numeric violations MUST emit `"metric_delta": null` in JSON mode.
        - Tooling/CLI errors (e.g., invalid CLI flag, `--max-lines <= 0`, unreadable/non-UTF-8 file) emit `"gate_id": "GATE-TOOLING"` in valid JSON when `--json` is passed, or 4-field text otherwise, and exit `1`.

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
                "subject": "src/dsp/spectrogram.rs",
                "metric_delta": "+12 lines (512 vs <= 500)",
                "remediation": "Split responsibilities so physical production lines outside test-gated blocks/items are <= 500."
            },
            {
                "gate_id": "GATE-FACADE",
                "subject": "src/dsp/spectrogram.rs",
                "metric_delta": null,
                "remediation": "Replace pub(crate) with pub(super) for internal DSP helpers."
            }
        ]
    }
    ```

### 3.2 Mandatory 5-Gate Enforcement Matrix (+ `GATE-TOOLING`)

| Gate ID        | Enforcement Rules                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Failure Condition (Fail-Closed)                                                                                                                                                                                                 |
| :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GATE-TOOLING` | Validate CLI flags (fail closed on unknown/invalid args), `--max-lines > 0` (reject `<= 0` or non-integer), and readable valid UTF-8 on every scanned file under `src/dsp/`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Invalid CLI flags, `--max-lines <= 0`, `OSError`, or `UnicodeDecodeError`                                                                                                                                                       |
| `GATE-LAYOUT`  | `src/dsp/` directory exists; `src/dsp.rs` monolith removed; `src/dsp/mod.rs` exists; **zero nested subdirectories** under `src/dsp/`; **zero non-`.rs` files** under `src/dsp/`; every `.rs` file directly under `src/dsp/` is explicitly mapped in `LAYER_MAP` (rejecting any unmapped `.rs` file including standalone test-only helper files).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Missing dir/`mod.rs`, monolith present, any nested subdir, any non-`.rs` file, or any unmapped `.rs` file                                                                                                                       |
| `GATE-SIZE`    | Every `.rs` file under `src/dsp/` has `<= --max-lines` (500) physical production lines (all physical lines including blank lines, inline comments, and doc comments outside EVERY brace-delimited test-gated block or standalone test-gated helper item annotated with simple `#[cfg(test)]` or compound `#[cfg(all(test, ...))]` attributes — supporting multiple blocks/items per file, delimited cleanly from each test attribute through its matching closing `}` or `;` on comment- and string-stripped source).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Any file `> --max-lines` (500)                                                                                                                                                                                                  |
| `GATE-FACADE`  | `0` `pub mod` / `pub(...) mod` declarations; `0` `pub(self)`, `0` `pub(crate)`, and `0` `pub(in ...)` visibility modifiers across `src/dsp/*.rs` (`pub(super)` exclusively for shared internal helpers); `0` bare `pub` top-level items in domain submodules outside `REQUIRED_PUBLIC_SYMBOLS` (enforcing `pub(super)` on `project_power_to_log_mel`); `0` `pub` fields, inherent methods, or associated constants on private internal structs (public members permitted ONLY on the 4 baseline public structs `ImpulseConfig`, `SpectrogramConfig`, `TapFeatures`, `ChannelNormStats`); `0` glob `pub use ...::*;` in `mod.rs`; exact 20-symbol public set equality in `mod.rs`; all 4 mandatory **case- and level-sensitive** level-2 headings (`//! ## Submodule Responsibility Catalog`, `//! ## Public Facade Boundary`, `//! ## Acyclic Dependency Hierarchy`, `//! ## Placement Guidelines`) AND all 5 domain submodule filenames (`audio_io.rs`, `onset.rs`, `spectrogram.rs`, `physics.rs`, `dynamic.rs`) present in `mod.rs`. | Any visibility leak (`pub mod`, `pub(self)`, `pub(crate)`, `pub(in ...)`, non-baseline bare `pub`, `pub` member on private struct), glob re-export, missing/extra public symbol, or missing/mismatched heading or catalog entry |
| `GATE-ACYCLIC` | `0` cycles in `prod_graph`; `0` cycles in independent `test_graph`; strict downward production layering `layer(src) > layer(dst)` across Layers `0..=2`; strict `ALLOWED_PROD_EDGES` enforcement (four Layer 0 stages `audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs` have `0` intra-DSP production edges; Layer 1 `physics.rs` allowed ONLY `spectrogram.rs`); `SYMBOL_OWNER_MAP` resolves ALL three indirect facade-re-export bypass paths — relative parent `super::<symbol>`, internal crate `crate::dsp::<symbol>`, AND full package `durian_sonic::dsp::<symbol>` — inside `src/dsp/*.rs` to owning submodules in both `prod_graph` and `test_graph`.                                                                                                                                                                                                                                                                                                                                                                   | Any production or test cycle, upward/same-layer prod edge, unapproved prod edge outside `ALLOWED_PROD_EDGES`, or indirect facade-bypass import violating layer/allowed edges                                                    |
| `GATE-HYGIENE` | `0` intra-DSP wildcard imports of ANY form in production code (`use super::*;`, `use super::<mod>::*;`, `use crate::dsp::*;`, `use crate::dsp::<mod>::*;`, `use durian_sonic::dsp::*;`, `use durian_sonic::dsp::<mod>::*;`, including brace-grouped `{..., *}` forms; `use super::*;` permitted inside test-gated blocks only); `0` decorative separators (`===` / `---` runs of `>= 3` chars) on BOTH non-doc line comments (`// ...`) AND non-doc block comments (`/* ... */`) across entire files (explicitly exempting documentation comments `//!`, `///`, `/*! ... */`, `/** ... */` so Markdown horizontal rules and tables remain valid); `0` Unicode emojis matching `[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]` anywhere across entire files (while permitting non-emoji Unicode mathematical and prose symbols such as `→`, `≤`, `≥`, `×`, `β`, `—`).                                                                                                                                                                | Any intra-DSP wildcard prod import, decorative separator on non-doc line/block comments, or banned Unicode emoji anywhere                                                                                                       |

---

## 4. Pre-Merge Acceptance Gate Contracts (`FR-005`, `FR-006`, `FR-008`, `FR-009`, `FR-011`)

Executed locally before merge (not permanent CI jobs). Every pre-merge gate uses the consistent 4-field human-readable text diagnostic format (`FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>`, with `delta=n/a` for non-numeric violations; JSON output is NOT required for pre-merge gates), uses OS-provided temporary directories (`tempfile.gettempdir()`), portable `time.perf_counter()`, explicit UTF-8 encoding, and POSIX-normalized paths, and exits `1` on failure.

### 4.1 Deterministic Numerical & Bidirectional Serialization Parity (`GATE-PARITY`, `FR-005`, `SC-003`)

- **Clean Working Tree Pre-Check**: Fail closed (`FAIL [GATE-PARITY] git working tree | delta=n/a | remediation=Commit or stash uncommitted changes before capturing BASELINE_COMMIT.`) if `git status --porcelain` is non-empty prior to recording `BASELINE_COMMIT`.
- **Temporary Standalone Driver Contract**:
    - Path: `examples/durian_007_dsp_parity_driver.rs` (never added to `Cargo.toml` or `tests/`).
    - MUST contain **zero `#[test]` functions** and **zero runnable rustdoc examples** (`FR-008`).
    - MUST be deleted (along with detached baseline worktree pruning) **strictly BEFORE** executing final `cargo test --all`, `cargo clippy --all-targets -- -D warnings`, `cargo doc --no-deps --document-private-items`, and `cargo test --doc`.
- **Complete Public API & Edge-Case Input Coverage (All 16 Public Operations + Both `From<&DspConfig>` Conversions)**:
    - Config conversions & derived helpers: `ImpulseConfig::from(&DspConfig::default())` (`window_samples`, `pre_onset_samples`, `min_gap_samples`) and `SpectrogramConfig::from(&DspConfig::default())` (`num_freq_bins`).
    - `resample_mono`: identity (22,050 -> 22,050 Hz), downsample 48,000 -> 22,050 Hz, downsample 44,100 -> 22,050 Hz.
    - `decode_audio_to_mono`: deterministic synthetic stereo 48 kHz 16-bit PCM WAV written inside the OS temp directory (always runs even without local `data/` audio), PLUS optional local files `data/sound_iphone/durian_001_unripe_iphone.m4a` and `data/sound_android/durian_001_unripe_android.wav` evaluated **independently per file**.
    - `normalize_peak`: synthetic tap waveform + all-zero silent waveform.
    - `detect_onset_centers` & `extract_tap_impulses`: synthetic 10-second 5-tap impulse train (non-empty assertion), all-zero silent waveform (empty output assertion), AND shorter-than-window non-empty signal (`vec![0.5; 100]` -> `[0]` / 1 zero-padded normalized tap) (plus available real recordings).
    - `compute_power_spectrogram`, `hz_to_mel`, `mel_to_hz`, `build_mel_filterbank`, `compute_log_mel_spectrogram`: deterministic decaying resonant tap waveform, all-zero silent waveform, empty audio slice `&[]` (`(513, 128)` finite zeros), and non-positive dynamic-range ceilings (`top_db = -80.0` and `top_db = 0.0` verifying verbatim baseline formula equivalence).
    - `extract_physics_features_from_power_spec`, `extract_physics_features`, `extract_tap_features`: synthetic decaying resonant tap waveform, all-zero silent waveform (`[0.0; 4]`), AND zero-frame power spectrogram `Array2::zeros((513, 0))` (plus first extracted tap of available real recordings).
    - `compute_delta`, `build_3ch_spectrogram`, `normalize_3ch_spectrogram`: synthetic Log-Mel spectrogram, degenerate time-axis inputs (`Array2::zeros((8, 0))`, `Array2::from_elem((8, 1), 0.5)`, and `width == 0`), and non-identity `ChannelNormStats` near `STD_FLOOR`.
- **Mandatory Numerical & Structural Assertions (Every Failure Mode Emits 4-Field `FAIL [GATE-PARITY]`)**:
    1. **Shape/Dimension/Length Equality**: exact shape/length match against baseline (`delta=actual vs expected`).
    2. **Non-Vacuous Empty-Output Assertions**: active synthetic signals produce non-empty onset/impulse vectors and non-zero energy; silent signals produce empty onset/impulse vectors and `[0.0; 4]` physics features.
    3. **Finiteness Check**: `val.is_finite()` (`0` `NaN`/`Inf`) on EVERY output element for all positive dynamic-range ceiling (`top_db > 0.0`) stages before delta computation; for explicit non-positive `top_db <= 0.0` cases, verify verbatim baseline equivalence (exact finite match `<= 1e-6` or matching `is_nan()` / `is_infinite()` predicate parity).
    4. **Elementwise Parity**: floating-point stages `max_abs_diff <= 1e-6` against pre-refactoring baseline; onset centers (`Vec<usize>`) exact index-for-index equality (`==`).
- **Optional Real Audio Independent Per-File Evaluation & Drift Guard**:
    - Each optional file (`.m4a` and `.wav`) is evaluated independently: if only one exists in both baseline and post-refactoring runs, that file is verified and only the absent file is skipped gracefully.
    - `--mode export` records `present: bool` and `sha256` (computed via locked `sha2 0.11.3`) per file in `real_audio_manifest.json`.
    - `--mode verify-and-export` recomputes presence and SHA-256 per file and **fails closed** (`FAIL [GATE-PARITY] <audio_path> | delta=presence or sha256 drift | remediation=...`) if either file's presence or SHA-256 digest changed between `pre` and `post`.
- **3-Class True Bidirectional `ChannelNormStats` Serialization Compatibility & Staged Isolation**:
    - Covers **3 representative state classes**:
        1. `identity`: `ChannelNormStats::identity()` (`mean: [0.0; 3], std: [1.0; 3]`).
        2. `trained_near_floor`: trained non-identity values with a channel near `STD_FLOOR` (e.g., `mean: [0.4125, -0.003125, 0.00048828125]`, `std: [0.2375, 1.0001e-6, 0.04125]`).
        3. `invalid_validation_equivalence` (cleanly separated because JSON cannot represent `f32::NAN` or `f32::INFINITY`, which `serde_json` serializes as `null`):
            - **JSON-round-tripped invalid fixtures** (stored in `channel_norm_stats_classes.json` and reloaded bidirectionally in both `pre -> post` and `post -> pre`): (a) `std < STD_FLOOR` valid JSON that deserializes `Ok` at Stage 1 and fails `validate()` at Stage 2 with verbatim error-string equality; and (b) malformed JSON missing `std` that fails `serde_json::from_str` identically at Stage 1.
            - **In-memory Rust invalid struct fixtures** (`NaN` mean, `Inf` std): constructed directly in Rust in both `pre` and `post` runs (without JSON float round-tripping) to assert identical `validate().is_err()` rejection and verbatim error-string equality recorded in `channel_norm_stats_classes.json`.
    - **LF-Normalized Byte Equality**: normalize line endings (`\r\n` -> `\n`) when comparing `serde_json::to_string_pretty` bytes produced by the locked deterministic `serde_json 1.0.157` (`ryu`) serializer (`Cargo.lock` unchanged).
    - **Forward (`pre -> post`, `--mode verify-and-export`)** & **Reverse (`post -> pre`, `--mode verify-reverse` inside temporary detached `git worktree` at `BASELINE_COMMIT`)** emit **4-stage diagnostic isolation** on any failure:
        - `Stage 1 (deserialization/field-order/serde drift)`: `serde_json::from_str` failure or top-level JSON key order != `["mean", "std"]`.
        - `Stage 2 (validation divergence)`: `validate()` pass/fail mismatch or verbatim error message mismatch.
        - `Stage 3 (field-value mismatch)`: `deserialized != expected_struct`.
        - `Stage 4 (byte-formatting mismatch)`: LF-normalized `to_string_pretty` bytes differ despite equal struct values.
    - **Guaranteed Recovery/Cleanup**: detached `git worktree` removal (`git worktree remove --force` + `git worktree prune`) and relocating `examples/durian_007_dsp_parity_driver.rs` out of the repository into `$TEMP_ROOT/durian_007_dsp_parity_driver.rs` execute inside `try ... finally` so no orphaned worktree or temporary repo files remain on failure or interrupt while preserving a recoverable backup under `$TEMP_ROOT` for retry until final Step 3.6 cleanup.

### 4.2 Normalized Unit-Test Equivalence & Baseline Test-Count Parity (`GATE-TESTS`, `GATE-TEST-EQUIV`, `FR-008`, `SC-002`)

- **Execution Order**: Runs strictly **AFTER** deleting `examples/durian_007_dsp_parity_driver.rs` and pruning the temporary baseline worktree.
- **`GATE-TESTS`**: Runs `cargo test --all`, asserting `0` failures, exact `passed == baseline.passed` (unit, CLI, integration, and all 22 DSP rustdoc doctests), and exact `ignored == baseline.ignored` (confirming early-return skips in optional real-audio tests report as `passed` rather than `ignored`).
- **`GATE-TEST-EQUIV`**: Extracts all 68 `#[test]` function bodies from `BASELINE_COMMIT:src/dsp.rs` and compares them against the 68 relocated `#[test]` functions across `src/dsp/{audio_io,onset,spectrogram,physics,dynamic}.rs` after stripping ONLY non-functional decorative comment separators (`// ===` / `// ---`) and normalizing permissible internal sibling-reference prefixes — failing closed (`FAIL [GATE-TEST-EQUIV]`) on any missing/extra test or any diff in test logic, inputs, or assertions.

### 4.3 Warm Incremental Build-Time Non-Regression (`GATE-BUILD-TIME`, `FR-006`, `SC-001`)

- **Mandatory Comparability Preconditions**: Identical `rustc --version`, identical `cargo --version`, identical profile flags (`--all-targets` / `--release`), same idle AC-powered host, and zero unrelated code or `Cargo.toml`/`Cargo.lock` changes between baseline and post-refactoring capture (enforced automatically via saved toolchain versions in `baseline_build.json`).
- **Protocol**: Independent cache warmup for both `cargo check --all-targets` and `cargo build --release`, then median of 3 warm runs via portable `time.perf_counter()` following an identical minimal functional edit inside `extract_physics_features_from_power_spec` (`src/dsp.rs` pre-refactor -> Layer 1 leaf `src/dsp/physics.rs` post-refactor, with zero internal DSP dependents), reverted inside `try ... finally` (handling `KeyboardInterrupt`) after every run.
- **Jitter & Retry Rule (Fail-Closed)**: If single-run spread `(max - min) / median > 10.0%`, allow at most **1** clean idle-host re-run. If the retry spread STILL exceeds `10.0%`, **fail closed** with `FAIL [GATE-BUILD-TIME]` (never silently accept high jitter).
- **Threshold**: Fails closed if `post_median > baseline_median * 1.05` on either `cargo check --all-targets` or `cargo build --release`.

### 4.4 Benchmark Compatibility & DSP Group Non-Regression (`GATE-BENCH`, `FR-009`, `SC-008`)

- **Mandatory Comparability Preconditions**: Identical `rustc`/`cargo` version, identical release/bench profile flags, same idle AC-powered host, and zero unrelated code or dependency changes.
- **Execution & Artifact Integrity (Fail-Closed)**:
    - Record `run_start_epoch` before running `cargo bench --bench training_benchmarks -- --baseline durian007_pre`.
    - All 4 unmodified workspace benchmark suites MUST exit with code `0`; any non-zero exit fails closed immediately with 4-field `FAIL [GATE-BENCH]`.
    - For both DSP benchmarks (`dsp_pipeline/dsp_extract_tap_features` and `dsp_pipeline/dsp_extract_tap_impulses`), validate that `change/estimates.json` and `new/estimates.json` exist, have `mtime >= run_start_epoch` (not stale), parse as valid JSON, and contain finite numeric `median.point_estimate` values — failing closed with 4-field `FAIL [GATE-BENCH]` on any missing, stale, or malformed artifact.
- **Quantitative Gating & Precedence**:
    - `change/estimates.json`: `median.point_estimate <= 0.05` (`<= +5.0%` relative latency delta).
    - `dsp_extract_tap_features/new/estimates.json`: `median.point_estimate < 4_000_000.0` ns (strict `< 4.0 ms` single-tap latency).
    - Trigger at most **1** clean idle AC-powered confirmation run **ONLY** when either quantitative threshold (`median delta > +5.0%` OR `dsp_extract_tap_features median >= 4.0 ms`) is exceeded, ignoring sub-5% Criterion `p < 0.05` statistical-significance noise flags.

### 4.5 Pre-Merge Workspace Hygiene Guard (`GATE-HYGIENE-PREMERGE`, `FR-005`, `SC-003`)

- Fails closed with 4-field `FAIL [GATE-HYGIENE-PREMERGE]` if:
    1. Any tracked or untracked `examples/durian_007_dsp_parity_driver.rs` exists in the working tree, or `git ls-files --others --exclude-standard` reports any untracked file under `examples/` or matching `*parity*`.
    2. Any tracked non-`specs/` file contains temporary-path references (`durian_007_pre`, `durian_007_post`, `durian_007_baseline`, `durian_007_dsp_parity_driver`, `durian_007_validation`).
    3. Any file in the unmodified external files list (§1.4) has a non-empty `git diff <baseline_commit> --stat -- ...` (covering working tree, staged index, and feature-branch commits against `BASELINE_COMMIT`).
