//! Acoustic Digital Signal Processing, Impulse Onset Detection & Feature Extraction
//!
//! This module provides pure-Rust DSP primitives for DurianSonic:
//! - Multi-format audio decoding (`symphonia`) and 22,050 Hz anti-aliased mono resampling (`rubato`)
//! - Short-time RMS envelope onset detection, peak normalization, and 0.8s tap window extraction
//! - Single-pass RealFFT power spectrogram, Slaney Mel filterbank, and Log-Mel compression
//! - Acoustic physics resonance feature extraction and dual-branch tap feature packaging
//! - 3-channel dynamic acoustic spectrograms (Log-Mel, Delta, Delta-Delta) and Z-score normalization
//!
//! ## Submodule Responsibility Catalog
//!
//! Each pipeline stage resides in a strictly private, single-responsibility submodule under
//! `src/dsp/` bounded at `<= 500` physical production lines outside co-located unit tests:
//!
//! - `audio_io.rs` (Layer 0): Multi-format audio decoding (`decode_audio_to_mono`) and FFT
//!   anti-aliased mono resampling (`resample_mono`).
//! - `onset.rs` (Layer 0): Impulse window configuration (`ImpulseConfig`), peak amplitude
//!   normalization (`normalize_peak`), short-time RMS onset detection (`detect_onset_centers`),
//!   and normalized tap window slicing (`extract_tap_impulses`).
//! - `spectrogram.rs` (Layer 0): Spectrogram configuration (`SpectrogramConfig`), Hann-windowed
//!   RealFFT power spectrogram (`compute_power_spectrogram`), Mel frequency scale conversions
//!   (`hz_to_mel`, `mel_to_hz`), Slaney area-normalized Mel filterbank construction
//!   (`build_mel_filterbank`), consolidated internal Log-Mel compression
//!   (`project_power_to_log_mel`), and standalone Log-Mel computation
//!   (`compute_log_mel_spectrogram`).
//! - `physics.rs` (Layer 1): Dual-branch feature container (`TapFeatures`), acoustic physics
//!   feature extraction (`extract_physics_features_from_power_spec`, `extract_physics_features`),
//!   and single-pass dual-branch tap feature extraction (`extract_tap_features`).
//! - `dynamic.rs` (Layer 0): Symmetric temporal derivative regression (`compute_delta`),
//!   3-channel dynamic spectrogram construction (`build_3ch_spectrogram`), channel-first Z-score
//!   normalization (`normalize_3ch_spectrogram`), and serializable normalization statistics
//!   (`ChannelNormStats`).
//!
//! ## Public Facade Boundary
//!
//! `src/dsp/mod.rs` is the sole public entry point (`durian_sonic::dsp::*`) for the DSP
//! subsystem:
//!
//! - All 5 domain submodules are declared strictly private (`mod <name>;`, zero `pub mod` or
//!   `pub(...) mod`), preventing callers from coupling to internal file layout.
//! - The public interface is frozen at the exact 20 baseline symbols (4 structs + 16 functions)
//!   via explicit named `pub use` re-exports (zero glob `pub use ...::*;` re-exports).
//! - Cross-submodule internal helpers (such as `spectrogram::project_power_to_log_mel`) use
//!   `pub(super)` exclusively. `pub(self)`, `pub(crate)`, `pub(in ...)`, non-baseline bare `pub`
//!   top-level items, and `pub` members on private internal structs are prohibited.
//!
//! ## Acyclic Dependency Hierarchy
//!
//! Production imports inside `src/dsp/` form a strict 3-layer directed acyclic graph
//! (`Layers 0..=2`, enforcing `layer(src) > layer(dst)` with explicit allowed production edges):
//!
//! - Layer 0 (`audio_io.rs`, `onset.rs`, `spectrogram.rs`, `dynamic.rs`): Standalone base
//!   stages completely isolated from one another (`0` intra-DSP production dependencies).
//! - Layer 1 (`physics.rs`): Composed dual-branch extraction permitted in production code to
//!   depend exclusively on `spectrogram.rs` (`compute_power_spectrogram`,
//!   `project_power_to_log_mel`, `SpectrogramConfig`).
//! - Layer 2 (`mod.rs`): Unified public facade declaring all 5 private submodules and
//!   re-exporting the exact 20 public symbols.
//!
//! Co-located `#[cfg(test)]` suites may invoke sibling stages to preserve real-audio
//! integration-style unit tests verbatim and are audited independently for zero cycles.
//!
//! ## Placement Guidelines
//!
//! - Add new standalone audio codecs, decoders, or resamplers to `audio_io.rs` (Layer 0).
//! - Add new time-domain envelope segmentation or impulse windowing logic to `onset.rs` (Layer 0).
//! - Add new spectral transforms, filterbanks, or shared `pub(super)` spectral projection
//!   helpers to `spectrogram.rs` (Layer 0).
//! - Add new acoustic physics heuristics or composed multi-branch feature extractors that reuse
//!   an STFT power spectrogram to `physics.rs` (Layer 1).
//! - Add new temporal derivative or tensor channel normalization transforms to `dynamic.rs`
//!   (Layer 0).
//! - Keep every file at or below 500 physical production lines, keep internal helpers scoped to
//!   `pub(super)`, and verify all architectural gates with `python3 scripts/verify_dsp_modules.py`.

mod audio_io;
mod dynamic;
mod onset;
mod physics;
mod spectrogram;

pub use audio_io::{decode_audio_to_mono, resample_mono};
pub use dynamic::{
    build_3ch_spectrogram, compute_delta, normalize_3ch_spectrogram, ChannelNormStats,
};
pub use onset::{detect_onset_centers, extract_tap_impulses, normalize_peak, ImpulseConfig};
pub use physics::{
    extract_physics_features, extract_physics_features_from_power_spec, extract_tap_features,
    TapFeatures,
};
pub use spectrogram::{
    build_mel_filterbank, compute_log_mel_spectrogram, compute_power_spectrogram, hz_to_mel,
    mel_to_hz, SpectrogramConfig,
};
