//! Physically Valid Acoustic Data Augmentation
//!
//! This module implements train-only physically valid acoustic augmentations:
//! - Waveform CPU references: onset jitter (±40ms) and background noise (SNR 15-35 dB)
//! - Spectrogram CPU references: spectral tilt, cross-device noise-floor simulation
//!   (SoftGate / AmbientFloor), and SpecAugment (frequency & time masking)
//! - On-device batched tensor primitives (`SpecAugmentParams`, `BatchAugmentPlan`,
//!   `build_spectral_tilt_ramp`, `apply_spectral_tilt_batch`, `apply_noise_floor_batch`,
//!   `apply_spec_augment_batch`, `apply_batch_spectrogram_augment`) executing without
//!   autodiff tracking on both CPU (`Flex`) and GPU (`Wgpu`) backends
//!
//! Pitch Shifting and Time Stretching are strictly prohibited as they distort
//! cavity resonance frequency and temporal decay slope, corrupting ripeness labels.

use burn::tensor::{Device, Tensor};
use ndarray::Array2;

use crate::dsp::{normalize_peak, ImpulseConfig};

/// Apply temporal onset jitter to a tap window.
///
/// Samples a random jitter offset delta in [-max_jitter_samples, +max_jitter_samples],
/// shifts the window extraction center by delta, and re-normalizes to peak amplitude 1.0.
/// Preserves exact window length (17,640 samples) and [-1.0, 1.0] bounds.
///
/// # Arguments
///
/// * `full_samples` - Full recording waveform containing the tap
/// * `center_sample` - Original onset center sample index
/// * `max_jitter_samples` - Maximum jitter in samples (880 samples ≈ ±40ms at 22,050 Hz)
/// * `cfg` - Impulse configuration for window parameters
///
/// # Returns
///
/// Jittered and peak-normalized tap window of exact length window_samples()
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::apply_onset_jitter;
/// use durian_sonic::dsp::ImpulseConfig;
///
/// let cfg = ImpulseConfig::default();
/// let full_signal = vec![0.0; 50_000];
/// let jittered = apply_onset_jitter(&full_signal, 10_000, 880, &cfg);
/// assert_eq!(jittered.len(), 17_640);
/// ```
pub fn apply_onset_jitter(
    full_samples: &[f32],
    center_sample: usize,
    max_jitter_samples: usize,
    cfg: &ImpulseConfig,
) -> Vec<f32> {
    use rand::{rng, RngExt};

    let win_len = cfg.window_samples();
    let pre_len = cfg.pre_onset_samples();

    if win_len == 0 {
        return Vec::new();
    }

    let delta: i64 = if max_jitter_samples > 0 {
        let max_jitter = max_jitter_samples.min((i64::MAX / 2) as usize) as i64;
        rng().random_range(-max_jitter..=max_jitter)
    } else {
        0
    };

    let jittered_center = if delta >= 0 {
        center_sample.saturating_add(delta as usize)
    } else {
        center_sample.saturating_sub(delta.unsigned_abs() as usize)
    };
    let raw_start = jittered_center.saturating_sub(pre_len);

    if full_samples.len() < win_len {
        let copy_start = raw_start.min(full_samples.len());
        let available = full_samples.len() - copy_start;
        let mut padded = vec![0.0; win_len];
        padded[..available].copy_from_slice(&full_samples[copy_start..]);
        normalize_peak(&padded)
    } else {
        let start = raw_start.min(full_samples.len() - win_len);
        normalize_peak(&full_samples[start..start + win_len])
    }
}

/// Add Gaussian white noise at a random SNR.
///
/// Generates Box-Muller Gaussian white noise N(0, sigma_noise^2) and adds it to the
/// input window, then re-normalizes to peak amplitude 1.0. SNR is uniformly sampled
/// from [min_snr_db, max_snr_db]. Preserves exact window length and [-1.0, 1.0] bounds.
///
/// # Arguments
///
/// * `window` - Input tap window (typically 17,640 samples)
/// * `min_snr_db` - Minimum SNR in dB (default 15.0)
/// * `max_snr_db` - Maximum SNR in dB (default 35.0)
///
/// # Returns
///
/// Noisy window with added Gaussian white noise, peak-normalized to [-1.0, 1.0]
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::add_background_noise;
///
/// let window = vec![0.5; 17_640];
/// let noisy = add_background_noise(&window, 15.0, 35.0);
/// assert_eq!(noisy.len(), 17_640);
/// assert!(noisy.iter().all(|&x| x.is_finite() && x >= -1.0 && x <= 1.0));
/// ```
pub fn add_background_noise(window: &[f32], min_snr_db: f32, max_snr_db: f32) -> Vec<f32> {
    use rand::{rng, RngExt};

    if window.is_empty() {
        return Vec::new();
    }

    if !min_snr_db.is_finite() || !max_snr_db.is_finite() {
        tracing::warn!(
            "Non-finite SNR bounds ({}, {}) passed to add_background_noise; skipping noise injection",
            min_snr_db,
            max_snr_db
        );
        return normalize_peak(window);
    }

    let mut rng = rng();
    let (lo, hi) = (min_snr_db.min(max_snr_db), min_snr_db.max(max_snr_db));
    let snr_db = if (hi - lo).abs() < 1e-6 {
        lo
    } else {
        rng.random_range(lo..=hi)
    };

    let p_sig: f32 = window.iter().map(|&x| x * x).sum::<f32>() / window.len() as f32;

    if !p_sig.is_finite() || p_sig <= 1e-12 {
        if !p_sig.is_finite() {
            tracing::warn!(
                "Non-finite signal power encountered in add_background_noise; skipping noise injection"
            );
        }
        return normalize_peak(window);
    }

    let sigma_noise = (p_sig * 10.0_f32.powf(-snr_db / 10.0)).sqrt();

    let mut noisy = Vec::with_capacity(window.len());
    for &sample in window {
        let u1: f32 = rng.random_range(1e-7..1.0);
        let u2: f32 = rng.random_range(0.0..(2.0 * std::f32::consts::PI));
        let z = (-2.0 * u1.ln()).sqrt() * u2.cos();
        noisy.push(sample + sigma_noise * z);
    }

    normalize_peak(&noisy)
}

/// Apply linear spectral tilt across Mel frequency bands using a caller-provided RNG.
pub fn apply_spectral_tilt_with_rng<R: rand::Rng + ?Sized>(
    mel_spec: &mut Array2<f32>,
    max_tilt_db: f32,
    top_db: f32,
    rng: &mut R,
) {
    use rand::RngExt;

    let (n_mels, _n_frames) = mel_spec.dim();

    if max_tilt_db == 0.0 || !max_tilt_db.is_finite() || top_db <= 0.0 || n_mels <= 1 {
        for val in mel_spec.iter_mut() {
            *val = val.clamp(0.0, 1.0);
        }
        return;
    }

    let bound = max_tilt_db.abs();
    let tilt_db = rng.random_range(-bound..=bound);

    for m in 0..n_mels {
        let delta = (tilt_db / top_db) * (2.0 * m as f32 / (n_mels - 1) as f32 - 1.0);
        for t in 0..mel_spec.ncols() {
            mel_spec[[m, t]] = (mel_spec[[m, t]] + delta).clamp(0.0, 1.0);
        }
    }
}

/// Apply linear spectral tilt across Mel frequency bands.
///
/// Samples a random tilt_db in [-max_tilt_db, +max_tilt_db] and adds a linear
/// dB offset across Mel rows: Delta_m = (tilt_db / top_db) * (2m / (M-1) - 1).
/// All values are clamped to [0.0, 1.0] after modification. Operates in-place.
///
/// # Arguments
///
/// * `mel_spec` - Log-Mel spectrogram (128, 128) with values in [0.0, 1.0]
/// * `max_tilt_db` - Maximum tilt magnitude in dB (default 3.0)
/// * `top_db` - Dynamic range in dB (default 80.0)
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::apply_spectral_tilt;
/// use ndarray::Array2;
///
/// let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
/// apply_spectral_tilt(&mut mel_spec, 3.0, 80.0);
/// assert!(mel_spec.iter().all(|&x| x >= 0.0 && x <= 1.0));
/// ```
pub fn apply_spectral_tilt(mel_spec: &mut Array2<f32>, max_tilt_db: f32, top_db: f32) {
    let mut rng = rand::rng();
    apply_spectral_tilt_with_rng(mel_spec, max_tilt_db, top_db, &mut rng);
}

/// Apply physically valid cross-device noise-floor augmentation on a normalized Log-Mel spectrogram
/// using a caller-provided RNG.
///
/// Simulates recording-device and environment variations without shifting resonance frequencies
/// or stretching temporal decay:
/// - **Soft noise-gating (50%)**: smoothly attenuates quiet background bins below a sampled
///   threshold (`0.12..0.32`) to simulate noise-gated microphones (e.g., screen-recording or AGC paths)
///   while leaving high-energy tap resonance peaks untouched.
/// - **Ambient floor elevation (50%)**: adds stationary broadband power in the log-power domain
///   at a sampled floor level (`0.05..0.24`), simulating noisier orchard environments.
///
/// All values remain strictly within `[0.0, 1.0]`. Operates in-place.
pub fn apply_noise_floor_augment_with_rng<R: rand::Rng + ?Sized>(
    mel_spec: &mut Array2<f32>,
    top_db: f32,
    rng: &mut R,
) {
    use rand::RngExt;

    if mel_spec.is_empty() || !top_db.is_finite() || top_db <= 0.0 {
        return;
    }

    if rng.random_range(0..2) == 0 {
        // Soft-knee noise gate: depresses quiet background bins while preserving peaks >= gate
        let gate: f32 = rng.random_range(0.12..=0.32);
        let atten: f32 = rng.random_range(0.15..=0.55);
        for val in mel_spec.iter_mut() {
            let v = val.clamp(0.0, 1.0);
            if v < gate {
                let ratio = v / gate;
                *val = (v * (atten + (1.0 - atten) * ratio)).clamp(0.0, 1.0);
            } else {
                *val = v;
            }
        }
    } else {
        // Power-domain ambient floor addition: 10^(v * top_db / 10) + 10^(floor * top_db / 10)
        let floor: f32 = rng.random_range(0.05..=0.24);
        let scale = top_db / 10.0; // 8.0 for top_db = 80.0
        for val in mel_spec.iter_mut() {
            let v = val.clamp(0.0, 1.0);
            let hi = v.max(floor);
            let diff = (v - floor).abs();
            let lifted = hi + (1.0 + 10.0_f32.powf(-scale * diff)).log10() / scale;
            *val = lifted.clamp(0.0, 1.0);
        }
    }
}

/// Apply physically valid cross-device noise-floor augmentation using thread-local RNG.
pub fn apply_noise_floor_augment(mel_spec: &mut Array2<f32>, top_db: f32) {
    let mut rng = rand::rng();
    apply_noise_floor_augment_with_rng(mel_spec, top_db, &mut rng);
}

/// Apply SpecAugment frequency and time masking using a caller-provided RNG.
pub fn apply_spec_augment_with_rng<R: rand::Rng + ?Sized>(
    mel_spec: &mut Array2<f32>,
    max_freq_mask: usize,
    max_time_mask: usize,
    noise_floor_val: f32,
    rng: &mut R,
) {
    use rand::RngExt;

    let (n_mels, n_frames) = mel_spec.dim();

    if n_mels < 4 || n_frames < 4 {
        return;
    }

    let f_bound = max_freq_mask.min(n_mels / 4);
    if f_bound > 0 {
        let f_mask = rng.random_range(0..=f_bound);
        if f_mask > 0 && f_mask < n_mels {
            let f0 = rng.random_range(0..=(n_mels - f_mask));
            for f in f0..(f0 + f_mask) {
                for t in 0..n_frames {
                    mel_spec[[f, t]] = noise_floor_val;
                }
            }
        }
    }

    let t_bound = max_time_mask.min(n_frames / 4);
    if t_bound > 0 {
        let t_mask = rng.random_range(0..=t_bound);
        if t_mask > 0 && t_mask < n_frames {
            let t0 = rng.random_range(0..=(n_frames - t_mask));
            for f in 0..n_mels {
                for t in t0..(t0 + t_mask) {
                    mel_spec[[f, t]] = noise_floor_val;
                }
            }
        }
    }
}

/// Apply SpecAugment frequency and time masking.
///
/// Masks a random contiguous frequency band (up to max_freq_mask or n_mels/4)
/// and a random contiguous time band (up to max_time_mask or n_frames/4) by
/// setting masked elements to noise_floor_val (0.0 = -80 dB floor). Operates in-place.
///
/// # Arguments
///
/// * `mel_spec` - Log-Mel spectrogram (128, 128) with values in [0.0, 1.0]
/// * `max_freq_mask` - Maximum frequency mask width (default 12)
/// * `max_time_mask` - Maximum time mask width (default 16)
/// * `noise_floor_val` - Replacement value for masked regions (default 0.0)
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::apply_spec_augment;
/// use ndarray::Array2;
///
/// let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
/// apply_spec_augment(&mut mel_spec, 12, 16, 0.0);
/// assert!(mel_spec.iter().all(|&x| x >= 0.0 && x <= 1.0));
/// ```
pub fn apply_spec_augment(
    mel_spec: &mut Array2<f32>,
    max_freq_mask: usize,
    max_time_mask: usize,
    noise_floor_val: f32,
) {
    let mut rng = rand::rng();
    apply_spec_augment_with_rng(
        mel_spec,
        max_freq_mask,
        max_time_mask,
        noise_floor_val,
        &mut rng,
    );
}

// On-device batched spectrogram augmentation primitives

#[inline]
fn finite_clamp(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default
    }
}

/// Sanitize an interval `[lo, hi]` against NaN, infinities, inversion, and range bounds.
fn sanitize_interval(
    lo: f32,
    hi: f32,
    default_lo: f32,
    default_hi: f32,
    min_bound: f32,
    max_bound: f32,
) -> (f32, f32) {
    let a = if lo.is_nan() {
        default_lo
    } else {
        lo.clamp(min_bound, max_bound)
    };
    let b = if hi.is_nan() {
        default_hi
    } else {
        hi.clamp(min_bound, max_bound)
    };
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn sample_mask_range<R: rand::Rng + ?Sized>(
    dim_len: usize,
    max_mask: usize,
    rng: &mut R,
) -> (usize, usize) {
    use rand::RngExt;

    let bound = max_mask.min(dim_len / 4);
    let width = if bound > 0 {
        rng.random_range(0..=bound)
    } else {
        0
    };
    let start = if width > 0 && width < dim_len {
        rng.random_range(0..=(dim_len - width))
    } else {
        0
    };
    (start, width)
}

fn run_sanitized_no_grad(
    mel_batch: Tensor<4>,
    f: impl FnOnce(Tensor<4>) -> Tensor<4>,
) -> Tensor<4> {
    let (raw, target_device) = strip_autodiff_context(mel_batch);
    let sanitized = sanitize_unit_spectrogram(raw);
    restore_autodiff_context(f(sanitized), &target_device)
}

/// Sanitize unit spectrogram inputs by mapping NaN/Inf to 0.0 before clamping to `[0.0, 1.0]`.
///
/// Ensures CPU (`flex`) and GPU (`wgpu`) backends produce finite outputs without relying on
/// driver-specific `clamp` behavior for non-finite inputs.
pub(crate) fn sanitize_unit_spectrogram(mel: Tensor<4>) -> Tensor<4> {
    let is_non_finite = mel.clone().is_nan().bool_or(mel.clone().is_inf());
    mel.mask_fill(is_non_finite, 0.0).clamp(0.0, 1.0)
}

/// Strip any autodiff wrapper from a 4D tensor, returning `(raw_tensor, original_device)`.
pub(crate) fn strip_autodiff_context(mel: Tensor<4>) -> (Tensor<4>, Device) {
    let target_device = mel.device();
    let raw = if target_device.is_autodiff() {
        mel.inner()
    } else {
        mel
    };
    (raw, target_device)
}

/// Restore `target_device`'s autodiff and gradient-checkpointing context onto a non-autodiff
/// tensor without attaching gradient tracking (`!is_tracked() && !is_require_grad()`).
pub(crate) fn restore_autodiff_context(tensor: Tensor<4>, target_device: &Device) -> Tensor<4> {
    if target_device.is_autodiff() {
        let wrapped = tensor.autodiff();
        if let Some(strategy) = target_device.gradient_checkpointing_strategy() {
            wrapped.with_gradient_checkpointing_strategy(strategy)
        } else {
            wrapped
        }
    } else {
        tensor
    }
}

/// Process-wide WGPU test device singleton so parallel unit tests never collide on
/// `Device::wgpu_options().init()`'s single-initialization service registration.
#[cfg(test)]
pub(crate) fn shared_test_wgpu_device() -> Option<Device> {
    use std::sync::OnceLock;
    static GPU_DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    GPU_DEVICE
        .get_or_init(|| match Device::wgpu_options().init() {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("WGPU GPU adapter unavailable in test environment: {:?}", e);
                None
            }
        })
        .clone()
}

/// Physical acoustic augmentation hyperparameters.
///
/// Represents validated cross-device defaults; safe silent degradation for degenerate
/// values (inverted min/max, probabilities > 100, non-finite scalars) is enforced by
/// `BatchAugmentPlan::sample`.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::SpecAugmentParams;
///
/// let params = SpecAugmentParams::training_defaults(80.0);
/// assert_eq!(params.tilt_prob_pct, 50);
/// assert_eq!(params.max_tilt_db, 3.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecAugmentParams {
    /// Per-sample spectral tilt activation probability in `0..=100` (capped at `100`).
    pub tilt_prob_pct: u8,
    /// Maximum absolute linear spectral tilt magnitude in dB (`<= 0` uses `.abs()`, `0`/non-finite disables).
    pub max_tilt_db: f32,
    /// Per-sample noise-floor activation probability in `0..=100` (50/50 SoftGate vs AmbientFloor).
    pub noise_floor_prob_pct: u8,
    /// Lower bound of SoftGate knee threshold in `(0.0, 1.0]`.
    pub soft_gate_min: f32,
    /// Upper bound of SoftGate knee threshold in `(0.0, 1.0]`.
    pub soft_gate_max: f32,
    /// Lower bound of SoftGate quiet-region attenuation factor in `[0.0, 1.0]`.
    pub soft_gate_atten_min: f32,
    /// Upper bound of SoftGate quiet-region attenuation factor in `[0.0, 1.0]`.
    pub soft_gate_atten_max: f32,
    /// Lower bound of AmbientFloor power-domain lift level in `[0.0, 1.0]`.
    pub ambient_floor_min: f32,
    /// Upper bound of AmbientFloor power-domain lift level in `[0.0, 1.0]`.
    pub ambient_floor_max: f32,
    /// Per-sample SpecAugment activation probability in `0..=100` (single draw gates freq and time masks).
    pub spec_mask_prob_pct: u8,
    /// Maximum frequency mask width in Mel bins (capped to `n_mels / 4`).
    pub max_freq_mask: usize,
    /// Maximum time mask width in spectrogram frames (capped to `n_frames / 4`).
    pub max_time_mask: usize,
    /// Fill value for masked SpecAugment bins in `[0.0, 1.0]` (`0.0 = -top_db` floor).
    pub noise_floor_val: f32,
    /// Acoustic dynamic range in dB (`<= 0.0` or non-finite disables tilt and noise-floor).
    pub top_db: f32,
}

impl SpecAugmentParams {
    /// Validated physical training defaults.
    ///
    /// - Spectral tilt: +/-3.0 dB at 50% probability
    /// - Noise-floor: 40% probability (50/50 split between SoftGate and AmbientFloor)
    ///   - SoftGate: threshold [0.12, 0.32], attenuation [0.15, 0.55]
    ///   - AmbientFloor: level [0.05, 0.24]
    /// - SpecAugment: 30% probability, max freq mask 8, max time mask 10
    /// - Zero pitch shift or time stretch (physical invariant)
    ///
    /// # Examples
    ///
    /// ```
    /// use durian_sonic::augment::SpecAugmentParams;
    ///
    /// let params = SpecAugmentParams::training_defaults(80.0);
    /// assert_eq!(params.max_freq_mask, 8);
    /// assert_eq!(params.max_time_mask, 10);
    /// ```
    pub fn training_defaults(top_db: f32) -> Self {
        Self {
            tilt_prob_pct: 50,
            max_tilt_db: 3.0,
            noise_floor_prob_pct: 40,
            soft_gate_min: 0.12,
            soft_gate_max: 0.32,
            soft_gate_atten_min: 0.15,
            soft_gate_atten_max: 0.55,
            ambient_floor_min: 0.05,
            ambient_floor_max: 0.24,
            spec_mask_prob_pct: 30,
            max_freq_mask: 8,
            max_time_mask: 10,
            noise_floor_val: 0.0,
            top_db,
        }
    }
}

/// Deterministic per-batch augmentation parameter bundle.
///
/// Sampled on host from the epoch's seeded RNG, holding per-sample parameters
/// for all three augmentation stages. Combined with 1D SpecAugment keep-masks,
/// total host footprint stays <= 128 KB at B = 64.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{SpecAugmentParams, BatchAugmentPlan};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let params = SpecAugmentParams::training_defaults(80.0);
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);
/// assert_eq!(plan.batch_size, 64);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct BatchAugmentPlan {
    /// Expected batch size `B` (each per-sample vector has length `batch_size`).
    pub batch_size: usize,
    /// Expected Mel frequency bin count `F`.
    pub n_mels: usize,
    /// Expected spectrogram frame count `T`.
    pub n_frames: usize,
    /// Per-sample linear spectral tilt in dB (`0.0` when inactive).
    pub tilt_db: Vec<f32>,
    /// Execution gate: must be `true` for spectral tilt stage to run.
    pub any_tilt: bool,
    /// Per-sample SoftGate knee threshold in `(0.0, 1.0]` (`1.0` when inactive).
    pub soft_gate_threshold: Vec<f32>,
    /// Per-sample SoftGate attenuation factor in `[0.0, 1.0]` (`1.0` when inactive).
    pub soft_gate_atten: Vec<f32>,
    /// Execution gate: must be `true` for SoftGate stage to run.
    pub any_soft_gate: bool,
    /// Per-sample AmbientFloor level in `[0.0, 1.0]` (`0.0` when inactive).
    pub ambient_floor: Vec<f32>,
    /// Per-sample AmbientFloor binary indicator (`1.0` active, `0.0` inactive; mutually exclusive with SoftGate).
    pub ambient_active: Vec<f32>,
    /// Execution gate: must be `true` for AmbientFloor stage to run.
    pub any_ambient: bool,
    /// Per-sample frequency mask `(start_bin, width)` pairs (`width == 0` is no-op).
    pub freq_mask_ranges: Vec<(usize, usize)>,
    /// Per-sample time mask `(start_frame, width)` pairs (`width == 0` is no-op).
    pub time_mask_ranges: Vec<(usize, usize)>,
    /// Fill value in `[0.0, 1.0]` written into masked SpecAugment bins.
    pub noise_floor_val: f32,
    /// Execution gate: must be `true` for SpecAugment masking stage to run.
    pub any_spec_mask: bool,
}

impl BatchAugmentPlan {
    /// Sample a deterministic per-batch augmentation plan from the caller's seeded RNG.
    ///
    /// Applies safe silent degradation for degenerate parameters:
    /// - Swaps inverted min > max intervals and replaces NaN bounds with safe defaults
    /// - Caps probabilities > 100 to 100
    /// - Disables spectral tilt and noise-floor sampling when `top_db` is non-finite or `<= 0.0`
    /// - Uses `abs()` for negative `max_tilt_db`, disables tilt for zero/non-finite
    /// - Maps non-finite `noise_floor_val` to `0.0`, clamps to `[0.0, 1.0]`
    ///
    /// # Examples
    ///
    /// ```
    /// use durian_sonic::augment::{SpecAugmentParams, BatchAugmentPlan};
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    ///
    /// let params = SpecAugmentParams::training_defaults(80.0);
    /// let mut rng = ChaCha8Rng::seed_from_u64(42);
    /// let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
    ///
    /// let mut rng2 = ChaCha8Rng::seed_from_u64(42);
    /// let plan2 = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng2);
    /// assert_eq!(plan, plan2);
    /// ```
    pub fn sample<R: rand::Rng + ?Sized>(
        batch_size: usize,
        n_mels: usize,
        n_frames: usize,
        params: &SpecAugmentParams,
        rng: &mut R,
    ) -> Self {
        use rand::RngExt;

        let tilt_prob = params.tilt_prob_pct.min(100);
        let noise_floor_prob = params.noise_floor_prob_pct.min(100);
        let spec_mask_prob = params.spec_mask_prob_pct.min(100);

        let top_db_valid = params.top_db.is_finite() && params.top_db > 0.0;
        let max_tilt_abs = if params.max_tilt_db.is_finite() {
            params.max_tilt_db.abs()
        } else {
            0.0
        };
        let tilt_enabled = top_db_valid && max_tilt_abs > 0.0;

        let (soft_gate_min, soft_gate_max) = sanitize_interval(
            params.soft_gate_min,
            params.soft_gate_max,
            0.12,
            0.32,
            1e-6,
            1.0,
        );
        let (soft_gate_atten_min, soft_gate_atten_max) = sanitize_interval(
            params.soft_gate_atten_min,
            params.soft_gate_atten_max,
            0.15,
            0.55,
            0.0,
            1.0,
        );
        let (ambient_floor_min, ambient_floor_max) = sanitize_interval(
            params.ambient_floor_min,
            params.ambient_floor_max,
            0.05,
            0.24,
            0.0,
            1.0,
        );

        let mut tilt_db = Vec::with_capacity(batch_size);
        let mut soft_gate_threshold = Vec::with_capacity(batch_size);
        let mut soft_gate_atten = Vec::with_capacity(batch_size);
        let mut ambient_floor = Vec::with_capacity(batch_size);
        let mut ambient_active = Vec::with_capacity(batch_size);
        let mut freq_mask_ranges = Vec::with_capacity(batch_size);
        let mut time_mask_ranges = Vec::with_capacity(batch_size);

        let mut any_tilt = false;
        let mut any_soft_gate = false;
        let mut any_ambient = false;
        let mut any_spec_mask = false;

        for _ in 0..batch_size {
            let apply_tilt = tilt_enabled && rng.random_range(0..100) < tilt_prob;
            let tilt = if apply_tilt {
                let t = rng.random_range(-max_tilt_abs..=max_tilt_abs);
                any_tilt = any_tilt || t != 0.0;
                t
            } else {
                0.0
            };
            tilt_db.push(tilt);

            // Mutually exclusive 50/50 split between SoftGate and AmbientFloor
            let (sg_thr, sg_att, amb_fl, amb_act) =
                if top_db_valid && rng.random_range(0..100) < noise_floor_prob {
                    if rng.random_range(0..2) == 0 {
                        any_soft_gate = true;
                        (
                            rng.random_range(soft_gate_min..=soft_gate_max),
                            rng.random_range(soft_gate_atten_min..=soft_gate_atten_max),
                            0.0,
                            0.0,
                        )
                    } else {
                        any_ambient = true;
                        (
                            1.0,
                            1.0,
                            rng.random_range(ambient_floor_min..=ambient_floor_max),
                            1.0,
                        )
                    }
                } else {
                    (1.0, 1.0, 0.0, 0.0)
                };
            soft_gate_threshold.push(sg_thr);
            soft_gate_atten.push(sg_att);
            ambient_floor.push(amb_fl);
            ambient_active.push(amb_act);

            // Single Bernoulli draw gates both frequency and time masks together
            let apply_spec_mask = rng.random_range(0..100) < spec_mask_prob;
            if apply_spec_mask && n_mels >= 4 && n_frames >= 4 {
                let f_range = sample_mask_range(n_mels, params.max_freq_mask, rng);
                let t_range = sample_mask_range(n_frames, params.max_time_mask, rng);
                freq_mask_ranges.push(f_range);
                time_mask_ranges.push(t_range);
                any_spec_mask = any_spec_mask || f_range.1 > 0 || t_range.1 > 0;
            } else {
                freq_mask_ranges.push((0, 0));
                time_mask_ranges.push((0, 0));
            }
        }

        let noise_floor_val = finite_clamp(params.noise_floor_val, 0.0, 1.0, 0.0);

        Self {
            batch_size,
            n_mels,
            n_frames,
            tilt_db,
            any_tilt,
            soft_gate_threshold,
            soft_gate_atten,
            any_soft_gate,
            ambient_floor,
            ambient_active,
            any_ambient,
            freq_mask_ranges,
            time_mask_ranges,
            noise_floor_val,
            any_spec_mask,
        }
    }

    /// Construct a no-op plan with all transforms inactive.
    ///
    /// Useful for deterministic tests or explicit disabling of augmentation.
    ///
    /// # Examples
    ///
    /// ```
    /// use durian_sonic::augment::BatchAugmentPlan;
    ///
    /// let plan = BatchAugmentPlan::identity(64, 128, 128);
    /// assert!(!plan.any_tilt);
    /// assert!(!plan.any_soft_gate);
    /// assert!(!plan.any_ambient);
    /// assert!(!plan.any_spec_mask);
    /// ```
    pub fn identity(batch_size: usize, n_mels: usize, n_frames: usize) -> Self {
        Self {
            batch_size,
            n_mels,
            n_frames,
            tilt_db: vec![0.0; batch_size],
            any_tilt: false,
            soft_gate_threshold: vec![1.0; batch_size],
            soft_gate_atten: vec![1.0; batch_size],
            any_soft_gate: false,
            ambient_floor: vec![0.0; batch_size],
            ambient_active: vec![0.0; batch_size],
            any_ambient: false,
            freq_mask_ranges: vec![(0, 0); batch_size],
            time_mask_ranges: vec![(0, 0); batch_size],
            noise_floor_val: 0.0,
            any_spec_mask: false,
        }
    }
}

/// Build the linear Mel frequency ramp `[1, 1, n_mels, 1]` on device.
///
/// Computes `2.0 * m / (n_mels - 1) - 1.0` for each frequency bin m,
/// ranging from -1.0 (lowest frequency) to +1.0 (highest frequency).
/// Degrades to 0.0 when n_mels <= 1.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::build_spectral_tilt_ramp;
/// use burn::tensor::Device;
///
/// let device = Device::flex();
/// let ramp = build_spectral_tilt_ramp(128, &device);
/// assert_eq!(ramp.dims(), [1, 1, 128, 1]);
/// ```
pub fn build_spectral_tilt_ramp(n_mels: usize, device: &Device) -> Tensor<4> {
    if n_mels <= 1 {
        return Tensor::zeros([1, 1, n_mels, 1], device);
    }

    let freq_range = (n_mels - 1) as f32;
    let values: Vec<f32> = (0..n_mels)
        .map(|m| 2.0 * m as f32 / freq_range - 1.0)
        .collect();

    Tensor::from_data(
        burn::tensor::TensorData::new(values, [1, 1, n_mels, 1]),
        device,
    )
}

fn resolve_freq_ramp(n_mels: usize, device: &Device, freq_ramp: Option<&Tensor<4>>) -> Tensor<4> {
    let expected_shape = [1, 1, n_mels, 1];
    match freq_ramp {
        Some(r) if r.dims() == expected_shape && r.device() == *device => r.clone(),
        Some(r) if r.dims() == expected_shape && r.device().is_autodiff() => {
            let inner_r = r.clone().inner();
            if inner_r.device() == *device {
                inner_r
            } else {
                tracing::warn!(
                    "Provided autodiff freq_ramp inner device ({:?}) did not match target device ({:?}); rebuilding ramp",
                    inner_r.device(),
                    device
                );
                build_spectral_tilt_ramp(n_mels, device)
            }
        }
        Some(r) => {
            tracing::warn!(
                "Provided freq_ramp (dims={:?}, device={:?}) did not match expected ({:?}, {:?}); rebuilding ramp",
                r.dims(),
                r.device(),
                expected_shape,
                device
            );
            build_spectral_tilt_ramp(n_mels, device)
        }
        None => build_spectral_tilt_ramp(n_mels, device),
    }
}

fn warn_if_plan_batch_mismatch(plan: &BatchAugmentPlan, batch_size: usize) {
    if plan.batch_size != batch_size {
        tracing::warn!(
            "BatchAugmentPlan batch_size ({}) does not match tensor batch_size ({}); missing entries default to identity",
            plan.batch_size,
            batch_size
        );
    }
}

fn push_tilt_scales(
    packed: &mut Vec<f32>,
    tilt_db: &[f32],
    batch_size: usize,
    top_db: f32,
) -> bool {
    let start = packed.len();
    let inv_top_db = 1.0 / top_db;
    if !inv_top_db.is_finite() {
        return false;
    }

    let mut any_nonzero = false;
    for b in 0..batch_size {
        let t = tilt_db.get(b).copied().unwrap_or(0.0);
        let s = if t.is_finite() && t != 0.0 {
            let raw = t * inv_top_db;
            if raw.is_finite() {
                raw
            } else {
                // Finite saturated scale avoids Inf * 0.0 = NaN on odd-F center ramp bins
                t.signum() * 1e18
            }
        } else {
            0.0
        };
        any_nonzero = any_nonzero || s != 0.0;
        packed.push(s);
    }
    if !any_nonzero {
        packed.truncate(start);
    }
    any_nonzero
}

fn push_soft_gate_params(packed: &mut Vec<f32>, plan: &BatchAugmentPlan, batch_size: usize) {
    let base = packed.len();
    packed.resize(base + 3 * batch_size, 0.0);
    let (inv_gates, rest) = packed[base..].split_at_mut(batch_size);
    let (attens, one_minus_attens) = rest.split_at_mut(batch_size);

    for b in 0..batch_size {
        let g = plan.soft_gate_threshold.get(b).copied().unwrap_or(1.0);
        let gate = if g.is_finite() && g > 0.0 {
            g.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        let atten = finite_clamp(
            plan.soft_gate_atten.get(b).copied().unwrap_or(1.0),
            0.0,
            1.0,
            1.0,
        );
        inv_gates[b] = 1.0 / gate;
        attens[b] = atten;
        one_minus_attens[b] = 1.0 - atten;
    }
}

fn push_ambient_params(packed: &mut Vec<f32>, plan: &BatchAugmentPlan, batch_size: usize) {
    let base = packed.len();
    packed.resize(base + 2 * batch_size, 0.0);
    let (floors, actives) = packed[base..].split_at_mut(batch_size);

    for b in 0..batch_size {
        floors[b] = finite_clamp(
            plan.ambient_floor.get(b).copied().unwrap_or(0.0),
            0.0,
            1.0,
            0.0,
        );
        actives[b] = finite_clamp(
            plan.ambient_active.get(b).copied().unwrap_or(0.0),
            0.0,
            1.0,
            0.0,
        );
    }
}

fn fill_mask_row(
    buf: &mut [f32],
    batch_idx: usize,
    dim_len: usize,
    range: Option<&(usize, usize)>,
) -> bool {
    if let Some(&(start, width)) = range {
        if width > 0 && width < dim_len && start < dim_len {
            let end = start.saturating_add(width).min(dim_len);
            let row = batch_idx * dim_len;
            buf[row + start..row + end].fill(0.0);
            return true;
        }
    }
    false
}

fn push_spec_masks(
    packed: &mut Vec<f32>,
    plan: &BatchAugmentPlan,
    batch_size: usize,
    n_mels: usize,
    n_frames: usize,
) -> bool {
    let base = packed.len();
    let freq_len = batch_size * n_mels;
    let time_len = batch_size * n_frames;
    packed.resize(base + freq_len + time_len, 1.0);

    let (freq_keep, time_keep) = packed[base..].split_at_mut(freq_len);
    let mut any_effective_mask = false;

    for b in 0..batch_size {
        any_effective_mask |= fill_mask_row(freq_keep, b, n_mels, plan.freq_mask_ranges.get(b));
        any_effective_mask |= fill_mask_row(time_keep, b, n_frames, plan.time_mask_ranges.get(b));
    }

    if !any_effective_mask {
        packed.truncate(base);
    }
    any_effective_mask
}

fn slice_packed_4d(
    packed_t: &Tensor<1>,
    offset: usize,
    len: usize,
    shape: [usize; 4],
) -> Tensor<4> {
    packed_t.clone().slice(offset..offset + len).reshape(shape)
}

fn apply_soft_gate_ops(
    mel: Tensor<4>,
    packed_t: &Tensor<1>,
    offset: usize,
    batch_size: usize,
) -> Tensor<4> {
    let shape = [batch_size, 1, 1, 1];
    let inv_gate_t = slice_packed_4d(packed_t, offset, batch_size, shape);
    let atten_t = slice_packed_4d(packed_t, offset + batch_size, batch_size, shape);
    let one_minus_atten_t = slice_packed_4d(packed_t, offset + 2 * batch_size, batch_size, shape);

    let ratio = mel.clone().mul(inv_gate_t).clamp(0.0, 1.0);
    let gain = atten_t.add(one_minus_atten_t.mul(ratio));
    // Both mel and gain are strictly in [0.0, 1.0], so their IEEE-754 product stays in [0.0, 1.0]
    mel.mul(gain)
}

fn apply_ambient_ops(
    mel: Tensor<4>,
    packed_t: &Tensor<1>,
    offset: usize,
    batch_size: usize,
    top_db: f32,
) -> Tensor<4> {
    let k = (top_db / 10.0) * std::f32::consts::LN_10;
    let inv_k = 1.0 / k;
    if !k.is_finite() || !inv_k.is_finite() || k <= 0.0 {
        return mel;
    }

    let shape = [batch_size, 1, 1, 1];
    let floor_t = slice_packed_4d(packed_t, offset, batch_size, shape);
    let active_t = slice_packed_4d(packed_t, offset + batch_size, batch_size, shape);

    // Broadcast-safe exact algebraic max(v, floor) reusing diff = |v - floor|
    let diff = mel.clone().sub(floor_t.clone()).abs();
    let hi = mel.clone().add(floor_t).add(diff.clone()).mul_scalar(0.5);
    let lifted = hi
        .add(diff.mul_scalar(-k).exp().log1p().mul_scalar(inv_k))
        .clamp(0.0, 1.0);
    mel.clone()
        .add(lifted.sub(mel).mul(active_t))
        .clamp(0.0, 1.0)
}

fn apply_spec_mask_ops(
    mel: Tensor<4>,
    packed_t: &Tensor<1>,
    offset: usize,
    batch_size: usize,
    n_mels: usize,
    n_frames: usize,
    noise_floor_val: f32,
) -> Tensor<4> {
    let freq_len = batch_size * n_mels;
    let time_len = batch_size * n_frames;
    let freq_mask = slice_packed_4d(packed_t, offset, freq_len, [batch_size, 1, n_mels, 1]);
    let time_mask = slice_packed_4d(
        packed_t,
        offset + freq_len,
        time_len,
        [batch_size, 1, 1, n_frames],
    );

    let floor = finite_clamp(noise_floor_val, 0.0, 1.0, 0.0);

    if floor == 0.0 {
        // Input is already sanitized in [0, 1] and keep-masks are in {0, 1}
        mel.mul(freq_mask).mul(time_mask)
    } else {
        let keep = freq_mask.mul(time_mask);
        let fill = keep.clone().neg().add_scalar(1.0).mul_scalar(floor);
        mel.mul(keep).add(fill).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy)]
struct AugmentStages {
    tilt: bool,
    noise_floor: bool,
    spec_mask: bool,
}

fn apply_stages_pre_sanitized(
    mut mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
    stages: AugmentStages,
) -> Tensor<4> {
    let [batch_size, _c, n_mels, n_frames] = mel_batch.dims();
    if batch_size == 0 {
        return mel_batch;
    }

    let top_db_ok = top_db.is_finite() && top_db > 0.0;
    let try_tilt = stages.tilt && top_db_ok && n_mels > 1 && plan.any_tilt;
    let do_soft_gate = stages.noise_floor && top_db_ok && plan.any_soft_gate;
    let do_ambient = stages.noise_floor && top_db_ok && plan.any_ambient;
    let try_spec = stages.spec_mask && n_mels >= 4 && n_frames >= 4 && plan.any_spec_mask;

    if !try_tilt && !do_soft_gate && !do_ambient && !try_spec {
        return mel_batch;
    }

    let cap = (if try_tilt { batch_size } else { 0 })
        + (if do_soft_gate { 3 * batch_size } else { 0 })
        + (if do_ambient { 2 * batch_size } else { 0 })
        + (if try_spec {
            batch_size * (n_mels + n_frames)
        } else {
            0
        });
    let mut packed = Vec::with_capacity(cap);

    let tilt_off = if try_tilt {
        let off = packed.len();
        if push_tilt_scales(&mut packed, &plan.tilt_db, batch_size, top_db) {
            Some(off)
        } else {
            None
        }
    } else {
        None
    };

    let soft_gate_off = if do_soft_gate {
        let off = packed.len();
        push_soft_gate_params(&mut packed, plan, batch_size);
        Some(off)
    } else {
        None
    };

    let ambient_off = if do_ambient {
        let off = packed.len();
        push_ambient_params(&mut packed, plan, batch_size);
        Some(off)
    } else {
        None
    };

    let spec_off = if try_spec {
        let off = packed.len();
        if push_spec_masks(&mut packed, plan, batch_size, n_mels, n_frames) {
            Some(off)
        } else {
            None
        }
    } else {
        None
    };

    if packed.is_empty() {
        return mel_batch;
    }

    let device = mel_batch.device();
    let total_len = packed.len();
    let packed_t =
        Tensor::<1>::from_data(burn::tensor::TensorData::new(packed, [total_len]), &device);

    if let Some(off) = tilt_off {
        let ramp = resolve_freq_ramp(n_mels, &device, freq_ramp);
        let scale_t = slice_packed_4d(&packed_t, off, batch_size, [batch_size, 1, 1, 1]);
        mel_batch = mel_batch.add(scale_t.mul(ramp)).clamp(0.0, 1.0);
    }

    if let Some(off) = soft_gate_off {
        mel_batch = apply_soft_gate_ops(mel_batch, &packed_t, off, batch_size);
    }

    if let Some(off) = ambient_off {
        mel_batch = apply_ambient_ops(mel_batch, &packed_t, off, batch_size, top_db);
    }

    if let Some(off) = spec_off {
        mel_batch = apply_spec_mask_ops(
            mel_batch,
            &packed_t,
            off,
            batch_size,
            n_mels,
            n_frames,
            plan.noise_floor_val,
        );
    }

    mel_batch
}

fn apply_spectral_tilt_sanitized(
    mel_batch: Tensor<4>,
    tilt_db: &[f32],
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    let [batch_size, _c, n_mels, _n_frames] = mel_batch.dims();

    if !top_db.is_finite() || top_db <= 0.0 || n_mels <= 1 || batch_size == 0 {
        return mel_batch;
    }

    if tilt_db.len() != batch_size {
        tracing::warn!(
            "tilt_db length ({}) does not match tensor batch_size ({}); missing entries default to 0.0 dB",
            tilt_db.len(),
            batch_size
        );
    }

    let mut scales = Vec::with_capacity(batch_size);
    if !push_tilt_scales(&mut scales, tilt_db, batch_size, top_db) {
        return mel_batch;
    }

    let device = mel_batch.device();
    let ramp = resolve_freq_ramp(n_mels, &device, freq_ramp);
    let scale_tensor = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(scales, [batch_size, 1, 1, 1]),
        &device,
    );

    mel_batch.add(scale_tensor.mul(ramp)).clamp(0.0, 1.0)
}

/// Apply batched linear spectral tilt on-device to `[B, 1, F, T]`.
///
/// Sanitizes non-finite inputs to `0.0` before clamping and applies
/// `clamp(mel + (tilt_db / top_db) * freq_ramp, 0.0, 1.0)` in a single
/// branchless vectorized pass.
///
/// # Arguments
///
/// * `mel_batch` - Input batch `[B, 1, F, T]` with values in `[0.0, 1.0]`
/// * `tilt_db` - Per-sample tilt magnitudes in dB (length `B`)
/// * `top_db` - Dynamic range in dB
/// * `freq_ramp` - Optional cached ramp `[1, 1, F, 1]`; rebuilt dynamically if absent or mismatched
///
/// # Returns
///
/// Tilted batch `[B, 1, F, T]` with every element finite and in `[0.0, 1.0]`.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{apply_spectral_tilt_batch, build_spectral_tilt_ramp};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::ones([4, 1, 128, 128], &device).mul_scalar(0.5);
/// let tilt_db = vec![-2.0, 0.0, 1.5, 3.0];
/// let freq_ramp = build_spectral_tilt_ramp(128, &device);
///
/// let tilted = apply_spectral_tilt_batch(mel_batch, &tilt_db, 80.0, Some(&freq_ramp));
/// assert_eq!(tilted.dims(), [4, 1, 128, 128]);
/// ```
pub fn apply_spectral_tilt_batch(
    mel_batch: Tensor<4>,
    tilt_db: &[f32],
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    run_sanitized_no_grad(mel_batch, |sanitized| {
        apply_spectral_tilt_sanitized(sanitized, tilt_db, top_db, freq_ramp)
    })
}

/// Apply batched cross-device noise-floor augmentation (SoftGate + AmbientFloor) on-device.
///
/// Executes branchless vectorized SoftGate attenuation (`ratio = clamp(v / gate, 0, 1)`,
/// `gain = atten + (1 - atten) * ratio`) and power-domain AmbientFloor elevation
/// (`max(v, floor) + ln(1 + exp(-k * |v - floor|)) / k`) across `[B, 1, F, T]`.
///
/// # Arguments
///
/// * `mel_batch` - Input spectrogram batch `[B, 1, F, T]`
/// * `plan` - Per-sample noise-floor parameters (`soft_gate_*`, `ambient_*`)
/// * `top_db` - Dynamic range in dB (`<= 0.0` or non-finite degrades to sanitized clamp)
///
/// # Returns
///
/// Augmented spectrogram batch `[B, 1, F, T]` with every element finite in `[0.0, 1.0]`.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{apply_noise_floor_batch, BatchAugmentPlan};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::ones([2, 1, 16, 16], &device).mul_scalar(0.4);
/// let mut plan = BatchAugmentPlan::identity(2, 16, 16);
/// plan.soft_gate_threshold[0] = 0.25;
/// plan.soft_gate_atten[0] = 0.35;
/// plan.any_soft_gate = true;
/// plan.ambient_floor[1] = 0.15;
/// plan.ambient_active[1] = 1.0;
/// plan.any_ambient = true;
///
/// let out = apply_noise_floor_batch(mel_batch, &plan, 80.0);
/// assert_eq!(out.dims(), [2, 1, 16, 16]);
/// ```
pub fn apply_noise_floor_batch(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
) -> Tensor<4> {
    warn_if_plan_batch_mismatch(plan, mel_batch.dims()[0]);
    run_sanitized_no_grad(mel_batch, |sanitized| {
        apply_stages_pre_sanitized(
            sanitized,
            plan,
            top_db,
            None,
            AugmentStages {
                tilt: false,
                noise_floor: true,
                spec_mask: false,
            },
        )
    })
}

/// Apply batched SpecAugment frequency and time masking on-device to `[B, 1, F, T]`.
///
/// Builds compact 1D per-sample keep-masks `[B, 1, F, 1]` and `[B, 1, 1, T]` and applies
/// both masks in a single vectorized broadcast pass without per-sample tensor slicing.
/// Inputs with `F < 4` or `T < 4` skip masking and return the sanitized `[0.0, 1.0]` tensor.
///
/// # Arguments
///
/// * `mel_batch` - Input spectrogram batch `[B, 1, F, T]`
/// * `plan` - Per-sample mask ranges (`freq_mask_ranges`, `time_mask_ranges`, `noise_floor_val`)
///
/// # Returns
///
/// Masked spectrogram batch `[B, 1, F, T]` with every element finite in `[0.0, 1.0]`.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{apply_spec_augment_batch, BatchAugmentPlan};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::ones([2, 1, 16, 16], &device).mul_scalar(0.6);
/// let mut plan = BatchAugmentPlan::identity(2, 16, 16);
/// plan.freq_mask_ranges[0] = (2, 3);
/// plan.time_mask_ranges[1] = (4, 4);
/// plan.any_spec_mask = true;
///
/// let masked = apply_spec_augment_batch(mel_batch, &plan);
/// assert_eq!(masked.dims(), [2, 1, 16, 16]);
/// ```
pub fn apply_spec_augment_batch(mel_batch: Tensor<4>, plan: &BatchAugmentPlan) -> Tensor<4> {
    warn_if_plan_batch_mismatch(plan, mel_batch.dims()[0]);
    run_sanitized_no_grad(mel_batch, |sanitized| {
        apply_stages_pre_sanitized(
            sanitized,
            plan,
            80.0,
            None,
            AugmentStages {
                tilt: false,
                noise_floor: false,
                spec_mask: true,
            },
        )
    })
}

/// Fast-path 3-stage augmentation for callers whose input is already non-autodiff and sanitized
/// to finite `[0.0, 1.0]` during host packing (avoids redundant GPU NaN/Inf scan kernels and
/// consolidates all per-batch augmentation parameters and 1D keep-masks into one H2D upload).
pub(crate) fn apply_batch_spectrogram_augment_pre_sanitized(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    apply_stages_pre_sanitized(
        mel_batch,
        plan,
        top_db,
        freq_ramp,
        AugmentStages {
            tilt: true,
            noise_floor: true,
            spec_mask: true,
        },
    )
}

/// Apply the full 3-stage on-device spectrogram augmentation chain in strict physical order:
/// (1) spectral tilt -> (2) noise-floor simulation -> (3) SpecAugment freq/time masking.
///
/// Sanitizes pre-existing non-finite/out-of-range inputs at entry, executes without gradient
/// tracking, and guarantees every output element is finite and within `[0.0, 1.0]`.
/// When `top_db` is `<= 0.0` or non-finite, stages (1) and (2) are skipped while stage (3)
/// SpecAugment masking still runs for `F >= 4 && T >= 4`.
///
/// # Arguments
///
/// * `mel_batch` - Input mel-spectrogram batch `[B, 1, F, T]`
/// * `plan` - Per-sample augmentation parameters
/// * `top_db` - Dynamic range in decibels for spectral tilt and noise-floor
/// * `freq_ramp` - Optional pre-built spectral tilt ramp `[1, 1, F, 1]`
///
/// # Returns
///
/// Augmented mel-spectrogram tensor `[B, 1, F, T]` with all values finite in `[0.0, 1.0]`.
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{
///     apply_batch_spectrogram_augment, build_spectral_tilt_ramp, BatchAugmentPlan,
/// };
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::ones([2, 1, 128, 128], &device).mul_scalar(0.5);
/// let freq_ramp = build_spectral_tilt_ramp(128, &device);
///
/// let mut plan = BatchAugmentPlan::identity(2, 128, 128);
/// plan.tilt_db = vec![1.0, -1.0];
/// plan.any_tilt = true;
/// plan.soft_gate_threshold[0] = 0.25;
/// plan.soft_gate_atten[0] = 0.4;
/// plan.any_soft_gate = true;
/// plan.freq_mask_ranges = vec![(0, 8), (10, 8)];
/// plan.time_mask_ranges = vec![(5, 10), (20, 10)];
/// plan.any_spec_mask = true;
///
/// let result = apply_batch_spectrogram_augment(mel_batch, &plan, 80.0, Some(&freq_ramp));
/// assert_eq!(result.dims(), [2, 1, 128, 128]);
/// ```
pub fn apply_batch_spectrogram_augment(
    mel_batch: Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    warn_if_plan_batch_mismatch(plan, mel_batch.dims()[0]);
    run_sanitized_no_grad(mel_batch, |sanitized| {
        apply_batch_spectrogram_augment_pre_sanitized(sanitized, plan, top_db, freq_ramp)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use burn::tensor::Device;
    use ndarray::Array2;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    const MAX_PARITY_ERR: f32 = 1e-4;
    const MAX_AUX_HOST_BYTES_B64: usize = 128 * 1024;
    // With max_freq_mask=8 (9 choices) and max_time_mask=10 (11 choices), P(fw=0 && tw=0) = 1/99,
    // so over 32 forced draws at least 28 non-zero masks is overwhelmingly expected.
    const MIN_NONZERO_SPEC_MASKS_AT_100_PCT: usize = 28;

    fn cpu_reference_spectral_tilt(spec: &mut Array2<f32>, tilt_db: f32, top_db: f32) {
        let (n_mels, n_frames) = spec.dim();
        if n_mels <= 1 || !top_db.is_finite() || top_db <= 0.0 || !tilt_db.is_finite() {
            for val in spec.iter_mut() {
                *val = val.clamp(0.0, 1.0);
            }
            return;
        }
        for m in 0..n_mels {
            let delta = (tilt_db / top_db) * (2.0 * m as f32 / (n_mels - 1) as f32 - 1.0);
            for t in 0..n_frames {
                spec[[m, t]] = (spec[[m, t]] + delta).clamp(0.0, 1.0);
            }
        }
    }

    fn cpu_reference_soft_gate(spec: &mut Array2<f32>, gate: f32, atten: f32) {
        for val in spec.iter_mut() {
            let v = val.clamp(0.0, 1.0);
            *val = if v < gate {
                let ratio = v / gate;
                (v * (atten + (1.0 - atten) * ratio)).clamp(0.0, 1.0)
            } else {
                v
            };
        }
    }

    fn cpu_reference_ambient_floor(spec: &mut Array2<f32>, floor: f32, top_db: f32) {
        let scale = top_db / 10.0;
        for val in spec.iter_mut() {
            let v = val.clamp(0.0, 1.0);
            let hi = v.max(floor);
            let diff = (v - floor).abs();
            let lifted = hi + (1.0 + 10.0_f32.powf(-scale * diff)).log10() / scale;
            *val = lifted.clamp(0.0, 1.0);
        }
    }

    fn cpu_reference_spec_augment(
        spec: &mut Array2<f32>,
        freq_range: (usize, usize),
        time_range: (usize, usize),
        noise_floor_val: f32,
    ) {
        let (n_mels, n_frames) = spec.dim();
        let (f0, fw) = freq_range;
        if fw > 0 {
            for f in f0..(f0 + fw).min(n_mels) {
                for t in 0..n_frames {
                    spec[[f, t]] = noise_floor_val;
                }
            }
        }
        let (t0, tw) = time_range;
        if tw > 0 {
            for f in 0..n_mels {
                for t in t0..(t0 + tw).min(n_frames) {
                    spec[[f, t]] = noise_floor_val;
                }
            }
        }
    }

    fn assert_spectral_tilt_parity_on_device(device: &Device, label: &str) {
        let batch_size = 7;
        let n_mels = 128;
        let n_frames = 128;
        let top_db = 80.0;
        let tilt_db = [-3.0_f32, -1.75, -0.5, 0.0, 0.75, 2.25, 3.0];

        let mut input_data = Vec::with_capacity(batch_size * n_mels * n_frames);
        for b in 0..batch_size {
            for f in 0..n_mels {
                for t in 0..n_frames {
                    input_data.push(((b * 13 + f * 3 + t) as f32 * 0.001) % 1.0);
                }
            }
        }

        let mut expected_data = Vec::with_capacity(input_data.len());
        for (b, &tilt) in tilt_db.iter().enumerate() {
            let start = b * n_mels * n_frames;
            let mut spec = Array2::from_shape_vec(
                (n_mels, n_frames),
                input_data[start..start + n_mels * n_frames].to_vec(),
            )
            .unwrap();
            cpu_reference_spectral_tilt(&mut spec, tilt, top_db);
            expected_data.extend(spec.iter().copied());
        }

        let freq_ramp = build_spectral_tilt_ramp(n_mels, device);
        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data, [batch_size, 1, n_mels, n_frames]),
            device,
        );
        let actual_data = apply_spectral_tilt_batch(mel_batch, &tilt_db, top_db, Some(&freq_ramp))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let max_err = actual_data
            .iter()
            .zip(expected_data.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= MAX_PARITY_ERR,
            "{} spectral tilt parity failed: max_abs_err={:.6e} > {}",
            label,
            max_err,
            MAX_PARITY_ERR
        );
    }

    fn assert_noise_floor_parity_on_device(device: &Device, label: &str) {
        let batch_size = 5;
        let n_mels = 64;
        let n_frames = 64;
        let top_db = 80.0;

        let mel_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| ((i * 7) % 101) as f32 / 100.0)
            .collect();

        // Explicit mixed plan: 2 SoftGate, 2 AmbientFloor, 1 inactive (decoupled from RNG order)
        let mut plan = BatchAugmentPlan::identity(batch_size, n_mels, n_frames);
        plan.soft_gate_threshold[0] = 0.16;
        plan.soft_gate_atten[0] = 0.22;
        plan.soft_gate_threshold[1] = 0.30;
        plan.soft_gate_atten[1] = 0.50;
        plan.any_soft_gate = true;
        plan.ambient_floor[2] = 0.08;
        plan.ambient_active[2] = 1.0;
        plan.ambient_floor[3] = 0.22;
        plan.ambient_active[3] = 1.0;
        plan.any_ambient = true;

        let mut expected_data = Vec::with_capacity(mel_data.len());
        for b in 0..batch_size {
            let start = b * n_mels * n_frames;
            let mut spec = Array2::from_shape_vec(
                (n_mels, n_frames),
                mel_data[start..start + n_mels * n_frames].to_vec(),
            )
            .unwrap();
            match b {
                0 => cpu_reference_soft_gate(&mut spec, 0.16, 0.22),
                1 => cpu_reference_soft_gate(&mut spec, 0.30, 0.50),
                2 => cpu_reference_ambient_floor(&mut spec, 0.08, top_db),
                3 => cpu_reference_ambient_floor(&mut spec, 0.22, top_db),
                _ => {
                    for v in spec.iter_mut() {
                        *v = v.clamp(0.0, 1.0);
                    }
                }
            }
            expected_data.extend(spec.iter().copied());
        }

        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data, [batch_size, 1, n_mels, n_frames]),
            device,
        );
        let result = apply_noise_floor_batch(mel_batch, &plan, top_db);
        assert_eq!(result.dims(), [batch_size, 1, n_mels, n_frames]);
        let actual = result.into_data().try_to_vec::<f32>().unwrap();
        let max_err = actual
            .iter()
            .zip(expected_data.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= MAX_PARITY_ERR,
            "{} noise-floor parity failed: max_abs_err={:.6e} > {}",
            label,
            max_err,
            MAX_PARITY_ERR
        );
    }

    fn assert_spec_augment_parity_on_device(device: &Device, label: &str) {
        let batch_size = 4;
        let n_mels = 64;
        let n_frames = 64;
        let mel_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| ((i % 100) as f32) / 100.0)
            .collect();

        // Explicit per-sample mask ranges covering zero-width, start=0, end-boundary, and interior
        let freq_ranges = [(0, 0), (0, 8), (n_mels - 8, 8), (20, 6)];
        let time_ranges = [(0, 0), (0, 10), (n_frames - 10, 10), (25, 8)];

        let mut plan = BatchAugmentPlan::identity(batch_size, n_mels, n_frames);
        plan.freq_mask_ranges = freq_ranges.to_vec();
        plan.time_mask_ranges = time_ranges.to_vec();
        plan.any_spec_mask = true;

        let mut expected = Vec::with_capacity(mel_data.len());
        for b in 0..batch_size {
            let start = b * n_mels * n_frames;
            let mut spec = Array2::from_shape_vec(
                (n_mels, n_frames),
                mel_data[start..start + n_mels * n_frames].to_vec(),
            )
            .unwrap();
            cpu_reference_spec_augment(&mut spec, freq_ranges[b], time_ranges[b], 0.0);
            expected.extend(spec.iter().copied());
        }

        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data, [batch_size, 1, n_mels, n_frames]),
            device,
        );
        let actual = apply_spec_augment_batch(mel_batch, &plan)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let max_err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= MAX_PARITY_ERR,
            "{} SpecAugment parity failed: max_abs_err={:.6e} > {}",
            label,
            max_err,
            MAX_PARITY_ERR
        );
    }

    fn assert_3stage_parity_and_order_on_device(device: &Device, label: &str) {
        let batch_size = 4;
        let n_mels = 32;
        let n_frames = 32;
        let top_db = 80.0_f32;
        let noise_floor_val = 0.0_f32;

        let input_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| 0.05 + (((i * 17 + 3) % 91) as f32) / 100.0)
            .collect();

        // Explicit 3-stage plan covering all 4 packed sections unconditionally:
        // sample 0: tilt + SoftGate + SpecAugment
        // sample 1: tilt + AmbientFloor + guaranteed non-empty SpecAugment (f0=4, fw=3)
        // sample 2: tilt + AmbientFloor + SpecAugment
        // sample 3: tilt + SoftGate + no SpecAugment
        let mut plan = BatchAugmentPlan::identity(batch_size, n_mels, n_frames);
        plan.noise_floor_val = noise_floor_val;
        plan.tilt_db = vec![-2.4, 1.8, -1.1, 2.7];
        plan.any_tilt = true;
        plan.soft_gate_threshold[0] = 0.20;
        plan.soft_gate_atten[0] = 0.25;
        plan.soft_gate_threshold[3] = 0.28;
        plan.soft_gate_atten[3] = 0.45;
        plan.any_soft_gate = true;
        plan.ambient_floor[1] = 0.18;
        plan.ambient_active[1] = 1.0;
        plan.ambient_floor[2] = 0.11;
        plan.ambient_active[2] = 1.0;
        plan.any_ambient = true;
        plan.freq_mask_ranges = vec![(2, 4), (4, 3), (10, 5), (0, 0)];
        plan.time_mask_ranges = vec![(6, 5), (12, 4), (0, 3), (0, 0)];
        plan.any_spec_mask = true;

        let mut expected_data = Vec::with_capacity(input_data.len());
        for b in 0..batch_size {
            let start = b * n_mels * n_frames;
            let mut spec = Array2::from_shape_vec(
                (n_mels, n_frames),
                input_data[start..start + n_mels * n_frames].to_vec(),
            )
            .unwrap();
            cpu_reference_spectral_tilt(&mut spec, plan.tilt_db[b], top_db);
            if plan.soft_gate_threshold[b] < 1.0 {
                cpu_reference_soft_gate(
                    &mut spec,
                    plan.soft_gate_threshold[b],
                    plan.soft_gate_atten[b],
                );
            } else {
                cpu_reference_ambient_floor(&mut spec, plan.ambient_floor[b], top_db);
            }
            cpu_reference_spec_augment(
                &mut spec,
                plan.freq_mask_ranges[b],
                plan.time_mask_ranges[b],
                noise_floor_val,
            );
            expected_data.extend(spec.iter().copied());
        }

        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data, [batch_size, 1, n_mels, n_frames]),
            device,
        );
        let ramp = build_spectral_tilt_ramp(n_mels, device);
        let actual = apply_batch_spectrogram_augment(mel_batch, &plan, top_db, Some(&ramp))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let max_err = actual
            .iter()
            .zip(expected_data.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= MAX_PARITY_ERR,
            "{} 3-stage consolidated parity failed: max_abs_err={:.6e} > {}",
            label,
            max_err,
            MAX_PARITY_ERR
        );

        // Confirm SpecAugment ran LAST after AmbientFloor on sample 1 (f=4..7 stays 0.0)
        let base = n_mels * n_frames;
        for f in 4..7 {
            for t in 0..n_frames {
                assert_eq!(
                    actual[base + f * n_frames + t],
                    noise_floor_val,
                    "{} masked bin ({},{}) must stay at noise_floor_val after AmbientFloor",
                    label,
                    f,
                    t
                );
            }
        }
    }

    fn assert_nan_inf_sanitization_exact_on_device(device: &Device, label: &str) {
        let raw_vals = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.5,
            1.5,
            0.0,
            0.42,
            1.0,
        ];
        let expected = [0.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.42, 1.0];
        let plan = BatchAugmentPlan::identity(1, 2, 4);

        let dirty = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(raw_vals.to_vec(), [1, 1, 2, 4]),
            device,
        );
        let actual = apply_batch_spectrogram_augment(dirty, &plan, 80.0, None)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (&got, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                got.is_finite(),
                "{} sanitization produced non-finite value at idx {}",
                label,
                i
            );
            assert_relative_eq!(got, exp, epsilon = 1e-6);
        }
    }

    // T019: Tests for waveform augmentations (apply_onset_jitter, add_background_noise)

    #[test]
    fn test_onset_jitter_preserves_length() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let full_samples = vec![0.5; 50_000];

        let jittered = apply_onset_jitter(&full_samples, 10_000, 880, &cfg);
        assert_eq!(jittered.len(), win_len);
    }

    #[test]
    fn test_onset_jitter_preserves_bounds() {
        let cfg = ImpulseConfig::default();
        let full_samples = vec![0.3; 50_000];

        let jittered = apply_onset_jitter(&full_samples, 10_000, 880, &cfg);
        assert!(jittered
            .iter()
            .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_onset_jitter_near_start() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let full_samples = vec![0.5; 50_000];

        let jittered = apply_onset_jitter(&full_samples, 1_000, 880, &cfg);
        assert_eq!(jittered.len(), win_len);
        assert!(jittered.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_onset_jitter_near_end() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let full_samples = vec![0.5; 30_000];

        let jittered = apply_onset_jitter(&full_samples, 25_000, 880, &cfg);
        assert_eq!(jittered.len(), win_len);
        assert!(jittered.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_onset_jitter_short_input_zero_pads() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let full_samples = vec![0.5; 10_000];

        let jittered = apply_onset_jitter(&full_samples, 5_000, 880, &cfg);
        assert_eq!(jittered.len(), win_len);
        assert!(jittered.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_onset_jitter_zero_jitter() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let full_samples = vec![0.5; 50_000];

        let jittered = apply_onset_jitter(&full_samples, 10_000, 0, &cfg);
        assert_eq!(jittered.len(), win_len);
        assert!(jittered.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_onset_jitter_peak_normalized() {
        let cfg = ImpulseConfig::default();
        let mut full_samples = vec![0.3; 50_000];
        full_samples[10_000] = 0.5;

        let jittered = apply_onset_jitter(&full_samples, 10_000, 880, &cfg);
        let peak = jittered.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
        assert_relative_eq!(peak, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_add_background_noise_preserves_length() {
        let window = vec![0.5; 17_640];
        let noisy = add_background_noise(&window, 15.0, 35.0);
        assert_eq!(noisy.len(), 17_640);
    }

    #[test]
    fn test_add_background_noise_preserves_bounds() {
        let window = vec![0.3; 17_640];
        let noisy = add_background_noise(&window, 15.0, 35.0);
        assert!(noisy
            .iter()
            .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_add_background_noise_inverted_snr_range() {
        let window = vec![0.5; 17_640];
        let noisy = add_background_noise(&window, 35.0, 15.0);
        assert_eq!(noisy.len(), 17_640);
        assert!(noisy.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_add_background_noise_equal_snr() {
        let window = vec![0.5; 17_640];
        let noisy = add_background_noise(&window, 25.0, 25.0);
        assert_eq!(noisy.len(), 17_640);
        assert!(noisy.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_add_background_noise_silent_input() {
        let window = vec![0.0; 17_640];
        let noisy = add_background_noise(&window, 15.0, 35.0);
        assert_eq!(noisy.len(), 17_640);
        assert!(noisy.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_add_background_noise_empty_input() {
        let window: Vec<f32> = vec![];
        let noisy = add_background_noise(&window, 15.0, 35.0);
        assert_eq!(noisy.len(), 0);
    }

    #[test]
    fn test_add_background_noise_preserves_frequency() {
        use crate::dsp::{extract_physics_features, SpectrogramConfig};

        let sr = 22_050;
        let freq = 600.0;
        let n = 17_640;
        let mut window = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let decay = (-t * 2.0).exp();
            window.push((2.0 * std::f32::consts::PI * freq * t).sin() * decay * 0.5);
        }

        let cfg = SpectrogramConfig::default();
        let features_orig = extract_physics_features(&window, &cfg);
        let f_peak_orig = features_orig[0];

        let noisy = add_background_noise(&window, 20.0, 30.0);
        let features_noisy = extract_physics_features(&noisy, &cfg);
        let f_peak_noisy = features_noisy[0];

        assert_relative_eq!(f_peak_orig, f_peak_noisy, epsilon = 0.1);
    }

    // T020: Tests for spectrogram augmentations (apply_spectral_tilt, apply_spec_augment)

    #[test]
    fn test_spectral_tilt_preserves_shape() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, 3.0, 80.0);
        assert_eq!(mel_spec.dim(), (128, 128));
    }

    #[test]
    fn test_spectral_tilt_preserves_bounds() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, 3.0, 80.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spectral_tilt_zero_tilt() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        let original = mel_spec.clone();
        apply_spectral_tilt(&mut mel_spec, 0.0, 80.0);
        assert_eq!(mel_spec, original);
    }

    #[test]
    fn test_spectral_tilt_negative_tilt() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, -3.0, 80.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spectral_tilt_non_finite_tilt() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, f32::NAN, 80.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spectral_tilt_zero_top_db() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, 3.0, 0.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spectral_tilt_negative_top_db() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, 3.0, -80.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spectral_tilt_single_row() {
        let mut mel_spec = Array2::<f32>::from_elem((1, 128), 0.5);
        apply_spectral_tilt(&mut mel_spec, 3.0, 80.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spec_augment_preserves_shape() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment(&mut mel_spec, 12, 16, 0.0);
        assert_eq!(mel_spec.dim(), (128, 128));
    }

    #[test]
    fn test_spec_augment_preserves_bounds() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment(&mut mel_spec, 12, 16, 0.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_spec_augment_contains_floor_value() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment_with_rng(&mut mel_spec, 12, 16, 0.0, &mut rng);
        assert!(
            mel_spec.iter().any(|&x| x == 0.0),
            "Seeded SpecAugment must mask at least one bin/frame to the floor value"
        );
    }

    #[test]
    fn test_spec_augment_zero_freq_mask() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment(&mut mel_spec, 0, 16, 0.0);
        assert_eq!(mel_spec.dim(), (128, 128));
    }

    #[test]
    fn test_spec_augment_zero_time_mask() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment(&mut mel_spec, 12, 0, 0.0);
        assert_eq!(mel_spec.dim(), (128, 128));
    }

    #[test]
    fn test_spec_augment_zero_both_masks() {
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        let original = mel_spec.clone();
        apply_spec_augment(&mut mel_spec, 0, 0, 0.0);
        assert_eq!(mel_spec, original);
    }

    #[test]
    fn test_spec_augment_small_matrix() {
        let mut mel_spec = Array2::<f32>::from_elem((3, 3), 0.5);
        apply_spec_augment(&mut mel_spec, 12, 16, 0.0);
        assert!(mel_spec.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }

    #[test]
    fn test_noise_floor_augment_bounds_determinism_and_peak_preservation() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut base = Array2::<f32>::from_elem((128, 128), 0.08);
        base[[20, 30]] = 0.95; // Strong tap resonance peak

        for seed in 0..10u64 {
            let mut spec_a = base.clone();
            let mut spec_b = base.clone();
            let mut rng_a = ChaCha8Rng::seed_from_u64(seed);
            let mut rng_b = ChaCha8Rng::seed_from_u64(seed);

            apply_noise_floor_augment_with_rng(&mut spec_a, 80.0, &mut rng_a);
            apply_noise_floor_augment_with_rng(&mut spec_b, 80.0, &mut rng_b);

            assert_eq!(
                spec_a, spec_b,
                "Seeded noise-floor augment must be deterministic"
            );
            assert!(
                spec_a
                    .iter()
                    .all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)),
                "Augmented spectrogram must remain finite and in [0.0, 1.0]"
            );
            assert!(
                (spec_a[[20, 30]] - 0.95).abs() < 1e-3,
                "Strong resonance peak must remain preserved, got {}",
                spec_a[[20, 30]]
            );
        }
    }

    // T004: Tests for SpecAugmentParams, BatchAugmentPlan, and build_spectral_tilt_ramp

    #[test]
    fn test_spec_augment_params_training_defaults() {
        let params = SpecAugmentParams::training_defaults(80.0);

        assert_eq!(params.tilt_prob_pct, 50);
        assert_eq!(params.max_tilt_db, 3.0);
        assert_eq!(params.noise_floor_prob_pct, 40);
        assert_eq!(params.soft_gate_min, 0.12);
        assert_eq!(params.soft_gate_max, 0.32);
        assert_eq!(params.soft_gate_atten_min, 0.15);
        assert_eq!(params.soft_gate_atten_max, 0.55);
        assert_eq!(params.ambient_floor_min, 0.05);
        assert_eq!(params.ambient_floor_max, 0.24);
        assert_eq!(params.spec_mask_prob_pct, 30);
        assert_eq!(params.max_freq_mask, 8);
        assert_eq!(params.max_time_mask, 10);
        assert_eq!(params.noise_floor_val, 0.0);
        assert_eq!(params.top_db, 80.0);
    }

    #[test]
    fn test_batch_augment_plan_identity() {
        let plan = BatchAugmentPlan::identity(64, 128, 128);

        assert_eq!(plan.batch_size, 64);
        assert_eq!(plan.n_mels, 128);
        assert_eq!(plan.n_frames, 128);
        assert_eq!(plan.tilt_db.len(), 64);
        assert!(plan.tilt_db.iter().all(|&x| x == 0.0));
        assert!(!plan.any_tilt);

        assert_eq!(plan.soft_gate_threshold.len(), 64);
        assert!(plan.soft_gate_threshold.iter().all(|&x| x == 1.0));
        assert_eq!(plan.soft_gate_atten.len(), 64);
        assert!(plan.soft_gate_atten.iter().all(|&x| x == 1.0));
        assert!(!plan.any_soft_gate);

        assert_eq!(plan.ambient_floor.len(), 64);
        assert!(plan.ambient_floor.iter().all(|&x| x == 0.0));
        assert_eq!(plan.ambient_active.len(), 64);
        assert!(plan.ambient_active.iter().all(|&x| x == 0.0));
        assert!(!plan.any_ambient);

        assert_eq!(plan.freq_mask_ranges.len(), 64);
        assert!(plan.freq_mask_ranges.iter().all(|(_, w)| *w == 0));
        assert_eq!(plan.time_mask_ranges.len(), 64);
        assert!(plan.time_mask_ranges.iter().all(|(_, w)| *w == 0));
        assert!(!plan.any_spec_mask);
    }

    #[test]
    fn test_batch_augment_plan_sample_enforces_batch_size() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for expected_b in [1_usize, 64] {
            let plan = BatchAugmentPlan::sample(expected_b, 128, 128, &params, &mut rng);
            assert_eq!(plan.batch_size, expected_b);
            assert_eq!(plan.tilt_db.len(), expected_b);
            assert_eq!(plan.soft_gate_threshold.len(), expected_b);
            assert_eq!(plan.soft_gate_atten.len(), expected_b);
            assert_eq!(plan.ambient_floor.len(), expected_b);
            assert_eq!(plan.ambient_active.len(), expected_b);
            assert_eq!(plan.freq_mask_ranges.len(), expected_b);
            assert_eq!(plan.time_mask_ranges.len(), expected_b);
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_tilt_bounds() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);
        assert_eq!(plan.tilt_db.len(), 64);
        assert!(
            plan.any_tilt,
            "64-sample batch at 50% tilt_prob_pct must activate tilt"
        );

        let mut active_count = 0usize;
        for (b, &tilt) in plan.tilt_db.iter().enumerate() {
            assert!(
                tilt.is_finite() && tilt.abs() <= params.max_tilt_db,
                "Sample {} tilt_db={} exceeds bound {}",
                b,
                tilt,
                params.max_tilt_db
            );
            if tilt != 0.0 {
                active_count += 1;
            }
        }
        assert!(
            active_count > 0,
            "Expected at least one non-zero spectral tilt across 64 samples"
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_noise_floor_mutual_exclusion() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);
        assert!(plan.any_soft_gate && plan.any_ambient);

        let mut soft_gate_count = 0usize;
        let mut ambient_count = 0usize;
        for b in 0..plan.batch_size {
            let has_soft_gate = plan.soft_gate_threshold[b] < 1.0;
            let has_ambient = plan.ambient_active[b] > 0.0;
            assert!(
                !(has_soft_gate && has_ambient),
                "Sample {} has both SoftGate and AmbientFloor",
                b
            );

            if has_soft_gate {
                soft_gate_count += 1;
                assert!(
                    (params.soft_gate_min..=params.soft_gate_max)
                        .contains(&plan.soft_gate_threshold[b]),
                    "Sample {} soft_gate_threshold={} out of range",
                    b,
                    plan.soft_gate_threshold[b]
                );
                assert!(
                    (params.soft_gate_atten_min..=params.soft_gate_atten_max)
                        .contains(&plan.soft_gate_atten[b]),
                    "Sample {} soft_gate_atten={} out of range",
                    b,
                    plan.soft_gate_atten[b]
                );
            } else if has_ambient {
                ambient_count += 1;
                assert_eq!(plan.ambient_active[b], 1.0);
                assert!(
                    (params.ambient_floor_min..=params.ambient_floor_max)
                        .contains(&plan.ambient_floor[b]),
                    "Sample {} ambient_floor={} out of range",
                    b,
                    plan.ambient_floor[b]
                );
            }
        }
        assert!(
            soft_gate_count > 0 && ambient_count > 0,
            "Expected both SoftGate ({}) and AmbientFloor ({}) to activate across 64 samples",
            soft_gate_count,
            ambient_count
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_spec_mask_bounds() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);
        assert_eq!(plan.freq_mask_ranges.len(), 64);
        assert_eq!(plan.time_mask_ranges.len(), 64);
        assert!(plan.any_spec_mask);

        let mut active_freq = 0usize;
        let mut active_time = 0usize;
        for (b, &(f0, width)) in plan.freq_mask_ranges.iter().enumerate() {
            assert!(
                f0 + width <= plan.n_mels,
                "Sample {} freq mask ({}, {}) exceeds n_mels={}",
                b,
                f0,
                width,
                plan.n_mels
            );
            assert!(
                width <= params.max_freq_mask.min(plan.n_mels / 4),
                "Sample {} freq width {} exceeds bound",
                b,
                width
            );
            if width > 0 {
                active_freq += 1;
            }
        }

        for (b, &(t0, width)) in plan.time_mask_ranges.iter().enumerate() {
            assert!(
                t0 + width <= plan.n_frames,
                "Sample {} time mask ({}, {}) exceeds n_frames={}",
                b,
                t0,
                width,
                plan.n_frames
            );
            assert!(
                width <= params.max_time_mask.min(plan.n_frames / 4),
                "Sample {} time width {} exceeds bound",
                b,
                width
            );
            if width > 0 {
                active_time += 1;
            }
        }

        assert!(
            active_freq > 0 && active_time > 0,
            "Expected non-zero freq ({}) and time ({}) masks across 64 samples",
            active_freq,
            active_time
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_inverted_intervals() {
        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.noise_floor_prob_pct = 100;
        params.soft_gate_min = 0.32;
        params.soft_gate_max = 0.12;
        params.soft_gate_atten_min = 0.55;
        params.soft_gate_atten_max = 0.15;
        params.ambient_floor_min = 0.24;
        params.ambient_floor_max = 0.05;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        assert_eq!(plan.batch_size, 32);
        let mut soft_gate_count = 0usize;
        let mut ambient_count = 0usize;
        for b in 0..32 {
            if plan.soft_gate_threshold[b] < 1.0 {
                soft_gate_count += 1;
                assert!(
                    (0.12..=0.32).contains(&plan.soft_gate_threshold[b]),
                    "Sample {} swapped soft_gate_threshold={} out of [0.12, 0.32]",
                    b,
                    plan.soft_gate_threshold[b]
                );
                assert!(
                    (0.15..=0.55).contains(&plan.soft_gate_atten[b]),
                    "Sample {} swapped soft_gate_atten={} out of [0.15, 0.55]",
                    b,
                    plan.soft_gate_atten[b]
                );
            } else if plan.ambient_active[b] > 0.0 {
                ambient_count += 1;
                assert!(
                    (0.05..=0.24).contains(&plan.ambient_floor[b]),
                    "Sample {} swapped ambient_floor={} out of [0.05, 0.24]",
                    b,
                    plan.ambient_floor[b]
                );
            } else {
                panic!(
                    "Sample {} had neither SoftGate nor AmbientFloor despite noise_floor_prob_pct=100",
                    b
                );
            }
        }
        assert!(
            soft_gate_count > 0 && ambient_count > 0,
            "Both inverted-interval branches must execute (soft_gate={}, ambient={})",
            soft_gate_count,
            ambient_count
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_non_finite_intervals() {
        let mut nan_params = SpecAugmentParams::training_defaults(80.0);
        nan_params.noise_floor_prob_pct = 100;
        nan_params.soft_gate_min = f32::NAN;
        nan_params.soft_gate_max = f32::INFINITY;
        nan_params.soft_gate_atten_min = f32::NEG_INFINITY;
        nan_params.soft_gate_atten_max = f32::NAN;
        nan_params.ambient_floor_min = f32::NAN;
        nan_params.ambient_floor_max = f32::NAN;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan_nan = BatchAugmentPlan::sample(32, 128, 128, &nan_params, &mut rng);

        let mut soft_gate_count = 0usize;
        let mut ambient_count = 0usize;
        for b in 0..32 {
            if plan_nan.ambient_active[b] == 0.0 {
                soft_gate_count += 1;
                // NaN min -> default_lo (0.12); +Inf max -> clamped max_bound (1.0)
                assert!(
                    (0.12..=1.0).contains(&plan_nan.soft_gate_threshold[b]),
                    "Sample {} degraded soft_gate_threshold={} out of [0.12, 1.0]",
                    b,
                    plan_nan.soft_gate_threshold[b]
                );
                // -Inf min -> clamped min_bound (0.0); NaN max -> default_hi (0.55)
                assert!(
                    (0.0..=0.55).contains(&plan_nan.soft_gate_atten[b]),
                    "Sample {} degraded soft_gate_atten={} out of [0.0, 0.55]",
                    b,
                    plan_nan.soft_gate_atten[b]
                );
            } else if plan_nan.ambient_active[b] == 1.0 {
                ambient_count += 1;
                // Both NaN -> defaults [0.05, 0.24]
                assert!(
                    (0.05..=0.24).contains(&plan_nan.ambient_floor[b]),
                    "Sample {} degraded ambient_floor={} out of default [0.05, 0.24]",
                    b,
                    plan_nan.ambient_floor[b]
                );
            } else {
                panic!(
                    "Sample {} had unexpected ambient_active={} under NaN intervals",
                    b, plan_nan.ambient_active[b]
                );
            }
        }
        assert!(
            soft_gate_count > 0 && ambient_count > 0,
            "NaN-interval fallback must activate both SoftGate ({}) and AmbientFloor ({})",
            soft_gate_count,
            ambient_count
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_probabilities_over_100() {
        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.tilt_prob_pct = 150;
        params.noise_floor_prob_pct = 200;
        params.spec_mask_prob_pct = 120;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        assert_eq!(plan.batch_size, 32);
        assert!(plan.any_tilt);
        assert!(
            plan.tilt_db
                .iter()
                .all(|&t| t.is_finite() && t != 0.0 && t.abs() <= params.max_tilt_db),
            "tilt_prob_pct > 100 must cap to 100% activation across all 32 samples"
        );
        assert!(plan.any_soft_gate && plan.any_ambient);
        for b in 0..32 {
            let soft_gate_active = plan.soft_gate_threshold[b] < 1.0;
            let ambient_active = plan.ambient_active[b] == 1.0;
            assert!(
                soft_gate_active ^ ambient_active,
                "noise_floor_prob_pct > 100 must activate SoftGate or AmbientFloor exclusively for sample {}",
                b
            );
        }
        assert!(plan.any_spec_mask);
        let spec_active = (0..32)
            .filter(|&b| plan.freq_mask_ranges[b].1 > 0 || plan.time_mask_ranges[b].1 > 0)
            .count();
        assert!(
            spec_active >= MIN_NONZERO_SPEC_MASKS_AT_100_PCT,
            "spec_mask_prob_pct > 100 must cap to 100% draw activation, got {}/32 non-zero masks",
            spec_active
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_degenerate_top_db() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for bad_top_db in [0.0_f32, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut params = SpecAugmentParams::training_defaults(bad_top_db);
            params.tilt_prob_pct = 100;
            let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

            assert_eq!(plan.batch_size, 32);
            assert!(
                !plan.any_tilt,
                "degenerate top_db={} must disable spectral tilt",
                bad_top_db
            );
            assert!(
                !plan.any_soft_gate && !plan.any_ambient,
                "degenerate top_db={} must disable noise-floor sampling",
                bad_top_db
            );
            assert!(
                plan.tilt_db.iter().all(|&t| t == 0.0),
                "degenerate top_db={} must yield all-zero tilt_db",
                bad_top_db
            );
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_max_tilt_db() {
        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.tilt_prob_pct = 100;
        params.max_tilt_db = -3.0; // Negative, should use abs()

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
        assert!(
            plan.any_tilt,
            "negative max_tilt_db must still activate tilt via abs()"
        );
        for (b, &tilt) in plan.tilt_db.iter().enumerate() {
            assert!(
                tilt.is_finite() && tilt != 0.0 && tilt.abs() <= 3.0,
                "Sample {} tilt={} invalid for max_tilt_db=-3.0",
                b,
                tilt
            );
        }

        // Zero and non-finite max_tilt_db disable tilt
        for bad_tilt in [0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            params.max_tilt_db = bad_tilt;
            let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
            assert!(
                !plan.any_tilt,
                "bad max_tilt_db={} must disable tilt",
                bad_tilt
            );
            assert!(
                plan.tilt_db.iter().all(|&x| x == 0.0),
                "bad max_tilt_db={} must yield all-zero tilts",
                bad_tilt
            );
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_zero_probabilities_produce_inactive_plan() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut zero_prob = SpecAugmentParams::training_defaults(80.0);
        zero_prob.tilt_prob_pct = 0;
        zero_prob.noise_floor_prob_pct = 0;
        zero_prob.spec_mask_prob_pct = 0;

        let plan_zero = BatchAugmentPlan::sample(32, 128, 128, &zero_prob, &mut rng);
        assert!(!plan_zero.any_tilt);
        assert!(!plan_zero.any_soft_gate);
        assert!(!plan_zero.any_ambient);
        assert!(!plan_zero.any_spec_mask);
        assert!(plan_zero.tilt_db.iter().all(|&x| x == 0.0));
        assert!(plan_zero.soft_gate_threshold.iter().all(|&x| x == 1.0));
        assert!(plan_zero.ambient_active.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_noise_floor_val() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let cases = [
            (f32::NAN, 0.0_f32),
            (f32::INFINITY, 0.0_f32),
            (f32::NEG_INFINITY, 0.0_f32),
            (-0.5_f32, 0.0_f32),
            (1.5_f32, 1.0_f32),
            (0.25_f32, 0.25_f32),
        ];

        for (raw, expected) in cases {
            let mut params = SpecAugmentParams::training_defaults(80.0);
            params.noise_floor_val = raw;
            let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
            assert_eq!(
                plan.noise_floor_val, expected,
                "noise_floor_val={} must degrade to {}",
                raw, expected
            );
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_host_footprint() {
        // Measure real host allocations from BatchAugmentPlan::sample + production packed upload Vec
        let batch_size = 64;
        let n_mels = 128;
        let n_frames = 128;
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng);
        assert!(plan.any_tilt && plan.any_soft_gate && plan.any_ambient && plan.any_spec_mask);

        let mut packed = Vec::new();
        assert!(push_tilt_scales(
            &mut packed,
            &plan.tilt_db,
            batch_size,
            params.top_db
        ));
        push_soft_gate_params(&mut packed, &plan, batch_size);
        push_ambient_params(&mut packed, &plan, batch_size);
        assert!(push_spec_masks(
            &mut packed,
            &plan,
            batch_size,
            n_mels,
            n_frames
        ));

        let f32_size = std::mem::size_of::<f32>();
        let range_size = std::mem::size_of::<(usize, usize)>();

        let plan_bytes = std::mem::size_of::<BatchAugmentPlan>()
            + (plan.tilt_db.capacity()
                + plan.soft_gate_threshold.capacity()
                + plan.soft_gate_atten.capacity()
                + plan.ambient_floor.capacity()
                + plan.ambient_active.capacity())
                * f32_size
            + (plan.freq_mask_ranges.capacity() + plan.time_mask_ranges.capacity()) * range_size;
        let packed_bytes = packed.capacity() * f32_size;
        let total_bytes = plan_bytes + packed_bytes;

        assert!(
            packed_bytes > 0,
            "Packed host upload buffer must be non-empty when all stages are active"
        );
        assert!(
            total_bytes <= MAX_AUX_HOST_BYTES_B64,
            "Measured host footprint {} bytes (plan={}, packed={}) exceeds 128 KB",
            total_bytes,
            plan_bytes,
            packed_bytes
        );
    }

    #[test]
    fn test_build_spectral_tilt_ramp_shape() {
        let device = Device::flex();
        let ramp = build_spectral_tilt_ramp(128, &device);
        assert_eq!(ramp.dims(), [1, 1, 128, 1]);
    }

    #[test]
    fn test_build_spectral_tilt_ramp_values() {
        let device = Device::flex();
        let ramp = build_spectral_tilt_ramp(128, &device);
        let data = ramp.into_data().try_to_vec::<f32>().unwrap();

        assert_relative_eq!(data[0], -1.0, epsilon = 1e-6);
        let mid_val = 2.0 * 63.0 / 127.0 - 1.0;
        assert_relative_eq!(data[63], mid_val, epsilon = 1e-6);
        assert_relative_eq!(data[127], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_build_spectral_tilt_ramp_degenerate_dimensions() {
        let device = Device::flex();

        let ramp = build_spectral_tilt_ramp(1, &device);
        let data = ramp.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(data, vec![0.0]);

        let ramp_zero = build_spectral_tilt_ramp(0, &device);
        assert_eq!(ramp_zero.dims()[2], 0);
    }

    #[test]
    fn test_apply_spectral_tilt_batch_parity_vs_cpu_reference() {
        assert_spectral_tilt_parity_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_apply_spectral_tilt_batch_parity_vs_cpu_reference_gpu() {
        let gpu = shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU spectral tilt parity test");
        assert_spectral_tilt_parity_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_apply_spectral_tilt_batch_generalized_shapes() {
        let device = Device::flex();

        // F == 1 degrades to sanitized clamp
        let mel_f1 = Tensor::<4>::from_floats([[[[0.3, 0.7, 0.9]]]], &device);
        let result_f1 = apply_spectral_tilt_batch(mel_f1, &[5.0], 80.0, None);
        assert_eq!(
            result_f1.into_data().try_to_vec::<f32>().unwrap(),
            vec![0.3, 0.7, 0.9]
        );

        // F == 2 exact -1.0/+1.0 ramp endpoints
        let mel_f2 = Tensor::<4>::from_floats([[[[0.5, 0.5], [0.5, 0.5]]]], &device);
        let result_f2 = apply_spectral_tilt_batch(mel_f2, &[80.0], 80.0, None);
        assert_eq!(
            result_f2.into_data().try_to_vec::<f32>().unwrap(),
            vec![0.0, 0.0, 1.0, 1.0]
        );

        // F != 128 dynamic ramp fallback (mismatched 128-bin ramp and wrong-batch-dim ramp)
        let mismatched_ramp = build_spectral_tilt_ramp(128, &device);
        let mel_f64 = Tensor::<4>::ones([2, 1, 64, 10], &device).mul_scalar(0.5);
        let result_f64_data = apply_spectral_tilt_batch(
            mel_f64.clone(),
            &[20.0, -20.0],
            80.0,
            Some(&mismatched_ramp),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        assert_relative_eq!(result_f64_data[0], 0.25, epsilon = 1e-5);
        assert_relative_eq!(result_f64_data[63 * 10], 0.75, epsilon = 1e-5);
        assert_relative_eq!(result_f64_data[64 * 10], 0.75, epsilon = 1e-5);
        assert_relative_eq!(result_f64_data[64 * 10 + 63 * 10], 0.25, epsilon = 1e-5);

        let wrong_shape_ramp = Tensor::<4>::zeros([2, 1, 64, 1], &device);
        let result_fallback =
            apply_spectral_tilt_batch(mel_f64, &[20.0, -20.0], 80.0, Some(&wrong_shape_ramp));
        assert_eq!(
            result_fallback.into_data().try_to_vec::<f32>().unwrap(),
            result_f64_data
        );
    }

    #[test]
    fn test_apply_spectral_tilt_batch_sanitizes_inputs_and_invalid_top_db() {
        let device = Device::flex();
        let mel_invalid =
            Tensor::<4>::from_floats([[[[f32::NAN, f32::INFINITY], [0.9, 1.1]]]], &device);
        let result_zero = apply_spectral_tilt_batch(mel_invalid.clone(), &[50.0], 0.0, None);
        assert_eq!(
            result_zero.into_data().try_to_vec::<f32>().unwrap(),
            vec![0.0, 0.0, 0.9, 1.0]
        );
        let result_nan = apply_spectral_tilt_batch(mel_invalid, &[50.0], f32::NAN, None);
        assert_eq!(
            result_nan.into_data().try_to_vec::<f32>().unwrap(),
            vec![0.0, 0.0, 0.9, 1.0]
        );
    }

    #[test]
    fn test_apply_noise_floor_batch_parity_vs_cpu_reference() {
        assert_noise_floor_parity_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_apply_noise_floor_batch_parity_vs_cpu_reference_gpu() {
        let gpu = shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU noise-floor parity test");
        assert_noise_floor_parity_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_apply_noise_floor_batch_softgate_peak_preservation_and_safe_degradation() {
        let device = Device::flex();

        let n_mels = 8;
        let n_frames = 4;
        let mel_data: Vec<f32> = (0..n_mels * n_frames)
            .map(|i| [0.2, 0.5, 0.7, 0.9][i % 4])
            .collect();
        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data.clone(), [1, 1, n_mels, n_frames]),
            &device,
        );

        // Precomputed SoftGate constants for gate=0.5, atten=0.3:
        // v=0.2 -> ratio=0.4, gain=0.3 + 0.7*0.4 = 0.58 -> 0.2 * 0.58 = 0.116
        // v in {0.5, 0.7, 0.9} >= gate -> gain=1.0 (exact peak preservation)
        let expected_row = [0.116_f32, 0.5, 0.7, 0.9];
        let mut plan = BatchAugmentPlan::identity(1, n_mels, n_frames);
        plan.soft_gate_threshold[0] = 0.5;
        plan.soft_gate_atten[0] = 0.3;
        plan.any_soft_gate = true;

        let result_data = apply_noise_floor_batch(mel_batch.clone(), &plan, 80.0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, &actual) in result_data.iter().enumerate() {
            assert_relative_eq!(actual, expected_row[i % 4], epsilon = 1e-5);
        }

        // Invalid top_db <= 0.0 and NaN degrade cleanly to sanitized input
        let mut amb_plan = BatchAugmentPlan::identity(1, n_mels, n_frames);
        amb_plan.ambient_floor[0] = 0.2;
        amb_plan.ambient_active[0] = 1.0;
        amb_plan.any_ambient = true;

        let res_zero = apply_noise_floor_batch(mel_batch.clone(), &amb_plan, 0.0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(res_zero, mel_data);

        let res_nan = apply_noise_floor_batch(mel_batch, &plan, f32::NAN)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(res_nan, mel_data);

        // Pre-existing NaN/Inf/out-of-range inputs sanitize to [0, 1] before AmbientFloor lift:
        // 0.0 lifted by floor=0.2 at top_db=80 -> 0.2 + log10(1 + 10^-1.6)/8 ≈ 0.20134
        // 1.0 lifted by floor=0.2 -> clamped to 1.0
        let dirty = Tensor::<4>::from_floats([[[[f32::NAN, f32::INFINITY, -0.4, 1.4]]]], &device);
        let clean = apply_noise_floor_batch(dirty, &amb_plan, 80.0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_zero_lifted = 0.2_f32 + (1.0_f32 + 10.0_f32.powf(-1.6)).log10() / 8.0;
        assert_relative_eq!(clean[0], expected_zero_lifted, epsilon = 1e-4);
        assert_relative_eq!(clean[1], expected_zero_lifted, epsilon = 1e-4);
        assert_relative_eq!(clean[2], expected_zero_lifted, epsilon = 1e-4);
        assert_relative_eq!(clean[3], 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_apply_spec_augment_batch_parity_vs_cpu_reference() {
        assert_spec_augment_parity_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_apply_spec_augment_batch_parity_vs_cpu_reference_gpu() {
        let gpu = shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU SpecAugment parity test");
        assert_spec_augment_parity_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_apply_spec_augment_batch_non_zero_floor_and_input_sanitization() {
        let device = Device::flex();
        let n_mels = 16;
        let n_frames = 16;
        let mel_data: Vec<f32> = (0..n_mels * n_frames)
            .map(|i| ((i % 100) as f32) / 100.0)
            .collect();

        let floor = 0.15_f32;
        let mut plan = BatchAugmentPlan::identity(1, n_mels, n_frames);
        plan.freq_mask_ranges = vec![(4, 3)];
        plan.time_mask_ranges = vec![(6, 4)];
        plan.noise_floor_val = floor;
        plan.any_spec_mask = true;

        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data.clone(), [1, 1, n_mels, n_frames]),
            &device,
        );
        let actual = apply_spec_augment_batch(mel_batch, &plan)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        for f in 0..n_mels {
            for t in 0..n_frames {
                let idx = f * n_frames + t;
                let masked = (4..7).contains(&f) || (6..10).contains(&t);
                let expected = if masked { floor } else { mel_data[idx] };
                assert_relative_eq!(actual[idx], expected, epsilon = 1e-5);
            }
        }

        // Pre-existing NaN sanitizes to 0.0 while valid bins preserve exact 0.5
        let dirty = Tensor::<4>::from_floats([[[[f32::NAN, 0.5, 0.5, 0.5]; 4]]], &device);
        let plan_dirty = BatchAugmentPlan::identity(1, 4, 4);
        let sanitized = apply_spec_augment_batch(dirty, &plan_dirty)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_sanitized = [0.0, 0.5, 0.5, 0.5].repeat(4);
        assert_eq!(sanitized, expected_sanitized);
    }

    #[test]
    fn test_apply_spec_augment_batch_tiny_dimension_edge_cases() {
        let device = Device::flex();

        // n_mels < 4 skips masking
        let mel_tiny_f = Tensor::<4>::from_floats([[[[0.5, 0.7, 0.9]]]], &device);
        let mut plan_tiny_f = BatchAugmentPlan::identity(1, 1, 3);
        plan_tiny_f.freq_mask_ranges = vec![(0, 1)];
        plan_tiny_f.time_mask_ranges = vec![(0, 1)];
        plan_tiny_f.any_spec_mask = true;
        assert_eq!(
            apply_spec_augment_batch(mel_tiny_f, &plan_tiny_f)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![0.5, 0.7, 0.9]
        );

        // n_frames < 4 skips masking
        let mel_tiny_t = Tensor::<4>::from_floats([[[[0.3], [0.5], [0.7], [0.9], [1.0]]]], &device);
        let mut plan_tiny_t = BatchAugmentPlan::identity(1, 5, 1);
        plan_tiny_t.freq_mask_ranges = vec![(0, 2)];
        plan_tiny_t.time_mask_ranges = vec![(0, 1)];
        plan_tiny_t.any_spec_mask = true;
        assert_eq!(
            apply_spec_augment_batch(mel_tiny_t, &plan_tiny_t)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![0.3, 0.5, 0.7, 0.9, 1.0]
        );

        // F == 4, T == 4 activates masking
        let mel_4x4 = Tensor::<4>::ones([1, 1, 4, 4], &device).mul_scalar(0.5);
        let mut plan_4x4 = BatchAugmentPlan::identity(1, 4, 4);
        plan_4x4.freq_mask_ranges = vec![(1, 1)];
        plan_4x4.time_mask_ranges = vec![(2, 1)];
        plan_4x4.any_spec_mask = true;

        let result_4x4_data = apply_spec_augment_batch(mel_4x4, &plan_4x4)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut expected_4x4 = vec![0.5; 16];
        for idx in [4, 5, 6, 7, 2, 10, 14] {
            expected_4x4[idx] = 0.0;
        }
        assert_eq!(result_4x4_data, expected_4x4);
    }

    #[test]
    fn test_apply_batch_spectrogram_augment_sanitizes_inputs_and_runs_pipeline() {
        let device = Device::flex();
        let mel_batch = Tensor::<4>::from_floats(
            [
                [[
                    [f32::NAN, 0.5, f32::INFINITY, 0.3],
                    [f32::NEG_INFINITY, -0.1, 1.5, 0.7],
                    [0.2, 0.4, 0.6, 0.8],
                    [0.1, 0.3, 0.5, 0.9],
                ]],
                [[
                    [0.2, 0.4, 0.6, 0.8],
                    [0.1, 0.3, 0.5, 0.9],
                    [0.4, 0.5, 0.6, 0.7],
                    [0.3, 0.4, 0.5, 0.6],
                ]],
            ],
            &device,
        );

        let mut plan = BatchAugmentPlan::identity(2, 4, 4);
        plan.tilt_db = vec![1.0, -1.0];
        plan.any_tilt = true;
        plan.soft_gate_threshold = vec![0.3, 1.0];
        plan.soft_gate_atten = vec![0.5, 1.0];
        plan.any_soft_gate = true;
        plan.freq_mask_ranges = vec![(0, 0), (1, 1)];
        plan.time_mask_ranges = vec![(1, 1), (0, 0)];
        plan.any_spec_mask = true;

        let freq_ramp = build_spectral_tilt_ramp(4, &device);
        let result = apply_batch_spectrogram_augment(mel_batch, &plan, 80.0, Some(&freq_ramp));
        let result_data = result.to_data().try_to_vec::<f32>().unwrap();
        assert!(result_data
            .iter()
            .all(|&val| val.is_finite() && (0.0..=1.0).contains(&val)));
        assert!(!result.is_tracked());

        // Sample 0: time column t=1 is masked to 0.0; unmasked (f=3, t=3) received +1.0/80 tilt
        for f in 0..4 {
            assert_eq!(result_data[f * 4 + 1], 0.0);
        }
        assert_relative_eq!(result_data[3 * 4 + 3], 0.9 + 1.0 / 80.0, epsilon = 1e-5);
        // Sample 0: (f=0, t=0) started as NaN -> sanitized to 0.0 -> tilted by -1/80 -> clamped 0.0
        assert_eq!(result_data[0], 0.0);
        // Sample 1: freq row f=1 is masked to 0.0; unmasked (f=0, t=3) received +1.0/80 tilt
        for t in 0..4 {
            assert_eq!(result_data[16 + 4 + t], 0.0);
        }
        assert_relative_eq!(result_data[16 + 3], 0.8 + 1.0 / 80.0, epsilon = 1e-5);

        // Autodiff device: tracked input is detached and produces untracked output
        let autodiff_device = Device::flex().autodiff();
        let mel_autodiff = Tensor::<4>::ones([1, 1, 4, 4], &autodiff_device)
            .mul_scalar(0.5)
            .require_grad();
        let mut plan_ad = BatchAugmentPlan::identity(1, 4, 4);
        plan_ad.tilt_db = vec![0.5];
        plan_ad.any_tilt = true;
        let freq_ramp_ad = build_spectral_tilt_ramp(4, &autodiff_device);
        let result_ad =
            apply_batch_spectrogram_augment(mel_autodiff, &plan_ad, 80.0, Some(&freq_ramp_ad));
        assert!(!result_ad.is_tracked());
        assert!(!result_ad.is_require_grad());
    }

    #[test]
    fn test_batch_augment_plan_sample_statistical_activation_rates() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n_batches = 3000;
        let batch_size = 32;
        let n_mels = 128;
        let n_frames = 128;

        let mut tilt_active_count = 0;
        let mut noise_floor_active_count = 0;
        let mut soft_gate_count = 0;
        let mut ambient_floor_count = 0;
        let mut spec_augment_active_count = 0;

        for _ in 0..n_batches {
            let plan = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng);

            for b in 0..batch_size {
                if plan.tilt_db[b] != 0.0 {
                    tilt_active_count += 1;
                }
                if plan.soft_gate_threshold[b] < 1.0 {
                    noise_floor_active_count += 1;
                    soft_gate_count += 1;
                }
                if plan.ambient_active[b] != 0.0 {
                    noise_floor_active_count += 1;
                    ambient_floor_count += 1;
                }
                if plan.freq_mask_ranges[b].1 > 0 || plan.time_mask_ranges[b].1 > 0 {
                    spec_augment_active_count += 1;
                }
            }
        }

        let total_samples = (n_batches * batch_size) as f64;
        let tilt_rate = tilt_active_count as f64 / total_samples;
        let noise_floor_rate = noise_floor_active_count as f64 / total_samples;
        let spec_augment_rate = spec_augment_active_count as f64 / total_samples;
        let soft_gate_ratio = soft_gate_count as f64 / noise_floor_active_count as f64;
        let ambient_ratio = ambient_floor_count as f64 / noise_floor_active_count as f64;

        let tolerance = 0.03;
        assert_relative_eq!(tilt_rate, 0.50, epsilon = tolerance);
        assert_relative_eq!(noise_floor_rate, 0.40, epsilon = tolerance);
        assert_relative_eq!(spec_augment_rate, 0.30, epsilon = tolerance);
        assert_relative_eq!(soft_gate_ratio, 0.50, epsilon = tolerance);
        assert_relative_eq!(ambient_ratio, 0.50, epsilon = tolerance);
    }

    #[test]
    fn test_apply_batch_spectrogram_augment_3stage_parity_and_order() {
        assert_3stage_parity_and_order_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_apply_batch_spectrogram_augment_3stage_parity_gpu() {
        let gpu = shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU 3-stage parity test");
        assert_3stage_parity_and_order_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_apply_batch_spectrogram_augment_extreme_tilt_and_subnormal_top_db_no_nan() {
        let device = Device::flex();
        // Odd n_mels = 127 ensures exact 0.0 center ramp bin where +/-Inf * 0.0 would create NaN
        let n_mels = 127;
        let n_frames = 8;
        let mel = Tensor::<4>::ones([2, 1, n_mels, n_frames], &device).mul_scalar(0.5);

        // Extreme finite tilt_db with normal top_db: ends saturate to 0.0/1.0, center bin stays exact 0.5
        let data_extreme =
            apply_spectral_tilt_batch(mel.clone(), &[f32::MAX, -f32::MAX], 0.5, None)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        assert!(
            data_extreme
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "Extreme finite tilt_db must not leak NaN on odd n_mels"
        );
        let plane = n_mels * n_frames;
        let center_row = 63 * n_frames;
        let last_row = 126 * n_frames;
        assert_relative_eq!(data_extreme[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(data_extreme[center_row], 0.5, epsilon = 1e-6);
        assert_relative_eq!(data_extreme[last_row], 1.0, epsilon = 1e-6);
        assert_relative_eq!(data_extreme[plane], 1.0, epsilon = 1e-6);
        assert_relative_eq!(data_extreme[plane + center_row], 0.5, epsilon = 1e-6);
        assert_relative_eq!(data_extreme[plane + last_row], 0.0, epsilon = 1e-6);

        // Subnormal positive top_db (1.0 / top_db overflows to +Inf) degrades cleanly to exact 0.5
        let mut plan = BatchAugmentPlan::identity(2, n_mels, n_frames);
        plan.tilt_db = vec![0.0, 2.0];
        plan.any_tilt = true;
        plan.ambient_floor = vec![0.2, 0.2];
        plan.ambient_active = vec![1.0, 1.0];
        plan.any_ambient = true;

        let data_subnormal = apply_batch_spectrogram_augment(mel, &plan, 1e-40_f32, None)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            data_subnormal
                .iter()
                .all(|&v| v.is_finite() && (v - 0.5).abs() <= 1e-6),
            "Subnormal positive top_db must degrade cleanly to untouched 0.5"
        );
    }

    #[test]
    fn test_nan_inf_sanitization_exact_cpu() {
        assert_nan_inf_sanitization_exact_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_nan_inf_sanitization_exact_gpu() {
        let gpu =
            shared_test_wgpu_device().expect("WGPU GPU adapter required for GPU sanitization test");
        assert_nan_inf_sanitization_exact_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_batch_augment_plan_and_augmentation_determinism_and_cross_device_drift() {
        let params = SpecAugmentParams::training_defaults(80.0);
        let batch_size = 4;
        let n_mels = 128;
        let n_frames = 128;
        let seed = 12345u64;

        let mut rng1 = ChaCha8Rng::seed_from_u64(seed);
        let plan1 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng1);
        let mut rng2 = ChaCha8Rng::seed_from_u64(seed);
        let plan2 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng2);
        assert_eq!(
            plan1, plan2,
            "Identical seed must produce identical BatchAugmentPlan"
        );

        let mut rng3 = ChaCha8Rng::seed_from_u64(seed + 1);
        let plan3 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng3);
        assert_ne!(
            plan1, plan3,
            "Different seeds must produce different BatchAugmentPlans"
        );

        let device_cpu = Device::flex();
        let input_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| (i as f32 * 0.001).sin() * 0.5 + 0.5)
            .collect();
        let mel_batch_cpu = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device_cpu,
        );
        let freq_ramp = build_spectral_tilt_ramp(n_mels, &device_cpu);

        let data_a = apply_batch_spectrogram_augment(
            mel_batch_cpu.clone(),
            &plan1,
            params.top_db,
            Some(&freq_ramp),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        let data_b = apply_batch_spectrogram_augment(
            mel_batch_cpu.clone(),
            &plan2,
            params.top_db,
            Some(&freq_ramp),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        assert_eq!(
            data_a, data_b,
            "Same seed + same device must produce bit-identical augmented tensors"
        );

        let data_c =
            apply_batch_spectrogram_augment(mel_batch_cpu, &plan3, params.top_db, Some(&freq_ramp))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        let different_count = data_a
            .iter()
            .zip(data_c.iter())
            .filter(|(a, c)| (*a - *c).abs() > 1e-6)
            .count();
        assert!(
            different_count > 0,
            "Different seeds must produce different augmented outputs"
        );
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_batch_augment_cross_device_cpu_vs_gpu_drift() {
        let device_cpu = Device::flex();
        let device_gpu = shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for CPU-vs-GPU augmentation drift test");

        let params = SpecAugmentParams::training_defaults(80.0);
        let batch_size = 4;
        let n_mels = 128;
        let n_frames = 128;
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let plan = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng);

        let input_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| (i as f32 * 0.001).sin() * 0.5 + 0.5)
            .collect();

        let mel_cpu = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device_cpu,
        );
        let ramp_cpu = build_spectral_tilt_ramp(n_mels, &device_cpu);
        let data_cpu =
            apply_batch_spectrogram_augment(mel_cpu, &plan, params.top_db, Some(&ramp_cpu))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

        let mel_gpu = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data, [batch_size, 1, n_mels, n_frames]),
            &device_gpu,
        );
        let ramp_gpu = build_spectral_tilt_ramp(n_mels, &device_gpu);
        let data_gpu =
            apply_batch_spectrogram_augment(mel_gpu, &plan, params.top_db, Some(&ramp_gpu))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

        let max_drift = data_cpu
            .iter()
            .zip(data_gpu.iter())
            .map(|(c, g)| (c - g).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_drift <= MAX_PARITY_ERR,
            "CPU vs GPU augmented 1-channel drift {:.6e} exceeds {}",
            max_drift,
            MAX_PARITY_ERR
        );
    }

    #[test]
    fn test_apply_spec_augment_with_rng_can_mask_last_bin_and_frame() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let mut saw_last_freq = false;
        let mut saw_last_time = false;

        for _ in 0..200 {
            let mut mel = Array2::<f32>::from_elem((8, 8), 0.5);
            apply_spec_augment_with_rng(&mut mel, 2, 2, 0.0, &mut rng);
            if mel[[7, 0]] == 0.0 && mel[[7, 7]] == 0.0 {
                saw_last_freq = true;
            }
            if mel[[0, 7]] == 0.0 && mel[[7, 7]] == 0.0 {
                saw_last_time = true;
            }
            if saw_last_freq && saw_last_time {
                break;
            }
        }
        assert!(
            saw_last_freq && saw_last_time,
            "Inclusive upper bound must allow masking last Mel bin ({}) and last time frame ({})",
            saw_last_freq,
            saw_last_time
        );
    }

    #[test]
    fn test_add_background_noise_guards_non_finite_snr_and_input() {
        let valid = vec![0.25f32; 128];
        let out_nan_snr = add_background_noise(&valid, f32::NAN, 25.0);
        assert_eq!(out_nan_snr.len(), 128);
        assert!(out_nan_snr.iter().all(|v| v.is_finite()));

        let out_inf_snr = add_background_noise(&valid, 15.0, f32::INFINITY);
        assert!(out_inf_snr.iter().all(|v| v.is_finite()));

        let mut nan_wave = vec![0.25f32; 128];
        nan_wave[10] = f32::NAN;
        let out_nan_wave = add_background_noise(&nan_wave, 15.0, 25.0);
        assert_eq!(out_nan_wave.len(), 128);
    }

    #[test]
    fn test_apply_batch_spectrogram_augment_mismatched_plan_and_invalid_top_db_still_masks() {
        let device = Device::flex();
        let mel = Tensor::<4>::ones([3, 1, 8, 8], &device).mul_scalar(0.6);

        // Shorter plan (batch_size = 2 vs tensor B = 3) with invalid top_db = -10.0:
        // stages 1-2 degrade safely, stage 3 SpecAugment still masks samples 0..2,
        // and sample 2 defaults to identity.
        let mut plan = BatchAugmentPlan::identity(2, 8, 8);
        plan.tilt_db = vec![3.0, -3.0];
        plan.any_tilt = true;
        plan.freq_mask_ranges = vec![(0, 2), (6, 2)];
        plan.any_spec_mask = true;
        plan.noise_floor_val = 0.0;

        let out = apply_batch_spectrogram_augment(mel, &plan, -10.0, None);
        let vals: Vec<f32> = out.into_data().try_to_vec().unwrap();
        assert!(vals
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        // Sample 0, freq bin 0 masked to 0.0 despite invalid top_db
        assert_eq!(vals[0], 0.0);
        // Sample 1, freq bin 7 masked to 0.0
        assert_eq!(vals[64 + 7 * 8], 0.0);
        // Sample 2 (beyond plan.batch_size) untouched at 0.6
        assert!((vals[128] - 0.6).abs() < 1e-6);
    }
}
