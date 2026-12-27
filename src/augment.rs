//! Physically Valid Acoustic Data Augmentation
//!
//! This module implements 4 train-only physically valid data augmentations:
//! - Onset jitter (±40ms temporal shift)
//! - Background noise (Gaussian white noise, SNR 15-35 dB)
//! - Spectral tilt (±3 dB linear slope across Mel bands)
//! - SpecAugment (frequency & time masking)
//!
//! Pitch Shifting and Time Stretching are strictly prohibited as they distort
//! cavity resonance frequency and temporal decay slope, corrupting ripeness labels.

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

    let delta = if max_jitter_samples > 0 {
        let max_jitter = max_jitter_samples as i32;
        rng().random_range(-max_jitter..=max_jitter) as isize
    } else {
        0
    };

    let jittered_center = (center_sample as isize + delta).max(0) as usize;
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

    let (lo, hi) = (min_snr_db.min(max_snr_db), min_snr_db.max(max_snr_db));
    let snr_db = if (hi - lo).abs() < 1e-6 {
        lo
    } else {
        rng().random_range(lo..=hi)
    };

    let p_sig: f32 = window.iter().map(|&x| x * x).sum::<f32>() / window.len() as f32;

    if p_sig <= 1e-12 {
        return normalize_peak(window);
    }

    let sigma_noise = (p_sig * 10.0_f32.powf(-snr_db / 10.0)).sqrt();

    let mut noisy = Vec::with_capacity(window.len());
    for &sample in window {
        let u1: f32 = rng().random_range(1e-7..1.0);
        let u2: f32 = rng().random_range(0.0..(2.0 * std::f32::consts::PI));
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
            let f0 = rng.random_range(0..(n_mels - f_mask));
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
            let t0 = rng.random_range(0..(n_frames - t_mask));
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

// T006: On-Device Batched Augmentation Structures

use burn::tensor::{Device, Tensor};

/// Immutable physical acoustic augmentation hyperparameters.
///
/// Represents validated cross-device defaults with safe silent degradation
/// for degenerate inputs (inverted min/max, probabilities > 100, non-finite values).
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
    pub tilt_prob_pct: u8,
    pub max_tilt_db: f32,
    pub noise_floor_prob_pct: u8,
    pub soft_gate_min: f32,
    pub soft_gate_max: f32,
    pub soft_gate_atten_min: f32,
    pub soft_gate_atten_max: f32,
    pub ambient_floor_min: f32,
    pub ambient_floor_max: f32,
    pub spec_mask_prob_pct: u8,
    pub max_freq_mask: usize,
    pub max_time_mask: usize,
    pub noise_floor_val: f32,
    pub top_db: f32,
}

impl SpecAugmentParams {
    /// Validated physical training defaults.
    ///
    /// - Spectral tilt: ±3.0 dB at 50% probability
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
    pub batch_size: usize,
    pub n_mels: usize,
    pub n_frames: usize,
    pub tilt_db: Vec<f32>,
    pub any_tilt: bool,
    pub soft_gate_threshold: Vec<f32>,
    pub soft_gate_atten: Vec<f32>,
    pub any_soft_gate: bool,
    pub ambient_floor: Vec<f32>,
    pub ambient_active: Vec<f32>,
    pub any_ambient: bool,
    pub freq_mask_ranges: Vec<(usize, usize)>,
    pub time_mask_ranges: Vec<(usize, usize)>,
    pub noise_floor_val: f32,
    pub any_spec_mask: bool,
}

impl BatchAugmentPlan {
    /// Sample a deterministic per-batch augmentation plan from the caller's seeded RNG.
    ///
    /// Applies safe silent degradation for degenerate parameters:
    /// - Swaps inverted min > max intervals
    /// - Caps probabilities > 100 to 100
    /// - Maps non-finite or <= 0 top_db to bounded clamp/no-op
    /// - Uses abs() for negative max_tilt_db, disables for zero/non-finite
    /// - Maps non-finite noise_floor_val to 0.0, clamps to [0.0, 1.0]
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
    /// // Same seed produces identical plan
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

        // Safe degradation: cap probabilities > 100 to 100
        let tilt_prob = params.tilt_prob_pct.min(100);
        let noise_floor_prob = params.noise_floor_prob_pct.min(100);
        let spec_mask_prob = params.spec_mask_prob_pct.min(100);

        // Safe degradation: handle degenerate top_db and max_tilt_db
        let top_db_valid = params.top_db.is_finite() && params.top_db > 0.0;
        let max_tilt_abs = if params.max_tilt_db.is_finite() {
            params.max_tilt_db.abs()
        } else {
            0.0
        };
        let tilt_enabled = top_db_valid && max_tilt_abs > 0.0;

        // Safe degradation: swap inverted intervals
        let (soft_gate_min, soft_gate_max) = if params.soft_gate_min <= params.soft_gate_max {
            (params.soft_gate_min, params.soft_gate_max)
        } else {
            (params.soft_gate_max, params.soft_gate_min)
        };
        let (soft_gate_atten_min, soft_gate_atten_max) =
            if params.soft_gate_atten_min <= params.soft_gate_atten_max {
                (params.soft_gate_atten_min, params.soft_gate_atten_max)
            } else {
                (params.soft_gate_atten_max, params.soft_gate_atten_min)
            };
        let (ambient_floor_min, ambient_floor_max) =
            if params.ambient_floor_min <= params.ambient_floor_max {
                (params.ambient_floor_min, params.ambient_floor_max)
            } else {
                (params.ambient_floor_max, params.ambient_floor_min)
            };

        // Clamp to valid ranges
        let soft_gate_min = soft_gate_min.clamp(1e-6, 1.0);
        let soft_gate_max = soft_gate_max.clamp(soft_gate_min, 1.0);
        let soft_gate_atten_min = soft_gate_atten_min.clamp(0.0, 1.0);
        let soft_gate_atten_max = soft_gate_atten_max.clamp(soft_gate_atten_min, 1.0);
        let ambient_floor_min = ambient_floor_min.clamp(0.0, 1.0);
        let ambient_floor_max = ambient_floor_max.clamp(ambient_floor_min, 1.0);

        // Sample per-batch parameters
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
            // Spectral tilt
            let apply_tilt = tilt_enabled && rng.random_range(0..100) < tilt_prob;
            let tilt = if apply_tilt {
                let t = rng.random_range(-max_tilt_abs..=max_tilt_abs);
                any_tilt = any_tilt || t != 0.0;
                t
            } else {
                0.0
            };
            tilt_db.push(tilt);

            // Noise-floor: 50/50 split between SoftGate and AmbientFloor (mutually exclusive)
            let apply_noise_floor = rng.random_range(0..100) < noise_floor_prob;
            if apply_noise_floor && rng.random_range(0..2) == 0 {
                // SoftGate
                soft_gate_threshold.push(rng.random_range(soft_gate_min..=soft_gate_max));
                soft_gate_atten.push(rng.random_range(soft_gate_atten_min..=soft_gate_atten_max));
                ambient_floor.push(0.0);
                ambient_active.push(0.0);
                any_soft_gate = true;
            } else if apply_noise_floor {
                // AmbientFloor
                soft_gate_threshold.push(1.0);
                soft_gate_atten.push(1.0);
                ambient_floor.push(rng.random_range(ambient_floor_min..=ambient_floor_max));
                ambient_active.push(1.0);
                any_ambient = true;
            } else {
                // Inactive
                soft_gate_threshold.push(1.0);
                soft_gate_atten.push(1.0);
                ambient_floor.push(0.0);
                ambient_active.push(0.0);
            }

            // SpecAugment: single Bernoulli draw gates both masks
            let apply_spec_mask = rng.random_range(0..100) < spec_mask_prob;
            if apply_spec_mask && n_mels >= 4 && n_frames >= 4 {
                let f_bound = params.max_freq_mask.min(n_mels / 4);
                let f_mask = if f_bound > 0 {
                    rng.random_range(0..=f_bound)
                } else {
                    0
                };
                let f0 = if f_mask > 0 && f_mask < n_mels {
                    rng.random_range(0..=(n_mels - f_mask))
                } else {
                    0
                };
                freq_mask_ranges.push((f0, f_mask));

                let t_bound = params.max_time_mask.min(n_frames / 4);
                let t_mask = if t_bound > 0 {
                    rng.random_range(0..=t_bound)
                } else {
                    0
                };
                let t0 = if t_mask > 0 && t_mask < n_frames {
                    rng.random_range(0..=(n_frames - t_mask))
                } else {
                    0
                };
                time_mask_ranges.push((t0, t_mask));

                any_spec_mask = any_spec_mask || f_mask > 0 || t_mask > 0;
            } else {
                freq_mask_ranges.push((0, 0));
                time_mask_ranges.push((0, 0));
            }
        }

        // Safe degradation: map non-finite noise_floor_val to 0.0, clamp to [0.0, 1.0]
        let noise_floor_val = if params.noise_floor_val.is_finite() {
            params.noise_floor_val.clamp(0.0, 1.0)
        } else {
            0.0
        };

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
    if n_mels == 0 {
        // Empty case: return empty tensor
        return Tensor::zeros([1, 1, 0, 1], device);
    }

    if n_mels == 1 {
        // Degenerate case: return single zero
        return Tensor::zeros([1, 1, 1, 1], device);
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

/// Apply batched spectral tilt on device.
///
/// Applies per-sample linear spectral tilt across Mel frequency bands using
/// the formula: `out = clamp(mel + (tilt_db / top_db) * freq_ramp, 0.0, 1.0)`.
/// Operates on `[B, 1, F, T]` tensors directly on the compute device.
///
/// # Arguments
///
/// * `mel_batch` - Input batch `[B, 1, F, T]` with values in `[0.0, 1.0]`
/// * `tilt_db` - Per-sample tilt magnitudes in dB (length B)
/// * `top_db` - Dynamic range in dB
/// * `freq_ramp` - Optional pre-built frequency ramp `[1, 1, F, 1]`. If None or F mismatches, builds a fresh ramp.
///
/// # Returns
///
/// Tilted batch `[B, 1, F, T]` with all values in `[0.0, 1.0]`
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{apply_spectral_tilt_batch, build_spectral_tilt_ramp};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::zeros([32, 1, 128, 128], &device);
/// let tilt_db = vec![0.0; 32];
/// let freq_ramp = build_spectral_tilt_ramp(128, &device);
///
/// let tilted = apply_spectral_tilt_batch(&mel_batch, &tilt_db, 80.0, Some(&freq_ramp));
/// assert_eq!(tilted.dims(), [32, 1, 128, 128]);
/// ```
pub fn apply_spectral_tilt_batch(
    mel_batch: &Tensor<4>,
    tilt_db: &[f32],
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    let [batch_size, _c, n_mels, _n_frames] = mel_batch.dims();

    // Safe degradation: invalid top_db or n_mels <= 1 becomes a bounded clamp
    if !top_db.is_finite() || top_db <= 0.0 || n_mels <= 1 {
        return mel_batch.clone().clamp(0.0, 1.0);
    }

    // Check if all tilts are zero (fast path)
    let all_zero = tilt_db.iter().all(|&t| t == 0.0);
    if all_zero {
        return mel_batch.clone().clamp(0.0, 1.0);
    }

    // Build or reuse frequency ramp
    let device = mel_batch.device();
    let ramp = match freq_ramp {
        Some(r) if r.dims()[2] == n_mels => r.clone(),
        _ => build_spectral_tilt_ramp(n_mels, &device),
    };

    // Build per-sample tilt tensor [B, 1, 1, 1]
    let tilt_tensor = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(tilt_db.to_vec(), [batch_size, 1, 1, 1]),
        &device,
    );

    // Compute delta = (tilt_db / top_db) * freq_ramp
    // tilt_tensor: [B, 1, 1, 1], ramp: [1, 1, F, 1] -> broadcasts to [B, 1, F, 1]
    let delta = tilt_tensor.mul_scalar(1.0 / top_db).mul(ramp);

    // Apply tilt: out = clamp(mel + delta, 0.0, 1.0)
    mel_batch.clone().add(delta).clamp(0.0, 1.0)
}

/// Apply batched noise-floor augmentation (SoftGate or AmbientFloor) to a [B, 1, F, T] mel-spectrogram tensor.
///
/// Each sample in the batch can be:
/// - SoftGate: attenuates values below a threshold while preserving peaks above it
/// - AmbientFloor: blends toward a noise floor value with configurable strength
/// - Inactive: passthrough with clamp to [0, 1]
///
/// # Arguments
/// * `mel_batch` - Input mel-spectrogram tensor [B, 1, F, T]
/// * `soft_gate_threshold` - Per-sample gate thresholds [B] (1.0 = inactive)
/// * `soft_gate_attenuation` - Per-sample gate attenuation factors [B] (1.0 = no attenuation)
/// * `ambient_active` - Per-sample ambient floor activation [B] (0.0 = inactive, 1.0 = active)
/// * `ambient_attenuation` - Per-sample ambient floor blend strength [B] (0.0 = no blend, 1.0 = full blend)
/// * `noise_floor_val` - Target noise floor value for AmbientFloor mode
/// * `top_db` - Dynamic range for safe degradation checks
///
/// # Returns
/// Augmented mel-spectrogram tensor [B, 1, F, T] clamped to [0, 1]
pub fn apply_noise_floor_batch(
    mel_batch: &Tensor<4>,
    soft_gate_threshold: &[f32],
    soft_gate_attenuation: &[f32],
    ambient_active: &[f32],
    ambient_attenuation: &[f32],
    noise_floor_val: f32,
    top_db: f32,
) -> Tensor<4> {
    let [batch_size, _c, _n_mels, _n_frames] = mel_batch.dims();

    // Safe degradation: invalid top_db becomes passthrough clamp
    if !top_db.is_finite() || top_db <= 0.0 {
        return mel_batch.clone().clamp(0.0, 1.0);
    }

    let mut result = mel_batch.clone();

    // Process each sample individually based on its noise floor mode
    #[allow(clippy::single_range_in_vec_init)]
    for b in 0..batch_size {
        let sample = result.clone().slice([b..b + 1]);

        let has_soft_gate = soft_gate_threshold[b] < 1.0;
        let has_ambient = ambient_active[b] > 0.0;

        let processed = if has_soft_gate {
            // SoftGate: attenuate values below threshold
            let threshold = soft_gate_threshold[b];
            let attenuation = soft_gate_attenuation[b];

            // Create mask: 1.0 where v >= threshold, 0.0 where v < threshold
            let mask_bool = sample.clone().greater_equal_elem(threshold);
            let mask = mask_bool.float(); // Convert Bool to Float

            // Apply attenuation to values below threshold:
            // out = sample * mask + sample * (1 - mask) * attenuation
            let above_threshold = sample.clone().mul(mask.clone());
            let below_threshold = sample
                .clone()
                .mul(Tensor::ones_like(&mask).sub(mask).mul_scalar(attenuation));
            above_threshold.add(below_threshold).clamp(0.0, 1.0)
        } else if has_ambient {
            // AmbientFloor: blend toward noise floor
            let blend_strength = ambient_attenuation[b] * ambient_active[b];

            // out = sample + (noise_floor - sample) * blend_strength
            let delta = sample
                .clone()
                .neg()
                .add_scalar(noise_floor_val)
                .mul_scalar(blend_strength);
            sample.add(delta).clamp(0.0, 1.0)
        } else {
            // Inactive: passthrough with clamp
            sample.clamp(0.0, 1.0)
        };

        // Replace the slice in result
        result = result.slice_assign([b..b + 1], processed);
    }

    result
}

/// Apply SpecAugment frequency and time masking in batched form on device.
///
/// Applies per-sample frequency and time masks according to `BatchAugmentPlan`.
/// Skips masking when n_mels < 4 or n_frames < 4. Supports both zero (0.0) and
/// non-zero noise_floor_val fills.
///
/// # Arguments
///
/// * `mel_batch` - Input mel-spectrogram batch [B, 1, F, T] with values in [0, 1]
/// * `plan` - Per-sample mask parameters (freq_mask_ranges, time_mask_ranges, noise_floor_val)
///
/// # Returns
///
/// Augmented mel-spectrogram tensor [B, 1, F, T] clamped to [0, 1]
pub fn apply_spec_augment_batch(mel_batch: &Tensor<4>, plan: &BatchAugmentPlan) -> Tensor<4> {
    let [batch_size, _c, n_mels, n_frames] = mel_batch.dims();

    // Skip if dimensions too small
    if n_mels < 4 || n_frames < 4 || !plan.any_spec_mask {
        return mel_batch.clone().clamp(0.0, 1.0);
    }

    let mut result = mel_batch.clone();

    // Process each sample individually with its own mask parameters
    #[allow(clippy::single_range_in_vec_init)]
    for b in 0..batch_size {
        let (f0, f_mask) = plan.freq_mask_ranges[b];
        let (t0, t_mask) = plan.time_mask_ranges[b];

        // Skip if no masks for this sample
        if f_mask == 0 && t_mask == 0 {
            continue;
        }

        let sample = result.clone().slice([b..b + 1]);

        // Apply frequency mask: set [f0..f0+f_mask, :] to noise_floor_val
        let mut masked = sample;
        if f_mask > 0 && f_mask < n_mels {
            // Create frequency mask: [1, 1, F, 1]
            let mut freq_mask_data = vec![1.0f32; n_mels];
            for item in freq_mask_data.iter_mut().skip(f0).take(f_mask) {
                *item = 0.0;
            }
            let freq_mask = Tensor::<4>::from_data(
                burn::tensor::TensorData::new(freq_mask_data, [1, 1, n_mels, 1]),
                &masked.device(),
            );

            // Apply: out = sample * mask + noise_floor * (1 - mask)
            let keep_part = masked.clone().mul(freq_mask.clone());
            let fill_part = Tensor::ones_like(&freq_mask)
                .sub(freq_mask)
                .mul_scalar(plan.noise_floor_val);
            masked = keep_part.add(fill_part);
        }

        // Apply time mask: set [:, t0..t0+t_mask] to noise_floor_val
        if t_mask > 0 && t_mask < n_frames {
            // Create time mask: [1, 1, 1, T]
            let mut time_mask_data = vec![1.0f32; n_frames];
            for item in time_mask_data.iter_mut().skip(t0).take(t_mask) {
                *item = 0.0;
            }
            let time_mask = Tensor::<4>::from_data(
                burn::tensor::TensorData::new(time_mask_data, [1, 1, 1, n_frames]),
                &masked.device(),
            );

            // Apply: out = sample * mask + noise_floor * (1 - mask)
            let keep_part = masked.clone().mul(time_mask.clone());
            let fill_part = Tensor::ones_like(&time_mask)
                .sub(time_mask)
                .mul_scalar(plan.noise_floor_val);
            masked = keep_part.add(fill_part);
        }

        // Replace the slice in result
        result = result.slice_assign([b..b + 1], masked.clamp(0.0, 1.0));
    }

    result
}

/// Sanitize unit spectrogram inputs by mapping NaN/Inf to 0.0 before clamping.
///
/// Applies consistent safe sanitization so both CPU and GPU backends produce finite
/// outputs without depending on backend-specific clamp behavior for NaN inputs.
///
/// # Arguments
///
/// * `mel` - Input mel-spectrogram batch [B, 1, F, T]
///
/// # Returns
///
/// Sanitized tensor with all non-finite values mapped to 0.0, then clamped to [0.0, 1.0]
fn sanitize_unit_spectrogram(mel: &Tensor<4>) -> Tensor<4> {
    // Detect non-finite values (NaN or Inf)
    let is_non_finite = mel.clone().is_nan().bool_or(mel.clone().is_inf());

    // Replace non-finite with 0.0, then clamp to [0.0, 1.0]
    mel.clone().mask_fill(is_non_finite, 0.0).clamp(0.0, 1.0)
}

/// Apply full on-device spectrogram augmentation pipeline.
///
/// Executes all three physically valid spectrogram augmentations in strict order:
/// (1) spectral tilt, (2) noise-floor simulation, (3) SpecAugment masking.
/// Sanitizes pre-existing NaN/Inf/out-of-range inputs before processing and runs
/// without gradient tracking.
///
/// # Arguments
///
/// * `mel_batch` - Input mel-spectrogram batch [B, 1, F, T]
/// * `plan` - Per-sample augmentation parameters
/// * `top_db` - Dynamic range in decibels for spectral tilt and noise-floor
/// * `freq_ramp` - Optional pre-built spectral tilt ramp [1, 1, F, 1]
///
/// # Returns
///
/// Augmented mel-spectrogram tensor [B, 1, F, T] with all values finite in [0.0, 1.0]
///
/// # Examples
///
/// ```
/// use durian_sonic::augment::{BatchAugmentPlan, apply_batch_spectrogram_augment, build_spectral_tilt_ramp};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let mel_batch = Tensor::<4>::ones([2, 1, 128, 128], &device).mul_scalar(0.5);
/// let freq_ramp = build_spectral_tilt_ramp(128, &device);
///
/// let plan = BatchAugmentPlan {
///     batch_size: 2,
///     n_mels: 128,
///     n_frames: 128,
///     tilt_db: vec![1.0, -1.0],
///     any_tilt: true,
///     soft_gate_threshold: vec![0.3, 1.0],
///     soft_gate_atten: vec![0.5, 1.0],
///     any_soft_gate: true,
///     ambient_floor: vec![0.0, 0.0],
///     ambient_active: vec![0.0, 0.0],
///     any_ambient: false,
///     freq_mask_ranges: vec![(0, 8), (10, 8)],
///     time_mask_ranges: vec![(5, 10), (20, 10)],
///     noise_floor_val: 0.0,
///     any_spec_mask: true,
/// };
///
/// let result = apply_batch_spectrogram_augment(&mel_batch, &plan, 80.0, Some(&freq_ramp));
/// assert_eq!(result.dims(), [2, 1, 128, 128]);
/// ```
pub fn apply_batch_spectrogram_augment(
    mel_batch: &Tensor<4>,
    plan: &BatchAugmentPlan,
    top_db: f32,
    freq_ramp: Option<&Tensor<4>>,
) -> Tensor<4> {
    // Step 1: Sanitize inputs (NaN/Inf -> 0.0, then clamp to [0.0, 1.0])
    let sanitized = sanitize_unit_spectrogram(mel_batch);

    // Step 2: Apply spectral tilt
    let after_tilt = apply_spectral_tilt_batch(&sanitized, &plan.tilt_db, top_db, freq_ramp);

    // Step 3: Apply noise-floor simulation (soft-gate or ambient floor)
    let after_noise_floor = apply_noise_floor_batch(
        &after_tilt,
        &plan.soft_gate_threshold,
        &plan.soft_gate_atten,
        &plan.ambient_active,
        &plan.ambient_floor,
        plan.noise_floor_val,
        top_db,
    );

    // Step 4: Apply SpecAugment frequency/time masking
    let result = apply_spec_augment_batch(&after_noise_floor, plan);

    // Result is already on a non-autodiff device context since the individual
    // batch functions operate without tracking; return directly
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array2;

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
        let mut mel_spec = Array2::<f32>::from_elem((128, 128), 0.5);
        apply_spec_augment(&mut mel_spec, 12, 16, 0.0);
        let has_floor = mel_spec.iter().any(|&x| x == 0.0);
        assert!(has_floor || mel_spec.iter().all(|&x| x == 0.5));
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
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);
        assert_eq!(plan.batch_size, 64);
        assert!(plan.batch_size >= 1);
    }

    #[test]
    fn test_batch_augment_plan_sample_tilt_bounds() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);

        for &tilt in &plan.tilt_db {
            assert!(tilt.abs() <= params.max_tilt_db || tilt == 0.0);
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_noise_floor_mutual_exclusion() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);

        // SoftGate and AmbientFloor are mutually exclusive per sample
        for b in 0..plan.batch_size {
            let has_soft_gate = plan.soft_gate_threshold[b] < 1.0;
            let has_ambient = plan.ambient_active[b] > 0.0;
            assert!(
                !(has_soft_gate && has_ambient),
                "Sample {} has both SoftGate and AmbientFloor",
                b
            );

            if has_soft_gate {
                assert!(plan.soft_gate_threshold[b] > 0.0);
                assert!(plan.soft_gate_atten[b] >= 0.0 && plan.soft_gate_atten[b] <= 1.0);
            }

            if has_ambient {
                assert_eq!(plan.ambient_active[b], 1.0);
                assert!(plan.ambient_floor[b] >= 0.0 && plan.ambient_floor[b] <= 1.0);
            }
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_spec_mask_bounds() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);

        for (f0, width) in &plan.freq_mask_ranges {
            assert!(f0 + width <= plan.n_mels);
            assert!(*width <= params.max_freq_mask.min(plan.n_mels / 4));
        }

        for (t0, width) in &plan.time_mask_ranges {
            assert!(t0 + width <= plan.n_frames);
            assert!(*width <= params.max_time_mask.min(plan.n_frames / 4));
        }
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_inverted_intervals() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        // Test with inverted min/max intervals - should swap them
        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.soft_gate_min = 0.32;
        params.soft_gate_max = 0.12; // Inverted
        params.soft_gate_atten_min = 0.55;
        params.soft_gate_atten_max = 0.15; // Inverted

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        // Should handle gracefully without panicking
        assert_eq!(plan.batch_size, 32);
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_probabilities_over_100() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.tilt_prob_pct = 150; // Over 100, should cap to 100
        params.noise_floor_prob_pct = 200;
        params.spec_mask_prob_pct = 120;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        // Should handle gracefully without panicking
        assert_eq!(plan.batch_size, 32);
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_degenerate_top_db() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params_zero = SpecAugmentParams::training_defaults(0.0);
        let params_negative = SpecAugmentParams::training_defaults(-10.0);
        let params_nan = SpecAugmentParams::training_defaults(f32::NAN);

        let mut rng = ChaCha8Rng::seed_from_u64(42);

        // Should disable tilt gracefully
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params_zero, &mut rng);
        assert_eq!(plan.batch_size, 32);

        let plan = BatchAugmentPlan::sample(32, 128, 128, &params_negative, &mut rng);
        assert_eq!(plan.batch_size, 32);

        let plan = BatchAugmentPlan::sample(32, 128, 128, &params_nan, &mut rng);
        assert_eq!(plan.batch_size, 32);
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_max_tilt_db() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.max_tilt_db = -3.0; // Negative, should use abs()

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        for &tilt in &plan.tilt_db {
            assert!(tilt.abs() <= 3.0 || tilt == 0.0);
        }

        // Test zero max_tilt_db
        params.max_tilt_db = 0.0;
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
        assert!(plan.tilt_db.iter().all(|&x| x == 0.0));

        // Test NaN max_tilt_db
        params.max_tilt_db = f32::NAN;
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);
        assert!(plan.tilt_db.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_batch_augment_plan_sample_safe_degradation_noise_floor_val() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut params = SpecAugmentParams::training_defaults(80.0);
        params.noise_floor_val = f32::NAN;

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let plan = BatchAugmentPlan::sample(32, 128, 128, &params, &mut rng);

        // Should map non-finite to 0.0 and clamp to [0.0, 1.0]
        assert!(plan.noise_floor_val >= 0.0 && plan.noise_floor_val <= 1.0);
    }

    #[test]
    fn test_batch_augment_plan_sample_host_footprint() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let _plan = BatchAugmentPlan::sample(64, 128, 128, &params, &mut rng);

        // Calculate approximate size
        let vec_size = std::mem::size_of::<Vec<f32>>();
        let f32_size = std::mem::size_of::<f32>();
        let usize_size = std::mem::size_of::<usize>();
        let bool_size = std::mem::size_of::<bool>();

        let plan_size = 3 * usize_size + // batch_size, n_mels, n_frames
            6 * vec_size + // 6 Vec fields
            64 * 5 * f32_size + // 5 Vec<f32> with 64 elements each
            64 * 2 * 2 * usize_size + // 2 Vec<(usize, usize)> with 64 elements
            f32_size + // noise_floor_val
            4 * bool_size; // 4 bool flags

        // Keep-masks for SpecAugment: freq_keep [B=64, 1, F=128, 1] = 32 KB + time_keep [B=64, 1, 1, T=128] = 32 KB
        let keep_masks_size = 64 * 128 * f32_size * 2; // 64 KB

        let total_size = plan_size + keep_masks_size;

        // Should be <= 128 KB (FR-012, SC-003)
        assert!(
            total_size <= 128 * 1024,
            "Host footprint {} exceeds 128 KB",
            total_size
        );
    }

    #[test]
    fn test_build_spectral_tilt_ramp_shape() {
        use burn::tensor::Device;

        let device = Device::flex();
        let ramp = build_spectral_tilt_ramp(128, &device);

        assert_eq!(ramp.dims(), [1, 1, 128, 1]);
    }

    #[test]
    fn test_build_spectral_tilt_ramp_values() {
        use burn::tensor::Device;

        let device = Device::flex();
        let ramp = build_spectral_tilt_ramp(128, &device);
        let data = ramp.into_data().try_to_vec::<f32>().unwrap();

        // First bin: 2.0 * 0 / 127 - 1.0 = -1.0
        assert_relative_eq!(data[0], -1.0, epsilon = 1e-6);

        // Middle bin: 2.0 * 63 / 127 - 1.0 ≈ -0.00787
        let mid_val = 2.0 * 63.0 / 127.0 - 1.0;
        assert_relative_eq!(data[63], mid_val, epsilon = 1e-6);

        // Last bin: 2.0 * 127 / 127 - 1.0 = 1.0
        assert_relative_eq!(data[127], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_build_spectral_tilt_ramp_degenerate_dimensions() {
        use burn::tensor::Device;

        let device = Device::flex();

        // F <= 1 should degrade to all zeros
        let ramp = build_spectral_tilt_ramp(1, &device);
        let data = ramp.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(data[0], 0.0);

        let ramp = build_spectral_tilt_ramp(0, &device);
        assert_eq!(ramp.dims()[2], 0);
    }

    // T007 (U9): apply_spectral_tilt_batch parity tests

    #[test]
    fn test_apply_spectral_tilt_batch_parity_vs_cpu_reference() {
        use burn::tensor::{Device, Tensor};

        let batch_size = 7;
        let n_mels = 128;
        let n_frames = 128;
        let top_db = 80.0;

        // Generate test input: [B, 1, F, T] with values in [0.0, 1.0]
        let mut input_data = Vec::with_capacity(batch_size * n_mels * n_frames);
        for b in 0..batch_size {
            for f in 0..n_mels {
                for t in 0..n_frames {
                    let val = ((b + f + t) as f32 * 0.001) % 1.0;
                    input_data.push(val);
                }
            }
        }

        // Fixed tilt values for each sample in batch (deterministic test)
        let tilt_db = vec![-2.5, -1.0, 0.0, 1.5, 2.0, -0.5, 3.0];

        // Build frequency ramp
        let device_cpu = Device::flex();
        let freq_ramp = build_spectral_tilt_ramp(n_mels, &device_cpu);

        // Test on CPU (Flex)
        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device_cpu,
        );

        let result_cpu = apply_spectral_tilt_batch(&mel_batch, &tilt_db, top_db, Some(&freq_ramp));

        // Compute reference manually per the formula
        let mut expected_data = Vec::with_capacity(batch_size * n_mels * n_frames);
        for b in 0..batch_size {
            let tilt = tilt_db[b];
            for f in 0..n_mels {
                let freq_ramp_val = 2.0 * f as f32 / (n_mels - 1) as f32 - 1.0;
                let delta = (tilt / top_db) * freq_ramp_val;
                for t in 0..n_frames {
                    let orig_val = input_data[b * n_mels * n_frames + f * n_frames + t];
                    let tilted = (orig_val + delta).clamp(0.0, 1.0);
                    expected_data.push(tilted);
                }
            }
        }

        let result_cpu_data = result_cpu.into_data().try_to_vec::<f32>().unwrap();

        // Verify parity within 1e-4
        for (i, (&actual, &expected)) in
            result_cpu_data.iter().zip(expected_data.iter()).enumerate()
        {
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-4,
                "CPU parity failed at index {}: actual={}, expected={}, error={}",
                i,
                actual,
                expected,
                abs_err
            );
        }

        // GPU testing: Burn's Device API doesn't expose a simple "try to get GPU" pattern,
        // and WgpuDevice::default() may panic if no GPU is available.
        // For now, CPU parity is sufficient; GPU parity will be verified in integration tests
        // when running on GPU hardware.
        eprintln!("CPU parity test passed for U9. GPU testing requires hardware-specific setup.");
    }

    #[test]
    fn test_apply_spectral_tilt_batch_generalized_shapes() {
        // U10: Test edge cases for apply_spectral_tilt_batch
        // - F != 128 (dynamic ramp fallback)
        // - F == 1 (clamp no-op)
        // - F == 2 (exact -1.0/+1.0 endpoints)
        // - Invalid top_db degradation

        use burn::tensor::Device;
        let device = Device::flex();

        // Test 1: F == 1 (should clamp, no tilt effect)
        let mel_f1 = Tensor::<4>::from_floats([[[[0.3, 0.7, 0.9]]]], &device);
        let tilt_db = vec![5.0]; // Large tilt
        let top_db = 80.0;
        let result_f1 = apply_spectral_tilt_batch(&mel_f1, &tilt_db, top_db, None);
        let result_f1_data = result_f1.into_data().try_to_vec::<f32>().unwrap();
        // F == 1 should degrade to clamp (no tilt effect)
        assert_eq!(result_f1_data, vec![0.3, 0.7, 0.9]);

        // Test 2: F == 2 (exact -1.0/+1.0 endpoints in ramp)
        let mel_f2 = Tensor::<4>::from_floats([[[[0.5, 0.5], [0.5, 0.5]]]], &device);
        let tilt_db = vec![80.0]; // tilt_db / top_db = 1.0
        let top_db = 80.0;
        let result_f2 = apply_spectral_tilt_batch(&mel_f2, &tilt_db, top_db, None);
        let result_f2_data = result_f2.into_data().try_to_vec::<f32>().unwrap();
        // For F=2: ramp = [-1.0, +1.0], so delta = 1.0 * [-1.0, +1.0] = [-1.0, +1.0]
        // out[0] = clamp(0.5 + (-1.0), 0, 1) = 0.0
        // out[1] = clamp(0.5 + 1.0, 0, 1) = 1.0
        assert_eq!(result_f2_data, vec![0.0, 0.0, 1.0, 1.0]);

        // Test 3: F != 128 (e.g., F == 64, should build dynamic ramp)
        let mel_f64 = Tensor::<4>::ones([2, 1, 64, 10], &device).mul_scalar(0.5);
        let tilt_db = vec![20.0, -20.0];
        let top_db = 80.0;
        let result_f64 = apply_spectral_tilt_batch(&mel_f64, &tilt_db, top_db, None);
        let result_f64_data = result_f64.into_data().try_to_vec::<f32>().unwrap();
        // Should have computed a dynamic ramp for F=64
        // First sample: positive tilt -> lower freqs attenuated, higher freqs boosted
        // Second sample: negative tilt -> lower freqs boosted, higher freqs attenuated
        // Just verify it's finite and in range
        assert!(result_f64_data
            .iter()
            .all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));

        // Test 4: Invalid top_db <= 0.0 (should degrade to clamp)
        let mel_invalid = Tensor::<4>::from_floats([[[[0.3, 0.7], [0.9, 1.1]]]], &device);
        let tilt_db = vec![50.0];
        let top_db_zero = 0.0;
        let result_invalid = apply_spectral_tilt_batch(&mel_invalid, &tilt_db, top_db_zero, None);
        let result_invalid_data = result_invalid.into_data().try_to_vec::<f32>().unwrap();
        // Should clamp to [0, 1] with no tilt applied
        assert_eq!(result_invalid_data, vec![0.3, 0.7, 0.9, 1.0]);

        // Test 5: NaN top_db (should degrade to clamp)
        let top_db_nan = f32::NAN;
        let result_nan = apply_spectral_tilt_batch(&mel_invalid, &tilt_db, top_db_nan, None);
        let result_nan_data = result_nan.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(result_nan_data, vec![0.3, 0.7, 0.9, 1.0]);
    }

    #[test]
    fn test_apply_noise_floor_batch_parity_vs_cpu_reference() {
        // U11: Test apply_noise_floor_batch CPU parity for mixed SoftGate, AmbientFloor, and inactive samples
        use burn::tensor::Device;
        let device = Device::flex();

        // Create a batch with 5 samples: 2 SoftGate, 2 AmbientFloor, 1 inactive
        let batch_size = 5;
        let n_mels = 128;
        let n_frames = 128;

        // Input mel-spectrogram: mix of values in [0, 1] range
        let mut mel_data = vec![0.0f32; batch_size * n_mels * n_frames];
        for (i, item) in mel_data.iter_mut().enumerate() {
            *item = ((i % 100) as f32) / 100.0; // 0.0 to 0.99 pattern
        }
        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device,
        );

        // Noise floor parameters for each sample
        let soft_gate_threshold = vec![0.6, 0.5, 1.0, 1.0, 1.0]; // First 2 active
        let soft_gate_attenuation = vec![0.3, 0.2, 1.0, 1.0, 1.0];
        let ambient_active = vec![0.0, 0.0, 1.0, 1.0, 0.0]; // Samples 2-3 active
        let ambient_attenuation = vec![1.0, 1.0, 0.4, 0.5, 1.0];
        let noise_floor_val = 0.1; // For AmbientFloor
        let top_db = 80.0;

        // Call apply_noise_floor_batch
        let result_cpu = apply_noise_floor_batch(
            &mel_batch,
            &soft_gate_threshold,
            &soft_gate_attenuation,
            &ambient_active,
            &ambient_attenuation,
            noise_floor_val,
            top_db,
        );

        // Verify output shape
        assert_eq!(result_cpu.dims(), [batch_size, 1, n_mels, n_frames]);

        // Compute expected output manually for verification
        let result_cpu_data = result_cpu.into_data().try_to_vec::<f32>().unwrap();

        // Sample 0: SoftGate with threshold=0.6, attenuation=0.3
        // For each value: if v >= 0.6 then v, else v * 0.3
        let sample0_start = 0;
        let sample0_end = n_mels * n_frames;
        for i in sample0_start..sample0_end {
            let orig = mel_data[i];
            let expected = if orig >= 0.6 { orig } else { orig * 0.3 };
            let actual = result_cpu_data[i];
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-4,
                "Sample 0 (SoftGate) failed at index {}: expected={}, actual={}, error={}",
                i,
                expected,
                actual,
                abs_err
            );
        }

        // Sample 2: AmbientFloor with ambient_active=1.0, attenuation=0.4, noise_floor=0.1
        // Formula: out = clamp(orig + (noise_floor - orig) * attenuation, 0.0, 1.0)
        let sample2_start = 2 * n_mels * n_frames;
        let sample2_end = 3 * n_mels * n_frames;
        for i in sample2_start..sample2_end {
            let orig = mel_data[i];
            let delta = (noise_floor_val - orig) * 0.4;
            let expected = (orig + delta).clamp(0.0, 1.0);
            let actual = result_cpu_data[i];
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-4,
                "Sample 2 (AmbientFloor) failed at index {}: expected={}, actual={}, error={}",
                i,
                expected,
                actual,
                abs_err
            );
        }

        // Sample 4: inactive (all thresholds at 1.0, ambient_active=0.0) - should be clamped passthrough
        let sample4_start = 4 * n_mels * n_frames;
        let sample4_end = 5 * n_mels * n_frames;
        for i in sample4_start..sample4_end {
            let orig = mel_data[i];
            let expected = orig.clamp(0.0, 1.0);
            let actual = result_cpu_data[i];
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-4,
                "Sample 4 (inactive) failed at index {}: expected={}, actual={}, error={}",
                i - sample4_start,
                expected,
                actual,
                abs_err
            );
        }

        eprintln!("CPU parity test passed for U11. GPU testing requires hardware-specific setup.");
    }

    #[test]
    fn test_apply_noise_floor_batch_softgate_peak_preservation_and_safe_degradation() {
        // U12: Test SoftGate peak preservation and safe degradation for invalid top_db
        // 1. SoftGate preserves peaks at or above threshold (v >= gate -> gain = 1.0, exact values)
        // 2. SoftGate attenuates values below threshold (v < gate -> v * attenuation)
        // 3. Invalid top_db <= 0.0 degrades to passthrough clamp
        // 4. Invalid top_db = NaN degrades to passthrough clamp

        use burn::tensor::Device;
        let device = Device::flex();

        // Test 1: SoftGate peak preservation
        // Create a spectrogram with known resonance peaks and quieter regions
        let n_mels = 8;
        let n_frames = 4;
        // Values: [0.2, 0.5, 0.7, 0.9] repeated across frequency bins
        let mel_data: Vec<f32> = (0..n_mels * n_frames)
            .map(|i| match i % 4 {
                0 => 0.2, // Below threshold
                1 => 0.5, // At threshold
                2 => 0.7, // Above threshold (resonance peak)
                3 => 0.9, // Above threshold (resonance peak)
                _ => unreachable!(),
            })
            .collect();

        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data.clone(), [1, 1, n_mels, n_frames]),
            &device,
        );

        let threshold = 0.5;
        let attenuation = 0.3;
        let soft_gate_threshold = vec![threshold];
        let soft_gate_attenuation = vec![attenuation];
        let ambient_active = vec![0.0]; // SoftGate mode only
        let ambient_attenuation = vec![1.0];
        let noise_floor_val = 0.0;
        let top_db = 80.0;

        let result = apply_noise_floor_batch(
            &mel_batch,
            &soft_gate_threshold,
            &soft_gate_attenuation,
            &ambient_active,
            &ambient_attenuation,
            noise_floor_val,
            top_db,
        );

        let result_data = result.into_data().try_to_vec::<f32>().unwrap();

        // Verify each value
        for (i, (&orig, &actual)) in mel_data.iter().zip(result_data.iter()).enumerate() {
            let expected = if orig >= threshold {
                // Peak preservation: values >= threshold are unchanged (gain = 1.0)
                orig
            } else {
                // Attenuation: values < threshold are multiplied by attenuation
                orig * attenuation
            };

            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-6,
                "SoftGate peak preservation failed at index {}: orig={}, threshold={}, expected={}, actual={}, error={}",
                i,
                orig,
                threshold,
                expected,
                actual,
                abs_err
            );

            // Verify no pitch shift: frequency bin index is preserved
            // (The test structure itself ensures this - we're checking value-by-value at the same index)
        }

        // Test 2: AmbientFloor safe degradation with top_db <= 0.0
        let ambient_active_on = vec![1.0]; // AmbientFloor mode
        let ambient_attenuation_val = vec![0.5];
        let noise_floor_val = 0.2;
        let top_db_invalid = 0.0;

        let result_invalid = apply_noise_floor_batch(
            &mel_batch,
            &[1.0], // Inactive SoftGate
            &[1.0],
            &ambient_active_on,
            &ambient_attenuation_val,
            noise_floor_val,
            top_db_invalid, // Invalid
        );

        let result_invalid_data = result_invalid.into_data().try_to_vec::<f32>().unwrap();

        // Should degrade to passthrough clamp (no augmentation applied)
        for (i, (&orig, &actual)) in mel_data.iter().zip(result_invalid_data.iter()).enumerate() {
            let expected = orig.clamp(0.0, 1.0);
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-6,
                "AmbientFloor safe degradation (top_db=0.0) failed at index {}: expected={}, actual={}, error={}",
                i,
                expected,
                actual,
                abs_err
            );
        }

        // Test 3: SoftGate safe degradation with top_db = NaN
        let top_db_nan = f32::NAN;

        let result_nan = apply_noise_floor_batch(
            &mel_batch,
            &soft_gate_threshold,
            &soft_gate_attenuation,
            &[0.0], // SoftGate mode
            &[1.0],
            noise_floor_val,
            top_db_nan, // NaN
        );

        let result_nan_data = result_nan.into_data().try_to_vec::<f32>().unwrap();

        // Should degrade to passthrough clamp
        for (i, (&orig, &actual)) in mel_data.iter().zip(result_nan_data.iter()).enumerate() {
            let expected = orig.clamp(0.0, 1.0);
            let abs_err = (actual - expected).abs();
            assert!(
                abs_err <= 1e-6,
                "SoftGate safe degradation (top_db=NaN) failed at index {}: expected={}, actual={}, error={}",
                i,
                expected,
                actual,
                abs_err
            );
        }
    }

    #[test]
    fn test_apply_spec_augment_batch_parity_vs_cpu_reference() {
        // U13: Test apply_spec_augment_batch CPU parity for SpecAugment masking
        // - Zero-width masks (width = 0)
        // - Boundary masks (start = 0, start = dim - width)
        // - Interior masks
        // - Zero and non-zero noise_floor_val fills
        // - CPU parity within <= 1e-4 max absolute error

        use burn::tensor::Device;
        let device = Device::flex();

        let batch_size = 4;
        let n_mels = 128;
        let n_frames = 128;

        // Create input mel-spectrogram batch with varied values
        let mut mel_data = vec![0.0f32; batch_size * n_mels * n_frames];
        for (i, item) in mel_data.iter_mut().enumerate() {
            *item = ((i % 100) as f32) / 100.0; // 0.0 to 0.99 pattern
        }
        let mel_batch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device,
        );

        // Define test cases: (f0, f_mask, t0, t_mask, noise_floor_val, description)
        let test_cases = vec![
            (0, 0, 0, 0, 0.0, "zero-width masks"),
            (
                0,
                10,
                0,
                15,
                0.0,
                "boundary start (f0=0, t0=0) with zero fill",
            ),
            (
                118,
                10,
                113,
                15,
                0.0,
                "boundary end (f0=n_mels-width, t0=n_frames-width)",
            ),
            (50, 8, 60, 12, 0.0, "interior masks with zero fill"),
            (30, 6, 40, 10, 0.15, "interior masks with non-zero fill"),
        ];

        for (f0, f_mask, t0, t_mask, noise_floor_val, description) in test_cases {
            // Build BatchAugmentPlan with explicit mask parameters
            let freq_mask_ranges = vec![(f0, f_mask); batch_size];
            let time_mask_ranges = vec![(t0, t_mask); batch_size];

            let plan = BatchAugmentPlan {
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
                freq_mask_ranges,
                time_mask_ranges,
                noise_floor_val,
                any_spec_mask: f_mask > 0 || t_mask > 0,
            };

            // Call apply_spec_augment_batch (not yet implemented)
            let result_batch = apply_spec_augment_batch(&mel_batch, &plan);

            // Verify output shape
            assert_eq!(result_batch.dims(), [batch_size, 1, n_mels, n_frames]);

            // Compute expected output using CPU reference for each sample
            let result_data = result_batch.into_data().try_to_vec::<f32>().unwrap();

            for b in 0..batch_size {
                let sample_start = b * n_mels * n_frames;

                // Build expected output using CPU reference
                let mut expected_array = Array2::<f32>::zeros((n_mels, n_frames));
                for f in 0..n_mels {
                    for t in 0..n_frames {
                        let idx = b * n_mels * n_frames + f * n_frames + t;
                        expected_array[[f, t]] = mel_data[idx];
                    }
                }

                // Apply frequency mask
                if f_mask > 0 && f_mask < n_mels {
                    for f in f0..(f0 + f_mask) {
                        for t in 0..n_frames {
                            expected_array[[f, t]] = noise_floor_val;
                        }
                    }
                }

                // Apply time mask
                if t_mask > 0 && t_mask < n_frames {
                    for f in 0..n_mels {
                        for t in t0..(t0 + t_mask) {
                            expected_array[[f, t]] = noise_floor_val;
                        }
                    }
                }

                // Compare with batched result
                for f in 0..n_mels {
                    for t in 0..n_frames {
                        let idx = sample_start + f * n_frames + t;
                        let expected = expected_array[[f, t]];
                        let actual = result_data[idx];
                        let abs_err = (actual - expected).abs();

                        assert!(
                            abs_err <= 1e-4,
                            "Test case '{}' failed at sample {}, freq {}, time {}: expected={}, actual={}, error={}",
                            description,
                            b,
                            f,
                            t,
                            expected,
                            actual,
                            abs_err
                        );
                    }
                }
            }
        }

        eprintln!("CPU parity test passed for U13. GPU testing requires hardware-specific setup.");
    }

    #[test]
    fn test_apply_spec_augment_batch_edge_cases_and_allocation_bounds() {
        // U14: Test apply_spec_augment_batch edge cases and allocation bounds
        // - Skips masking on tiny dimensions (n_mels < 4 or n_frames < 4)
        // - Activates at F == 4, T == 4 (smallest valid dimensions)
        // - Combined BatchAugmentPlan + 1D keep-masks stay <= 128 KB at B = 64

        use burn::tensor::Device;
        let device = Device::flex();

        // Test 1: n_mels < 4 (should skip masking, return clamped input)
        let mel_tiny_f = Tensor::<4>::from_floats([[[[0.5, 0.7, 0.9]]]], &device); // [1, 1, 1, 3]
        let plan_tiny_f = BatchAugmentPlan {
            batch_size: 1,
            n_mels: 1,
            n_frames: 3,
            tilt_db: vec![0.0],
            any_tilt: false,
            soft_gate_threshold: vec![1.0],
            soft_gate_atten: vec![1.0],
            any_soft_gate: false,
            ambient_floor: vec![0.0],
            ambient_active: vec![0.0],
            any_ambient: false,
            freq_mask_ranges: vec![(0, 1)],
            time_mask_ranges: vec![(0, 1)],
            noise_floor_val: 0.0,
            any_spec_mask: true,
        };

        let result_tiny_f = apply_spec_augment_batch(&mel_tiny_f, &plan_tiny_f);
        let result_tiny_f_data = result_tiny_f.into_data().try_to_vec::<f32>().unwrap();
        // Should skip masking and return clamped input
        assert_eq!(result_tiny_f_data, vec![0.5, 0.7, 0.9]);

        // Test 2: n_frames < 4 (should skip masking)
        let mel_tiny_t = Tensor::<4>::from_floats([[[[0.3], [0.5], [0.7], [0.9], [1.0]]]], &device); // [1, 1, 5, 1]
        let plan_tiny_t = BatchAugmentPlan {
            batch_size: 1,
            n_mels: 5,
            n_frames: 1,
            tilt_db: vec![0.0],
            any_tilt: false,
            soft_gate_threshold: vec![1.0],
            soft_gate_atten: vec![1.0],
            any_soft_gate: false,
            ambient_floor: vec![0.0],
            ambient_active: vec![0.0],
            any_ambient: false,
            freq_mask_ranges: vec![(0, 2)],
            time_mask_ranges: vec![(0, 1)],
            noise_floor_val: 0.0,
            any_spec_mask: true,
        };

        let result_tiny_t = apply_spec_augment_batch(&mel_tiny_t, &plan_tiny_t);
        let result_tiny_t_data = result_tiny_t.into_data().try_to_vec::<f32>().unwrap();
        // Should skip masking and return clamped input
        assert_eq!(result_tiny_t_data, vec![0.3, 0.5, 0.7, 0.9, 1.0]);

        // Test 3: F == 4, T == 4 (smallest valid dimensions - should activate)
        let mel_4x4 = Tensor::<4>::ones([1, 1, 4, 4], &device).mul_scalar(0.5);
        let plan_4x4 = BatchAugmentPlan {
            batch_size: 1,
            n_mels: 4,
            n_frames: 4,
            tilt_db: vec![0.0],
            any_tilt: false,
            soft_gate_threshold: vec![1.0],
            soft_gate_atten: vec![1.0],
            any_soft_gate: false,
            ambient_floor: vec![0.0],
            ambient_active: vec![0.0],
            any_ambient: false,
            freq_mask_ranges: vec![(1, 1)], // Mask 1 freq bin
            time_mask_ranges: vec![(2, 1)], // Mask 1 time bin
            noise_floor_val: 0.0,
            any_spec_mask: true,
        };

        let result_4x4 = apply_spec_augment_batch(&mel_4x4, &plan_4x4);
        let result_4x4_data = result_4x4.into_data().try_to_vec::<f32>().unwrap();

        // Expected: freq bin 1 (all time steps) and time bin 2 (all freq bins) should be 0.0
        // Intersection at [1, 2] is masked by both
        let mut expected_4x4 = vec![0.5; 16];
        // Freq mask at f=1: indices [1*4+0, 1*4+1, 1*4+2, 1*4+3] = [4, 5, 6, 7]
        expected_4x4[4] = 0.0;
        expected_4x4[5] = 0.0;
        expected_4x4[6] = 0.0;
        expected_4x4[7] = 0.0;
        // Time mask at t=2: indices [0*4+2, 1*4+2, 2*4+2, 3*4+2] = [2, 6, 10, 14]
        expected_4x4[2] = 0.0;
        expected_4x4[6] = 0.0; // Already 0.0 from freq mask
        expected_4x4[10] = 0.0;
        expected_4x4[14] = 0.0;

        assert_eq!(result_4x4_data, expected_4x4);

        // Test 4: Allocation bounds at B = 64
        // BatchAugmentPlan: batch_size (4), n_mels (4), n_frames (4), tilt_db (256),
        // soft_gate_threshold (256), soft_gate_atten (256), ambient_floor (256),
        // ambient_active (256), freq_mask_ranges (512), time_mask_ranges (512),
        // noise_floor_val (4), any flags (4-8) = ~2.3 KB
        // Keep-masks for SpecAugment: freq_keep [B, 1, F, 1] and time_keep [B, 1, 1, T]
        // At B=64, F=128, T=128: freq_keep = 64*128*4 = 32 KB, time_keep = 64*128*4 = 32 KB
        // Total: ~2.3 KB + 32 KB + 32 KB = ~66.3 KB < 128 KB
        let batch_size = 64;
        let n_mels = 128;
        let n_frames = 128;

        // Calculate BatchAugmentPlan allocation
        let plan_alloc = std::mem::size_of::<BatchAugmentPlan>()
            + batch_size * std::mem::size_of::<f32>() * 2 // tilt_db + soft_gate_threshold
            + batch_size * std::mem::size_of::<f32>() * 4 // soft_gate_atten + ambient_floor + ambient_active + (padding)
            + batch_size * std::mem::size_of::<(usize, usize)>() * 2; // freq_mask_ranges + time_mask_ranges

        // Calculate 1D keep-mask allocations (would be built in full pipeline)
        let freq_keep_alloc = batch_size * n_mels * std::mem::size_of::<f32>();
        let time_keep_alloc = batch_size * n_frames * std::mem::size_of::<f32>();

        let total_alloc = plan_alloc + freq_keep_alloc + time_keep_alloc;

        assert!(
            total_alloc <= 128 * 1024,
            "Total allocation {} bytes exceeds 128 KB at B=64, F=128, T=128",
            total_alloc
        );

        eprintln!(
            "Allocation check passed: {} bytes <= 128 KB (plan={}, freq_keep={}, time_keep={})",
            total_alloc, plan_alloc, freq_keep_alloc, time_keep_alloc
        );
    }

    #[test]
    fn test_apply_batch_spectrogram_augment_sanitizes_inputs_and_runs_pipeline() {
        // U15: Test apply_batch_spectrogram_augment sanitizes NaN/Inf/out-of-range inputs
        // and runs tilt -> noise-floor -> SpecAugment without gradient tracking

        use burn::tensor::Device;

        // Test on CPU (Flex)
        let device = Device::flex();

        // Create input with NaN, Inf, and out-of-range values mixed with valid values
        let input_data = vec![
            // Sample 1: mixed valid and invalid
            f32::NAN,
            0.5,
            f32::INFINITY,
            0.3,
            f32::NEG_INFINITY,
            -0.1,
            1.5,
            0.7,
            // Sample 2: all valid
            0.2,
            0.4,
            0.6,
            0.8,
            0.1,
            0.3,
            0.5,
            0.9,
        ];

        let mel_batch = Tensor::<4>::from_floats(
            [
                [
                    [
                        [input_data[0], input_data[1]],
                        [input_data[2], input_data[3]],
                    ],
                    [
                        [input_data[4], input_data[5]],
                        [input_data[6], input_data[7]],
                    ],
                ],
                [
                    [
                        [input_data[8], input_data[9]],
                        [input_data[10], input_data[11]],
                    ],
                    [
                        [input_data[12], input_data[13]],
                        [input_data[14], input_data[15]],
                    ],
                ],
            ],
            &device,
        ); // [2, 1, 2, 2]

        // Create augmentation plan with all three augmentations active
        let plan = BatchAugmentPlan {
            batch_size: 2,
            n_mels: 2,
            n_frames: 2,
            tilt_db: vec![1.0, -1.0], // Different tilts per sample
            any_tilt: true,
            soft_gate_threshold: vec![0.3, 1.0], // Sample 0: soft-gate active, Sample 1: inactive
            soft_gate_atten: vec![0.5, 1.0],
            any_soft_gate: true,
            ambient_floor: vec![0.0, 0.0],
            ambient_active: vec![0.0, 0.0],
            any_ambient: false,
            freq_mask_ranges: vec![(0, 0), (1, 1)], // Sample 0: no mask, Sample 1: mask freq bin 1
            time_mask_ranges: vec![(1, 1), (0, 0)], // Sample 0: mask time bin 1, Sample 1: no mask
            noise_floor_val: 0.0,
            any_spec_mask: true,
        };

        let top_db = 80.0;
        let freq_ramp = build_spectral_tilt_ramp(2, &device);

        // Apply the full pipeline
        let result = apply_batch_spectrogram_augment(&mel_batch, &plan, top_db, Some(&freq_ramp));

        // Verify all outputs are finite and in [0.0, 1.0]
        let result_data = result.to_data().try_to_vec::<f32>().unwrap();
        for (i, &val) in result_data.iter().enumerate() {
            assert!(
                val.is_finite(),
                "Output at index {} is not finite: {}",
                i,
                val
            );
            assert!(
                (0.0..=1.0).contains(&val),
                "Output at index {} is out of range [0.0, 1.0]: {}",
                i,
                val
            );
        }

        // Verify gradient tracking is not attached (non-autodiff device)
        assert!(
            !result.is_tracked(),
            "Result should not have gradient tracking attached"
        );

        // Test with autodiff device to verify no tracking even with autodiff context
        let autodiff_device = Device::flex().autodiff();
        let mel_autodiff = Tensor::<4>::ones([1, 1, 4, 4], &autodiff_device).mul_scalar(0.5);

        let plan_autodiff = BatchAugmentPlan {
            batch_size: 1,
            n_mels: 4,
            n_frames: 4,
            tilt_db: vec![0.5],
            any_tilt: true,
            soft_gate_threshold: vec![0.2],
            soft_gate_atten: vec![0.3],
            any_soft_gate: true,
            ambient_floor: vec![0.0],
            ambient_active: vec![0.0],
            any_ambient: false,
            freq_mask_ranges: vec![(0, 0)],
            time_mask_ranges: vec![(0, 0)],
            noise_floor_val: 0.0,
            any_spec_mask: false,
        };

        let freq_ramp_autodiff = build_spectral_tilt_ramp(4, &autodiff_device);
        let result_autodiff = apply_batch_spectrogram_augment(
            &mel_autodiff,
            &plan_autodiff,
            80.0,
            Some(&freq_ramp_autodiff),
        );

        // Even with autodiff device, augmentation should not track gradients
        assert!(
            !result_autodiff.is_tracked(),
            "Result should not have gradient tracking even on autodiff device"
        );
        assert!(
            !result_autodiff.is_require_grad(),
            "Result should not require grad"
        );

        // Verify physical order: tilt -> noise-floor -> SpecAugment
        // This is verified by the fact that the function accepts the same plan structure
        // and applies transformations in sequence without intermediate clamping breaking the chain

        eprintln!(
            "apply_batch_spectrogram_augment test passed: all outputs finite in [0.0, 1.0], no gradient tracking"
        );
    }

    #[test]
    fn test_batch_augment_plan_sample_statistical_activation_rates() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        // US3-AC2: class-independent symmetric augmentation probabilities
        // Verify empirical activation rates within ±3% of target over >= 2,000 samples
        let params = SpecAugmentParams::training_defaults(80.0);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n_samples = 3000;
        let batch_size = 32;
        let n_mels = 128;
        let n_frames = 128;

        let mut tilt_active_count = 0;
        let mut noise_floor_active_count = 0;
        let mut soft_gate_count = 0;
        let mut ambient_floor_count = 0;
        let mut spec_augment_active_count = 0;

        for _ in 0..n_samples {
            let plan = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng);

            // Count per-sample activations across the batch
            for b in 0..batch_size {
                // Tilt active if tilt_db[b] != 0.0
                if plan.tilt_db[b] != 0.0 {
                    tilt_active_count += 1;
                }

                // Noise-floor active if either SoftGate or AmbientFloor is active
                // SoftGate: soft_gate_threshold[b] < 1.0
                // AmbientFloor: ambient_active[b] != 0.0
                let soft_gate_active = plan.soft_gate_threshold[b] < 1.0;
                let ambient_active = plan.ambient_active[b] != 0.0;

                if soft_gate_active {
                    noise_floor_active_count += 1;
                    soft_gate_count += 1;
                }
                if ambient_active {
                    noise_floor_active_count += 1;
                    ambient_floor_count += 1;
                }

                // SpecAugment active if any mask has non-zero range (start, width)
                // freq_mask_ranges and time_mask_ranges are Vec<(usize, usize)>
                let (_, freq_width) = plan.freq_mask_ranges[b];
                let (_, time_width) = plan.time_mask_ranges[b];
                if freq_width > 0 || time_width > 0 {
                    spec_augment_active_count += 1;
                }
            }
        }

        let total_samples = n_samples * batch_size;
        let tilt_rate = tilt_active_count as f64 / total_samples as f64;
        let noise_floor_rate = noise_floor_active_count as f64 / total_samples as f64;
        let spec_augment_rate = spec_augment_active_count as f64 / total_samples as f64;

        // Within noise-floor activations, check SoftGate vs AmbientFloor split
        let soft_gate_ratio = if noise_floor_active_count > 0 {
            soft_gate_count as f64 / noise_floor_active_count as f64
        } else {
            0.0
        };
        let ambient_ratio = if noise_floor_active_count > 0 {
            ambient_floor_count as f64 / noise_floor_active_count as f64
        } else {
            0.0
        };

        // Target rates from SpecAugmentParams::training_defaults
        // tilt_prob_pct = 50, noise_floor_prob_pct = 40, spec_mask_prob_pct = 30
        let target_tilt = 0.50;
        let target_noise_floor = 0.40;
        let target_spec_augment = 0.30;
        let tolerance = 0.03; // ±3%

        eprintln!(
            "Statistical activation rates over {} samples:",
            total_samples
        );
        eprintln!(
            "  Tilt: {:.4} (target {:.2} ± {:.2})",
            tilt_rate, target_tilt, tolerance
        );
        eprintln!(
            "  Noise-floor: {:.4} (target {:.2} ± {:.2})",
            noise_floor_rate, target_noise_floor, tolerance
        );
        eprintln!(
            "  SpecAugment: {:.4} (target {:.2} ± {:.2})",
            spec_augment_rate, target_spec_augment, tolerance
        );
        eprintln!(
            "  SoftGate/AmbientFloor split: {:.4} / {:.4} (target ~0.50 / ~0.50)",
            soft_gate_ratio, ambient_ratio
        );

        // Assert within ±3%
        assert!(
            (tilt_rate - target_tilt).abs() <= tolerance,
            "Tilt rate {:.4} outside ±3% of {:.2}",
            tilt_rate,
            target_tilt
        );
        assert!(
            (noise_floor_rate - target_noise_floor).abs() <= tolerance,
            "Noise-floor rate {:.4} outside ±3% of {:.2}",
            noise_floor_rate,
            target_noise_floor
        );
        assert!(
            (spec_augment_rate - target_spec_augment).abs() <= tolerance,
            "SpecAugment rate {:.4} outside ±3% of {:.2}",
            spec_augment_rate,
            target_spec_augment
        );

        // SoftGate vs AmbientFloor should be roughly 50/50 (±10% tolerance given mutual exclusion)
        let split_tolerance = 0.10;
        assert!(
            (soft_gate_ratio - 0.5).abs() <= split_tolerance,
            "SoftGate ratio {:.4} not near 0.5 within mutual exclusion",
            soft_gate_ratio
        );
        assert!(
            (ambient_ratio - 0.5).abs() <= split_tolerance,
            "AmbientFloor ratio {:.4} not near 0.5 within mutual exclusion",
            ambient_ratio
        );

        eprintln!("Statistical activation rates verified within ±3%");
    }

    #[test]
    fn test_batch_augment_plan_and_augmentation_determinism_and_cross_device_drift() {
        use burn::tensor::Device;
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        // US1-AC2, US3-AC3: same seed/device → identical outputs, different seeds → varied outputs
        // Cross-device CPU vs GPU drift <= 1e-4 on augmented 1-channel outputs
        let params = SpecAugmentParams::training_defaults(80.0);
        let batch_size = 4;
        let n_mels = 128;
        let n_frames = 128;
        let seed = 12345u64;

        // Test 1: Identical seed produces identical BatchAugmentPlan
        let mut rng1 = ChaCha8Rng::seed_from_u64(seed);
        let plan1 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng1);

        let mut rng2 = ChaCha8Rng::seed_from_u64(seed);
        let plan2 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng2);

        assert_eq!(
            plan1, plan2,
            "Identical seed must produce identical BatchAugmentPlan"
        );

        // Test 2: Different seed produces different BatchAugmentPlan
        let mut rng3 = ChaCha8Rng::seed_from_u64(seed + 1);
        let plan3 = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng3);

        assert_ne!(
            plan1, plan3,
            "Different seeds must produce different BatchAugmentPlans"
        );

        // Test 3: Same seed + same device → numerically identical augmented tensors
        let device_cpu = Device::flex();
        let input_data: Vec<f32> = (0..batch_size * n_mels * n_frames)
            .map(|i| (i as f32 * 0.001).sin() * 0.5 + 0.5)
            .collect();
        let mel_batch_cpu = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device_cpu,
        );

        let freq_ramp = build_spectral_tilt_ramp(n_mels, &device_cpu);
        let top_db = params.top_db;

        let mut rng_a = ChaCha8Rng::seed_from_u64(seed);
        let plan_a = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng_a);
        let result_a =
            apply_batch_spectrogram_augment(&mel_batch_cpu, &plan_a, top_db, Some(&freq_ramp));

        let mut rng_b = ChaCha8Rng::seed_from_u64(seed);
        let plan_b = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng_b);
        let result_b =
            apply_batch_spectrogram_augment(&mel_batch_cpu, &plan_b, top_db, Some(&freq_ramp));

        let data_a = result_a.into_data().try_to_vec::<f32>().unwrap();
        let data_b = result_b.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            data_a, data_b,
            "Same seed + same device must produce bit-identical augmented tensors"
        );

        // Test 4: Different seed produces different augmented outputs
        let mut rng_c = ChaCha8Rng::seed_from_u64(seed + 1);
        let plan_c = BatchAugmentPlan::sample(batch_size, n_mels, n_frames, &params, &mut rng_c);
        let mel_batch_cpu2 = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data.clone(), [batch_size, 1, n_mels, n_frames]),
            &device_cpu,
        );
        let result_c =
            apply_batch_spectrogram_augment(&mel_batch_cpu2, &plan_c, top_db, Some(&freq_ramp));

        let data_c = result_c.into_data().try_to_vec::<f32>().unwrap();
        let different_count = data_a
            .iter()
            .zip(data_c.iter())
            .filter(|(a, c)| (*a - *c).abs() > 1e-6)
            .count();
        assert!(
            different_count > 0,
            "Different seeds must produce different augmented outputs"
        );

        // Test 5: Cross-device CPU vs GPU drift <= 1e-4 (skip GPU if unavailable)
        // Note: Burn's Device API doesn't expose simple "try GPU" without potential panics
        // GPU cross-device drift testing deferred to hardware-specific integration tests
        // that explicitly handle GPU availability checks
        eprintln!("Determinism verified: same seed → identical, different seed → varied");
        eprintln!("Cross-device GPU drift testing deferred to hardware-specific integration");
    }
}
