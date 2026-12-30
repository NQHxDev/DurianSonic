//! Acoustic physics feature extraction and single-pass dual-branch tap feature packaging.
//!
//! Layer 1 composed stage depending exclusively on `spectrogram.rs` in production code.

use ndarray::Array2;

use super::spectrogram::{compute_power_spectrogram, project_power_to_log_mel, SpectrogramConfig};

/// Combined dual-branch feature representation for a single tap impulse.
///
/// Contains both a 128x128 Log-Mel spectrogram (visual CNN input) and
/// 4 normalized acoustic physics features (auxiliary MLP input).
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::TapFeatures;
/// use ndarray::Array2;
///
/// let mel_spec = Array2::<f32>::zeros((128, 128));
/// let physics = [0.5, 0.6, 0.7, 0.8];
/// let features = TapFeatures {
///     mel_spec,
///     physics_features: physics,
/// };
/// assert_eq!(features.mel_spec.dim(), (128, 128));
/// assert_eq!(features.physics_features.len(), 4);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TapFeatures {
    /// Log-Mel spectrogram (0.0 = -80 dB noise floor, 1.0 = 0 dB peak)
    pub mel_spec: Array2<f32>,
    /// [f_peak, C_s, R_85, beta_decay] all in [0.0, 1.0]
    pub physics_features: [f32; 4],
}

/// Extract 4 normalized acoustic physics features from power spectrogram.
///
/// Returns `[0.0, 0.0, 0.0, 0.0]` if the spectrogram is empty, non-finite, or has
/// `total_power <= 1e-10` (silent input). Otherwise locates `peak_frame` within
/// `0..40.min(n_frames)` and computes:
/// - Index 0: Peak Resonance Frequency (`f_peak`) in `[80, 1200]` Hz over energy-weighted
///   impact frames `peak_frame..(peak_frame + 28).min(n_frames)` (~160 ms)
/// - Index 1: Spectral Centroid (`C_s`) normalized by 4000 Hz over the same impact window
/// - Index 2: Spectral Roll-off 85% (`R_85`) normalized by 6000 Hz over the same impact window
/// - Index 3: Temporal Decay Slope (`beta_decay`) via OLS on `peak_frame..(peak_frame + 32).min(n_frames)`
///   (~185 ms, returning `0.0` when `n_decay <= 10`)
///
/// # Arguments
///
/// * `power_spec` - Power spectrogram of shape (n_bins, n_frames)
/// * `cfg` - Spectrogram configuration
///
/// # Returns
///
/// Array of 4 features, all normalized to [0.0, 1.0]
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{SpectrogramConfig, compute_power_spectrogram, extract_physics_features_from_power_spec};
///
/// let cfg = SpectrogramConfig::default();
/// let signal = vec![0.0; 17_640];
/// let power_spec = compute_power_spectrogram(&signal, &cfg);
/// let features = extract_physics_features_from_power_spec(&power_spec, &cfg);
/// assert_eq!(features.len(), 4);
/// ```
pub fn extract_physics_features_from_power_spec(
    power_spec: &Array2<f32>,
    cfg: &SpectrogramConfig,
) -> [f32; 4] {
    let n_bins = power_spec.nrows();
    let n_frames = power_spec.ncols();
    if n_bins == 0 || n_frames == 0 || cfg.n_fft == 0 {
        tracing::warn!(
            "Degenerate power spectrogram ({}x{}, n_fft={}); returning zero physics features",
            n_bins,
            n_frames,
            cfg.n_fft
        );
        return [0.0, 0.0, 0.0, 0.0];
    }

    let total_power: f32 = power_spec.iter().sum();
    if !total_power.is_finite() {
        tracing::warn!(
            "Non-finite power values encountered in extract_physics_features_from_power_spec; returning zero physics features"
        );
        return [0.0, 0.0, 0.0, 0.0];
    }
    if total_power <= 1e-10 {
        return [0.0, 0.0, 0.0, 0.0];
    }

    let bin_freqs: Vec<f32> = (0..n_bins)
        .map(|i| i as f32 * cfg.sample_rate as f32 / cfg.n_fft as f32)
        .collect();

    // Compute per-frame broadband power to locate the true impact peak frame
    // (skips the ~100ms pre-onset lead-in noise on real recordings while remaining at
    // frame 0 for synthetic decaying signals that start at t = 0).
    let mut frame_powers = vec![0.0f32; n_frames];
    for t in 0..n_frames {
        let mut fp = 0.0f32;
        for k in 0..n_bins {
            fp += power_spec[[k, t]];
        }
        frame_powers[t] = fp;
    }

    let search_end = 40.min(n_frames).max(1);
    let peak_frame = (0..search_end)
        .max_by(|&a, &b| frame_powers[a].total_cmp(&frame_powers[b]))
        .unwrap_or(0);

    // Focus spectral integration on the active impact resonance window (peak_frame..peak_frame+28, ~160ms)
    // weighted by frame energy so background noise frames do not dilute resonance peaks.
    let impact_start = peak_frame;
    let impact_end = (peak_frame + 28).min(n_frames).max(impact_start + 1);
    let impact_energy_sum: f32 = frame_powers[impact_start..impact_end].iter().sum();

    let mut mean_power = vec![0.0f32; n_bins];
    if impact_energy_sum > 1e-10 {
        for k in 0..n_bins {
            let mut weighted_p = 0.0f32;
            for t in impact_start..impact_end {
                weighted_p += power_spec[[k, t]] * frame_powers[t];
            }
            mean_power[k] = weighted_p / impact_energy_sum;
        }
    } else {
        let n_impact = (impact_end - impact_start).max(1) as f32;
        for k in 0..n_bins {
            for t in impact_start..impact_end {
                mean_power[k] += power_spec[[k, t]];
            }
            mean_power[k] /= n_impact;
        }
    }

    let f_peak_norm = bin_freqs
        .iter()
        .enumerate()
        .filter(|(_, &f)| (80.0..=1200.0).contains(&f))
        .max_by(|(i, _), (j, _)| mean_power[*i].total_cmp(&mean_power[*j]))
        .filter(|(i, _)| mean_power[*i] > 1e-10)
        .map(|(_, &f_peak)| ((f_peak - 80.0) / (1200.0 - 80.0)).clamp(0.0, 1.0))
        .unwrap_or(0.0);

    let mean_magnitude: Vec<f32> = mean_power.iter().map(|&p| p.sqrt()).collect();

    let total_mag: f32 = mean_magnitude.iter().sum();
    let c_s = if total_mag > 1e-8 {
        let weighted_sum: f32 = bin_freqs
            .iter()
            .zip(mean_magnitude.iter())
            .map(|(f, m)| f * m)
            .sum();
        weighted_sum / (total_mag + 1e-8)
    } else {
        0.0
    };
    let c_s_norm = (c_s / 4000.0).clamp(0.0, 1.0);

    let total_power_impact: f32 = mean_power.iter().sum();
    let r_85_norm = if total_power_impact <= 1e-10 {
        0.0
    } else {
        let threshold = 0.85 * total_power_impact;
        let mut cumsum = 0.0f32;
        let r_85 = bin_freqs
            .iter()
            .zip(mean_power.iter())
            .find_map(|(&f, &m)| {
                cumsum += m;
                if cumsum >= threshold {
                    Some(f)
                } else {
                    None
                }
            })
            .unwrap_or(cfg.fmax);
        (r_85 / 6000.0).clamp(0.0, 1.0)
    };

    // Measure temporal decay slope right from the impact peak over ~185ms (32 frames),
    // capturing the true structural damping before the signal hits the ambient noise floor.
    let decay_start = peak_frame;
    let decay_end = (peak_frame + 32).min(n_frames);
    let n_decay = decay_end.saturating_sub(decay_start);

    let beta_decay_norm = if n_decay > 10 {
        let mut e_db = Vec::with_capacity(n_decay);
        for &frame_power in &frame_powers[decay_start..decay_end] {
            e_db.push(10.0 * (frame_power + 1e-10).log10());
        }

        let n = e_db.len() as f32;
        let mean_e: f32 = e_db.iter().sum::<f32>() / n;
        let mean_t = (n - 1.0) / 2.0;

        let cov: f32 = e_db
            .iter()
            .enumerate()
            .map(|(i, &e)| (i as f32 - mean_t) * (e - mean_e))
            .sum();

        let var_t: f32 = (0..e_db.len())
            .map(|i| {
                let diff = i as f32 - mean_t;
                diff * diff
            })
            .sum();

        let beta_decay = cov / (var_t + 1e-8);
        ((-beta_decay) / 2.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    [f_peak_norm, c_s_norm, r_85_norm, beta_decay_norm]
}

/// Extract 4 normalized acoustic physics features from audio waveform.
///
/// Convenience wrapper that computes power spectrogram then extracts features.
/// Returns [0.0, 0.0, 0.0, 0.0] if total power <= 1e-10 (silent input).
///
/// # Arguments
///
/// * `audio` - Input mono waveform (typically 17,640 samples)
/// * `cfg` - Spectrogram configuration
///
/// # Returns
///
/// Array of 4 features: [f_peak, C_s, R_85, beta_decay], all in [0.0, 1.0]
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{SpectrogramConfig, extract_physics_features};
///
/// let cfg = SpectrogramConfig::default();
/// let signal = vec![0.0; 17_640];
/// let features = extract_physics_features(&signal, &cfg);
/// assert_eq!(features.len(), 4);
/// ```
pub fn extract_physics_features(audio: &[f32], cfg: &SpectrogramConfig) -> [f32; 4] {
    let power_spec = compute_power_spectrogram(audio, cfg);
    extract_physics_features_from_power_spec(&power_spec, cfg)
}

/// Extract full TapFeatures using single-pass STFT with pre-built mel_basis.
///
/// Computes power spectrogram once, then uses it for both Log-Mel spectrogram
/// and 4 acoustic physics features, maximizing efficiency.
///
/// # Arguments
///
/// * `audio` - Normalized tap impulse (17,640 samples)
/// * `cfg` - Spectrogram configuration
/// * `mel_basis` - Pre-built Mel filterbank matrix (n_mels x n_bins)
///
/// # Returns
///
/// TapFeatures with 128x128 log-Mel and [f_peak, C_s, R_85, beta_decay]
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{SpectrogramConfig, build_mel_filterbank, extract_tap_features};
///
/// let cfg = SpectrogramConfig::default();
/// let mel_basis = build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);
/// let signal = vec![0.0; 17_640];
/// let features = extract_tap_features(&signal, &cfg, &mel_basis);
/// assert_eq!(features.mel_spec.shape(), &[128, 128]);
/// assert_eq!(features.physics_features.len(), 4);
/// ```
pub fn extract_tap_features(
    audio: &[f32],
    cfg: &SpectrogramConfig,
    mel_basis: &Array2<f32>,
) -> TapFeatures {
    let power_spec = compute_power_spectrogram(audio, cfg);
    let log_mel = project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db);
    let physics_features = extract_physics_features_from_power_spec(&power_spec, cfg);

    TapFeatures {
        mel_spec: log_mel,
        physics_features,
    }
}

#[cfg(test)]
mod tests {
    use super::super::audio_io::decode_audio_to_mono;
    use super::super::onset::{extract_tap_impulses, ImpulseConfig};
    use super::super::spectrogram::{build_mel_filterbank, compute_log_mel_spectrogram};
    use super::*;
    use std::path::Path;

    #[test]
    fn test_tap_features_construction() {
        let mel_spec = Array2::<f32>::zeros((128, 128));
        let physics_features = [0.5f32, 0.6, 0.7, 0.8];
        let features = TapFeatures {
            mel_spec: mel_spec.clone(),
            physics_features,
        };
        assert_eq!(features.mel_spec.dim(), (128, 128));
        assert_eq!(features.physics_features.len(), 4);
        assert_eq!(features.physics_features[0], 0.5);
    }

    #[test]
    fn test_extract_physics_features_shape() {
        let cfg = SpectrogramConfig::default();
        let signal = vec![0.0; 17_640];
        let features = extract_physics_features(&signal, &cfg);

        assert_eq!(features.len(), 4);
        for &val in &features {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_extract_physics_features_frequency_bounds() {
        let cfg = SpectrogramConfig::default();
        let mut signal = vec![0.0; 17_640];
        for (i, sample) in signal.iter_mut().enumerate() {
            *sample = (i as f32 * 0.1).sin();
        }

        let features = extract_physics_features(&signal, &cfg);
        let f_peak = features[0];
        let c_s = features[1];
        let r_85 = features[2];
        let beta_decay = features[3];

        // All features are normalized to [0.0, 1.0]
        assert!((0.0..=1.0).contains(&f_peak));
        assert!((0.0..=1.0).contains(&c_s));
        assert!((0.0..=1.0).contains(&r_85));
        assert!((0.0..=1.0).contains(&beta_decay));
    }

    #[test]
    fn test_extract_physics_features_decay_rate_non_negative() {
        let cfg = SpectrogramConfig::default();
        let mut signal = vec![0.0; 17_640];

        for (i, sample) in signal.iter_mut().enumerate() {
            *sample = (-(i as f32) * 0.001).exp();
        }

        let features = extract_physics_features(&signal, &cfg);
        let beta_decay = features[3];

        assert!(beta_decay >= 0.0);
        assert!(beta_decay.is_finite());
    }

    #[test]
    fn test_extract_tap_features_shape() {
        let cfg = SpectrogramConfig::default();
        let signal = vec![0.0; 17_640];
        let mel_basis =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);
        let features = extract_tap_features(&signal, &cfg, &mel_basis);

        assert_eq!(features.mel_spec.shape()[0], 128);
        assert_eq!(features.mel_spec.shape()[1], 128);
        assert_eq!(features.physics_features.len(), 4);
    }

    #[test]
    fn test_extract_tap_features_real_android_wav() {
        let path = Path::new("data/sound_android/durian_001_unripe_android.wav");
        if !path.exists() {
            return;
        }

        let cfg_impulse = ImpulseConfig::default();
        let cfg_spec = SpectrogramConfig::default();

        let samples = decode_audio_to_mono(path, cfg_impulse.target_sr).unwrap();
        let impulses = extract_tap_impulses(&samples, &cfg_impulse);

        assert!(!impulses.is_empty());

        let mel_basis = build_mel_filterbank(
            cfg_spec.sample_rate,
            cfg_spec.n_fft,
            cfg_spec.n_mels,
            cfg_spec.fmin,
            cfg_spec.fmax,
        );
        let features = extract_tap_features(&impulses[0], &cfg_spec, &mel_basis);

        assert_eq!(features.mel_spec.shape()[0], 128);
        assert_eq!(features.mel_spec.shape()[1], 128);

        for val in features.mel_spec.iter() {
            assert!(val.is_finite());
            assert!(*val >= 0.0 && *val <= 1.0);
        }

        for &val in &features.physics_features {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_extract_tap_features_real_iphone_m4a() {
        let path = Path::new("data/sound_iphone/durian_001_unripe_iphone.m4a");
        if !path.exists() {
            return;
        }

        let cfg_impulse = ImpulseConfig::default();
        let cfg_spec = SpectrogramConfig::default();

        let samples = decode_audio_to_mono(path, cfg_impulse.target_sr).unwrap();
        let impulses = extract_tap_impulses(&samples, &cfg_impulse);

        assert!(!impulses.is_empty());

        let mel_basis = build_mel_filterbank(
            cfg_spec.sample_rate,
            cfg_spec.n_fft,
            cfg_spec.n_mels,
            cfg_spec.fmin,
            cfg_spec.fmax,
        );
        let features = extract_tap_features(&impulses[0], &cfg_spec, &mel_basis);

        assert_eq!(features.mel_spec.shape()[0], 128);
        assert_eq!(features.mel_spec.shape()[1], 128);

        for val in features.mel_spec.iter() {
            assert!(val.is_finite());
            assert!(*val >= 0.0 && *val <= 1.0);
        }

        for &val in &features.physics_features {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_physics_features_sine_wave_resonance() {
        let cfg = SpectrogramConfig::default();
        let sr = cfg.sample_rate as f32;
        let n = 17_640;

        let mut unripe_signal = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr;
            let decay = (-t * 1.5).exp();
            unripe_signal.push((2.0 * std::f32::consts::PI * 600.0 * t).sin() * decay * 0.5);
        }

        let mut overripe_signal = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr;
            let decay = (-t * 4.0).exp();
            overripe_signal.push((2.0 * std::f32::consts::PI * 180.0 * t).sin() * decay * 0.5);
        }

        let features_unripe = extract_physics_features(&unripe_signal, &cfg);
        let features_overripe = extract_physics_features(&overripe_signal, &cfg);

        for i in 0..4 {
            assert!(
                (0.0..=1.0).contains(&features_unripe[i]),
                "Unripe feature {} = {} is outside [0.0, 1.0]",
                i,
                features_unripe[i]
            );
            assert!(
                (0.0..=1.0).contains(&features_overripe[i]),
                "Overripe feature {} = {} is outside [0.0, 1.0]",
                i,
                features_overripe[i]
            );
        }

        let f_peak_unripe = features_unripe[0];
        let f_peak_overripe = features_overripe[0];

        assert!(
            f_peak_unripe > f_peak_overripe,
            "Unripe (600 Hz) f_peak={} should be > Overripe (180 Hz) f_peak={}",
            f_peak_unripe,
            f_peak_overripe
        );

        let c_s_unripe = features_unripe[1];
        let c_s_overripe = features_overripe[1];

        assert!(
            c_s_unripe > c_s_overripe,
            "Unripe (600 Hz) C_s={} should be > Overripe (180 Hz) C_s={}",
            c_s_unripe,
            c_s_overripe
        );

        let beta_unripe = features_unripe[3];
        let beta_overripe = features_overripe[3];

        assert!(
            beta_overripe > beta_unripe,
            "Overripe (fast decay) beta={} should be > Unripe (slow decay) beta={}",
            beta_overripe,
            beta_unripe
        );
    }

    #[test]
    fn test_physics_features_silent_returns_zeros() {
        let cfg = SpectrogramConfig::default();
        let silent_signal = vec![0.0; 17_640];

        let features = extract_physics_features(&silent_signal, &cfg);

        assert_eq!(features[0], 0.0, "f_peak should be 0.0 for silent input");
        assert_eq!(features[1], 0.0, "C_s should be 0.0 for silent input");
        assert_eq!(features[2], 0.0, "R_85 should be 0.0 for silent input");
        assert_eq!(
            features[3], 0.0,
            "beta_decay should be 0.0 for silent input"
        );
    }

    #[test]
    fn test_extract_tap_features_single_pass_equivalence() {
        let cfg = SpectrogramConfig::default();
        let sr = cfg.sample_rate as f32;
        let n = 17_640;

        let mut signal = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr;
            let decay = (-t * 2.0).exp();
            signal.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * decay * 0.5);
        }

        let mel_basis =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

        let features_single = extract_tap_features(&signal, &cfg, &mel_basis);

        let mel_spec_expected = compute_log_mel_spectrogram(&signal, &cfg, &mel_basis);
        let power_spec = compute_power_spectrogram(&signal, &cfg);
        let physics_expected = extract_physics_features_from_power_spec(&power_spec, &cfg);

        for (i, &expected) in physics_expected.iter().enumerate() {
            let diff = (features_single.physics_features[i] - expected).abs();
            assert!(
                diff < 1e-6,
                "Physics feature {} mismatch: {} vs {}",
                i,
                features_single.physics_features[i],
                expected
            );
        }

        for (i, (&val_single, &val_expected)) in features_single
            .mel_spec
            .iter()
            .zip(mel_spec_expected.iter())
            .enumerate()
        {
            let diff = (val_single - val_expected).abs();
            assert!(
                diff < 1e-5,
                "Mel spec element {} mismatch: {} vs {}",
                i,
                val_single,
                val_expected
            );
        }
    }

    #[test]
    fn test_extract_physics_handles_empty_nan_zero_nfft_and_edge_bands() {
        let cfg = SpectrogramConfig::default();

        // Empty spectrogram must not panic
        let empty = Array2::<f32>::zeros((513, 0));
        assert_eq!(
            extract_physics_features_from_power_spec(&empty, &cfg),
            [0.0, 0.0, 0.0, 0.0]
        );

        // Zero n_fft must not divide by zero
        let zero_fft_cfg = SpectrogramConfig { n_fft: 0, ..cfg };
        let spec = Array2::<f32>::ones((513, 16));
        assert_eq!(
            extract_physics_features_from_power_spec(&spec, &zero_fft_cfg),
            [0.0, 0.0, 0.0, 0.0]
        );

        // NaN-contaminated power_spec must return finite zeros, never propagate NaN
        let mut nan_spec = Array2::<f32>::ones((513, 16));
        nan_spec[[10, 2]] = f32::NAN;
        assert_eq!(
            extract_physics_features_from_power_spec(&nan_spec, &cfg),
            [0.0, 0.0, 0.0, 0.0]
        );

        // High-frequency (>1200 Hz) energy only + short duration (<= 10 frames): f_peak=0, beta=0
        let mut hi_spec = Array2::<f32>::zeros((513, 8));
        hi_spec[[200, 0]] = 10.0; // ~4306 Hz (> 1200 Hz)
        let feats = extract_physics_features_from_power_spec(&hi_spec, &cfg);
        assert_eq!(feats[0], 0.0);
        assert!(feats[1] > 0.5 && feats[1].is_finite());
        assert_eq!(feats[3], 0.0);
    }
}
