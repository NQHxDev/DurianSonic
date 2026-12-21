//! Transient tap onset detection, peak normalization, and window extraction.
//!
//! Layer 0 standalone base stage (zero intra-DSP production dependencies).

use crate::config::DspConfig;

/// Configuration for transient tap onset detection and window extraction.
///
/// Encapsulates physical time-domain parameters for detecting percussive impulses
/// in 22,050 Hz mono waveforms and extracting normalized 0.8s tap windows.
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::ImpulseConfig;
/// use durian_sonic::config::DspConfig;
///
/// let cfg = ImpulseConfig::default();
/// assert_eq!(cfg.window_samples(), 17_640);
/// assert_eq!(cfg.pre_onset_samples(), 2_205);
///
/// let dsp_cfg = DspConfig::default();
/// let impulse_cfg = ImpulseConfig::from(&dsp_cfg);
/// assert_eq!(impulse_cfg.target_sr, 22_050);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseConfig {
    /// Unified target mono sampling rate (> 0)
    pub target_sr: u32,
    /// Total duration of an extracted tap impulse window (> 0.0)
    pub window_sec: f32,
    /// Attack lead-in before RMS peak (100 ms, >= 0.0 and < window_sec)
    pub pre_onset_sec: f32,
    /// Minimum refractory interval between consecutive tap peaks (400 ms, > 0.0)
    pub min_interval_sec: f32,
    /// Adaptive RMS threshold ratio (> 0.0 and <= 1.0, floored at 1e-4)
    pub threshold_ratio: f32,
}

impl Default for ImpulseConfig {
    fn default() -> Self {
        Self {
            target_sr: 22_050,
            window_sec: 0.8,
            pre_onset_sec: 0.1,
            min_interval_sec: 0.4,
            threshold_ratio: 0.25,
        }
    }
}

impl From<&DspConfig> for ImpulseConfig {
    fn from(dsp: &DspConfig) -> Self {
        Self {
            target_sr: dsp.sample_rate,
            window_sec: dsp.window_sec,
            pre_onset_sec: dsp.pre_onset_sec,
            min_interval_sec: dsp.min_interval_sec,
            threshold_ratio: dsp.threshold_ratio,
        }
    }
}

impl ImpulseConfig {
    /// Total window length in samples (window_sec * target_sr, rounded)
    pub fn window_samples(&self) -> usize {
        (self.window_sec * self.target_sr as f32).round() as usize
    }

    /// Pre-onset lead-in length in samples (pre_onset_sec * target_sr, rounded)
    pub fn pre_onset_samples(&self) -> usize {
        (self.pre_onset_sec * self.target_sr as f32).round() as usize
    }

    /// Minimum gap between consecutive peaks in samples (min_interval_sec * target_sr, rounded)
    pub fn min_gap_samples(&self) -> usize {
        (self.min_interval_sec * self.target_sr as f32).round() as usize
    }
}

/// Normalize a waveform to peak amplitude 1.0.
///
/// Divides every sample by the maximum absolute amplitude, with a denominator
/// floor of 1e-8 to safely handle all-zero silent inputs without producing NaN.
///
/// # Arguments
///
/// * `window` - Input waveform slice
///
/// # Returns
///
/// Normalized waveform with peak absolute amplitude 1.0 (or 0.0 for silent input)
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::normalize_peak;
///
/// let signal = vec![0.5, -0.8, 0.3];
/// let normalized = normalize_peak(&signal);
/// assert!((normalized.iter().map(|x| x.abs()).fold(0.0f32, f32::max) - 1.0).abs() < 1e-6);
///
/// let silent = vec![0.0; 1000];
/// let normalized_silent = normalize_peak(&silent);
/// assert!(normalized_silent.iter().all(|&x| x == 0.0));
/// ```
pub fn normalize_peak(window: &[f32]) -> Vec<f32> {
    let peak = window
        .iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max)
        .max(1e-8);
    window.iter().map(|x| x / peak).collect()
}

/// Detect onset centers in mono waveform using short-time RMS envelope.
///
/// Scans the input signal in non-overlapping 256-sample frames (~11.61 ms at 22,050 Hz),
/// computes RMS energy per frame, and identifies local peaks above an adaptive threshold
/// separated by at least min_interval_sec (0.4s refractory period).
///
/// # Arguments
///
/// * `samples` - Input mono waveform at target_sr Hz
/// * `cfg` - Impulse detection configuration
///
/// # Returns
///
/// Vector of sample indices marking detected onset centers
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{ImpulseConfig, detect_onset_centers};
///
/// let cfg = ImpulseConfig::default();
/// let samples = vec![0.0; 50_000];
/// let centers = detect_onset_centers(&samples, &cfg);
/// ```
pub fn detect_onset_centers(samples: &[f32], cfg: &ImpulseConfig) -> Vec<usize> {
    let win_len = cfg.window_samples();

    if samples.is_empty() || win_len == 0 {
        return Vec::new();
    }

    if samples.len() < win_len {
        return vec![0];
    }

    const ENV_FRAME: usize = 256;

    let rms_envelope: Vec<f32> = samples
        .chunks(ENV_FRAME)
        .map(|chunk| {
            let sum_sq: f32 = chunk.iter().map(|x| x * x).sum();
            (sum_sq / chunk.len() as f32).sqrt()
        })
        .collect();

    if rms_envelope.len() < 3 {
        return Vec::new();
    }

    let max_rms = rms_envelope.iter().cloned().fold(0.0f32, f32::max);
    let threshold = (max_rms * cfg.threshold_ratio).max(1e-4);

    let pre_len = cfg.pre_onset_samples();
    let min_gap = cfg.min_gap_samples();

    let mut centers = Vec::new();

    for i in 1..(rms_envelope.len() - 1) {
        let is_peak = rms_envelope[i] >= threshold
            && rms_envelope[i] >= rms_envelope[i - 1]
            && rms_envelope[i] > rms_envelope[i + 1];

        if !is_peak {
            continue;
        }

        let center_sample = i * ENV_FRAME;

        if let Some(&prev_center) = centers.last() {
            if center_sample.saturating_sub(prev_center) < min_gap {
                continue;
            }
        }

        let start = center_sample.saturating_sub(pre_len);
        if start + win_len > samples.len() {
            break;
        }

        centers.push(center_sample);
    }

    centers
}

/// Extract normalized tap impulse windows from mono waveform.
///
/// Delegates onset detection to detect_onset_centers, then slices out 0.8s windows
/// (-100ms pre-onset to +700ms decay tail) and normalizes each to peak amplitude 1.0.
///
/// # Arguments
///
/// * `samples` - Input mono waveform at target_sr Hz
/// * `cfg` - Impulse detection configuration
///
/// # Returns
///
/// Vector of normalized tap windows, each of length window_samples() (17,640)
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{ImpulseConfig, extract_tap_impulses};
///
/// let cfg = ImpulseConfig::default();
/// let samples = vec![0.5; 50_000];
/// let impulses = extract_tap_impulses(&samples, &cfg);
/// ```
pub fn extract_tap_impulses(samples: &[f32], cfg: &ImpulseConfig) -> Vec<Vec<f32>> {
    let win_len = cfg.window_samples();

    if samples.is_empty() || win_len == 0 {
        return Vec::new();
    }

    if samples.len() < win_len {
        let mut padded = samples.to_vec();
        padded.resize(win_len, 0.0);
        return vec![normalize_peak(&padded)];
    }

    let centers = detect_onset_centers(samples, cfg);
    let pre_len = cfg.pre_onset_samples();

    centers
        .into_iter()
        .map(|center| {
            let start = center.saturating_sub(pre_len);
            let window = &samples[start..(start + win_len)];
            normalize_peak(window)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::audio_io::decode_audio_to_mono;
    use super::*;
    use approx::assert_relative_eq;
    use std::path::Path;

    #[test]
    fn test_impulse_config_default() {
        let cfg = ImpulseConfig::default();
        assert_eq!(cfg.target_sr, 22_050);
        assert_eq!(cfg.window_sec, 0.8);
        assert_eq!(cfg.pre_onset_sec, 0.1);
        assert_eq!(cfg.min_interval_sec, 0.4);
        assert_eq!(cfg.threshold_ratio, 0.25);
    }

    #[test]
    fn test_impulse_config_from_dsp_config() {
        let dsp_cfg = DspConfig::default();
        let impulse_cfg = ImpulseConfig::from(&dsp_cfg);
        assert_eq!(impulse_cfg.target_sr, dsp_cfg.sample_rate);
        assert_eq!(impulse_cfg.window_sec, dsp_cfg.window_sec);
        assert_eq!(impulse_cfg.pre_onset_sec, dsp_cfg.pre_onset_sec);
        assert_eq!(impulse_cfg.min_interval_sec, dsp_cfg.min_interval_sec);
        assert_eq!(impulse_cfg.threshold_ratio, dsp_cfg.threshold_ratio);
    }

    #[test]
    fn test_impulse_config_derived_samples() {
        let cfg = ImpulseConfig::default();
        assert_eq!(cfg.window_samples(), 17_640);
        assert_eq!(cfg.pre_onset_samples(), 2_205);
        assert_eq!(cfg.min_gap_samples(), 8_820);
    }

    #[test]
    fn test_normalize_peak_normal_signal() {
        let input = vec![0.5, -0.8, 0.3, -0.4];
        let normalized = normalize_peak(&input);
        assert_eq!(normalized.len(), input.len());

        let max_abs = normalized.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert_relative_eq!(max_abs, 1.0, epsilon = 1e-6);

        for &val in &normalized {
            assert!((-1.0..=1.0).contains(&val));
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_normalize_peak_all_zero_silent() {
        let input = vec![0.0; 17_640];
        let normalized = normalize_peak(&input);
        assert_eq!(normalized.len(), input.len());

        for &val in &normalized {
            assert_eq!(val, 0.0);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_normalize_peak_very_small_signal() {
        let input = vec![1e-10, -2e-10, 1.5e-10];
        let normalized = normalize_peak(&input);

        for &val in &normalized {
            assert!(val.is_finite());
            assert!(!val.is_nan());
        }
    }

    #[test]
    fn test_detect_onset_centers_empty_slice() {
        let cfg = ImpulseConfig::default();
        let centers = detect_onset_centers(&[], &cfg);
        assert_eq!(centers, Vec::<usize>::new());
    }

    #[test]
    fn test_detect_onset_centers_short_non_empty_slice() {
        let cfg = ImpulseConfig::default();
        let samples = vec![0.5; 100];
        let centers = detect_onset_centers(&samples, &cfg);
        assert_eq!(centers, vec![0]);
    }

    #[test]
    fn test_detect_onset_centers_pre_onset_boundary_saturation() {
        let cfg = ImpulseConfig::default();
        let sr = cfg.target_sr as usize;
        let mut samples = vec![0.0; sr * 2];

        for sample in samples.iter_mut().skip(128).take(256) {
            *sample = 0.8;
        }

        let centers = detect_onset_centers(&samples, &cfg);

        assert!(!centers.is_empty());
        if let Some(&first_center) = centers.first() {
            let start = first_center.saturating_sub(cfg.pre_onset_samples());
            assert!(start + cfg.window_samples() <= samples.len());
        }
    }

    #[test]
    fn test_detect_onset_centers_refractory_suppression() {
        let cfg = ImpulseConfig::default();
        let sr = cfg.target_sr as usize;
        let mut samples = vec![0.1; sr * 2];

        for sample in samples.iter_mut().skip(512).take(256) {
            *sample = 0.9;
        }
        for sample in samples.iter_mut().skip(1024).take(256) {
            *sample = 0.85;
        }

        let centers = detect_onset_centers(&samples, &cfg);

        for i in 1..centers.len() {
            let gap = centers[i].saturating_sub(centers[i - 1]);
            assert!(
                gap >= cfg.min_gap_samples(),
                "Gap {} is less than min_gap {}",
                gap,
                cfg.min_gap_samples()
            );
        }
    }

    #[test]
    fn test_detect_onset_centers_trailing_eof_exclusion() {
        let cfg = ImpulseConfig::default();
        let win_len = cfg.window_samples();
        let pre_len = cfg.pre_onset_samples();

        let mut samples = vec![0.1; win_len + 5000];

        for i in (samples.len() - 1000)..(samples.len() - 700) {
            samples[i] = 0.9;
        }

        let centers = detect_onset_centers(&samples, &cfg);

        for &center in &centers {
            let start = center.saturating_sub(pre_len);
            assert!(
                start + win_len <= samples.len(),
                "Window at center {} would exceed buffer length",
                center
            );
        }
    }

    #[test]
    fn test_extract_tap_impulses_empty_slice() {
        let cfg = ImpulseConfig::default();
        let impulses = extract_tap_impulses(&[], &cfg);
        assert_eq!(impulses.len(), 0);
    }

    #[test]
    fn test_extract_tap_impulses_short_non_empty_slice() {
        let cfg = ImpulseConfig::default();
        let samples = vec![0.5; 100];
        let impulses = extract_tap_impulses(&samples, &cfg);

        assert_eq!(impulses.len(), 1);
        assert_eq!(impulses[0].len(), 17_640);

        let max_abs = impulses[0].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 0.0);
    }

    #[test]
    fn test_extract_tap_impulses_synthetic_train() {
        let cfg = ImpulseConfig::default();
        let sr = 22_050;
        let duration = 10.0;
        let n_samples = (sr as f32 * duration) as usize;

        let mut samples = vec![0.0; n_samples];

        let impulse_positions = vec![
            (sr as f32 * 0.5) as usize,
            (sr as f32 * 2.0) as usize,
            (sr as f32 * 3.5) as usize,
            (sr as f32 * 5.0) as usize,
            (sr as f32 * 6.5) as usize,
        ];

        for &pos in &impulse_positions {
            for i in 0..2000 {
                if pos + i < n_samples {
                    let decay = (-(i as f32) / 500.0).exp();
                    let sine = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin();
                    samples[pos + i] += 0.8 * decay * sine;
                }
            }
        }

        let impulses = extract_tap_impulses(&samples, &cfg);

        assert_eq!(impulses.len(), 5);

        for impulse in &impulses {
            assert_eq!(impulse.len(), 17_640);

            let max_abs = impulse.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert_relative_eq!(max_abs, 1.0, epsilon = 1e-6);
        }

        let centers = detect_onset_centers(&samples, &cfg);
        for i in 1..centers.len() {
            let gap = centers[i].saturating_sub(centers[i - 1]);
            assert!(gap >= 8_820);
        }
    }

    #[test]
    fn test_detect_onset_centers_all_zero_silent() {
        let cfg = ImpulseConfig::default();
        let samples = vec![0.0; 50_000];
        let centers = detect_onset_centers(&samples, &cfg);
        assert_eq!(centers.len(), 0);
    }

    #[test]
    fn test_extract_tap_impulses_real_iphone_m4a() {
        let path = Path::new("data/sound_iphone/durian_001_unripe_iphone.m4a");
        if !path.exists() {
            return;
        }

        let samples = decode_audio_to_mono(path, 22_050).unwrap();
        let cfg = ImpulseConfig::default();
        let impulses = extract_tap_impulses(&samples, &cfg);

        assert!(
            impulses.len() >= 5,
            "Expected >= 5 taps, got {}",
            impulses.len()
        );

        for impulse in &impulses {
            assert_eq!(impulse.len(), 17_640);

            let max_abs = impulse.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert_relative_eq!(max_abs, 1.0, epsilon = 1e-6);

            for &val in impulse {
                assert!(val.is_finite());
                assert!((-1.0..=1.0).contains(&val));
            }
        }
    }

    #[test]
    fn test_extract_tap_impulses_real_android_wav() {
        let path = Path::new("data/sound_android/durian_001_unripe_android.wav");
        if !path.exists() {
            return;
        }

        let samples = decode_audio_to_mono(path, 22_050).unwrap();
        let cfg = ImpulseConfig::default();
        let impulses = extract_tap_impulses(&samples, &cfg);

        assert!(
            impulses.len() >= 5,
            "Expected >= 5 taps, got {}",
            impulses.len()
        );

        for impulse in &impulses {
            assert_eq!(impulse.len(), 17_640);

            let max_abs = impulse.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert_relative_eq!(max_abs, 1.0, epsilon = 1e-6);
        }
    }
}
