//! Time-frequency STFT power spectrogram, Mel filterbank, and Log-Mel compression.
//!
//! Layer 0 standalone base stage (zero intra-DSP production dependencies).

use ndarray::Array2;

use crate::config::DspConfig;

/// Configuration for STFT power spectrogram and Log-Mel filterbank.
///
/// Encapsulates time-frequency transformation parameters for computing
/// 128-frame 1024-point RealFFT power spectrograms and projecting onto
/// 128 Mel frequency bands over 50-8,000 Hz.
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::SpectrogramConfig;
///
/// let cfg = SpectrogramConfig::default();
/// assert_eq!(cfg.num_freq_bins(), 513);
/// assert_eq!(cfg.n_mels, 128);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SpectrogramConfig {
    /// Input waveform sampling rate (> 0)
    pub sample_rate: u32,
    /// Hann window & RealFFT size (> 0, power of two; frequency bin width ~21.533 Hz)
    pub n_fft: usize,
    /// STFT frame step size (> 0; frame 127 ends at sample 127 * 128 + 1024 = 17,280)
    pub hop_length: usize,
    /// Number of triangular Mel filterbank channels (> 0)
    pub n_mels: usize,
    /// Lower frequency cutoff (>= 0.0 and < fmax)
    pub fmin: f32,
    /// Upper frequency cutoff (> fmin and <= sample_rate / 2.0)
    pub fmax: f32,
    /// Dynamic range below window maximum power before clamping (> 0.0)
    pub top_db: f32,
}

impl Default for SpectrogramConfig {
    fn default() -> Self {
        Self {
            sample_rate: 22_050,
            n_fft: 1024,
            hop_length: 128,
            n_mels: 128,
            fmin: 50.0,
            fmax: 8_000.0,
            top_db: 80.0,
        }
    }
}

impl From<&DspConfig> for SpectrogramConfig {
    fn from(dsp: &DspConfig) -> Self {
        Self {
            sample_rate: dsp.sample_rate,
            n_fft: dsp.n_fft,
            hop_length: dsp.hop_length,
            n_mels: dsp.n_mels,
            fmin: dsp.fmin,
            fmax: dsp.fmax,
            top_db: dsp.top_db,
        }
    }
}

impl SpectrogramConfig {
    /// Number of non-negative frequency bins in RealFFT output (n_fft / 2 + 1)
    pub fn num_freq_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// Compute single-pass STFT power spectrogram using RealFFT.
///
/// Computes `cfg.n_fft`-point FFT with `cfg.hop_length`-sample hop across a fixed
/// 128 frames, producing shape `(cfg.n_fft / 2 + 1, 128)` (`(513, 128)` with default config).
/// Each frame is Hann-windowed before FFT. Power = |FFT|^2 (unfloored raw power).
/// Out-of-bounds frames are zero-padded.
///
/// # Arguments
///
/// * `audio` - Input mono waveform (typically 17,640 samples for 0.8s window)
/// * `cfg` - Spectrogram configuration (`n_fft > 0`, power of two)
///
/// # Returns
///
/// Power spectrogram of shape `(cfg.n_fft / 2 + 1, 128)` with unfloored raw power values
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{SpectrogramConfig, compute_power_spectrogram};
///
/// let cfg = SpectrogramConfig::default();
/// let signal = vec![0.0; 17_640];
/// let spec = compute_power_spectrogram(&signal, &cfg);
/// assert_eq!(spec.shape(), &[513, 128]);
/// ```
pub fn compute_power_spectrogram(audio: &[f32], cfg: &SpectrogramConfig) -> Array2<f32> {
    use realfft::RealFftPlanner;
    use std::f32::consts::PI;

    let n_fft = cfg.n_fft;
    assert!(
        n_fft > 0 && n_fft.is_power_of_two(),
        "SpectrogramConfig::n_fft must be a non-zero power of two, got {}",
        n_fft
    );
    let hop = cfg.hop_length;
    let n_bins = n_fft / 2 + 1;
    let target_frames = 128;

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut windowed = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n_fft as f32).cos()))
        .collect();

    let mut power_spec = Array2::<f32>::zeros((n_bins, target_frames));

    for frame_idx in 0..target_frames {
        let frame_start = frame_idx * hop;
        let valid = audio.len().saturating_sub(frame_start).min(n_fft);

        for i in 0..valid {
            windowed[i] = audio[frame_start + i] * hann[i];
        }
        windowed[valid..].fill(0.0);

        // Invariant: windowed, spectrum, and scratch were created by r2c for n_fft.
        r2c.process_with_scratch(&mut windowed, &mut spectrum, &mut scratch)
            .expect("RealFFT forward pass cannot fail when buffer lengths match planned n_fft");

        for (bin, complex_val) in spectrum.iter().enumerate() {
            let power = complex_val.re * complex_val.re + complex_val.im * complex_val.im;
            power_spec[[bin, frame_idx]] = power;
        }
    }

    power_spec
}

/// Convert frequency in Hz to Mel scale.
///
/// Uses the formula: m = 2595 * log10(1 + f / 700)
///
/// # Arguments
///
/// * `hz` - Frequency in Hertz
///
/// # Returns
///
/// Frequency in Mel scale
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::hz_to_mel;
///
/// let mel = hz_to_mel(1000.0);
/// assert!(mel > 0.0);
/// ```
pub fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Convert frequency in Mel scale to Hz.
///
/// Uses the formula: f = 700 * (10^(m / 2595) - 1)
///
/// # Arguments
///
/// * `mel` - Frequency in Mel scale
///
/// # Returns
///
/// Frequency in Hertz
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{hz_to_mel, mel_to_hz};
///
/// let hz = 1000.0;
/// let mel = hz_to_mel(hz);
/// let hz_back = mel_to_hz(mel);
/// assert!((hz - hz_back).abs() < 1e-3);
/// ```
pub fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Build Mel filterbank matrix with Slaney area normalization.
///
/// Creates triangular filters spaced uniformly on Mel scale between fmin and fmax.
/// Each filter is normalized using Slaney area normalization: enorm = 2.0 / (f_right - f_left).
///
/// # Arguments
///
/// * `sample_rate` - Audio sample rate in Hz
/// * `n_fft` - FFT size (number of frequency bins = n_fft / 2 + 1)
/// * `n_mels` - Number of Mel bands
/// * `fmin` - Lower frequency cutoff in Hz
/// * `fmax` - Upper frequency cutoff in Hz
///
/// # Returns
///
/// Mel filterbank matrix of shape (n_mels, n_fft/2 + 1)
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::build_mel_filterbank;
///
/// let filterbank = build_mel_filterbank(22_050, 1024, 128, 50.0, 8_000.0);
/// assert_eq!(filterbank.shape(), &[128, 513]);
/// ```
pub fn build_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Array2<f32> {
    let n_bins = n_fft / 2 + 1;

    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);

    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32))
        .collect();

    let bin_freqs: Vec<f32> = (0..n_bins)
        .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
        .collect();

    let mut filters = Array2::<f32>::zeros((n_mels, n_bins));

    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];

        let enorm = 2.0 / (f_right - f_left).max(1e-8);

        for (k, &freq) in bin_freqs.iter().enumerate() {
            let weight = if freq >= f_left && freq <= f_center {
                (freq - f_left) / (f_center - f_left + 1e-8)
            } else if freq > f_center && freq <= f_right {
                (f_right - freq) / (f_right - f_center + 1e-8)
            } else {
                0.0
            };
            filters[[m, k]] = weight * enorm;
        }
    }

    filters
}

/// Project an already-computed STFT power spectrogram to normalized Log-Mel bands.
///
/// Consolidates Mel projection, peak-relative dB conversion (`1e-10` floor), and
/// `[0.0, 1.0]` dynamic-range scaling so single-pass tap extraction avoids duplicate STFTs.
pub(super) fn project_power_to_log_mel(
    power_spec: &Array2<f32>,
    mel_basis: &Array2<f32>,
    top_db: f32,
) -> Array2<f32> {
    let mel_spec = mel_basis.dot(power_spec);

    let p_max = mel_spec.iter().cloned().fold(0.0f32, f32::max).max(1e-10);

    let mut log_mel = mel_spec.mapv(|x| 10.0 * (x.max(1e-10) / p_max).log10());

    log_mel.mapv_inplace(|x| ((x + top_db) / top_db).clamp(0.0, 1.0));

    log_mel
}

/// Compute log-Mel spectrogram with dynamic range compression.
///
/// Projects power spectrogram through pre-built Mel filterbank, converts to Log-dB
/// relative to window peak power, clamps to dynamic range, and normalizes to [0, 1].
///
/// # Arguments
///
/// * `audio` - Input mono waveform (typically 17,640 samples)
/// * `cfg` - Spectrogram configuration
/// * `mel_basis` - Pre-built Mel filterbank matrix (n_mels x n_bins)
///
/// # Returns
///
/// Log-Mel spectrogram (128 x 128), normalized to [0, 1] where 0.0 = -80 dB noise floor, 1.0 = 0 dB peak
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{SpectrogramConfig, build_mel_filterbank, compute_log_mel_spectrogram};
///
/// let cfg = SpectrogramConfig::default();
/// let mel_basis = build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);
/// let signal = vec![0.0; 17_640];
/// let log_mel = compute_log_mel_spectrogram(&signal, &cfg, &mel_basis);
/// assert_eq!(log_mel.shape(), &[128, 128]);
/// ```
pub fn compute_log_mel_spectrogram(
    audio: &[f32],
    cfg: &SpectrogramConfig,
    mel_basis: &Array2<f32>,
) -> Array2<f32> {
    let power_spec = compute_power_spectrogram(audio, cfg);
    project_power_to_log_mel(&power_spec, mel_basis, cfg.top_db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectrogram_config_default() {
        let cfg = SpectrogramConfig::default();
        assert_eq!(cfg.sample_rate, 22_050);
        assert_eq!(cfg.n_fft, 1024);
        assert_eq!(cfg.hop_length, 128);
        assert_eq!(cfg.n_mels, 128);
        assert_eq!(cfg.fmin, 50.0);
        assert_eq!(cfg.fmax, 8_000.0);
        assert_eq!(cfg.top_db, 80.0);
    }

    #[test]
    fn test_spectrogram_config_from_dsp_config() {
        let dsp_cfg = DspConfig::default();
        let spec_cfg = SpectrogramConfig::from(&dsp_cfg);
        assert_eq!(spec_cfg.sample_rate, dsp_cfg.sample_rate);
        assert_eq!(spec_cfg.n_fft, dsp_cfg.n_fft);
        assert_eq!(spec_cfg.hop_length, dsp_cfg.hop_length);
        assert_eq!(spec_cfg.n_mels, dsp_cfg.n_mels);
        assert_eq!(spec_cfg.fmin, dsp_cfg.fmin);
        assert_eq!(spec_cfg.fmax, dsp_cfg.fmax);
        assert_eq!(spec_cfg.top_db, dsp_cfg.top_db);
    }

    #[test]
    fn test_spectrogram_config_num_freq_bins() {
        let cfg = SpectrogramConfig::default();
        assert_eq!(cfg.num_freq_bins(), 513);
    }

    #[test]
    fn test_compute_power_spectrogram_shape() {
        let cfg = SpectrogramConfig::default();
        let signal = vec![0.0; 17_640];
        let spec = compute_power_spectrogram(&signal, &cfg);

        assert_eq!(spec.shape()[0], 513);
        assert_eq!(spec.shape()[1], 128);
    }

    #[test]
    fn test_compute_power_spectrogram_all_positive() {
        let cfg = SpectrogramConfig::default();
        let mut signal = vec![0.0; 17_640];
        for (i, sample) in signal.iter_mut().enumerate() {
            *sample = (i as f32 * 0.01).sin();
        }

        let spec = compute_power_spectrogram(&signal, &cfg);

        for val in spec.iter() {
            assert!(*val >= 0.0);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_compute_power_spectrogram_empty_input() {
        let cfg = SpectrogramConfig::default();
        let signal = vec![];
        let spec = compute_power_spectrogram(&signal, &cfg);

        assert_eq!(spec.shape()[0], 513);
        assert_eq!(spec.shape()[1], 128);
    }

    #[test]
    fn test_build_mel_filterbank_shape() {
        let cfg = SpectrogramConfig::default();
        let filters =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

        assert_eq!(filters.shape()[0], 128);
        assert_eq!(filters.shape()[1], 513);
    }

    #[test]
    fn test_build_mel_filterbank_slaney_normalized() {
        let cfg = SpectrogramConfig::default();
        let filters =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

        for row in filters.rows() {
            for val in row.iter() {
                assert!(*val >= 0.0);
                assert!(val.is_finite());
            }
        }
    }

    #[test]
    fn test_mel_projection_shape() {
        let cfg = SpectrogramConfig::default();
        let power_spec = Array2::<f32>::ones((513, 128));
        let filterbank =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

        let mel_spec = filterbank.dot(&power_spec);

        assert_eq!(mel_spec.shape()[0], 128);
        assert_eq!(mel_spec.shape()[1], 128);
    }

    #[test]
    fn test_compute_log_mel_spectrogram_shape() {
        let cfg = SpectrogramConfig::default();
        let signal = vec![0.0; 17_640];
        let mel_basis =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);
        let log_mel = compute_log_mel_spectrogram(&signal, &cfg, &mel_basis);

        assert_eq!(log_mel.shape()[0], 128);
        assert_eq!(log_mel.shape()[1], 128);
    }

    #[test]
    fn test_compute_log_mel_spectrogram_normalized_range() {
        let cfg = SpectrogramConfig::default();
        let mut signal = vec![0.0; 17_640];
        for (i, sample) in signal.iter_mut().enumerate() {
            *sample = (i as f32 * 0.01).sin() * 0.5;
        }

        let mel_basis =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);
        let log_mel = compute_log_mel_spectrogram(&signal, &cfg, &mel_basis);

        for val in log_mel.iter() {
            assert!(*val >= 0.0);
            assert!(*val <= 1.0);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_mel_scale_roundtrip_accuracy() {
        let test_freqs = [80.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

        for &hz in &test_freqs {
            let mel = hz_to_mel(hz);
            let hz_back = mel_to_hz(mel);
            let error = (hz_back - hz).abs() / hz;
            assert!(error < 1e-5, "Roundtrip error too large for {} Hz", hz);
        }
    }

    #[test]
    fn test_mel_filterbank_slaney_area_normalization() {
        let cfg = SpectrogramConfig::default();
        let filters =
            build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

        let mel_min = hz_to_mel(cfg.fmin);
        let mel_max = hz_to_mel(cfg.fmax);
        let mel_points: Vec<f32> = (0..=cfg.n_mels + 1)
            .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f32 / (cfg.n_mels + 1) as f32))
            .collect();
        let df = cfg.sample_rate as f32 / cfg.n_fft as f32;
        let mut checked_area_filters = 0usize;

        for m in 0..cfg.n_mels {
            let row = filters.row(m);
            let non_zero_count = row.iter().filter(|&&val| val > 0.0).count();
            let sum: f32 = row.iter().sum();

            if non_zero_count >= 3 {
                let expected_enorm = 2.0 / (mel_points[m + 2] - mel_points[m]).max(1e-8);
                let peak_val = row.iter().cloned().fold(0.0f32, f32::max);

                assert!(
                    peak_val > 0.0 && peak_val <= expected_enorm + 1e-5,
                    "Mel filter {} peak {} must be in (0, {}]",
                    m,
                    peak_val,
                    expected_enorm
                );

                // For well-resolved bands (>= 5 FFT bins), Riemann area integrates to ~1.0.
                if non_zero_count >= 5 {
                    let area = sum * df;
                    assert!(
                        (area - 1.0).abs() < 0.1,
                        "Mel filter {} Slaney discrete area {} should be close to 1.0 (bins={})",
                        m,
                        area,
                        non_zero_count
                    );
                    checked_area_filters += 1;
                }

                assert!(
                    sum > 0.0 && sum.is_finite(),
                    "Mel filter {} has invalid sum {}",
                    m,
                    sum
                );
            }
        }
        assert!(
            checked_area_filters > 50,
            "Expected > 50 well-resolved Mel filters checked for Slaney area, got {}",
            checked_area_filters
        );
    }
}
