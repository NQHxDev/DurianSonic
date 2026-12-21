//! 3-channel dynamic acoustic spectrogram construction and Z-score normalization.
//!
//! Layer 0 standalone base stage (zero intra-DSP production dependencies).

use anyhow::{anyhow, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Compute temporal derivative (Delta) using symmetric weighted regression.
///
/// Applies a centered finite-difference weighted regression along the time axis (axis 1)
/// with half-width `width` (N). The formula for each time frame t is:
///
/// Delta[f, t] = sum(n=1..N: n * (S[f, clamp(t+n)] - S[f, clamp(t-n)])) / (2 * sum(n=1..N: n^2))
///
/// For N=2 (default), denominator = 2*(1^2 + 2^2) = 10.0, matching librosa/HTK conventions.
/// Edge frames use replicated boundary clamping to ensure stable finite outputs.
///
/// # Arguments
///
/// * `spec` - Input spectrogram of shape (F, T)
/// * `width` - Half-width N for the regression window (default 2)
///
/// # Returns
///
/// Delta spectrogram of shape (F, T) with all-zero output for T <= 1 or width == 0
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::compute_delta;
/// use ndarray::Array2;
///
/// let spec = Array2::from_shape_vec((3, 5), vec![
///     1.0, 2.0, 3.0, 4.0, 5.0,
///     0.5, 1.5, 2.5, 3.5, 4.5,
///     0.0, 1.0, 2.0, 3.0, 4.0,
/// ]).unwrap();
///
/// let delta = compute_delta(&spec, 2);
/// assert_eq!(delta.shape(), &[3, 5]);
/// assert!(delta.iter().all(|&v| v.is_finite()));
/// ```
pub fn compute_delta(spec: &Array2<f32>, width: usize) -> Array2<f32> {
    let (n_freq, n_time) = spec.dim();

    if n_time <= 1 || width == 0 {
        return Array2::zeros((n_freq, n_time));
    }

    let n = width;
    let denom = 2.0 * (1..=n).map(|i| (i * i) as f32).sum::<f32>();

    let mut delta = Array2::zeros((n_freq, n_time));

    for f in 0..n_freq {
        for t in 0..n_time {
            let mut numerator = 0.0;
            for k in 1..=n {
                let t_plus = (t + k).min(n_time - 1);
                let t_minus = t.saturating_sub(k);
                numerator += (k as f32) * (spec[[f, t_plus]] - spec[[f, t_minus]]);
            }
            delta[[f, t]] = numerator / denom;
        }
    }

    delta
}

/// Build 3-channel dynamic acoustic spectrogram: [Log-Mel, Delta, Delta-Delta].
///
/// Constructs a 3-channel representation suitable for MobileNetV4 RGB-pretrained stem:
/// - Channel 0: Static Log-Mel spectrogram (input)
/// - Channel 1: First temporal derivative (Delta)
/// - Channel 2: Second temporal derivative (Delta-Delta)
///
/// All channels have identical shape (F, T) and finite values. For silent/constant
/// spectrograms, Delta and Delta-Delta channels are identically zero.
///
/// # Arguments
///
/// * `log_mel` - Input Log-Mel spectrogram of shape (F, T) in [0.0, 1.0]
///
/// # Returns
///
/// Array of 3 spectrograms [ch0, ch1, ch2], each of shape (F, T)
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::build_3ch_spectrogram;
/// use ndarray::Array2;
///
/// let log_mel = Array2::from_shape_fn((128, 128), |(f, t)| {
///     (f as f32 * 0.01 + t as f32 * 0.001).clamp(0.0, 1.0)
/// });
///
/// let channels = build_3ch_spectrogram(&log_mel);
/// assert_eq!(channels.len(), 3);
/// assert_eq!(channels[0].shape(), &[128, 128]);
/// assert!(channels[1].iter().all(|&v| v.is_finite()));
/// assert!(channels[2].iter().all(|&v| v.is_finite()));
/// ```
pub fn build_3ch_spectrogram(log_mel: &Array2<f32>) -> [Array2<f32>; 3] {
    let ch0 = log_mel.clone();
    let ch1 = compute_delta(log_mel, 2);
    let ch2 = compute_delta(&ch1, 2);
    [ch0, ch1, ch2]
}

/// Normalize 3-channel spectrogram using per-channel Z-score statistics.
///
/// Applies channel-wise normalization: `(val - mean[c]) / std[c].max(STD_FLOOR)`
/// and returns a contiguous channel-first `[C, F, T]` layout suitable for Burn tensors.
///
/// # Arguments
///
/// * `channels` - Array of 3 spectrograms [ch0, ch1, ch2], each of shape (F, T)
/// * `stats` - Per-channel Z-score statistics (mean and std for 3 channels)
///
/// # Returns
///
/// Flattened `Vec<f32>` in channel-first order with length 3 * F * T
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::{normalize_3ch_spectrogram, ChannelNormStats};
/// use ndarray::Array2;
///
/// let ch0 = Array2::from_elem((128, 128), 0.5);
/// let ch1 = Array2::from_elem((128, 128), 0.0);
/// let ch2 = Array2::from_elem((128, 128), -0.5);
/// let channels = [ch0, ch1, ch2];
///
/// let stats = ChannelNormStats {
///     mean: [0.5, 0.0, -0.5],
///     std: [0.2, 0.15, 0.3],
/// };
///
/// let normalized = normalize_3ch_spectrogram(&channels, &stats);
/// assert_eq!(normalized.len(), 3 * 128 * 128);
/// assert!(normalized.iter().all(|&v| v.is_finite()));
/// ```
pub fn normalize_3ch_spectrogram(
    channels: &[Array2<f32>; 3],
    stats: &ChannelNormStats,
) -> Vec<f32> {
    let (n_freq, n_time) = channels[0].dim();
    let total_len = 3 * n_freq * n_time;
    let mut normalized = Vec::with_capacity(total_len);

    for (c, channel) in channels.iter().enumerate() {
        let mean = stats.mean[c];
        let std = stats.std[c].max(ChannelNormStats::STD_FLOOR);

        for &val in channel.iter() {
            let normed = (val - mean) / std;
            normalized.push(normed);
        }
    }

    normalized
}

/// Per-channel Z-score normalization statistics for 3-channel acoustic spectrograms.
///
/// Computed strictly on the Train split and applied identically to Val, Test, and
/// Phase 4 mobile inference to ensure distribution parity. Standard deviations are
/// floored at STD_FLOOR (1e-6) to prevent division by zero on degenerate inputs.
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::ChannelNormStats;
///
/// let stats = ChannelNormStats::identity();
/// assert_eq!(stats.mean, [0.0, 0.0, 0.0]);
/// assert_eq!(stats.std, [1.0, 1.0, 1.0]);
/// assert!(stats.validate().is_ok());
///
/// let stats_invalid = ChannelNormStats {
///     mean: [0.0, 0.0, f32::NAN],
///     std: [1.0, 1.0, 1.0],
/// };
/// assert!(stats_invalid.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelNormStats {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ChannelNormStats {
    /// Standard deviation floor to prevent division by zero
    pub const STD_FLOOR: f32 = 1e-6;

    /// Identity normalization (no-op transform)
    ///
    /// Returns stats that leave input unchanged: mean=0, std=1 for all channels.
    ///
    /// # Examples
    ///
    /// ```
    /// use durian_sonic::dsp::ChannelNormStats;
    ///
    /// let identity = ChannelNormStats::identity();
    /// assert_eq!(identity.mean, [0.0, 0.0, 0.0]);
    /// assert_eq!(identity.std, [1.0, 1.0, 1.0]);
    /// ```
    pub fn identity() -> Self {
        Self {
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        }
    }

    /// Validate that all statistics are finite and std values are >= STD_FLOOR.
    ///
    /// Returns an error if any mean or std value is NaN or Infinity, or if any
    /// std value is below STD_FLOOR (1e-6).
    ///
    /// # Examples
    ///
    /// ```
    /// use durian_sonic::dsp::ChannelNormStats;
    ///
    /// let valid_stats = ChannelNormStats {
    ///     mean: [0.5, -0.1, 0.2],
    ///     std: [0.3, 0.25, 0.4],
    /// };
    /// assert!(valid_stats.validate().is_ok());
    ///
    /// let invalid_std = ChannelNormStats {
    ///     mean: [0.0, 0.0, 0.0],
    ///     std: [1.0, 1e-7, 1.0],
    /// };
    /// assert!(invalid_std.validate().is_err());
    /// ```
    pub fn validate(&self) -> Result<()> {
        for (i, &m) in self.mean.iter().enumerate() {
            if !m.is_finite() {
                return Err(anyhow!("ChannelNormStats mean[{}] is not finite: {}", i, m));
            }
        }

        for (i, &s) in self.std.iter().enumerate() {
            if !s.is_finite() {
                return Err(anyhow!("ChannelNormStats std[{}] is not finite: {}", i, s));
            }
            if s < Self::STD_FLOOR {
                return Err(anyhow!(
                    "ChannelNormStats std[{}] is below STD_FLOOR ({}): {}",
                    i,
                    Self::STD_FLOOR,
                    s
                ));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_channel_norm_stats_std_floor_constant() {
        assert_eq!(ChannelNormStats::STD_FLOOR, 1e-6);
    }

    #[test]
    fn test_channel_norm_stats_identity() {
        let stats = ChannelNormStats::identity();
        assert_eq!(stats.mean, [0.0, 0.0, 0.0]);
        assert_eq!(stats.std, [1.0, 1.0, 1.0]);
        assert!(stats.validate().is_ok());
    }

    #[test]
    fn test_channel_norm_stats_validate_finite_mean() {
        let stats = ChannelNormStats {
            mean: [0.5, -0.1, 0.2],
            std: [0.3, 0.25, 0.4],
        };
        assert!(stats.validate().is_ok());

        let nan_mean = ChannelNormStats {
            mean: [0.0, f32::NAN, 0.0],
            std: [1.0, 1.0, 1.0],
        };
        assert!(nan_mean.validate().is_err());

        let inf_mean = ChannelNormStats {
            mean: [f32::INFINITY, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        };
        assert!(inf_mean.validate().is_err());
    }

    #[test]
    fn test_channel_norm_stats_validate_finite_std() {
        let nan_std = ChannelNormStats {
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, f32::NAN],
        };
        assert!(nan_std.validate().is_err());

        let inf_std = ChannelNormStats {
            mean: [0.0, 0.0, 0.0],
            std: [1.0, f32::INFINITY, 1.0],
        };
        assert!(inf_std.validate().is_err());
    }

    #[test]
    fn test_channel_norm_stats_validate_std_floor() {
        let below_floor = ChannelNormStats {
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1e-7, 1.0],
        };
        assert!(below_floor.validate().is_err());

        let at_floor = ChannelNormStats {
            mean: [0.0, 0.0, 0.0],
            std: [1e-6, 1e-6, 1e-6],
        };
        assert!(at_floor.validate().is_ok());

        let above_floor = ChannelNormStats {
            mean: [0.0, 0.0, 0.0],
            std: [1e-5, 1e-4, 1e-3],
        };
        assert!(above_floor.validate().is_ok());
    }

    #[test]
    fn test_compute_delta_exact_numerical_output() {
        let spec = Array2::from_shape_vec(
            (3, 5),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 1.5, 2.5, 3.5, 4.5, 0.0, 1.0, 2.0, 3.0, 4.0,
            ],
        )
        .unwrap();

        let delta = compute_delta(&spec, 2);

        assert_eq!(delta.shape(), &[3, 5]);

        let expected_t0 =
            (spec[[0, 1]] - spec[[0, 0]]) / 10.0 + 2.0 * (spec[[0, 2]] - spec[[0, 0]]) / 10.0;
        assert_relative_eq!(delta[[0, 0]], expected_t0, epsilon = 1e-6);

        let expected_t2 =
            (spec[[0, 3]] - spec[[0, 1]]) / 10.0 + 2.0 * (spec[[0, 4]] - spec[[0, 0]]) / 10.0;
        assert_relative_eq!(delta[[0, 2]], expected_t2, epsilon = 1e-6);

        let expected_t4 =
            (spec[[0, 4]] - spec[[0, 3]]) / 10.0 + 2.0 * (spec[[0, 4]] - spec[[0, 2]]) / 10.0;
        assert_relative_eq!(delta[[0, 4]], expected_t4, epsilon = 1e-6);

        for val in delta.iter() {
            assert!(val.is_finite(), "Delta output must be finite");
        }
    }

    #[test]
    fn test_compute_delta_zero_on_constant_spectrogram() {
        let constant_spec = Array2::from_elem((128, 128), 0.5);
        let delta = compute_delta(&constant_spec, 2);

        assert_eq!(delta.shape(), &[128, 128]);
        for &val in delta.iter() {
            assert_relative_eq!(val, 0.0, epsilon = 1e-6);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_compute_delta_zero_on_silent_spectrogram() {
        let silent_spec = Array2::zeros((128, 128));
        let delta = compute_delta(&silent_spec, 2);

        assert_eq!(delta.shape(), &[128, 128]);
        for &val in delta.iter() {
            assert_eq!(val, 0.0);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_compute_delta_degenerate_time_dimension() {
        let spec_t1 = Array2::from_shape_vec((128, 1), vec![0.5; 128]).unwrap();
        let delta_t1 = compute_delta(&spec_t1, 2);
        assert_eq!(delta_t1.shape(), &[128, 1]);
        for &val in delta_t1.iter() {
            assert_eq!(val, 0.0);
            assert!(val.is_finite());
        }

        let spec_t0 = Array2::zeros((128, 0));
        let delta_t0 = compute_delta(&spec_t0, 2);
        assert_eq!(delta_t0.shape(), &[128, 0]);
    }

    #[test]
    fn test_compute_delta_width_zero() {
        let spec = Array2::from_shape_vec(
            (3, 5),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 1.5, 2.5, 3.5, 4.5, 0.0, 1.0, 2.0, 3.0, 4.0,
            ],
        )
        .unwrap();

        let delta = compute_delta(&spec, 0);
        assert_eq!(delta.shape(), &[3, 5]);
        for &val in delta.iter() {
            assert_eq!(val, 0.0);
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_build_3ch_spectrogram_shape_and_channels() {
        let log_mel = Array2::from_shape_fn((128, 128), |(f, t)| {
            (f as f32 * 0.01 + t as f32 * 0.001).clamp(0.0, 1.0)
        });

        let channels = build_3ch_spectrogram(&log_mel);

        assert_eq!(channels.len(), 3);
        assert_eq!(channels[0].shape(), &[128, 128]);
        assert_eq!(channels[1].shape(), &[128, 128]);
        assert_eq!(channels[2].shape(), &[128, 128]);

        for (&orig, &ch0) in log_mel.iter().zip(channels[0].iter()) {
            assert_relative_eq!(ch0, orig, epsilon = 1e-6);
        }

        for val in channels[1].iter() {
            assert!(val.is_finite(), "Channel 1 must be finite");
        }
        for val in channels[2].iter() {
            assert!(val.is_finite(), "Channel 2 must be finite");
        }
    }

    #[test]
    fn test_build_3ch_spectrogram_silent_input() {
        let silent_log_mel = Array2::zeros((128, 128));
        let channels = build_3ch_spectrogram(&silent_log_mel);

        assert_eq!(channels.len(), 3);

        for &val in channels[0].iter() {
            assert_eq!(val, 0.0);
        }
        for &val in channels[1].iter() {
            assert_eq!(val, 0.0);
        }
        for &val in channels[2].iter() {
            assert_eq!(val, 0.0);
        }
    }

    #[test]
    fn test_normalize_3ch_spectrogram_shape_and_finite() {
        let ch0 = Array2::from_elem((128, 128), 0.5);
        let ch1 = Array2::from_elem((128, 128), 0.0);
        let ch2 = Array2::from_elem((128, 128), -0.5);
        let channels = [ch0, ch1, ch2];

        let stats = ChannelNormStats {
            mean: [0.5, 0.0, -0.5],
            std: [0.2, 0.15, 0.3],
        };

        let normalized = normalize_3ch_spectrogram(&channels, &stats);

        assert_eq!(normalized.len(), 3 * 128 * 128);

        for &val in normalized.iter() {
            assert!(val.is_finite(), "Normalized value must be finite");
        }
    }

    #[test]
    fn test_normalize_3ch_spectrogram_zero_variance_protection() {
        let ch0 = Array2::from_elem((128, 128), 1.0);
        let ch1 = Array2::from_elem((128, 128), 0.0);
        let ch2 = Array2::from_elem((128, 128), -1.0);
        let channels = [ch0, ch1, ch2];

        let stats = ChannelNormStats {
            mean: [1.0, 0.0, -1.0],
            std: [0.0, 0.0, 0.0],
        };

        let normalized = normalize_3ch_spectrogram(&channels, &stats);

        assert_eq!(normalized.len(), 3 * 128 * 128);

        for &val in normalized.iter() {
            assert!(val.is_finite(), "Must handle zero std with STD_FLOOR");
            assert!(!val.is_nan());
            assert!(!val.is_infinite());
        }
    }

    #[test]
    fn test_normalize_3ch_spectrogram_channel_first_layout() {
        let ch0 = Array2::from_shape_fn((2, 3), |(f, t)| (f * 3 + t) as f32);
        let ch1 = Array2::from_shape_fn((2, 3), |(f, t)| (f * 3 + t) as f32 + 10.0);
        let ch2 = Array2::from_shape_fn((2, 3), |(f, t)| (f * 3 + t) as f32 + 20.0);
        let channels = [ch0, ch1, ch2];

        let stats = ChannelNormStats::identity();
        let normalized = normalize_3ch_spectrogram(&channels, &stats);

        assert_eq!(normalized.len(), 3 * 2 * 3);

        assert_relative_eq!(normalized[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(normalized[1], 1.0, epsilon = 1e-6);
        assert_relative_eq!(normalized[2], 2.0, epsilon = 1e-6);

        assert_relative_eq!(normalized[6], 10.0, epsilon = 1e-6);
        assert_relative_eq!(normalized[7], 11.0, epsilon = 1e-6);

        assert_relative_eq!(normalized[12], 20.0, epsilon = 1e-6);
        assert_relative_eq!(normalized[13], 21.0, epsilon = 1e-6);
    }
}
