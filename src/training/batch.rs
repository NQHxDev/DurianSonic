//! Layer 1: Batch collation and train-only Z-score normalization.
//!
//! This module provides functions to collate TapSamples into batched tensors for training
//! and evaluation, with support for 1-channel and 3-channel (Delta/Delta-Delta) spectrograms
//! and per-channel Z-score normalization computed from Train split.

use burn::tensor::{Device, Int, Tensor};
use ndarray::Array2;

use crate::dataset::RipenessLabel;
use crate::dsp::{build_3ch_spectrogram, normalize_3ch_spectrogram};

use super::types::{DurianBatch, TapSample};

// Re-export ChannelNormStats for use by other training submodules
pub use crate::dsp::ChannelNormStats;

/// Collate a slice of TapSamples into a DurianBatch with dynamic batch size.
///
/// # Arguments
///
/// * `samples` - Slice of TapSamples to collate (B >= 1)
/// * `device` - Backend device
///
/// # Returns
///
/// DurianBatch with tensors of shape `[B, 1, 128, 128]`, `[B, 4]`, `[B]`
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::{TapSample, collate_tap_batch};
/// use durian_sonic::dataset::RipenessLabel;
/// use burn::prelude::*;
///
/// let device = Device::flex();
///
/// let samples = vec![
///     TapSample {
///         fruit_id: 1,
///         sample_num: 1,
///         tap_index: 0,
///         mel_data: vec![0.5; 16_384],
///         physics_feats: [0.5, 0.5, 0.5, 0.5],
///         label: RipenessLabel::Ripe,
///     },
/// ];
///
/// let batch = collate_tap_batch(&samples, &device);
/// assert_eq!(batch.mel_specs.dims(), [1, 1, 128, 128]);
/// ```
pub fn collate_tap_batch(samples: &[TapSample], device: &Device) -> DurianBatch {
    let batch_size = samples.len();

    // Flatten all mel_data into a single vector [B * 1 * 128 * 128]
    let mel_flat: Vec<f32> = samples
        .iter()
        .flat_map(|s| s.mel_data.iter().copied())
        .collect();

    let mel_specs = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(mel_flat, [batch_size, 1, 128, 128]),
        device,
    );

    // Flatten all physics_feats into [B * 4]
    let phys_flat: Vec<f32> = samples
        .iter()
        .flat_map(|s| s.physics_feats.iter().copied())
        .collect();

    let phys_feats = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(phys_flat, [batch_size, 4]),
        device,
    );

    // Convert labels to class indices {0, 1, 2}
    let labels: Vec<i64> = samples
        .iter()
        .map(|s| match s.label {
            RipenessLabel::Unripe => 0,
            RipenessLabel::Ripe => 1,
            RipenessLabel::Overripe => 2,
        })
        .collect();

    let targets =
        Tensor::<1, Int>::from_data(burn::tensor::TensorData::new(labels, [batch_size]), device);

    DurianBatch {
        mel_specs,
        phys_feats,
        targets,
    }
}

/// Compute per-channel Z-score normalization statistics from Train samples only.
///
/// Builds 3-channel spectrograms [Log-Mel, Delta, Delta-Delta] for all Train samples,
/// accumulates per-channel mean and standard deviation in f64 precision, and floors
/// std at ChannelNormStats::STD_FLOOR (1e-6) to prevent division by zero.
///
/// # Arguments
///
/// * `train_samples` - Train split TapSample slice (must be non-empty)
///
/// # Returns
///
/// ChannelNormStats with mean and std for 3 channels, all finite and validated
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::{TapSample, compute_channel_norm_stats};
/// use durian_sonic::dataset::RipenessLabel;
///
/// let samples = vec![
///     TapSample {
///         fruit_id: 1,
///         sample_num: 1,
///         tap_index: 0,
///         mel_data: vec![0.5; 16_384],
///         physics_feats: [0.5; 4],
///         label: RipenessLabel::Ripe,
///     },
/// ];
///
/// let stats = compute_channel_norm_stats(&samples);
/// assert!(stats.validate().is_ok());
/// ```
pub fn compute_channel_norm_stats(train_samples: &[TapSample]) -> ChannelNormStats {
    if train_samples.is_empty() {
        return ChannelNormStats::identity();
    }

    let mut sum = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];
    let mut count = 0u64;

    for sample in train_samples {
        let log_mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone())
            .expect("mel_data must be 128x128");
        let channels = build_3ch_spectrogram(&log_mel);

        for (c, channel) in channels.iter().enumerate() {
            for &val in channel.iter() {
                let v = val as f64;
                sum[c] += v;
                sum_sq[c] += v * v;
                count += 1;
            }
        }
    }

    let n = (count / 3) as f64;
    let mut mean = [0.0f32; 3];
    let mut std = [0.0f32; 3];

    for c in 0..3 {
        mean[c] = (sum[c] / n) as f32;
        let variance = (sum_sq[c] / n) - (sum[c] / n).powi(2);
        std[c] = (variance.max(0.0).sqrt() as f32).max(ChannelNormStats::STD_FLOOR);
    }

    ChannelNormStats { mean, std }
}

/// Collate 3-channel batch with on-the-fly Delta/Delta-Delta and Z-score normalization.
///
/// Preserves compact 1-channel TapSample storage while generating [B, 3, 128, 128]
/// normalized tensors for training. Builds 3-channel spectrograms on-the-fly and
/// applies per-channel Z-score normalization using Train-computed ChannelNormStats.
///
/// # Arguments
///
/// * `samples` - Batch of TapSample (1-channel mel_data preserved)
/// * `norm_stats` - Per-channel Z-score statistics from Train split
/// * `device` - Burn device for tensor allocation
///
/// # Returns
///
/// DurianBatch with mel_specs `[B, 3, 128, 128]`, phys_feats `[B, 4]`, targets `[B]`
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::{TapSample, collate_tap_batch_3ch};
/// use durian_sonic::dataset::RipenessLabel;
/// use durian_sonic::dsp::ChannelNormStats;
/// use burn::tensor::Device;
///
/// let samples = vec![
///     TapSample {
///         fruit_id: 1,
///         sample_num: 1,
///         tap_index: 0,
///         mel_data: vec![0.5; 16_384],
///         physics_feats: [0.5; 4],
///         label: RipenessLabel::Ripe,
///     },
/// ];
///
/// let stats = ChannelNormStats::identity();
/// let device = Device::flex();
/// let batch = collate_tap_batch_3ch(&samples, &stats, &device);
/// assert_eq!(batch.mel_specs.dims(), [1, 3, 128, 128]);
/// ```
pub fn collate_tap_batch_3ch(
    samples: &[TapSample],
    norm_stats: &ChannelNormStats,
    device: &Device,
) -> DurianBatch {
    let batch_size = samples.len();
    let mut mel_flat = Vec::with_capacity(batch_size * 3 * 128 * 128);

    for sample in samples {
        let log_mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone())
            .expect("mel_data must be 128x128");
        let channels = build_3ch_spectrogram(&log_mel);
        let normalized = normalize_3ch_spectrogram(&channels, norm_stats);
        mel_flat.extend(normalized);
    }

    let mel_specs = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(mel_flat, [batch_size, 3, 128, 128]),
        device,
    );

    let phys_flat: Vec<f32> = samples
        .iter()
        .flat_map(|s| s.physics_feats.iter().copied())
        .collect();

    let phys_feats = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(phys_flat, [batch_size, 4]),
        device,
    );

    let labels: Vec<i64> = samples
        .iter()
        .map(|s| match s.label {
            RipenessLabel::Unripe => 0,
            RipenessLabel::Ripe => 1,
            RipenessLabel::Overripe => 2,
        })
        .collect();

    let targets =
        Tensor::<1, Int>::from_data(burn::tensor::TensorData::new(labels, [batch_size]), device);

    DurianBatch {
        mel_specs,
        phys_feats,
        targets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn test_collate_tap_batch_dynamic_shapes() {
        let device = Device::flex();

        // Test with various batch sizes: 1 (single inference), 7 (partial epoch), 32 (full batch)
        for batch_size in [1, 7, 32] {
            let samples: Vec<TapSample> = (0..batch_size)
                .map(|i| TapSample {
                    fruit_id: (i + 1) as u32,
                    sample_num: (i + 1) as u32,
                    tap_index: i,
                    mel_data: vec![0.5; 16_384],
                    physics_feats: [0.1, 0.2, 0.3, 0.4],
                    label: match i % 3 {
                        0 => RipenessLabel::Unripe,
                        1 => RipenessLabel::Ripe,
                        _ => RipenessLabel::Overripe,
                    },
                })
                .collect();

            let batch = collate_tap_batch(&samples, &device);

            // Verify shapes
            assert_eq!(
                batch.mel_specs.dims(),
                [batch_size, 1, 128, 128],
                "Mel specs shape mismatch for B={}",
                batch_size
            );
            assert_eq!(
                batch.phys_feats.dims(),
                [batch_size, 4],
                "Physics features shape mismatch for B={}",
                batch_size
            );
            assert_eq!(
                batch.targets.dims(),
                [batch_size],
                "Targets shape mismatch for B={}",
                batch_size
            );

            // Verify data integrity (spot check)
            let mel_data = batch.mel_specs.to_data();
            for val in mel_data.iter::<f32>().take(100) {
                assert!(val.is_finite(), "Mel spec must be finite");
            }

            let targets_data = batch.targets.to_data();
            let targets_vec: Vec<i64> = targets_data.iter::<i64>().collect();
            for &t in &targets_vec {
                assert!(
                    (0..=2).contains(&t),
                    "Target must be in {{0, 1, 2}}, got {}",
                    t
                );
            }
        }
    }
}
