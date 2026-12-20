//! Layer 1: Batch collation and train-only Z-score normalization.
//!
//! This module provides functions to collate TapSamples into batched tensors for training
//! and evaluation, with support for 1-channel and 3-channel (Delta/Delta-Delta) spectrograms
//! and per-channel Z-score normalization computed from Train split.

use burn::tensor::{Device, Int, Tensor};
use ndarray::Array2;

use crate::dataset::RipenessLabel;
use crate::dsp::{build_3ch_spectrogram, normalize_3ch_spectrogram, ChannelNormStats};

use super::types::{DurianBatch, TapSample};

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

    #[test]
    fn test_compute_channel_norm_stats_train_only_computation() {
        let make_sample = |fruit_id: u32, base: f32, slope: f32| TapSample {
            fruit_id,
            sample_num: fruit_id,
            tap_index: 0,
            mel_data: (0..16_384)
                .map(|idx| {
                    let t = (idx % 128) as f32 / 127.0;
                    (base + slope * t).clamp(0.0, 1.0)
                })
                .collect(),
            physics_feats: [0.2, 0.4, 0.6, 0.8],
            label: RipenessLabel::Ripe,
        };

        let train_samples = vec![make_sample(1, 0.2, 0.2), make_sample(2, 0.4, 0.2)];
        // Validation/test samples intentionally live in a very different numerical regime
        let _val_samples = [make_sample(99, 0.95, 0.0)];

        let stats = compute_channel_norm_stats(&train_samples);
        assert!(stats.validate().is_ok());

        // Channel 0 mean must reflect Train samples only (~0.40, not pulled toward 0.95)
        let expected_ch0_mean = train_samples
            .iter()
            .flat_map(|s| s.mel_data.iter())
            .map(|&v| v as f64)
            .sum::<f64>()
            / (train_samples.len() * 16_384) as f64;
        assert!(
            (stats.mean[0] as f64 - expected_ch0_mean).abs() < 1e-5,
            "Channel 0 mean {} should match Train-only mean {}",
            stats.mean[0],
            expected_ch0_mean
        );
        assert!(stats.mean[0] < 0.5);
        assert!(stats.std[0] > 0.05);
        for c in 0..3 {
            assert!(stats.mean[c].is_finite());
            assert!(stats.std[c].is_finite() && stats.std[c] >= ChannelNormStats::STD_FLOOR);
        }

        // Empty slice falls back safely to identity stats
        let empty_stats = compute_channel_norm_stats(&[]);
        assert_eq!(empty_stats.mean, [0.0; 3]);
        assert_eq!(empty_stats.std, [1.0; 3]);
    }

    #[test]
    fn test_compute_channel_norm_stats_std_floor_protection() {
        let silent_samples = vec![
            TapSample {
                fruit_id: 1,
                sample_num: 1,
                tap_index: 0,
                mel_data: vec![0.5; 16_384],
                physics_feats: [0.0; 4],
                label: RipenessLabel::Unripe,
            },
            TapSample {
                fruit_id: 2,
                sample_num: 2,
                tap_index: 0,
                mel_data: vec![0.5; 16_384],
                physics_feats: [0.0; 4],
                label: RipenessLabel::Overripe,
            },
        ];

        let stats = compute_channel_norm_stats(&silent_samples);
        assert!(stats.validate().is_ok());
        assert!((stats.mean[0] - 0.5).abs() < 1e-6);
        assert!(stats.mean[1].abs() < 1e-6);
        assert!(stats.mean[2].abs() < 1e-6);

        for (c, &std_val) in stats.std.iter().enumerate() {
            assert!(
                (std_val - ChannelNormStats::STD_FLOOR).abs() < 1e-12,
                "Zero-variance channel {} must be floored to STD_FLOOR",
                c
            );
        }

        // Collating constant spectrograms with floored std must produce zero NaN/Inf
        let device = Device::flex();
        let batch = collate_tap_batch_3ch(&silent_samples, &stats, &device);
        let data = batch.mel_specs.to_data();
        assert!(data.iter::<f32>().all(|v| v.is_finite()));
    }

    #[test]
    fn test_collate_tap_batch_3ch_shape() {
        let device = Device::flex();
        let stats = ChannelNormStats::identity();

        for batch_size in [1, 4, 7] {
            let samples: Vec<TapSample> = (0..batch_size)
                .map(|i| TapSample {
                    fruit_id: (i + 1) as u32,
                    sample_num: (i + 1) as u32,
                    tap_index: i,
                    mel_data: (0..16_384)
                        .map(|j| ((i + j) % 100) as f32 / 100.0)
                        .collect(),
                    physics_feats: [0.1, 0.2, 0.3, 0.4],
                    label: match i % 3 {
                        0 => RipenessLabel::Unripe,
                        1 => RipenessLabel::Ripe,
                        _ => RipenessLabel::Overripe,
                    },
                })
                .collect();

            let batch = collate_tap_batch_3ch(&samples, &stats, &device);
            assert_eq!(batch.mel_specs.dims(), [batch_size, 3, 128, 128]);
            assert_eq!(batch.phys_feats.dims(), [batch_size, 4]);
            assert_eq!(batch.targets.dims(), [batch_size]);

            let mel_data = batch.mel_specs.to_data();
            assert!(mel_data.iter::<f32>().take(256).all(|v| v.is_finite()));

            let targets: Vec<i64> = batch.targets.to_data().iter::<i64>().collect();
            for (idx, &t) in targets.iter().enumerate() {
                assert_eq!(t, (idx % 3) as i64);
            }
        }
    }

    #[test]
    fn test_collate_tap_batch_3ch_preserves_compact_tap_sample() {
        let device = Device::flex();
        let mel_data: Vec<f32> = (0..16_384)
            .map(|idx| ((idx % 128) as f32 / 127.0) * 0.8 + 0.1)
            .collect();
        let original_mel = mel_data.clone();
        let samples = vec![TapSample {
            fruit_id: 7,
            sample_num: 3,
            tap_index: 0,
            mel_data,
            physics_feats: [0.25, 0.5, 0.75, 1.0],
            label: RipenessLabel::Ripe,
        }];

        let stats = compute_channel_norm_stats(&samples);
        let batch = collate_tap_batch_3ch(&samples, &stats, &device);

        // Input TapSample must stay compact 1-channel (16,384 floats) and unmutated
        assert_eq!(samples[0].mel_data.len(), 16_384);
        assert_eq!(samples[0].mel_data, original_mel);

        // On-the-fly batch tensor must expand to 3 normalized channels matching DSP pipeline
        assert_eq!(batch.mel_specs.dims(), [1, 3, 128, 128]);
        let log_mel = Array2::from_shape_vec((128, 128), original_mel).unwrap();
        let expected = normalize_3ch_spectrogram(&build_3ch_spectrogram(&log_mel), &stats);
        let actual: Vec<f32> = batch.mel_specs.to_data().iter::<f32>().collect();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-6);
        }
    }
}
