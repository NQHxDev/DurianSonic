//! Layer 1: Batch collation, on-device temporal expansion, and train-only Z-score normalization.
//!
//! Provides single-transfer 1-channel H2D batch preparation (`OnDeviceBatchPreparer`),
//! on-device batched temporal derivative computation (`compute_delta_on_device`), legacy
//! collation (`collate_tap_batch`, `collate_tap_batch_3ch`), and Train-split per-channel
//! normalization statistics (`compute_channel_norm_stats`).

use burn::tensor::{Device, Int, Tensor};
use ndarray::Array2;

use crate::augment::{
    apply_batch_spectrogram_augment_pre_sanitized, build_spectral_tilt_ramp,
    restore_autodiff_context, sanitize_unit_spectrogram, strip_autodiff_context, BatchAugmentPlan,
    SpecAugmentParams,
};
use crate::config::DspConfig;
use crate::dsp::{build_3ch_spectrogram, ChannelNormStats};

use super::types::{DurianBatch, TapSample};

/// Compute temporal derivative (Delta) on-device using symmetric weighted regression.
///
/// Applies the same centered finite-difference weighted regression as `dsp::compute_delta`
/// directly on batched 4D tensors `[B, C, F, T]` on the active compute device without
/// host readbacks. Uses edge-replication padding along the time axis (dim 3).
///
/// For width `N = 2` (typical), the formula per time frame `t` is:
/// `Delta[b, c, f, t] = sum(n=1..=2: n * (S[b, c, f, t+n] - S[b, c, f, t-n])) / 10.0`
///
/// # Arguments
///
/// * `spec` - Input spectrogram tensor of shape `[B, C, F, T]`
/// * `width` - Half-width `N` for the regression window (typically `2`)
///
/// # Returns
///
/// Delta spectrogram tensor of shape `[B, C, F, T]` with all-zero output when any spatial
/// or batch dimension is `0`, `T <= 1`, or `width == 0`.
///
/// # Examples
///
/// ```
/// use durian_sonic::training::compute_delta_on_device;
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let spec = Tensor::<4>::zeros([2, 1, 16, 16], &device);
/// let delta = compute_delta_on_device(&spec, 2);
/// assert_eq!(delta.dims(), [2, 1, 16, 16]);
/// ```
pub fn compute_delta_on_device(spec: &Tensor<4>, width: usize) -> Tensor<4> {
    let [batch_size, channels, n_freq, n_time] = spec.dims();

    if batch_size == 0 || channels == 0 || n_freq == 0 || n_time <= 1 || width == 0 {
        return Tensor::zeros_like(spec);
    }

    // Edge-replicate first and last time frames by `width` to match dsp::compute_delta clamping
    let first_col = spec
        .clone()
        .slice([0..batch_size, 0..channels, 0..n_freq, 0..1]);
    let last_col =
        spec.clone()
            .slice([0..batch_size, 0..channels, 0..n_freq, (n_time - 1)..n_time]);
    let padded = if width == 2 {
        // Avoid two repeat_dim dispatches on the default width=2 hot path
        Tensor::cat(
            vec![
                first_col.clone(),
                first_col,
                spec.clone(),
                last_col.clone(),
                last_col,
            ],
            3,
        )
    } else {
        let left_edge = first_col.repeat_dim(3, width);
        let right_edge = last_col.repeat_dim(3, width);
        Tensor::cat(vec![left_edge, spec.clone(), right_edge], 3)
    };

    let denom = 2.0 * (1..=width).map(|k| (k * k) as f32).sum::<f32>();
    let mut acc: Option<Tensor<4>> = None;

    for k in 1..=width {
        let forward = padded.clone().slice([
            0..batch_size,
            0..channels,
            0..n_freq,
            (width + k)..(width + k + n_time),
        ]);
        let backward = padded.clone().slice([
            0..batch_size,
            0..channels,
            0..n_freq,
            (width - k)..(width - k + n_time),
        ]);
        let diff = forward.sub(backward);
        let term = if k == 1 {
            diff
        } else {
            diff.mul_scalar(k as f32)
        };
        acc = Some(match acc {
            Some(prev) => prev.add(term),
            None => term,
        });
    }

    acc.unwrap_or_else(|| Tensor::zeros_like(spec))
        .div_scalar(denom)
}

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
    let labels: Vec<i64> = samples.iter().map(|s| s.label as i64).collect();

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
/// * `train_samples` - Train split `TapSample` slice (returns `ChannelNormStats::identity()` if empty)
///
/// # Returns
///
/// ChannelNormStats with mean and std for 3 channels, all finite and validated
///
/// # Panics
///
/// Panics if any `TapSample` in `train_samples` has `mel_data.len() != 16_384` (128x128).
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

/// Collate 3-channel batch with single-transfer 1-channel H2D upload and on-device 3-channel
/// temporal expansion and Z-score normalization (strictly unaugmented).
///
/// Preserves compact 1-channel `TapSample` storage while generating `[B, 3, 128, 128]`
/// normalized tensors on the active compute device without intermediate host readbacks.
///
/// # Arguments
///
/// * `samples` - Batch of `TapSample` (1-channel `mel_data` preserved)
/// * `norm_stats` - Per-channel Z-score statistics from Train split
/// * `device` - Burn device for tensor allocation
///
/// # Returns
///
/// `DurianBatch` with `mel_specs` `[B, 3, 128, 128]`, `phys_feats` `[B, 4]`, `targets` `[B]`.
///
/// # Examples
///
/// ```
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
    OnDeviceBatchPreparer::for_eval(norm_stats, device).prepare_eval_batch(samples)
}

/// Reusable on-device batch preparer for unified single-transfer training and evaluation.
///
/// Caches immutable pre-Epoch-1 unaugmented Train-split normalization tensors `[1, 3, 1, 1]`
/// (non-finite mean mapped to `0.0`, std floored at `ChannelNormStats::STD_FLOOR = 1e-6`)
/// and a default `[1, 1, 128, 1]` spectral tilt ramp on `device.without_autodiff()`.
/// Executes optional training augmentation, 3-channel Delta/Delta-Delta expansion, and
/// Z-score normalization strictly without gradient tracking, then restores the target
/// device's autodiff context cleanly.
///
/// # Examples
///
/// ```
/// use burn::tensor::Device;
/// use durian_sonic::dataset::RipenessLabel;
/// use durian_sonic::dsp::ChannelNormStats;
/// use durian_sonic::training::{OnDeviceBatchPreparer, TapSample};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let device = Device::flex().autodiff();
/// let stats = ChannelNormStats::identity();
/// let preparer = OnDeviceBatchPreparer::new(&stats, 80.0, &device);
/// let samples = vec![
///     TapSample {
///         fruit_id: 1,
///         sample_num: 1,
///         tap_index: 0,
///         mel_data: vec![0.5; 16_384],
///         physics_feats: [0.1, 0.2, 0.3, 0.4],
///         label: RipenessLabel::Ripe,
///     },
/// ];
/// let eval_batch = preparer.prepare_eval_batch(&samples);
/// assert_eq!(eval_batch.mel_specs.dims(), [1, 3, 128, 128]);
/// assert!(!eval_batch.mel_specs.is_tracked());
///
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// let train_batch = preparer.prepare_train_batch_indexed(&samples, &[0], &mut rng);
/// assert_eq!(train_batch.mel_specs.dims(), [1, 3, 128, 128]);
/// assert!(!train_batch.mel_specs.is_tracked());
/// ```
#[derive(Debug)]
pub struct OnDeviceBatchPreparer {
    target_device: Device,
    raw_device: Device,
    norm_mean: Tensor<4>,
    norm_std: Tensor<4>,
    freq_ramp: Tensor<4>,
    top_db: f32,
}

impl OnDeviceBatchPreparer {
    /// Construct a preparer for training or evaluation on `device`.
    ///
    /// Sanitizes degenerate statistics by flooring zero, negative, or non-finite `std`
    /// entries to `ChannelNormStats::STD_FLOOR` and mapping non-finite `mean` entries to `0.0`.
    /// `top_db` is used only during training augmentation (`<= 0.0` or non-finite disables
    /// tilt/noise-floor stages) and is ignored by eval methods.
    ///
    /// # Arguments
    ///
    /// * `norm_stats` - Pre-Epoch-1 unaugmented Train-split 3-channel statistics
    /// * `top_db` - Dynamic range in dB (typically `config.dsp.top_db`)
    /// * `device` - Target compute device (autodiff or non-autodiff)
    ///
    /// # Examples
    ///
    /// ```
    /// use burn::tensor::Device;
    /// use durian_sonic::dsp::ChannelNormStats;
    /// use durian_sonic::training::OnDeviceBatchPreparer;
    ///
    /// let device = Device::flex();
    /// let preparer = OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), 80.0, &device);
    /// let _ = format!("{:?}", preparer);
    /// ```
    pub fn new(norm_stats: &ChannelNormStats, top_db: f32, device: &Device) -> Self {
        let target_device = device.clone();
        let raw_device = device.clone().without_autodiff();

        let has_degenerate_stats = !norm_stats.mean.iter().all(|m| m.is_finite())
            || !norm_stats
                .std
                .iter()
                .all(|&s| s.is_finite() && s >= ChannelNormStats::STD_FLOOR);
        if has_degenerate_stats {
            tracing::warn!(
                "Sanitizing degenerate ChannelNormStats (mean={:?}, std={:?}) to finite bounds (STD_FLOOR={})",
                norm_stats.mean,
                norm_stats.std,
                ChannelNormStats::STD_FLOOR
            );
        }

        if !top_db.is_finite() || top_db <= 0.0 {
            tracing::warn!(
                "Invalid top_db={} passed to OnDeviceBatchPreparer::new; spectral tilt and noise-floor augmentation will be disabled",
                top_db
            );
        }

        let mean_sanitized: Vec<f32> = norm_stats
            .mean
            .iter()
            .map(|&m| if m.is_finite() { m } else { 0.0 })
            .collect();

        let std_sanitized: Vec<f32> = norm_stats
            .std
            .iter()
            .map(|&s| {
                if s.is_finite() && s > 0.0 {
                    s.max(ChannelNormStats::STD_FLOOR)
                } else {
                    ChannelNormStats::STD_FLOOR
                }
            })
            .collect();

        let norm_mean = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mean_sanitized, [1, 3, 1, 1]),
            &raw_device,
        );
        let norm_std = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(std_sanitized, [1, 3, 1, 1]),
            &raw_device,
        );
        let freq_ramp = build_spectral_tilt_ramp(128, &raw_device);

        Self {
            target_device,
            raw_device,
            norm_mean,
            norm_std,
            freq_ramp,
            top_db,
        }
    }

    pub(super) fn for_eval(norm_stats: &ChannelNormStats, device: &Device) -> Self {
        Self::new(norm_stats, DspConfig::default().top_db, device)
    }

    fn restore_target_device(&self, tensor: Tensor<4>) -> Tensor<4> {
        restore_autodiff_context(tensor, &self.target_device)
    }

    fn expand_and_normalize_3ch_sanitized(&self, mel_1ch: Tensor<4>) -> Tensor<4> {
        let delta = compute_delta_on_device(&mel_1ch, 2);
        let delta_delta = compute_delta_on_device(&delta, 2);
        let mel_3ch = Tensor::cat(vec![mel_1ch, delta, delta_delta], 1);
        let mel_norm = mel_3ch
            .sub(self.norm_mean.clone())
            .div(self.norm_std.clone());
        self.restore_target_device(mel_norm)
    }

    fn pack_1ch_and_metadata<'a, I>(&self, sample_iter: I) -> (Tensor<4>, Tensor<2>, Tensor<1, Int>)
    where
        I: ExactSizeIterator<Item = &'a TapSample>,
    {
        let batch_size = sample_iter.len();
        assert!(
            batch_size > 0,
            "OnDeviceBatchPreparer requires non-empty batch (batch_size >= 1)"
        );

        let mut mel_flat = Vec::with_capacity(batch_size * 128 * 128);
        let mut phys_flat = Vec::with_capacity(batch_size * 4);
        let mut labels = Vec::with_capacity(batch_size);
        let mut non_finite_phys_count = 0usize;

        for sample in sample_iter {
            assert_eq!(
                sample.mel_data.len(),
                128 * 128,
                "TapSample (fruit_id={}, sample_num={}, tap_index={}) mel_data length {} != 16384",
                sample.fruit_id,
                sample.sample_num,
                sample.tap_index,
                sample.mel_data.len()
            );
            mel_flat.extend(sample.mel_data.iter().map(|&v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }));
            for &pf in &sample.physics_feats {
                if pf.is_finite() {
                    phys_flat.push(pf);
                } else {
                    non_finite_phys_count += 1;
                    phys_flat.push(0.0);
                }
            }
            labels.push(sample.label as i64);
        }

        if non_finite_phys_count > 0 {
            tracing::warn!(
                "Sanitized {} non-finite physics feature value(s) to 0.0 during batch packing",
                non_finite_phys_count
            );
        }

        let mel_1ch = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_flat, [batch_size, 1, 128, 128]),
            &self.raw_device,
        );
        let phys_feats = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(phys_flat, [batch_size, 4]),
            &self.target_device,
        );
        let targets = Tensor::<1, Int>::from_data(
            burn::tensor::TensorData::new(labels, [batch_size]),
            &self.target_device,
        );

        (mel_1ch, phys_feats, targets)
    }

    fn prepare_eval_batch_iter<'a>(
        &self,
        samples: impl ExactSizeIterator<Item = &'a TapSample>,
    ) -> DurianBatch {
        let (mel_1ch, phys_feats, targets) = self.pack_1ch_and_metadata(samples);
        let mel_specs = self.expand_and_normalize_3ch_sanitized(mel_1ch);
        DurianBatch {
            mel_specs,
            phys_feats,
            targets,
        }
    }

    /// Expand a `[B, 1, F, T]` on-device spectrogram into Z-score normalized `[B, 3, F, T]`
    /// without gradient tracking, restoring the target device's autodiff context.
    ///
    /// Sanitizes pre-existing non-finite input elements to `0.0` before `[0.0, 1.0]` clamping
    /// and supports arbitrary `[B, 1, F, T]` dimensions.
    ///
    /// # Panics
    ///
    /// Panics if `mel_1ch.dims()[1] != 1` or if `mel_1ch` resides on a different physical device
    /// than the preparer.
    ///
    /// # Examples
    ///
    /// ```
    /// use burn::tensor::{Device, Tensor};
    /// use durian_sonic::dsp::ChannelNormStats;
    /// use durian_sonic::training::OnDeviceBatchPreparer;
    ///
    /// let device = Device::flex();
    /// let preparer = OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), 80.0, &device);
    /// let mel_1ch = Tensor::<4>::ones([2, 1, 16, 16], &device).mul_scalar(0.5);
    /// let mel_3ch = preparer.expand_and_normalize_3ch(mel_1ch);
    /// assert_eq!(mel_3ch.dims(), [2, 3, 16, 16]);
    /// ```
    pub fn expand_and_normalize_3ch(&self, mel_1ch: Tensor<4>) -> Tensor<4> {
        let (raw_mel, _) = strip_autodiff_context(mel_1ch);
        assert_eq!(
            raw_mel.dims()[1],
            1,
            "expand_and_normalize_3ch requires 1-channel input [B, 1, F, T], got {:?}",
            raw_mel.dims()
        );
        assert_eq!(
            raw_mel.device(),
            self.raw_device,
            "expand_and_normalize_3ch input device {:?} does not match preparer device {:?}",
            raw_mel.device(),
            self.raw_device
        );
        let sanitized = sanitize_unit_spectrogram(raw_mel);
        self.expand_and_normalize_3ch_sanitized(sanitized)
    }

    /// Prepare an unaugmented 3-channel normalized batch from a contiguous sample slice.
    ///
    /// # Panics
    ///
    /// Panics if `samples` is empty or any `TapSample.mel_data.len() != 16_384`.
    ///
    /// # Examples
    ///
    /// ```
    /// use burn::tensor::Device;
    /// use durian_sonic::dataset::RipenessLabel;
    /// use durian_sonic::dsp::ChannelNormStats;
    /// use durian_sonic::training::{OnDeviceBatchPreparer, TapSample};
    ///
    /// let device = Device::flex();
    /// let preparer = OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), 80.0, &device);
    /// let samples = vec![TapSample {
    ///     fruit_id: 1, sample_num: 1, tap_index: 0,
    ///     mel_data: vec![0.5; 16_384], physics_feats: [0.0; 4], label: RipenessLabel::Ripe,
    /// }];
    /// let batch = preparer.prepare_eval_batch(&samples);
    /// assert_eq!(batch.mel_specs.dims(), [1, 3, 128, 128]);
    /// ```
    pub fn prepare_eval_batch(&self, samples: &[TapSample]) -> DurianBatch {
        self.prepare_eval_batch_iter(samples.iter())
    }

    /// Prepare an unaugmented 3-channel normalized batch directly from indexed references
    /// without cloning `TapSample` host buffers.
    ///
    /// # Panics
    ///
    /// Panics if `indices` is empty, any index is out of bounds for `all_samples`,
    /// or any referenced `TapSample.mel_data.len() != 16_384`.
    ///
    /// # Examples
    ///
    /// ```
    /// use burn::tensor::Device;
    /// use durian_sonic::dataset::RipenessLabel;
    /// use durian_sonic::dsp::ChannelNormStats;
    /// use durian_sonic::training::{OnDeviceBatchPreparer, TapSample};
    ///
    /// let device = Device::flex();
    /// let preparer = OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), 80.0, &device);
    /// let samples = vec![TapSample {
    ///     fruit_id: 1, sample_num: 1, tap_index: 0,
    ///     mel_data: vec![0.5; 16_384], physics_feats: [0.0; 4], label: RipenessLabel::Ripe,
    /// }];
    /// let batch = preparer.prepare_eval_batch_indexed(&samples, &[0]);
    /// assert_eq!(batch.mel_specs.dims(), [1, 3, 128, 128]);
    /// ```
    pub fn prepare_eval_batch_indexed(
        &self,
        all_samples: &[TapSample],
        indices: &[usize],
    ) -> DurianBatch {
        self.prepare_eval_batch_iter(indices.iter().map(|&idx| &all_samples[idx]))
    }

    /// Prepare a training batch with on-device augmentation -> 3-channel expansion -> Z-score
    /// normalization directly from indexed references without cloning `TapSample` host buffers.
    ///
    /// # Panics
    ///
    /// Panics if `indices` is empty, any index is out of bounds for `all_samples`,
    /// or any referenced `TapSample.mel_data.len() != 16_384`.
    ///
    /// # Examples
    ///
    /// ```
    /// use burn::tensor::Device;
    /// use durian_sonic::dataset::RipenessLabel;
    /// use durian_sonic::dsp::ChannelNormStats;
    /// use durian_sonic::training::{OnDeviceBatchPreparer, TapSample};
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    ///
    /// let device = Device::flex();
    /// let preparer = OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), 80.0, &device);
    /// let samples = vec![TapSample {
    ///     fruit_id: 1, sample_num: 1, tap_index: 0,
    ///     mel_data: vec![0.5; 16_384], physics_feats: [0.0; 4], label: RipenessLabel::Ripe,
    /// }];
    /// let mut rng = ChaCha8Rng::seed_from_u64(42);
    /// let batch = preparer.prepare_train_batch_indexed(&samples, &[0], &mut rng);
    /// assert_eq!(batch.mel_specs.dims(), [1, 3, 128, 128]);
    /// ```
    pub fn prepare_train_batch_indexed<R: rand::Rng + ?Sized>(
        &self,
        all_samples: &[TapSample],
        indices: &[usize],
        rng: &mut R,
    ) -> DurianBatch {
        let batch_size = indices.len();
        let (mel_1ch, phys_feats, targets) =
            self.pack_1ch_and_metadata(indices.iter().map(|&idx| &all_samples[idx]));

        let params = SpecAugmentParams::training_defaults(self.top_db);
        let plan = BatchAugmentPlan::sample(batch_size, 128, 128, &params, rng);
        // pack_1ch_and_metadata already sanitized mel_1ch to finite [0.0, 1.0] on raw_device
        let mel_aug = apply_batch_spectrogram_augment_pre_sanitized(
            mel_1ch,
            &plan,
            self.top_db,
            Some(&self.freq_ramp),
        );
        let mel_specs = self.expand_and_normalize_3ch_sanitized(mel_aug);

        DurianBatch {
            mel_specs,
            phys_feats,
            targets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::RipenessLabel;
    use crate::dsp::{build_3ch_spectrogram, compute_delta, normalize_3ch_spectrogram};
    use crate::model::{DurianMobileNetV4, PoolingMode};
    use crate::training::weighted_cross_entropy_loss;
    use approx::assert_relative_eq;
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn::tensor::Device;
    use ndarray::Array2;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::sync::Mutex;

    const MAX_PARITY_ERR: f32 = 1e-4;
    const STD_FLOOR_NORM_REL_TOL: f32 = 1e-5;

    static BATCH_MODEL_INIT_LOCK: Mutex<()> = Mutex::new(());

    fn seeded_batch_test_model(seed: u64, device: &Device) -> DurianMobileNetV4 {
        let _guard = BATCH_MODEL_INIT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(seed);
        DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, device)
    }

    fn make_wave_mel(freq_scale: f32, time_scale: f32, offset: f32, use_cos: bool) -> Vec<f32> {
        (0..16_384)
            .map(|i| {
                let f = (i / 128) as f32;
                let t = (i % 128) as f32;
                let angle = f * freq_scale + t * time_scale;
                let wave = if use_cos { angle.cos() } else { angle.sin() };
                (wave * 0.35 + offset).clamp(0.0, 1.0)
            })
            .collect()
    }

    fn make_batch_sample(
        id: u32,
        mel_data: Vec<f32>,
        physics_feats: [f32; 4],
        label: RipenessLabel,
    ) -> TapSample {
        TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data,
            physics_feats,
            label,
        }
    }

    fn assert_delta_multi_ch_parity(device: &Device, label: &str) {
        let multi_ch_data: Vec<f32> = (0..(2 * 3 * 16 * 20))
            .map(|idx| ((idx * 17) % 97) as f32 / 97.0)
            .collect();
        let input_mc = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(multi_ch_data.clone(), [2, 3, 16, 20]),
            device,
        );
        let out_mc = compute_delta_on_device(&input_mc, 2);
        assert_eq!(out_mc.dims(), [2, 3, 16, 20]);
        let actual_mc: Vec<f32> = out_mc.to_data().iter::<f32>().collect();
        for b in 0..2 {
            for c in 0..3 {
                let offset = (b * 3 + c) * (16 * 20);
                let spec_2d =
                    Array2::from_shape_vec((16, 20), multi_ch_data[offset..offset + 320].to_vec())
                        .unwrap();
                let expected = compute_delta(&spec_2d, 2);
                let max_err = expected
                    .iter()
                    .zip(&actual_mc[offset..offset + 320])
                    .map(|(e, a)| (e - a).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err <= MAX_PARITY_ERR,
                    "{} multi-channel delta parity failed at b={}, c={}: err={:.6e}",
                    label,
                    b,
                    c,
                    max_err
                );
            }
        }
    }

    fn assert_degenerate_norm_stats_sanitization_on_device(device: &Device, label: &str) {
        let top_db = 80.0;
        let mel_const = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vec![0.5; 16], [1, 1, 4, 4]),
            device,
        );

        // Negative std must floor to STD_FLOOR (1e-6), NOT 1.0, and -Inf mean must map to 0.0
        let neg_std_stats = ChannelNormStats {
            mean: [0.0, 0.25, f32::NEG_INFINITY],
            std: [-0.1, -100.0, 0.0],
        };
        let out_neg: Vec<f32> = OnDeviceBatchPreparer::new(&neg_std_stats, top_db, device)
            .expand_and_normalize_3ch(mel_const.clone())
            .to_data()
            .iter::<f32>()
            .collect();
        assert_relative_eq!(
            out_neg[0],
            (0.5 - 0.0) / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );
        assert_relative_eq!(
            out_neg[16],
            (0.0 - 0.25) / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );
        assert_relative_eq!(out_neg[32], 0.0, epsilon = 1e-5);

        // Non-finite std (NaN, +Inf, -Inf) must floor to STD_FLOOR (1e-6)
        let non_finite_std_stats = ChannelNormStats {
            mean: [0.1, -0.2, 0.3],
            std: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        };
        let out_nf_std: Vec<f32> =
            OnDeviceBatchPreparer::new(&non_finite_std_stats, top_db, device)
                .expand_and_normalize_3ch(mel_const.clone())
                .to_data()
                .iter::<f32>()
                .collect();
        assert_relative_eq!(
            out_nf_std[0],
            (0.5 - 0.1) / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );
        assert_relative_eq!(
            out_nf_std[16],
            (0.0 - (-0.2)) / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );
        assert_relative_eq!(
            out_nf_std[32],
            (0.0 - 0.3) / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );

        // Non-finite mean (NaN, +Inf, -Inf) must sanitize to 0.0 while preserving finite std
        let non_finite_mean_stats = ChannelNormStats {
            mean: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            std: [0.5, 0.25, 0.2],
        };
        let out_nf_mean: Vec<f32> =
            OnDeviceBatchPreparer::new(&non_finite_mean_stats, top_db, device)
                .expand_and_normalize_3ch(mel_const.clone())
                .to_data()
                .iter::<f32>()
                .collect();
        assert_relative_eq!(out_nf_mean[0], 1.0, epsilon = 1e-5);
        assert_relative_eq!(out_nf_mean[16], 0.0, epsilon = 1e-5);
        assert_relative_eq!(out_nf_mean[32], 0.0, epsilon = 1e-5);

        // Sub-floor positive std (1e-9) clamps to STD_FLOOR while normal std (0.5) is unchanged
        let sub_floor_stats = ChannelNormStats {
            mean: [0.0, 0.2, 0.0],
            std: [1e-9, 0.5, 0.0],
        };
        let out_sub: Vec<f32> = OnDeviceBatchPreparer::new(&sub_floor_stats, top_db, device)
            .expand_and_normalize_3ch(mel_const)
            .to_data()
            .iter::<f32>()
            .collect();
        assert_relative_eq!(
            out_sub[0],
            0.5 / ChannelNormStats::STD_FLOOR,
            max_relative = STD_FLOOR_NORM_REL_TOL
        );
        assert_relative_eq!(out_sub[16], -0.4, epsilon = 1e-5);
        assert_relative_eq!(out_sub[32], 0.0, epsilon = 1e-5);

        // Non-finite physics_feats sanitize to 0.0 while finite values stay intact
        let sample_dirty_phys = vec![make_batch_sample(
            1,
            vec![0.5; 16_384],
            [f32::NAN, f32::INFINITY, -0.25, 0.4],
            RipenessLabel::Ripe,
        )];
        let batch_phys = OnDeviceBatchPreparer::new(&neg_std_stats, top_db, device)
            .prepare_eval_batch(&sample_dirty_phys);
        let phys: Vec<f32> = batch_phys.phys_feats.to_data().iter::<f32>().collect();
        assert_eq!(
            phys,
            vec![0.0, 0.0, -0.25, 0.4],
            "{}: non-finite physics_feats must sanitize to 0.0",
            label
        );

        // NaN/Inf/out-of-range mel inputs sanitize to [0.0, 1.0] before 3-channel expansion
        let dirty = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(
                vec![
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    -0.5,
                    1.5,
                    0.5,
                    0.25,
                    1.0,
                ],
                [1, 1, 2, 4],
            ),
            device,
        );
        let clean: Vec<f32> =
            OnDeviceBatchPreparer::new(&ChannelNormStats::identity(), top_db, device)
                .expand_and_normalize_3ch(dirty)
                .to_data()
                .iter::<f32>()
                .collect();
        assert!(
            clean.iter().all(|v| v.is_finite()),
            "{}: clean output must be finite",
            label
        );
        let expected_ch0 = [0.0_f32, 0.0, 0.0, 0.0, 1.0, 0.5, 0.25, 1.0];
        for (i, &exp) in expected_ch0.iter().enumerate() {
            assert_relative_eq!(clean[i], exp, epsilon = 1e-6);
        }
    }

    fn assert_autodiff_isolation_on_device(device: &Device, label: &str) {
        let samples = vec![
            make_batch_sample(
                1,
                (0..16_384).map(|i| (i % 100) as f32 / 100.0).collect(),
                [0.1, 0.2, 0.3, 0.4],
                RipenessLabel::Ripe,
            ),
            make_batch_sample(
                2,
                (0..16_384)
                    .map(|i| ((i * 3) % 100) as f32 / 100.0)
                    .collect(),
                [0.5, 0.6, 0.7, 0.8],
                RipenessLabel::Unripe,
            ),
        ];

        let norm_stats = compute_channel_norm_stats(&samples);
        let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, device);
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        let batch_train = preparer.prepare_train_batch_indexed(&samples, &[0, 1], &mut rng);
        let batch_eval = preparer.prepare_eval_batch(&samples);

        assert!(
            !batch_train.mel_specs.is_tracked(),
            "{}: train mel tracked",
            label
        );
        assert!(
            !batch_train.mel_specs.is_require_grad(),
            "{}: train mel require_grad",
            label
        );
        assert!(
            !batch_train.phys_feats.is_tracked(),
            "{}: train phys tracked",
            label
        );
        assert!(
            !batch_train.phys_feats.is_require_grad(),
            "{}: train phys require_grad",
            label
        );
        assert!(
            batch_train.mel_specs.device().is_autodiff(),
            "{}: train mel must restore autodiff device context",
            label
        );

        assert!(
            !batch_eval.mel_specs.is_tracked(),
            "{}: eval mel tracked",
            label
        );
        assert!(
            !batch_eval.mel_specs.is_require_grad(),
            "{}: eval mel require_grad",
            label
        );
        assert!(
            batch_eval.mel_specs.device().is_autodiff(),
            "{}: eval mel must restore autodiff device context",
            label
        );

        // Verify real forward + loss.backward() + AdamW parameter update works cleanly
        let mut model = seeded_batch_test_model(201, device);
        let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

        let logits_before = model.forward(
            batch_train.mel_specs.clone(),
            batch_train.phys_feats.clone(),
        );
        let before_vals: Vec<f32> = logits_before.to_data().iter::<f32>().collect();
        let loss =
            weighted_cross_entropy_loss(logits_before, &[1, 0], &[1.0, 1.0, 1.0], 0.05, device);
        let loss_val: f32 = loss.clone().into_scalar();
        assert!(loss_val.is_finite(), "{}: loss must be finite", label);

        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-2, model, grads_params);

        let logits_after = model.forward(batch_train.mel_specs, batch_train.phys_feats);
        let after_vals: Vec<f32> = logits_after.to_data().iter::<f32>().collect();
        assert!(after_vals.iter().all(|v| v.is_finite()));
        assert!(
            before_vals
                .iter()
                .zip(after_vals.iter())
                .any(|(b, a)| (b - a).abs() > 1e-6),
            "{}: AdamW step after loss.backward() must update model parameters",
            label
        );
    }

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

    #[test]
    fn test_compute_delta_on_device_parity_vs_cpu_reference() {
        let device = Device::flex();

        // Test dynamic shapes: [B, 1, F, T] with varied B, F, T (FR-012, SC-004)
        let test_cases = [
            (1, 128, 128),  // Single sample, production size
            (2, 128, 128),  // Minimum training batch
            (7, 128, 128),  // Partial batch
            (32, 128, 128), // Full batch
            (1, 64, 100),   // Non-128 F and T
            (7, 80, 50),    // Non-128 F and T, partial batch
        ];

        for (batch_size, n_mels, n_frames) in test_cases {
            let input_data: Vec<f32> = (0..(batch_size * n_mels * n_frames))
                .map(|idx| {
                    let b = idx / (n_mels * n_frames);
                    let f = (idx / n_frames) % n_mels;
                    let t = idx % n_frames;
                    ((b as f32 * 0.1 + f as f32 * 0.01 + t as f32 * 0.001).sin() * 0.5 + 0.5)
                        .clamp(0.0, 1.0)
                })
                .collect();

            let input_tensor = Tensor::<4>::from_data(
                burn::tensor::TensorData::new(
                    input_data.clone(),
                    [batch_size, 1, n_mels, n_frames],
                ),
                &device,
            );

            let result = compute_delta_on_device(&input_tensor, 2);
            assert_eq!(
                result.dims(),
                [batch_size, 1, n_mels, n_frames],
                "Output shape mismatch for B={}, F={}, T={}",
                batch_size,
                n_mels,
                n_frames
            );

            let result_vec: Vec<f32> = result.to_data().iter::<f32>().collect();

            for b in 0..batch_size {
                let start = b * n_mels * n_frames;
                let end = start + n_mels * n_frames;
                let spec_2d =
                    Array2::from_shape_vec((n_mels, n_frames), input_data[start..end].to_vec())
                        .expect("Shape must match");
                let expected_delta = compute_delta(&spec_2d, 2);
                let actual_delta = &result_vec[start..end];

                let mut max_err = 0.0_f32;
                for (idx, &expected_val) in expected_delta.iter().enumerate() {
                    let actual_val = actual_delta[idx];
                    assert!(
                        actual_val.is_finite(),
                        "Output must be finite at B={}, idx={}",
                        b,
                        idx
                    );
                    max_err = max_err.max((actual_val - expected_val).abs());
                }

                assert!(
                    max_err <= MAX_PARITY_ERR,
                    "Max absolute error {} exceeds {} for B={}, F={}, T={}, sample {}",
                    max_err,
                    MAX_PARITY_ERR,
                    batch_size,
                    n_mels,
                    n_frames,
                    b
                );
            }
        }

        assert_delta_multi_ch_parity(&device, "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_compute_delta_on_device_gpu_parity() {
        let gpu = crate::augment::shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU parity test");
        assert_delta_multi_ch_parity(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_compute_delta_on_device_degenerate_and_boundary_cases() {
        let device = Device::flex();

        // T == 1 degrades to all zeros with identical shape
        let input_t1 = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vec![0.3, 0.5, 0.7], [1, 1, 3, 1]),
            &device,
        );
        let result_t1 = compute_delta_on_device(&input_t1, 2);
        assert_eq!(result_t1.dims(), [1, 1, 3, 1]);
        assert!(
            result_t1.to_data().iter::<f32>().all(|v| v == 0.0),
            "T == 1 must produce all-zero delta tensor"
        );

        // width == 0 degrades to all zeros with identical shape
        let input_w0 = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 1, 2, 3]),
            &device,
        );
        let result_w0 = compute_delta_on_device(&input_w0, 0);
        assert_eq!(result_w0.dims(), [1, 1, 2, 3]);
        assert!(
            result_w0.to_data().iter::<f32>().all(|v| v == 0.0),
            "width == 0 must produce all-zero delta tensor"
        );

        // Boundary T == 2, width == 1: edge-replicated delta of [0.0, 1.0] is exact 0.5
        let input_t2w1 = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [1, 1, 3, 2]),
            &device,
        );
        let result_t2w1 = compute_delta_on_device(&input_t2w1, 1);
        assert_eq!(result_t2w1.dims(), [1, 1, 3, 2]);
        let data_t2w1: Vec<f32> = result_t2w1.to_data().iter::<f32>().collect();
        for (i, &v) in data_t2w1.iter().enumerate() {
            assert_relative_eq!(v, 0.5, epsilon = 1e-5);
            assert!(
                v.is_finite(),
                "T=2, width=1 value at idx {} must be finite",
                i
            );
        }

        // Zero batch dimension returns matching empty tensor without panicking
        let input_b0 = Tensor::<4>::zeros([0, 1, 8, 8], &device);
        let result_b0 = compute_delta_on_device(&input_b0, 2);
        assert_eq!(result_b0.dims(), [0, 1, 8, 8]);
    }

    #[test]
    fn test_compute_delta_on_device_general_widths_match_cpu_reference() {
        let device = Device::flex();
        let vals: Vec<f32> = (0..64).map(|i| ((i * 13) % 37) as f32 / 37.0).collect();
        let spec_2d = Array2::from_shape_vec((4, 16), vals.clone()).unwrap();
        let spec_4d =
            Tensor::<4>::from_data(burn::tensor::TensorData::new(vals, [1, 1, 4, 16]), &device);

        for width in [1_usize, 3] {
            let expected = compute_delta(&spec_2d, width);
            let actual: Vec<f32> = compute_delta_on_device(&spec_4d, width)
                .to_data()
                .iter::<f32>()
                .collect();
            let max_err = expected
                .iter()
                .zip(actual.iter())
                .map(|(e, a)| (e - a).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err <= MAX_PARITY_ERR,
                "width={} delta parity failed: max_err={:.6e}",
                width,
                max_err
            );
        }
    }

    #[test]
    fn test_on_device_batch_preparer_new_sanitizes_degenerate_norm_stats() {
        assert_degenerate_norm_stats_sanitization_on_device(&Device::flex(), "CPU Flex");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_on_device_batch_preparer_new_sanitizes_degenerate_norm_stats_gpu() {
        let gpu = crate::augment::shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU norm-stats sanitization test");
        assert_degenerate_norm_stats_sanitization_on_device(&gpu, "GPU Wgpu");
    }

    #[test]
    fn test_on_device_batch_preparer_eval_parity_vs_cpu_reference() {
        let device_cpu = Device::flex();
        let top_db = 80.0;
        let norm_stats = ChannelNormStats {
            mean: [0.3, 0.1, -0.05],
            std: [0.2, 0.15, 0.1],
        };

        let samples = vec![
            make_batch_sample(
                1,
                make_wave_mel(0.01, 0.005, 0.5, false),
                [0.1, 0.2, 0.3, 0.4],
                RipenessLabel::Ripe,
            ),
            make_batch_sample(
                2,
                make_wave_mel(0.02, -0.003, 0.6, true),
                [0.5, 0.6, 0.7, 0.8],
                RipenessLabel::Unripe,
            ),
        ];

        let mut expected_flat = Vec::with_capacity(2 * 3 * 16_384);
        for sample in &samples {
            let log_mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone()).unwrap();
            expected_flat.extend(normalize_3ch_spectrogram(
                &build_3ch_spectrogram(&log_mel),
                &norm_stats,
            ));
        }

        let preparer_cpu = OnDeviceBatchPreparer::new(&norm_stats, top_db, &device_cpu);
        let batch_cpu = preparer_cpu.prepare_eval_batch(&samples);
        assert_eq!(batch_cpu.mel_specs.dims(), [2, 3, 128, 128]);
        let cpu_eval_vec: Vec<f32> = batch_cpu.mel_specs.to_data().iter::<f32>().collect();

        let max_err_cpu = expected_flat
            .iter()
            .zip(cpu_eval_vec.iter())
            .map(|(e, a)| (e - a).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err_cpu <= MAX_PARITY_ERR,
            "CPU eval parity err={:.6e} > {}",
            max_err_cpu,
            MAX_PARITY_ERR
        );

        // prepare_eval_batch_indexed matches prepare_eval_batch and preserves reordered indices
        let batch_indexed = preparer_cpu.prepare_eval_batch_indexed(&samples, &[0, 1]);
        let indexed_vec: Vec<f32> = batch_indexed.mel_specs.to_data().iter::<f32>().collect();
        assert_eq!(cpu_eval_vec, indexed_vec);

        let batch_reordered = preparer_cpu.prepare_eval_batch_indexed(&samples, &[1, 0]);
        let reordered_mel: Vec<f32> = batch_reordered.mel_specs.to_data().iter::<f32>().collect();
        let sample_stride = 3 * 16_384;
        assert_eq!(
            &reordered_mel[0..sample_stride],
            &cpu_eval_vec[sample_stride..]
        );
        assert_eq!(
            &reordered_mel[sample_stride..],
            &cpu_eval_vec[0..sample_stride]
        );
        let reordered_phys: Vec<f32> = batch_reordered.phys_feats.to_data().iter::<f32>().collect();
        assert_eq!(reordered_phys, vec![0.5, 0.6, 0.7, 0.8, 0.1, 0.2, 0.3, 0.4]);
        let reordered_targets: Vec<i64> = batch_reordered.targets.to_data().iter::<i64>().collect();
        assert_eq!(reordered_targets, vec![0, 1]);
    }

    #[test]
    fn test_on_device_batch_preparer_expand_and_normalize_3ch_generalized_shape_and_sanitization() {
        let norm_stats = ChannelNormStats {
            mean: [0.3, 0.1, -0.05],
            std: [0.2, 0.15, 0.1],
        };
        let mut gen_vals: Vec<f32> = (0..(2 * 64 * 40))
            .map(|i| ((i * 11) % 100) as f32 / 100.0)
            .collect();
        gen_vals[0] = f32::NAN;
        gen_vals[1] = f32::INFINITY;

        let gen_sanitized: Vec<f32> = gen_vals
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let mut gen_expected = Vec::with_capacity(2 * 3 * 64 * 40);
        for b in 0..2 {
            let start = b * 64 * 40;
            let arr =
                Array2::from_shape_vec((64, 40), gen_sanitized[start..start + 64 * 40].to_vec())
                    .unwrap();
            gen_expected.extend(normalize_3ch_spectrogram(
                &build_3ch_spectrogram(&arr),
                &norm_stats,
            ));
        }

        let ad_device = Device::flex().autodiff();
        let ad_preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &ad_device);
        let gen_tensor = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(gen_vals, [2, 1, 64, 40]),
            &ad_device,
        )
        .require_grad();
        let expanded = ad_preparer.expand_and_normalize_3ch(gen_tensor);
        assert_eq!(expanded.dims(), [2, 3, 64, 40]);
        assert!(!expanded.is_tracked() && !expanded.is_require_grad());

        let expanded_vals: Vec<f32> = expanded.to_data().iter::<f32>().collect();
        let gen_err = expanded_vals
            .iter()
            .zip(gen_expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            gen_err <= MAX_PARITY_ERR,
            "Generalized [2, 1, 64, 40] parity err={:.6e} > {}",
            gen_err,
            MAX_PARITY_ERR
        );
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_on_device_batch_preparer_cpu_vs_gpu_drift() {
        let device_cpu = Device::flex();
        let device_gpu = crate::augment::shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for CPU-vs-GPU drift test");
        let top_db = 80.0;
        let norm_stats = ChannelNormStats {
            mean: [0.3, 0.1, -0.05],
            std: [0.2, 0.15, 0.1],
        };
        let samples = vec![
            make_batch_sample(
                1,
                make_wave_mel(0.01, 0.005, 0.5, false),
                [0.1, 0.2, 0.3, 0.4],
                RipenessLabel::Ripe,
            ),
            make_batch_sample(
                2,
                make_wave_mel(0.02, -0.003, 0.6, true),
                [0.5, 0.6, 0.7, 0.8],
                RipenessLabel::Unripe,
            ),
        ];

        let preparer_cpu = OnDeviceBatchPreparer::new(&norm_stats, top_db, &device_cpu);
        let preparer_gpu = OnDeviceBatchPreparer::new(&norm_stats, top_db, &device_gpu);

        let cpu_eval_vec: Vec<f32> = preparer_cpu
            .prepare_eval_batch(&samples)
            .mel_specs
            .to_data()
            .iter::<f32>()
            .collect();
        let gpu_eval_vec: Vec<f32> = preparer_gpu
            .prepare_eval_batch(&samples)
            .mel_specs
            .to_data()
            .iter::<f32>()
            .collect();
        let eval_drift = cpu_eval_vec
            .iter()
            .zip(gpu_eval_vec.iter())
            .map(|(c, g)| (c - g).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            eval_drift <= MAX_PARITY_ERR,
            "CPU vs GPU unaugmented 3-ch drift {:.6e} > {}",
            eval_drift,
            MAX_PARITY_ERR
        );

        let mut rng_cpu = ChaCha8Rng::seed_from_u64(777);
        let aug_cpu_vec: Vec<f32> = preparer_cpu
            .prepare_train_batch_indexed(&samples, &[0, 1], &mut rng_cpu)
            .mel_specs
            .to_data()
            .iter::<f32>()
            .collect();
        let mut rng_gpu = ChaCha8Rng::seed_from_u64(777);
        let aug_gpu_vec: Vec<f32> = preparer_gpu
            .prepare_train_batch_indexed(&samples, &[0, 1], &mut rng_gpu)
            .mel_specs
            .to_data()
            .iter::<f32>()
            .collect();
        let aug_drift = aug_cpu_vec
            .iter()
            .zip(aug_gpu_vec.iter())
            .map(|(c, g)| (c - g).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            aug_drift <= MAX_PARITY_ERR,
            "CPU vs GPU augmented 3-ch drift {:.6e} > {}",
            aug_drift,
            MAX_PARITY_ERR
        );
    }

    #[test]
    fn test_on_device_batch_preparer_train_batch_indexed_augmented_pipeline() {
        let device = Device::flex();
        let mel_data_0 = make_wave_mel(0.02, 0.01, 0.5, false);
        let mel_data_1 = make_wave_mel(0.03, -0.02, 0.45, true);
        let mut mel_data_2 = make_wave_mel(0.015, 0.025, 0.55, false);
        mel_data_2[100] = f32::NAN;
        mel_data_2[200] = f32::INFINITY;
        mel_data_2[300] = -0.5;
        mel_data_2[400] = 1.5;

        let samples = vec![
            make_batch_sample(1, mel_data_0, [1.0, 2.0, 3.0, 4.0], RipenessLabel::Ripe),
            make_batch_sample(2, mel_data_1, [5.0, 6.0, 7.0, 8.0], RipenessLabel::Unripe),
            make_batch_sample(
                3,
                mel_data_2,
                [9.0, 10.0, 11.0, 12.0],
                RipenessLabel::Overripe,
            ),
        ];

        let norm_stats = ChannelNormStats {
            mean: [0.4, 0.2, 0.0],
            std: [0.3, 0.2, 0.15],
        };
        let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let batch = preparer.prepare_train_batch_indexed(&samples, &[0, 1, 2], &mut rng);

        assert_eq!(batch.mel_specs.dims(), [3, 3, 128, 128]);
        assert_eq!(batch.phys_feats.dims(), [3, 4]);
        assert_eq!(batch.targets.dims(), [3]);

        let mel_data: Vec<f32> = batch.mel_specs.to_data().iter::<f32>().collect();
        assert!(mel_data.iter().all(|v| v.is_finite()));

        // Verify strict physical order: ch1 (Delta) and ch2 (Delta-Delta) match CPU DSP derivatives
        // computed from the augmented ch0 spectrogram after de-normalizing ch0.
        let plane = 128 * 128;
        for b in 0..3 {
            let sample_off = b * 3 * plane;
            let aug_ch0: Vec<f32> = mel_data[sample_off..sample_off + plane]
                .iter()
                .map(|&z| z * norm_stats.std[0] + norm_stats.mean[0])
                .collect();
            let aug_2d = Array2::from_shape_vec((128, 128), aug_ch0).unwrap();
            let expected_3ch =
                normalize_3ch_spectrogram(&build_3ch_spectrogram(&aug_2d), &norm_stats);
            let max_delta_err = mel_data[sample_off + plane..sample_off + 3 * plane]
                .iter()
                .zip(expected_3ch[plane..3 * plane].iter())
                .map(|(a, e)| (a - e).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_delta_err <= MAX_PARITY_ERR,
                "Sample {} ch1/ch2 deltas do not match augmented ch0 (err={:.6e})",
                b,
                max_delta_err
            );
        }

        let phys_data: Vec<f32> = batch.phys_feats.to_data().iter::<f32>().collect();
        assert_eq!(
            &phys_data[0..12],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
        let targets_data: Vec<i64> = batch.targets.to_data().iter::<i64>().collect();
        assert_eq!(targets_data, vec![1, 0, 2]);

        // Verify non-contiguous/reordered training indices [2, 0] align mel_specs, phys_feats,
        // and targets identically to a contiguous slice [samples[2], samples[0]] with the same seed.
        let mut rng_reordered = ChaCha8Rng::seed_from_u64(99);
        let batch_reordered =
            preparer.prepare_train_batch_indexed(&samples, &[2, 0], &mut rng_reordered);
        let reordered_slice = vec![samples[2].clone(), samples[0].clone()];
        let mut rng_direct = ChaCha8Rng::seed_from_u64(99);
        let batch_direct =
            preparer.prepare_train_batch_indexed(&reordered_slice, &[0, 1], &mut rng_direct);

        let reordered_mel: Vec<f32> = batch_reordered.mel_specs.to_data().iter::<f32>().collect();
        let direct_mel: Vec<f32> = batch_direct.mel_specs.to_data().iter::<f32>().collect();
        assert_eq!(
            reordered_mel, direct_mel,
            "Reordered indices [2, 0] must align mel_specs identically to [samples[2], samples[0]]"
        );
        let reordered_phys: Vec<f32> = batch_reordered.phys_feats.to_data().iter::<f32>().collect();
        assert_eq!(
            reordered_phys,
            vec![9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0]
        );
        let reordered_targets: Vec<i64> = batch_reordered.targets.to_data().iter::<i64>().collect();
        assert_eq!(reordered_targets, vec![2, 1]);

        // Augmentation actually modifies the batch compared to unaugmented evaluation
        let batch_unaug = preparer.prepare_eval_batch(&samples);
        let mel_unaug: Vec<f32> = batch_unaug.mel_specs.to_data().iter::<f32>().collect();
        assert!(mel_data
            .iter()
            .zip(mel_unaug.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6));
    }

    #[test]
    fn test_on_device_batch_preparer_autodiff_isolation() {
        assert_autodiff_isolation_on_device(&Device::flex().autodiff(), "CPU Flex Autodiff");
    }

    #[test]
    #[ignore = "requires WGPU GPU adapter"]
    fn test_on_device_batch_preparer_autodiff_isolation_gpu() {
        let gpu = crate::augment::shared_test_wgpu_device()
            .expect("WGPU GPU adapter required for GPU autodiff isolation test");
        assert_autodiff_isolation_on_device(&gpu.autodiff(), "GPU Wgpu Autodiff");
    }
}
