//! Layer 2: Model evaluation with dual-level metrics.
//!
//! This module evaluates trained DurianMobileNetV4 models on test/validation splits,
//! computing both tap-level (individual 0.8s windows) and recording-level (entropy-weighted
//! aggregated fruit predictions) confusion matrices and classification metrics.

use std::collections::BTreeMap;

use burn::module::Module;
use burn::tensor::Device;

use crate::dataset::RipenessLabel;
use crate::dsp::ChannelNormStats;
use crate::model::DurianMobileNetV4;

use super::aggregation::aggregate_recording_probabilities;
use super::batch::OnDeviceBatchPreparer;
use super::metrics::ConfusionMatrix3x3;
use super::types::{DualLevelEvaluation, RecordingPredictionDetail, TapSample};

/// Evaluates model with a pre-built `OnDeviceBatchPreparer`, returning dual-level metrics
/// and per-recording prediction details without re-uploading static normalization tensors.
pub(super) fn evaluate_model_with_preparer(
    model: &DurianMobileNetV4,
    samples: &[TapSample],
    preparer: &OnDeviceBatchPreparer,
    batch_size: usize,
) -> (DualLevelEvaluation, Vec<RecordingPredictionDetail>) {
    // Freeze model clone for inference so BatchNorm uses running_mean/running_var
    // (instead of normalizing across unshuffled validation/test mini-batches)
    // and Dropout is completely disabled.
    let eval_model = model.clone().freeze();

    let mut tap_level_cm = ConfusionMatrix3x3::default();
    let mut recording_groups: BTreeMap<u32, (u32, RipenessLabel, Vec<[f32; 3]>)> = BTreeMap::new();
    let mut non_finite_prob_taps = 0usize;

    if samples.is_empty() {
        tracing::warn!("evaluate_model_with_preparer called with empty sample slice");
    }

    for chunk in samples.chunks(batch_size.max(1)) {
        let batch = preparer.prepare_eval_batch(chunk);
        let probs = eval_model.forward_proba(batch.mel_specs, batch.phys_feats);
        assert_eq!(
            probs.dims(),
            [chunk.len(), 3],
            "evaluate_model_with_preparer requires 3-class probabilities [B, 3], got {:?}",
            probs.dims()
        );

        let probs_data = probs.to_data();
        let probs_vec: Vec<f32> = probs_data.iter::<f32>().collect();

        for (i, sample) in chunk.iter().enumerate() {
            let prob_slice = &probs_vec[i * 3..(i + 1) * 3];
            let tap_probs = [prob_slice[0], prob_slice[1], prob_slice[2]];
            if !tap_probs.iter().all(|p| p.is_finite()) {
                non_finite_prob_taps += 1;
            }

            let predicted_class = tap_probs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            let actual_class = sample.label as usize;
            tap_level_cm.record(actual_class, predicted_class);

            recording_groups
                .entry(sample.sample_num)
                .or_insert_with(|| (sample.fruit_id, sample.label, Vec::new()))
                .2
                .push(tap_probs);
        }
    }

    if non_finite_prob_taps > 0 {
        tracing::error!(
            "Encountered {} tap(s) with non-finite model probabilities during evaluation; metrics may be invalid",
            non_finite_prob_taps
        );
    }

    let class_names = ["Unripe", "Ripe", "Overripe"];
    let mut recording_level_cm = ConfusionMatrix3x3::default();
    let mut details = Vec::with_capacity(recording_groups.len());

    for (sample_num, (fruit_id, label, tap_probs)) in recording_groups {
        let aggregated = aggregate_recording_probabilities(&tap_probs);
        let (predicted_class, &confidence) = aggregated
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &0.0));

        let actual_class = label as usize;
        recording_level_cm.record(actual_class, predicted_class);

        details.push(RecordingPredictionDetail {
            sample_num,
            fruit_id,
            actual_class: class_names[actual_class].to_string(),
            predicted_class: class_names[predicted_class].to_string(),
            is_correct: actual_class == predicted_class,
            num_taps: tap_probs.len(),
            prob_unripe: aggregated[0],
            prob_ripe: aggregated[1],
            prob_overripe: aggregated[2],
            confidence,
        });
    }

    let eval = DualLevelEvaluation {
        tap_level: tap_level_cm.compute_report(),
        recording_level: recording_level_cm.compute_report(),
    };

    (eval, details)
}

/// Evaluates model with both dual-level metrics and per-recording prediction details.
///
/// Internal helper that returns detailed recording predictions alongside the standard
/// dual-level evaluation report. Used by training pipeline to generate test_predictions.csv.
pub(super) fn evaluate_model_with_details(
    model: &DurianMobileNetV4,
    samples: &[TapSample],
    norm_stats: &ChannelNormStats,
    batch_size: usize,
    device: &Device,
) -> (DualLevelEvaluation, Vec<RecordingPredictionDetail>) {
    let preparer = OnDeviceBatchPreparer::for_eval(norm_stats, device);
    evaluate_model_with_preparer(model, samples, &preparer, batch_size)
}

/// Evaluates model on a dataset split, producing dual-level (tap and recording) evaluation reports.
///
/// Automatically freezes a clone of the model so `BatchNorm` uses running statistics
/// and `Dropout` is disabled during evaluation.
///
/// # Arguments
/// - `model`: The neural network to evaluate
/// - `samples`: TapSample dataset split to evaluate
/// - `norm_stats`: Per-channel Z-score normalization statistics from the Train split
/// - `batch_size`: Batch size for forward passes
/// - `device`: Backend device
///
/// # Returns
/// DualLevelEvaluation containing:
/// - `tap_level`: Individual tap predictions vs ground truth
/// - `recording_level`: Entropy-weighted aggregated recording predictions vs ground truth
///
/// # Examples
///
/// ```no_run
/// use burn::tensor::Device;
/// use durian_sonic::dsp::ChannelNormStats;
/// use durian_sonic::model::{DurianMobileNetV4, PoolingMode};
/// use durian_sonic::training::{evaluate_model, TapSample};
///
/// let device = Device::flex();
/// let model = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
/// let samples: Vec<TapSample> = vec![];
/// let eval = evaluate_model(&model, &samples, &ChannelNormStats::identity(), 16, &device);
/// assert!(eval.tap_level.macro_f1.is_finite());
/// ```
pub fn evaluate_model(
    model: &DurianMobileNetV4,
    samples: &[TapSample],
    norm_stats: &ChannelNormStats,
    batch_size: usize,
    device: &Device,
) -> DualLevelEvaluation {
    evaluate_model_with_details(model, samples, norm_stats, batch_size, device).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{build_3ch_spectrogram, normalize_3ch_spectrogram};
    use crate::model::{DurianMobileNetV4, PoolingMode};
    use approx::assert_relative_eq;
    use burn::tensor::{Device, Tensor};
    use ndarray::Array2;
    use std::sync::Mutex;

    const PROB_SUM_TOLERANCE: f32 = 1e-5;
    const PARITY_TOLERANCE: f32 = 1e-4;

    static EVAL_MODEL_INIT_LOCK: Mutex<()> = Mutex::new(());

    fn seeded_eval_model(seed: u64, device: &Device) -> DurianMobileNetV4 {
        let _guard = EVAL_MODEL_INIT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(seed);
        DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            64,
            3,
            0.2,
            device,
        )
    }

    fn make_eval_sample(
        fruit_id: u32,
        sample_num: u32,
        tap_index: usize,
        mel_data: Vec<f32>,
        physics_feats: [f32; 4],
        label: RipenessLabel,
    ) -> TapSample {
        TapSample {
            fruit_id,
            sample_num,
            tap_index,
            mel_data,
            physics_feats,
            label,
        }
    }

    fn make_non_const_mel(phase: f32) -> Vec<f32> {
        (0..128 * 128)
            .map(|i| {
                let f = (i / 128) as f32;
                let t = (i % 128) as f32;
                ((f * 0.03 + t * 0.05 + phase).sin() * 0.35 + 0.5).clamp(0.0, 1.0)
            })
            .collect()
    }

    /// Computes expected per-recording probabilities independently using CPU DSP
    /// `build_3ch_spectrogram` + `normalize_3ch_spectrogram` and frozen `forward_proba`.
    fn cpu_reference_recording_probs(
        model: &DurianMobileNetV4,
        samples: &[TapSample],
        norm_stats: &ChannelNormStats,
        device: &Device,
    ) -> BTreeMap<u32, [f32; 3]> {
        let eval_model = model.clone().freeze();
        let mut grouped: BTreeMap<u32, Vec<[f32; 3]>> = BTreeMap::new();

        for sample in samples {
            let sanitized_mel: Vec<f32> = sample
                .mel_data
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        v.clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            let log_mel = Array2::from_shape_vec((128, 128), sanitized_mel).unwrap();
            let norm_3ch = normalize_3ch_spectrogram(&build_3ch_spectrogram(&log_mel), norm_stats);
            let mel_t = Tensor::<4>::from_data(
                burn::tensor::TensorData::new(norm_3ch, [1, 3, 128, 128]),
                device,
            );
            let phys_sanitized: Vec<f32> = sample
                .physics_feats
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect();
            let phys_t = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(phys_sanitized, [1, 4]),
                device,
            );
            let probs: Vec<f32> = eval_model
                .forward_proba(mel_t, phys_t)
                .to_data()
                .iter::<f32>()
                .collect();
            grouped
                .entry(sample.sample_num)
                .or_default()
                .push([probs[0], probs[1], probs[2]]);
        }

        grouped
            .into_iter()
            .map(|(sample_num, tap_probs)| {
                (sample_num, aggregate_recording_probabilities(&tap_probs))
            })
            .collect()
    }

    #[test]
    fn test_evaluate_model_characterization_baseline() {
        let device = Device::flex();

        // Multi-recording split: Rec 1 (5 taps), Rec 2 (3 taps), Rec 3 (1 tap, B=1 edge case)
        let samples = vec![
            make_eval_sample(
                1,
                1,
                0,
                make_non_const_mel(0.1),
                [1.0, 2.0, 3.0, 4.0],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                1,
                1,
                1,
                make_non_const_mel(0.2),
                [1.1, 2.1, 3.1, 4.1],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                1,
                1,
                2,
                make_non_const_mel(0.3),
                [1.2, 2.2, 3.2, 4.2],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                1,
                1,
                3,
                make_non_const_mel(0.4),
                [1.3, 2.3, 3.3, 4.3],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                1,
                1,
                4,
                make_non_const_mel(0.5),
                [1.4, 2.4, 3.4, 4.4],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                2,
                2,
                0,
                make_non_const_mel(1.0),
                [5.0, 6.0, 7.0, 8.0],
                RipenessLabel::Ripe,
            ),
            make_eval_sample(
                2,
                2,
                1,
                make_non_const_mel(1.1),
                [5.1, 6.1, 7.1, 8.1],
                RipenessLabel::Ripe,
            ),
            make_eval_sample(
                2,
                2,
                2,
                make_non_const_mel(1.2),
                [5.2, 6.2, 7.2, 8.2],
                RipenessLabel::Ripe,
            ),
            make_eval_sample(
                3,
                3,
                0,
                make_non_const_mel(2.0),
                [9.0, 10.0, 11.0, 12.0],
                RipenessLabel::Overripe,
            ),
        ];

        let norm_stats = ChannelNormStats {
            mean: [0.4, 0.2, 0.0],
            std: [0.3, 0.2, 0.15],
        };
        let model = seeded_eval_model(301, &device);
        let expected_probs = cpu_reference_recording_probs(&model, &samples, &norm_stats, &device);

        // batch_size = 4 exercises full [4, 4] and trailing partial [1] chunks
        let (eval, details) =
            evaluate_model_with_details(&model, &samples, &norm_stats, 4, &device);

        let tap_total: usize = eval
            .tap_level
            .confusion
            .iter()
            .flat_map(|row| row.iter())
            .sum();
        let rec_total: usize = eval
            .recording_level
            .confusion
            .iter()
            .flat_map(|row| row.iter())
            .sum();
        assert_eq!(tap_total, 9);
        assert_eq!(rec_total, 3);
        assert_eq!(details.len(), 3);
        assert_eq!((details[0].sample_num, details[0].num_taps), (1, 5));
        assert_eq!((details[1].sample_num, details[1].num_taps), (2, 3));
        assert_eq!((details[2].sample_num, details[2].num_taps), (3, 1));

        for detail in &details {
            let prob_sum = detail.prob_unripe + detail.prob_ripe + detail.prob_overripe;
            assert_relative_eq!(prob_sum, 1.0, epsilon = PROB_SUM_TOLERANCE);
            let exp = expected_probs[&detail.sample_num];
            assert_relative_eq!(detail.prob_unripe, exp[0], epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(detail.prob_ripe, exp[1], epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(detail.prob_overripe, exp[2], epsilon = PARITY_TOLERANCE);
        }

        // B = 1 standalone split matches Recording 3's single-tap evaluation
        let eval_single = evaluate_model(&model, &samples[8..9], &norm_stats, 4, &device);
        let single_tap_total: usize = eval_single
            .tap_level
            .confusion
            .iter()
            .flat_map(|row| row.iter())
            .sum();
        let single_rec_total: usize = eval_single
            .recording_level
            .confusion
            .iter()
            .flat_map(|row| row.iter())
            .sum();
        assert_eq!(single_tap_total, 1);
        assert_eq!(single_rec_total, 1);
    }

    #[test]
    fn test_evaluate_model_sanitizes_non_finite_inputs_and_is_batch_size_invariant() {
        let device = Device::flex();

        let mut dirty_mel = make_non_const_mel(0.1);
        dirty_mel[0] = f32::NAN;
        dirty_mel[1] = f32::INFINITY;
        dirty_mel[2] = -0.5;

        let samples = vec![
            make_eval_sample(
                1,
                1,
                0,
                dirty_mel,
                [1.0, 2.0, 3.0, 4.0],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                1,
                1,
                1,
                make_non_const_mel(0.7),
                [1.1, 2.1, 3.1, 4.1],
                RipenessLabel::Unripe,
            ),
            make_eval_sample(
                2,
                2,
                0,
                make_non_const_mel(1.3),
                [5.0, 6.0, 7.0, 8.0],
                RipenessLabel::Ripe,
            ),
        ];

        let norm_stats = ChannelNormStats {
            mean: [0.4, 0.2, 0.0],
            std: [0.3, 0.2, 0.15],
        };
        let model = seeded_eval_model(302, &device);
        let expected_probs = cpu_reference_recording_probs(&model, &samples, &norm_stats, &device);

        let (_, details_bs2) =
            evaluate_model_with_details(&model, &samples, &norm_stats, 2, &device);
        let (_, details_repeat) =
            evaluate_model_with_details(&model, &samples, &norm_stats, 2, &device);
        let (_, details_bs1) =
            evaluate_model_with_details(&model, &samples, &norm_stats, 1, &device);

        assert_eq!(details_bs2.len(), 2);
        for ((d2, d_rep), d1) in details_bs2
            .iter()
            .zip(details_repeat.iter())
            .zip(details_bs1.iter())
        {
            let exp = expected_probs[&d2.sample_num];
            assert_relative_eq!(d2.prob_unripe, exp[0], epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(d2.prob_ripe, exp[1], epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(d2.prob_overripe, exp[2], epsilon = PARITY_TOLERANCE);

            // Repeated calls are deterministic and batch-size invariant (strictly unaugmented)
            assert_relative_eq!(d2.prob_unripe, d_rep.prob_unripe, epsilon = 1e-6);
            assert_relative_eq!(d2.prob_ripe, d_rep.prob_ripe, epsilon = 1e-6);
            assert_relative_eq!(d2.prob_overripe, d_rep.prob_overripe, epsilon = 1e-6);

            assert_relative_eq!(d2.prob_unripe, d1.prob_unripe, epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(d2.prob_ripe, d1.prob_ripe, epsilon = PARITY_TOLERANCE);
            assert_relative_eq!(
                d2.prob_overripe,
                d1.prob_overripe,
                epsilon = PARITY_TOLERANCE
            );
        }
    }

    #[test]
    fn test_evaluate_model_empty_samples_and_zero_batch_size() {
        let device = Device::flex();
        let model = seeded_eval_model(303, &device);
        let norm_stats = ChannelNormStats::identity();

        let (empty_eval, empty_details) =
            evaluate_model_with_details(&model, &[], &norm_stats, 0, &device);
        assert!(empty_details.is_empty());
        assert_eq!(empty_eval.tap_level.confusion, [[0; 3]; 3]);
        assert_eq!(empty_eval.recording_level.confusion, [[0; 3]; 3]);
        assert!(empty_eval.tap_level.macro_f1.is_finite());

        // Single sample with batch_size == 0 must clamp to 1 instead of panicking
        let sample = TapSample {
            mel_data: vec![0.4; 128 * 128],
            physics_feats: [0.5, 0.5, 0.5, 0.5],
            label: RipenessLabel::Ripe,
            fruit_id: 1,
            sample_num: 1,
            tap_index: 0,
        };
        let (eval, details) =
            evaluate_model_with_details(&model, &[sample], &norm_stats, 0, &device);
        assert_eq!(details.len(), 1);
        let tap_total: usize = eval.tap_level.confusion.iter().flatten().sum();
        assert_eq!(tap_total, 1);
    }
}
