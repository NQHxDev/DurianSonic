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
use super::batch::collate_tap_batch_3ch;
use super::metrics::ConfusionMatrix3x3;
use super::types::{DualLevelEvaluation, RecordingPredictionDetail, TapSample};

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
    // Freeze model clone for inference so BatchNorm uses running_mean/running_var
    // (instead of normalizing across unshuffled validation/test mini-batches)
    // and Dropout is completely disabled.
    let eval_model = model.clone().freeze();

    let mut tap_level_cm = ConfusionMatrix3x3::default();
    let mut recording_groups: BTreeMap<u32, (u32, RipenessLabel, Vec<[f32; 3]>)> = BTreeMap::new();

    // Process samples in batches
    for chunk in samples.chunks(batch_size.max(1)) {
        let batch = collate_tap_batch_3ch(chunk, norm_stats, device);
        let probs = eval_model.forward_proba(batch.mel_specs, batch.phys_feats);

        let probs_data = probs.to_data();
        let probs_vec: Vec<f32> = probs_data.iter::<f32>().collect();

        for (i, sample) in chunk.iter().enumerate() {
            let prob_slice = &probs_vec[i * 3..(i + 1) * 3];
            let tap_probs = [prob_slice[0], prob_slice[1], prob_slice[2]];

            // Tap-level: argmax prediction
            let predicted_class = tap_probs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            let actual_class = sample.label as usize;
            tap_level_cm.record(actual_class, predicted_class);

            // Recording-level: group by sample_num
            recording_groups
                .entry(sample.sample_num)
                .or_insert_with(|| (sample.fruit_id, sample.label, Vec::new()))
                .2
                .push(tap_probs);
        }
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

/// Evaluates model on a dataset split, producing dual-level (tap and recording) evaluation reports.
///
/// Automatically freezes a clone of the model so `BatchNorm` uses running statistics
/// and `Dropout` is disabled during evaluation.
///
/// # Arguments
/// - `model`: The neural network to evaluate
/// - `samples`: TapSample dataset split to evaluate
/// - `batch_size`: Batch size for forward passes
/// - `device`: Backend device
///
/// # Returns
/// DualLevelEvaluation containing:
/// - `tap_level`: Individual tap predictions vs ground truth
/// - `recording_level`: Entropy-weighted aggregated recording predictions vs ground truth
pub fn evaluate_model(
    model: &DurianMobileNetV4,
    samples: &[TapSample],
    norm_stats: &ChannelNormStats,
    batch_size: usize,
    device: &Device,
) -> DualLevelEvaluation {
    evaluate_model_with_details(model, samples, norm_stats, batch_size, device).0
}
