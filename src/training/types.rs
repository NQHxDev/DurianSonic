//! Layer 0: Shared domain data structures for training module.
//!
//! This module defines all core type definitions used across the training subsystem,
//! including input/output data structures, batch representations, evaluation reports,
//! and training configuration options. These types form the foundation with zero
//! intra-training dependencies.

use std::path::PathBuf;

use burn::tensor::{Int, Tensor};

use crate::dataset::PlatformTarget;

// Re-export RipenessLabel for use by training submodules
pub use crate::dataset::RipenessLabel;

/// Represents a single extracted 0.8s tap window after Phase 2 DSP feature extraction.
///
/// # Field Constraints
/// - `fruit_id`: 1..=175 (physical durian fruit identifier)
/// - `sample_num`: 1..=N (1..=281 iOS, 1..=175 Android)
/// - `tap_index`: 0..K (zero-based window index within recording)
/// - `mel_data`: Length 16,384 (128 * 128), [0.0, 1.0] (row-major flattened Log-Mel spectrogram)
/// - `physics_feats`: Length 4, [0.0, 1.0]^4 (normalized acoustic physics vector)
/// - `label`: Unripe (0), Ripe (1), Overripe (2)
#[derive(Debug, Clone, PartialEq)]
pub struct TapSample {
    pub fruit_id: u32,
    pub sample_num: u32,
    pub tap_index: usize,
    pub mel_data: Vec<f32>,
    pub physics_feats: [f32; 4],
    pub label: RipenessLabel,
}

/// Bundle of train/validation/test data splits for model training.
///
/// Consolidates the three sample slices to reduce function parameter counts.
#[derive(Debug)]
pub struct DataSplits<'a> {
    pub train: &'a [TapSample],
    pub val: &'a [TapSample],
    pub test: &'a [TapSample],
}

/// Collated mini-batch structure for training and evaluation.
///
/// # Field Shapes
/// - `mel_specs`: `[B, 3, 128, 128]` Z-score normalized [Log-Mel, Delta, Delta-Delta]
/// - `phys_feats`: `[B, 4]` in `[0.0, 1.0]`
/// - `targets`: `[B]` in `{0, 1, 2}`
#[derive(Clone, Debug)]
pub struct DurianBatch {
    pub mel_specs: Tensor<4>,
    pub phys_feats: Tensor<2>,
    pub targets: Tensor<1, Int>,
}

/// Training options for cross-platform transfer and advanced workflows.
///
/// # Cross-Platform Transfer Workflow
/// 1. Train source platform (Android): `--platform android`
/// 2. Create filtered transfer source: `--platform android --exclude-target-eval iphone`
/// 3. Transfer to target (iPhone): `--platform iphone --warm-start android_filtered.mpk`
#[derive(Debug, Clone)]
pub struct TrainingOptions {
    /// Path to source checkpoint for warm-start transfer (Android -> iPhone).
    /// When set, loads backbone weights from source while keeping head fresh.
    pub warm_start_checkpoint: Option<PathBuf>,

    /// Target platform to exclude from source training data.
    /// Used to create leak-free transfer source: filters out all fruits that
    /// appear in target platform's Val/Test splits from source Train split.
    pub exclude_target_eval_platform: Option<PlatformTarget>,
}

#[allow(clippy::derivable_impls)]
impl Default for TrainingOptions {
    fn default() -> Self {
        Self {
            warm_start_checkpoint: None,
            exclude_target_eval_platform: None,
        }
    }
}

/// Comprehensive evaluation metrics report for 3-class ripeness classification.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvaluationReport {
    pub confusion: [[usize; 3]; 3],
    pub per_class_precision: [f32; 3],
    pub per_class_recall: [f32; 3],
    pub per_class_f1: [f32; 3],
    pub macro_f1: f32,
    pub balanced_accuracy: f32,
    pub overall_accuracy: f32,
    pub critical_fp_ripe_rate: f32,
}

/// Pairs tap-level and recording-level evaluation reports.
///
/// - `tap_level`: Evaluates each individual TapSample
/// - `recording_level`: Aggregates taps by sample_num using entropy weighting
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DualLevelEvaluation {
    pub tap_level: EvaluationReport,
    pub recording_level: EvaluationReport,
}

/// Per-epoch training and validation telemetry entry for reporting and curve plotting.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EpochHistoryEntry {
    pub epoch: usize,
    pub learning_rate: f64,
    pub train_loss: f32,
    pub val_tap_macro_f1: f32,
    pub val_tap_balanced_accuracy: f32,
    pub val_tap_overall_accuracy: f32,
    pub val_recording_macro_f1: f32,
    pub val_recording_balanced_accuracy: f32,
    pub val_recording_overall_accuracy: f32,
    pub is_best: bool,
}

/// Recording-level prediction detail for a single held-out fruit recording.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RecordingPredictionDetail {
    pub sample_num: u32,
    pub fruit_id: u32,
    pub actual_class: String,
    pub predicted_class: String,
    pub is_correct: bool,
    pub num_taps: usize,
    pub prob_unripe: f32,
    pub prob_ripe: f32,
    pub prob_overripe: f32,
    pub confidence: f32,
}

/// Training outcome summary for a platform model.
#[derive(Debug, Clone)]
pub struct TrainingOutcome {
    pub platform: PlatformTarget,
    pub class_weights: [f32; 3],
    pub best_epoch: usize,
    pub epochs_run: usize,
    pub best_val_recording_macro_f1: f32,
    pub artifact_path: PathBuf,
    pub artifact_size_bytes: u64,
    pub val_evaluation: DualLevelEvaluation,
    pub test_evaluation: DualLevelEvaluation,
    pub epoch_history: Vec<EpochHistoryEntry>,
    pub test_predictions: Vec<RecordingPredictionDetail>,
    pub report_files: Vec<PathBuf>,
    // Cross-platform transfer metadata (T027)
    pub init_mode: String,
    pub pretrained_source: Option<String>,
    pub split_seed: u64,
    pub train_fruit_ids: Vec<u32>,
    pub val_fruit_ids: Vec<u32>,
    pub test_fruit_ids: Vec<u32>,
    pub excluded_fruit_ids: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn test_tap_sample_construction_and_field_invariants() {
        // Create a valid TapSample with proper constraints
        let mel_data = vec![0.5f32; 16_384]; // 128 * 128 = 16,384
        let physics_feats = [0.3f32, 0.5f32, 0.7f32, 0.9f32];

        let sample = TapSample {
            fruit_id: 42,    // 1..=175
            sample_num: 100, // 1..=281 (iOS) or 1..=175 (Android)
            tap_index: 2,    // 0..K
            mel_data: mel_data.clone(),
            physics_feats,
            label: RipenessLabel::Ripe,
        };

        // Verify field values
        assert_eq!(sample.fruit_id, 42);
        assert_eq!(sample.sample_num, 100);
        assert_eq!(sample.tap_index, 2);
        assert_eq!(sample.mel_data.len(), 16_384);
        assert_eq!(sample.physics_feats.len(), 4);
        assert_eq!(sample.label, RipenessLabel::Ripe);

        // Verify mel_data is in [0.0, 1.0]
        for &val in &sample.mel_data {
            assert!((0.0..=1.0).contains(&val), "mel_data must be in [0.0, 1.0]");
        }

        // Verify physics_feats is in [0.0, 1.0]
        for &val in &sample.physics_feats {
            assert!(
                (0.0..=1.0).contains(&val),
                "physics_feats must be in [0.0, 1.0]"
            );
        }
    }

    #[test]
    fn test_tap_sample_clone_and_equality() {
        let mel_data = vec![0.5f32; 16_384];
        let sample1 = TapSample {
            fruit_id: 1,
            sample_num: 1,
            tap_index: 0,
            mel_data: mel_data.clone(),
            physics_feats: [0.1, 0.2, 0.3, 0.4],
            label: RipenessLabel::Unripe,
        };

        let sample2 = sample1.clone();
        assert_eq!(sample1, sample2);
    }

    #[test]
    fn test_durian_batch_tensor_construction() {
        let device = Device::flex();

        // Create batch tensors with correct shapes
        let batch_size = 4;

        // mel_specs: [B, 1, 128, 128]
        let mel_data = vec![0.5f32; batch_size * 128 * 128];
        let mel_specs = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data, [batch_size, 1, 128, 128]),
            &device,
        );

        // phys_feats: [B, 4]
        let phys_data = vec![0.5f32; batch_size * 4];
        let phys_feats = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(phys_data, [batch_size, 4]),
            &device,
        );

        // targets: [B]
        let target_data = vec![0i64, 1, 2, 1]; // class indices
        let targets = Tensor::<1, Int>::from_data(
            burn::tensor::TensorData::new(target_data, [batch_size]),
            &device,
        );

        let batch = DurianBatch {
            mel_specs: mel_specs.clone(),
            phys_feats: phys_feats.clone(),
            targets: targets.clone(),
        };

        // Verify tensor shapes
        assert_eq!(batch.mel_specs.dims(), [batch_size, 1, 128, 128]);
        assert_eq!(batch.phys_feats.dims(), [batch_size, 4]);
        assert_eq!(batch.targets.dims(), [batch_size]);
    }
}
