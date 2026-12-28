//! Layer 0: Shared domain data structures for training module.
//!
//! This module defines all core type definitions used across the training subsystem,
//! including input/output data structures, batch representations, evaluation reports,
//! and training configuration options. These types form the foundation with zero
//! intra-training dependencies.

use std::path::PathBuf;

use burn::tensor::{Int, Tensor};

use crate::dataset::{PlatformTarget, RipenessLabel};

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
/// - `mel_specs`: `[B, 3, 128, 128]` Z-score normalized `[Log-Mel, Delta, Delta-Delta]`
///   (MobileNetV4 3-channel pipeline) or `[B, 1, 128, 128]` in `[0.0, 1.0]` (legacy 1-channel `collate_tap_batch`)
/// - `phys_feats`: `[B, 4]` in `[0.0, 1.0]`
/// - `targets`: `[B]` in `{0, 1, 2}`
#[derive(Clone, Debug)]
pub struct DurianBatch {
    pub mel_specs: Tensor<4>,
    pub phys_feats: Tensor<2>,
    pub targets: Tensor<1, Int>,
}

/// Distinguishes default timestamped runs from explicit custom-output runs.
///
/// Controls whether training artifacts are written to an auto-generated timestamped directory
/// or directly to a user-specified path.
///
/// # Serialization
///
/// Serializes as snake_case JSON: `"default_timestamped"` or `"custom_output"`.
///
/// # Examples
///
/// ```
/// use durian_sonic::training::RunOutputMode;
///
/// let mode = RunOutputMode::DefaultTimestamped;
/// let json = serde_json::to_string(&mode).unwrap();
/// assert_eq!(json, r#""default_timestamped""#);
///
/// let mode: RunOutputMode = serde_json::from_str(r#""custom_output""#).unwrap();
/// assert_eq!(mode, RunOutputMode::CustomOutput);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunOutputMode {
    /// Default timestamped isolation mode: `artifacts/durian_<platform>/<YYYY-MM-DD_HH-MM-SS[_NN]>/`
    DefaultTimestamped,
    /// Explicit custom output mode: user-specified --output path without timestamp subfolder
    CustomOutput,
}

/// Represents the pre-created, validated destination for a single training execution.
///
/// Returned by `prepare_training_run_dir` after successfully creating or validating the
/// run directory. Contains all metadata needed to track the run's location and type.
///
/// # Invariants
///
/// - `output_mode == DefaultTimestamped` implies `run_id.is_some()` and `artifact_root.is_some()`
/// - `output_mode == CustomOutput` implies `run_id.is_none()` and `artifact_root.is_none()`
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::dataset::PlatformTarget;
/// use durian_sonic::training::{prepare_training_run_dir, RunOutputMode};
///
/// let resolved = prepare_training_run_dir(PlatformTarget::Android, None).unwrap();
/// assert_eq!(resolved.output_mode, RunOutputMode::DefaultTimestamped);
/// assert!(resolved.run_id.is_some());
/// assert!(resolved.artifact_root.is_some());
/// ```
#[derive(Debug, Clone)]
pub struct ResolvedRunDir {
    /// Existing writable directory created before dataset loading.
    pub run_dir: PathBuf,
    /// Some("YYYY-MM-DD_HH-MM-SS\[_NN\]") when DefaultTimestamped; None when CustomOutput.
    pub run_id: Option<String>,
    /// Some(platform_root) when DefaultTimestamped; None when CustomOutput.
    pub artifact_root: Option<PathBuf>,
    /// Must agree with run_id.is_some() and artifact_root.is_some().
    pub output_mode: RunOutputMode,
    /// RFC 3339 local timestamp with timezone offset.
    pub started_at: String,
}

/// Persisted inside run_dir/run_context.json before epoch training starts.
///
/// Captures the complete launch context for a training run, enabling full reproducibility
/// and audit trails. Written atomically before dataset loading.
///
/// # Schema Evolution
///
/// The `schema_version` field supports forward compatibility. Current version is 1.
///
/// # Examples
///
/// ```
/// use durian_sonic::training::{RunInvocationContext, RunOutputMode};
///
/// let context = RunInvocationContext {
///     schema_version: 1,
///     run_id: Some("2024-03-15_14-30-00".to_string()),
///     target_platform: "android".to_string(),
///     started_at: "2024-03-15T14:30:00+00:00".to_string(),
///     output_mode: RunOutputMode::DefaultTimestamped,
///     run_dir: "artifacts/durian_android/2024-03-15_14-30-00".to_string(),
///     source_config_path: Some("configs/custom.toml".to_string()),
///     compute_device: "gpu (auto)".to_string(),
///     warm_start_input: None,
///     resolved_warm_start_checkpoint: None,
///     exclude_target_eval_platform: None,
/// };
///
/// let json = serde_json::to_string_pretty(&context).unwrap();
/// let parsed: RunInvocationContext = serde_json::from_str(&json).unwrap();
/// assert_eq!(parsed.schema_version, 1);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RunInvocationContext {
    /// Always 1.
    pub schema_version: u32,
    /// Null for custom output runs.
    pub run_id: Option<String>,
    /// Canonical lowercase: "iphone" or "android".
    pub target_platform: String,
    /// RFC 3339 local timestamp with numeric UTC offset.
    pub started_at: String,
    /// "default_timestamped" or "custom_output".
    pub output_mode: RunOutputMode,
    /// Forward-slash normalized path of resolved run directory.
    pub run_dir: String,
    /// Forward-slash normalized CLI --config path; null if omitted programmatically.
    pub source_config_path: Option<String>,
    /// Non-empty descriptive compute backend identifier; defaults to "unspecified".
    pub compute_device: String,
    /// Forward-slash normalized raw --warm-start argument if provided; null otherwise.
    pub warm_start_input: Option<String>,
    /// Forward-slash normalized exact resolved .mpk path if warm-start used; null otherwise.
    pub resolved_warm_start_checkpoint: Option<String>,
    /// Canonical lowercase target platform if --exclude-target-eval set.
    pub exclude_target_eval_platform: Option<String>,
}

/// Summary metrics for latest completed run reference.
///
/// Contains the 8 key classification metrics plus total artifact size for the best epoch
/// of a completed training run. All float fields must be finite (no NaN or Infinity).
///
/// # Fields
///
/// - Recording-level validation metrics: macro F1, balanced accuracy, overall accuracy
/// - Recording-level test metrics: macro F1, balanced accuracy, overall accuracy, critical FP rate
/// - Tap-level test metric: macro F1
/// - Best checkpoint (`.mpk`) size in bytes
///
/// # Examples
///
/// ```
/// use durian_sonic::training::LatestRunMetricsSummary;
///
/// let metrics = LatestRunMetricsSummary {
///     val_recording_macro_f1: 0.92,
///     val_recording_balanced_accuracy: 0.91,
///     val_recording_overall_accuracy: 0.93,
///     test_recording_macro_f1: 0.90,
///     test_recording_balanced_accuracy: 0.89,
///     test_recording_overall_accuracy: 0.91,
///     test_recording_critical_fp_ripe_rate: 0.05,
///     test_tap_macro_f1: 0.88,
///     artifact_size_bytes: 15_728_640,
/// };
///
/// assert!(metrics.test_recording_macro_f1.is_finite());
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LatestRunMetricsSummary {
    pub val_recording_macro_f1: f32,
    pub val_recording_balanced_accuracy: f32,
    pub val_recording_overall_accuracy: f32,
    pub test_recording_macro_f1: f32,
    pub test_recording_balanced_accuracy: f32,
    pub test_recording_overall_accuracy: f32,
    pub test_recording_critical_fp_ripe_rate: f32,
    pub test_tap_macro_f1: f32,
    pub artifact_size_bytes: u64,
}

/// Persisted atomically at platform_artifact_root/latest_run.json.
///
/// Tracks the most recently completed default timestamped training run for a platform.
/// Updated only on successful completion of runs with `RunOutputMode::DefaultTimestamped`.
/// Never updated for interrupted runs or explicit `--output` custom runs.
///
/// # Validation Rules
///
/// - `schema_version` must equal 1
/// - `best_epoch >= 1 && best_epoch <= epochs_run`
/// - `epochs_run >= 1`
/// - All float metrics must be finite (no NaN or Infinity)
/// - All relative paths must use forward slashes and avoid `..`, leading `/`, or drive prefixes
///
/// # Examples
///
/// ```
/// use durian_sonic::training::{LatestRunReference, LatestRunMetricsSummary};
///
/// let reference = LatestRunReference {
///     schema_version: 1,
///     platform: "android".to_string(),
///     run_id: "2024-03-15_14-30-00".to_string(),
///     started_at: "2024-03-15T14:30:00+00:00".to_string(),
///     completed_at: "2024-03-15T16:45:00+00:00".to_string(),
///     best_epoch: 8,
///     epochs_run: 10,
///     checkpoint_rel_path: "2024-03-15_14-30-00/model_epoch_8.mpk".to_string(),
///     metadata_rel_path: "2024-03-15_14-30-00/model_epoch_8.meta.json".to_string(),
///     config_snapshot_rel_path: "2024-03-15_14-30-00/config_snapshot.toml".to_string(),
///     run_context_rel_path: "2024-03-15_14-30-00/run_context.json".to_string(),
///     metrics: LatestRunMetricsSummary {
///         val_recording_macro_f1: 0.92,
///         val_recording_balanced_accuracy: 0.91,
///         val_recording_overall_accuracy: 0.93,
///         test_recording_macro_f1: 0.90,
///         test_recording_balanced_accuracy: 0.89,
///         test_recording_overall_accuracy: 0.91,
///         test_recording_critical_fp_ripe_rate: 0.05,
///         test_tap_macro_f1: 0.88,
///         artifact_size_bytes: 15_728_640,
///     },
/// };
///
/// let json = serde_json::to_string_pretty(&reference).unwrap();
/// assert!(json.contains("\"platform\": \"android\""));
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LatestRunReference {
    /// Must equal 1.
    pub schema_version: u32,
    /// Canonical lowercase "iphone" or "android".
    pub platform: String,
    /// Non-empty timestamped folder name.
    pub run_id: String,
    /// RFC 3339 local start timestamp with explicit numeric UTC offset.
    pub started_at: String,
    /// RFC 3339 local completion timestamp.
    pub completed_at: String,
    /// >= 1 and <= epochs_run.
    pub best_epoch: usize,
    /// >= 1.
    pub epochs_run: usize,
    /// Portable forward-slash relative path from artifact root.
    pub checkpoint_rel_path: String,
    /// Portable forward-slash relative path from artifact root.
    pub metadata_rel_path: String,
    /// "run_id/config_snapshot.toml".
    pub config_snapshot_rel_path: String,
    /// "run_id/run_context.json".
    pub run_context_rel_path: String,
    /// Closed set of 8 validation/test summary metrics + best checkpoint byte size.
    pub metrics: LatestRunMetricsSummary,
}

/// Result of resolving --warm-start (platform root, latest_run.json, or direct .mpk file).
///
/// Returned by `resolve_warm_start_checkpoint` after successfully resolving and validating
/// a warm-start checkpoint path. Guarantees both `.mpk` and `.meta.json` files exist.
///
/// # Resolution Modes
///
/// 1. **Platform root directory**: Auto-resolves via `<root>/latest_run.json`
/// 2. **Direct latest_run.json file**: Resolves relative paths from parent directory
/// 3. **Direct .mpk file or stem**: Finds `.mpk` and `.meta.json` pair
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::resolve_warm_start_checkpoint;
/// use std::path::Path;
///
/// let resolved = resolve_warm_start_checkpoint(Path::new("artifacts/durian_android")).unwrap();
/// assert!(resolved.checkpoint_path.exists());
/// assert!(resolved.metadata_path.exists());
/// assert!(resolved.resolved_from_latest_ref.is_some());
/// ```
#[derive(Debug, Clone)]
pub struct ResolvedWarmStart {
    /// Original path supplied by the user or caller.
    pub input_path: PathBuf,
    /// Verified existing .mpk checkpoint file path.
    pub checkpoint_path: PathBuf,
    /// Verified existing .meta.json file path for anti-leakage verification.
    pub metadata_path: PathBuf,
    /// Some(<path/to/latest_run.json>) if auto-resolved; None if direct file.
    pub resolved_from_latest_ref: Option<PathBuf>,
}

/// Training options for cross-platform transfer and advanced workflows.
///
/// # Cross-Platform Transfer Workflow
/// 1. Train source platform (Android): `--platform android`
/// 2. Create filtered transfer source: `--platform android --exclude-target-eval iphone`
/// 3. Transfer to target (iPhone): `--platform iphone --warm-start android_filtered.mpk`
#[derive(Debug, Clone, Default)]
pub struct TrainingOptions {
    /// Path to source checkpoint for warm-start transfer (Android -> iPhone).
    /// When set, loads backbone weights from source while keeping head fresh.
    pub warm_start_checkpoint: Option<PathBuf>,

    /// Target platform to exclude from source training data.
    /// Used to create leak-free transfer source: filters out all fruits that
    /// appear in target platform's Val/Test splits from source Train split.
    pub exclude_target_eval_platform: Option<PlatformTarget>,

    /// CLI --config path recorded in run_context.json (null when None).
    pub source_config_path: Option<PathBuf>,

    /// Resolved compute device label recorded in run_context.json (defaults to "unspecified").
    pub compute_device: Option<String>,

    /// Run directory & mode (DefaultTimestamped updates latest; when None, uses CustomOutput).
    pub resolved_run: Option<ResolvedRunDir>,

    /// Pre-resolved warm-start descriptor populated by main.rs.
    pub resolved_warm_start: Option<ResolvedWarmStart>,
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

    #[test]
    fn test_run_output_mode_serde_tags() {
        let default_mode = RunOutputMode::DefaultTimestamped;
        let custom_mode = RunOutputMode::CustomOutput;

        let default_json = serde_json::to_string(&default_mode).unwrap();
        let custom_json = serde_json::to_string(&custom_mode).unwrap();

        assert_eq!(default_json, r#""default_timestamped""#);
        assert_eq!(custom_json, r#""custom_output""#);

        let parsed_default: RunOutputMode = serde_json::from_str(&default_json).unwrap();
        let parsed_custom: RunOutputMode = serde_json::from_str(&custom_json).unwrap();

        assert_eq!(parsed_default, RunOutputMode::DefaultTimestamped);
        assert_eq!(parsed_custom, RunOutputMode::CustomOutput);
    }

    #[test]
    fn test_training_options_default_initializes_new_fields_to_none() {
        let options = TrainingOptions::default();

        assert!(options.warm_start_checkpoint.is_none());
        assert!(options.exclude_target_eval_platform.is_none());
        assert!(options.source_config_path.is_none());
        assert!(options.compute_device.is_none());
        assert!(options.resolved_run.is_none());
        assert!(options.resolved_warm_start.is_none());
    }

    #[test]
    fn test_latest_run_reference_json_round_trip() {
        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T18:05:10+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 58,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics: LatestRunMetricsSummary {
                val_recording_macro_f1: 0.95,
                val_recording_balanced_accuracy: 0.94,
                val_recording_overall_accuracy: 0.93,
                test_recording_macro_f1: 0.92,
                test_recording_balanced_accuracy: 0.91,
                test_recording_overall_accuracy: 0.90,
                test_recording_critical_fp_ripe_rate: 0.05,
                test_tap_macro_f1: 0.88,
                artifact_size_bytes: 150_000_000,
            },
        };

        let json = serde_json::to_string_pretty(&reference).unwrap();
        let parsed: LatestRunReference = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.platform, "android");
        assert_eq!(parsed.run_id, "2026-12-26_17-13-42");
        assert_eq!(parsed.best_epoch, 45);
        assert_eq!(parsed.epochs_run, 58);
        assert_eq!(parsed.metrics.val_recording_macro_f1, 0.95);
    }

    #[test]
    fn test_run_invocation_context_json_round_trip() {
        let context = RunInvocationContext {
            schema_version: 1,
            run_id: Some("2026-12-26_17-13-42".to_string()),
            target_platform: "android".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            output_mode: RunOutputMode::DefaultTimestamped,
            run_dir: "artifacts/durian_android/2026-12-26_17-13-42".to_string(),
            source_config_path: Some("configs/default.toml".to_string()),
            compute_device: "gpu (auto)".to_string(),
            warm_start_input: None,
            resolved_warm_start_checkpoint: None,
            exclude_target_eval_platform: None,
        };

        let json = serde_json::to_string_pretty(&context).unwrap();
        let parsed: RunInvocationContext = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.run_id, Some("2026-12-26_17-13-42".to_string()));
        assert_eq!(parsed.target_platform, "android");
        assert_eq!(parsed.output_mode, RunOutputMode::DefaultTimestamped);
        assert_eq!(parsed.compute_device, "gpu (auto)");
    }
}
