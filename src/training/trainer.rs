use super::batch::OnDeviceBatchPreparer;
use super::evaluation::evaluate_model_with_preparer;
use super::loss::weighted_cross_entropy_loss;
use super::optim::{
    compute_stage_learning_rates, split_gradients_by_backbone, EarlyStopping, EarlyStoppingAction,
};
use super::reports::export_training_reports;
use super::types::{
    DataSplits, DualLevelEvaluation, EpochHistoryEntry, TapSample, TrainingOutcome,
};
use crate::dataset::PlatformTarget;
use crate::dsp::ChannelNormStats;
use crate::model::DurianMobileNetV4;
use anyhow::{Context, Result};
use burn::tensor::Device;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn unique_fruit_ids(samples: &[TapSample]) -> Vec<u32> {
    samples
        .iter()
        .map(|s| s.fruit_id)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect()
}

/// Trains a model on Train/Val/Test splits with early stopping and checkpoint management.
///
/// This is the public backward-compatible API. Platform is inferred from checkpoint_dir path.
/// For internal use with explicit platform, see `train_model_on_splits_internal`.
///
/// # Arguments
/// - `model`: Initialized DurianMobileNetV4 model
/// - `splits`: DataSplits with train/val/test TapSample datasets
/// - `norm_stats`: Channel normalization statistics
/// - `class_weights`: Platform-specific inverse class frequency weights `[3]`
/// - `config`: Training configuration (epochs, batch_size, lr, etc.)
/// - `checkpoint_dir`: Directory to save .mpk checkpoints
/// - `device`: Device for computation
///
/// # Returns
/// TrainingOutcome with best checkpoint path, test metrics, and training statistics
pub fn train_model_on_splits(
    model: DurianMobileNetV4,
    splits: &DataSplits,
    norm_stats: &ChannelNormStats,
    class_weights: &[f32; 3],
    config: &crate::config::Config,
    checkpoint_dir: &Path,
    device: &Device,
) -> Result<TrainingOutcome> {
    // Infer platform from path for backward compatibility (SC-003)
    let inferred_platform = if checkpoint_dir
        .to_string_lossy()
        .to_lowercase()
        .contains("android")
    {
        PlatformTarget::Android
    } else {
        PlatformTarget::Iphone
    };

    train_model_on_splits_internal(
        model,
        &SplitTrainingParams {
            splits,
            norm_stats,
            class_weights,
            config,
            checkpoint_dir,
            device,
            platform: inferred_platform,
            export_reports: true,
            has_pretrained_backbone: config.model.use_pretrained,
        },
    )
}

fn evaluate_best_epoch_improvement(
    early_stopping: &mut EarlyStopping,
    epoch: usize,
    rec_f1: f32,
    tap_f1: f32,
    best_val_tap_f1: f32,
) -> EarlyStoppingAction {
    let previous_best_f1 = early_stopping.best_macro_f1;
    let is_tie_with_better_tap_f1 =
        (rec_f1 - previous_best_f1).abs() < 1e-5 && tap_f1 > best_val_tap_f1;

    let mut action = early_stopping.step(epoch, rec_f1);
    if action != EarlyStoppingAction::Improved && is_tie_with_better_tap_f1 {
        early_stopping.best_epoch = epoch;
        early_stopping.patience_counter = 0;
        action = EarlyStoppingAction::Improved;
    }
    action
}

fn prune_superseded_checkpoint(prev_path: Option<&Path>, checkpoint_path: &Path) -> Result<()> {
    if let Some(prev) = prev_path {
        if prev != checkpoint_path {
            match std::fs::remove_file(prev) {
                Ok(()) => {
                    tracing::debug!("Removed superseded checkpoint: {}", prev.display());
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    tracing::debug!("Prior checkpoint already removed: {}", prev.display());
                }
                Err(e) => {
                    return Err(anyhow::anyhow!(
                        "Failed to remove superseded checkpoint '{}': {}. \
                         New best checkpoint is preserved at '{}'. Check file permissions or locks and remove the stale checkpoint manually before retrying.",
                        prev.display(),
                        e,
                        checkpoint_path.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Borrowed inputs and execution flags for [`train_model_on_splits_internal`].
pub(super) struct SplitTrainingParams<'a> {
    /// Train, validation, and test tap sample splits.
    pub(super) splits: &'a DataSplits<'a>,
    /// Precomputed 3-channel normalization statistics from the training split.
    pub(super) norm_stats: &'a ChannelNormStats,
    /// Platform-specific inverse class frequency weights `[Unripe, Ripe, Overripe]`.
    pub(super) class_weights: &'a [f32; 3],
    /// Effective training, DSP, dataset, and model configuration.
    pub(super) config: &'a crate::config::Config,
    /// Destination directory where `.mpk` checkpoints (and optional reports) are written.
    pub(super) checkpoint_dir: &'a Path,
    /// Autodiff-enabled computation device.
    pub(super) device: &'a Device,
    /// Target recording platform recorded in the resulting [`TrainingOutcome`].
    pub(super) platform: PlatformTarget,
    /// Whether to export CSV/JSON/Markdown/visual reports immediately after test evaluation.
    pub(super) export_reports: bool,
    /// Whether the supplied model carries pretrained or warm-started backbone weights,
    /// activating Two-Stage Fine-Tuning even when `config.model.use_pretrained == false`.
    pub(super) has_pretrained_backbone: bool,
}

/// Internal training loop with explicit platform, report export, and backbone-init control.
///
/// Used by `train_model_on_splits`, `run_platform_training` (so cross-platform `--warm-start`
/// activates Two-Stage Fine-Tuning even when `config.model.use_pretrained == false`), and unit
/// tests.
pub(super) fn train_model_on_splits_internal(
    mut model: DurianMobileNetV4,
    params: &SplitTrainingParams<'_>,
) -> Result<TrainingOutcome> {
    let &SplitTrainingParams {
        splits,
        norm_stats,
        class_weights,
        config,
        checkpoint_dir,
        device,
        platform,
        export_reports,
        has_pretrained_backbone,
    } = params;
    use burn::optim::{AdamWConfig, GradientsParams};
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let epochs = config.training.epochs;
    let batch_size = config.training.batch_size;
    anyhow::ensure!(
        batch_size >= 1,
        "Training requires batch_size >= 1, got {}",
        batch_size
    );
    anyhow::ensure!(
        !splits.train.is_empty(),
        "Training requires a non-empty train split"
    );
    if splits.val.is_empty() {
        tracing::warn!(
            "Validation split is empty; validation metrics and best-epoch selection will observe zero samples"
        );
    }
    let patience = config.training.early_stopping_patience;
    let label_smoothing = config.training.label_smoothing;
    let learning_rate = config.training.learning_rate;
    let stage1_learning_rate = config.training.stage1_learning_rate;
    let weight_decay = config.training.weight_decay;
    let stage2_min_epochs = config.training.stage2_min_epochs;

    // Two-Stage Fine-Tuning is active when pretrained or warm-started backbone weights
    // are loaded; RandomInit trains backbone and head jointly from Epoch 1 with multiplier 1.0.
    let effective_stage1_epochs = if has_pretrained_backbone {
        config.training.stage1_epochs.min(epochs)
    } else {
        0
    };
    let effective_backbone_lr_multiplier = if has_pretrained_backbone {
        config.training.backbone_lr_multiplier
    } else {
        1.0
    };

    // Compute post-oversampling class distribution in splits.train so we do not double-penalize
    // majority classes when train-only minority oversampling (1x/2x/3x) has already been applied.
    let mut train_tap_counts = [0usize; 3];
    for s in splits.train {
        train_tap_counts[s.label as usize] += 1;
    }
    let effective_loss_weights = if train_tap_counts.iter().all(|&c| c > 0) {
        let base_w = crate::dataset::compute_class_weights(&train_tap_counts);
        // Balance per-fruit gradient weight between 2x-replicated Ripe and 3x-replicated Overripe
        [base_w[0], base_w[1] * 1.15, base_w[2] * 0.75]
    } else {
        tracing::warn!(
            "One or more ripeness classes have 0 training taps ({:?}); falling back to provided class_weights {:?}",
            train_tap_counts,
            class_weights
        );
        *class_weights
    };

    // Initialize two independent AdamW optimizers so backbone and head maintain
    // decoupled momentum/variance states and exact differential learning rates.
    let mut backbone_optim = AdamWConfig::new()
        .with_weight_decay(weight_decay as f32)
        .init();
    let mut head_optim = AdamWConfig::new()
        .with_weight_decay(weight_decay as f32)
        .init();

    // Initialize early stopping and tracking
    let mut early_stopping = EarlyStopping::new(patience);
    let mut best_val_tap_f1: f32 = -1.0;
    let mut best_state: Option<(PathBuf, DualLevelEvaluation)> = None;
    let mut epoch_history: Vec<EpochHistoryEntry> = Vec::with_capacity(epochs);
    let mut epochs_run = 0;
    let total_batches = splits.train.len().div_ceil(batch_size);

    use std::io::Write;
    tracing::info!(
        "Starting training: {} epochs max, batch_size={}, {} batches/epoch, patience={}",
        epochs,
        batch_size,
        total_batches,
        patience
    );
    println!(
        "\n[3/3] Training DurianMobileNetV4 ({} epochs max, batch_size={}, {} batches/epoch, patience={}):",
        epochs, batch_size, total_batches, patience
    );
    tracing::info!(
        "Tap windows: Train={} (counts={:?}, eff_weights=[{:.3}, {:.3}, {:.3}]) | Val={} | Test={}",
        splits.train.len(),
        train_tap_counts,
        effective_loss_weights[0],
        effective_loss_weights[1],
        effective_loss_weights[2],
        splits.val.len(),
        splits.test.len()
    );
    println!(
        "      Tap windows: Train={} (Unripe={}, Ripe={}, Overripe={}) | Val={} | Test={}",
        splits.train.len(),
        train_tap_counts[0],
        train_tap_counts[1],
        train_tap_counts[2],
        splits.val.len(),
        splits.test.len()
    );
    println!(
        "      Effective loss weights (post-oversampling): [{:.3}, {:.3}, {:.3}]",
        effective_loss_weights[0], effective_loss_weights[1], effective_loss_weights[2]
    );

    // Emit structured pre-Epoch-1 augmentation status via tracing only (CLI prints stdout banner once)
    let enable_augmentation = config.training.enable_augmentation;
    tracing::info!("{}", config.training.augmentation_status_banner());
    println!();
    let _ = std::io::stdout().flush();

    let batch_preparer = OnDeviceBatchPreparer::new(norm_stats, config.dsp.top_db, device);

    for epoch in 1..=epochs {
        epochs_run = epoch;
        let epoch_start = std::time::Instant::now();

        // Two-Stage Fine-Tuning: Stage 1 (frozen backbone) -> Stage 2 (unfrozen with differential LR)
        let is_stage1 = effective_stage1_epochs > 0 && epoch <= effective_stage1_epochs;
        let is_stage2_start = effective_stage1_epochs > 0 && epoch == effective_stage1_epochs + 1;

        // Stage 1: Freeze backbone parameters and BatchNorm running stats (train head only)
        if is_stage1 && epoch == 1 {
            model = model.freeze_backbone();
            tracing::info!("[Stage 1] Backbone frozen - training head only");
        }

        // Stage 2: Unfreeze backbone and reset early-stopping patience
        if is_stage2_start {
            model = model.unfreeze_backbone();
            early_stopping.patience_counter = 0;
            tracing::info!(
                "[Stage 2] Backbone unfrozen - training with differential LR (backbone_lr_multiplier={:.2})",
                effective_backbone_lr_multiplier
            );
            tracing::info!("[Stage 2] Early stopping patience reset to 0");
        }

        let (head_lr, backbone_lr) = compute_stage_learning_rates(
            epoch,
            epochs,
            effective_stage1_epochs,
            stage1_learning_rate,
            learning_rate,
            effective_backbone_lr_multiplier,
        );

        tracing::info!(
            "Epoch {}/{} (head_lr={:.6}, backbone_lr={:.6})",
            epoch,
            epochs,
            head_lr,
            backbone_lr
        );

        // Decoupled per-epoch RNG streams ensure toggling augmentation preserves exact batch order
        let shuffle_seed = config.dataset.split_seed + (epoch as u64) * 1009;
        let mut shuffle_rng = ChaCha8Rng::seed_from_u64(shuffle_seed);
        let mut train_indices: Vec<usize> = (0..splits.train.len()).collect();
        train_indices.shuffle(&mut shuffle_rng);

        let aug_seed = config.dataset.split_seed + (epoch as u64) * 1009 + 500_000;
        let mut aug_rng = ChaCha8Rng::seed_from_u64(aug_seed);

        let mut epoch_train_loss = 0.0f32;
        let mut num_batches = 0;

        for (batch_idx, batch_indices) in train_indices.chunks(batch_size).enumerate() {
            // Skip trailing B==1 batch when N_train > 1 to avoid BatchNorm variance singularity
            if batch_indices.len() == 1 && splits.train.len() > 1 {
                tracing::debug!("Skipping B==1 trailing batch at index {}", batch_idx);
                continue;
            }

            let batch = if enable_augmentation {
                batch_preparer.prepare_train_batch_indexed(
                    splits.train,
                    batch_indices,
                    &mut aug_rng,
                )
            } else {
                batch_preparer.prepare_eval_batch_indexed(splits.train, batch_indices)
            };

            // Read host labels from splits.train to avoid a GPU-to-CPU readback of batch.targets
            let targets: Vec<usize> = batch_indices
                .iter()
                .map(|&idx| splits.train[idx].label as usize)
                .collect();

            // Forward pass: trainable model parameters on the autodiff device already track gradients;
            // omitting `.require_grad()` on inputs avoids unnecessary backward work through frozen layers.
            let logits = model.forward(batch.mel_specs, batch.phys_feats);

            // Compute loss using post-oversampling balanced weights
            let loss = weighted_cross_entropy_loss(
                logits,
                &targets,
                &effective_loss_weights,
                label_smoothing,
                device,
            );

            let loss_val: f32 = loss.clone().into_scalar();
            anyhow::ensure!(
                loss_val.is_finite(),
                "Non-finite training loss ({}) at epoch {} batch {}",
                loss_val,
                epoch,
                batch_idx + 1
            );
            epoch_train_loss += loss_val;
            num_batches += 1;

            // Backpropagation and optimizer step (head-only in Stage 1, dual-AdamW differential LR in Stage 2)
            let grads = loss.backward();
            if is_stage1 {
                let mut grads = grads;
                let head_grads = GradientsParams::from_module(&mut grads, &model.head);
                model.head = head_optim.step(head_lr, model.head, head_grads);
            } else {
                let (backbone_grads, head_grads) = split_gradients_by_backbone(grads, &model);
                model.backbone = backbone_optim.step(backbone_lr, model.backbone, backbone_grads);
                model.head = head_optim.step(head_lr, model.head, head_grads);
            }

            // Render live batch progress bar
            let current_batch = batch_idx + 1;
            let bar_width = 20;
            let filled = (current_batch * bar_width) / total_batches.max(1);
            let bar: String = (0..bar_width)
                .map(|i| {
                    if i < filled {
                        '='
                    } else if i == filled {
                        '>'
                    } else {
                        '.'
                    }
                })
                .collect();
            let running_avg_loss = epoch_train_loss / num_batches as f32;
            print!(
                "\r      Epoch {:02}/{:02} [{}] Batch {:3}/{:3} | Loss: {:.4} (avg: {:.4}) | {:.1}s",
                epoch,
                epochs,
                bar,
                current_batch,
                total_batches,
                loss_val,
                running_avg_loss,
                epoch_start.elapsed().as_secs_f32()
            );
            let _ = std::io::stdout().flush();
        }

        println!();

        let avg_train_loss = epoch_train_loss / num_batches.max(1) as f32;
        tracing::info!("Epoch {} - Avg Train Loss: {:.4}", epoch, avg_train_loss);

        print!(
            "\r      Epoch {:02}/{:02} [====================] Validating ({} taps)...                         ",
            epoch,
            epochs,
            splits.val.len()
        );
        let _ = std::io::stdout().flush();

        // Validation phase: reuse cached unaugmented OnDeviceBatchPreparer
        let val_start = std::time::Instant::now();
        let (val_eval, _) =
            evaluate_model_with_preparer(&model, splits.val, &batch_preparer, batch_size);
        let val_duration = val_start.elapsed().as_secs_f32();

        let val_tap_f1 = val_eval.tap_level.macro_f1;
        let val_rec_f1 = val_eval.recording_level.macro_f1;
        tracing::info!(
            "Epoch {} - Val Tap-Level Macro F1: {:.4}, Recording-Level Macro F1: {:.4} ({:.1}s)",
            epoch,
            val_tap_f1,
            val_rec_f1,
            val_duration
        );
        println!(
            "\r      Epoch {:02}/{:02} [====================] Val Tap F1: {:.4} | Rec F1: {:.4} | {:.1}s                   ",
            epoch,
            epochs,
            val_tap_f1,
            val_rec_f1,
            val_duration
        );
        let _ = std::io::stdout().flush();

        // Check for improvement and save checkpoint
        let action = evaluate_best_epoch_improvement(
            &mut early_stopping,
            epoch,
            val_rec_f1,
            val_tap_f1,
            best_val_tap_f1,
        );

        let improved = matches!(action, EarlyStoppingAction::Improved);
        if improved {
            best_val_tap_f1 = val_tap_f1;

            let checkpoint_name = format!("model_epoch_{}.mpk", epoch);
            let checkpoint_path = checkpoint_dir.join(&checkpoint_name);
            model.save_mpk(&checkpoint_path).with_context(|| {
                format!(
                    "Failed to save checkpoint '{}' after improved val_macro_f1={:.4}",
                    checkpoint_path.display(),
                    val_rec_f1
                )
            })?;

            // Prune superseded checkpoint
            prune_superseded_checkpoint(
                best_state.as_ref().map(|(p, _)| p.as_path()),
                &checkpoint_path,
            )?;

            tracing::info!(
                "Epoch {} - New best Val Recording-Level Macro F1: {:.4} (Tap F1: {:.4}). Checkpoint saved: {}",
                epoch,
                val_rec_f1,
                val_tap_f1,
                checkpoint_path.display()
            );
            println!(
                "      [*] New best Recording F1: {:.4} (Tap F1: {:.4}). Saved: {}",
                val_rec_f1, val_tap_f1, checkpoint_name
            );
            best_state = Some((checkpoint_path, val_eval.clone()));
        }

        epoch_history.push(EpochHistoryEntry {
            epoch,
            learning_rate: head_lr,
            train_loss: avg_train_loss,
            val_tap_macro_f1: val_tap_f1,
            val_tap_balanced_accuracy: val_eval.tap_level.balanced_accuracy,
            val_tap_overall_accuracy: val_eval.tap_level.overall_accuracy,
            val_recording_macro_f1: val_rec_f1,
            val_recording_balanced_accuracy: val_eval.recording_level.balanced_accuracy,
            val_recording_overall_accuracy: val_eval.recording_level.overall_accuracy,
            is_best: improved,
        });

        // Early stopping check: ensure at least `stage2_min_epochs` epochs complete after Stage 1.
        let min_stop_epoch = if effective_stage1_epochs > 0 {
            effective_stage1_epochs.saturating_add(stage2_min_epochs)
        } else {
            stage2_min_epochs
        };
        if matches!(action, EarlyStoppingAction::Stop) && epoch >= min_stop_epoch {
            tracing::info!(
                "Early stopping triggered at epoch {} after {} epochs without improvement. Best epoch: {}.",
                epoch,
                patience,
                early_stopping.best_epoch
            );
            println!(
                "\n      Early stopping: {} epochs without improvement. Restoring best epoch {}.\n",
                patience, early_stopping.best_epoch
            );
            break;
        }
    }

    // Load best model and evaluate on Test split
    let (best_checkpoint, best_val_eval) = best_state.ok_or_else(|| {
        anyhow::anyhow!(
            "No best checkpoint found after {} epoch(s). Check that epochs > 0 and validation Macro F1 is finite.",
            epochs_run
        )
    })?;
    tracing::info!(
        "Training complete: {} epochs run, best epoch {}, loading checkpoint: {}",
        epochs_run,
        early_stopping.best_epoch,
        best_checkpoint.display()
    );
    println!(
        "\nTraining complete: {} epochs run, best epoch {}. Loading checkpoint for final evaluation...",
        epochs_run, early_stopping.best_epoch
    );

    // Load best checkpoint into the existing model (preserves architecture)
    let best_model = model.load_mpk(&best_checkpoint, device).with_context(|| {
        format!(
            "Failed to restore best checkpoint: {}",
            best_checkpoint.display()
        )
    })?;

    let test_fruit_ids = unique_fruit_ids(splits.test);
    println!(
        "\n[4/4] Final Test Evaluation ({} taps, {} unique fruits):",
        splits.test.len(),
        test_fruit_ids.len()
    );
    let (test_eval, test_predictions) =
        evaluate_model_with_preparer(&best_model, splits.test, &batch_preparer, batch_size);
    tracing::info!(
        "Test Evaluation - Tap-Level Macro F1: {:.4}, Recording-Level Macro F1: {:.4}",
        test_eval.tap_level.macro_f1,
        test_eval.recording_level.macro_f1
    );
    println!(
        "      Tap-Level Macro F1: {:.4}, Recording-Level Macro F1: {:.4}",
        test_eval.tap_level.macro_f1, test_eval.recording_level.macro_f1
    );
    println!(
        "      Tap-Level Balanced Accuracy: {:.4}, Recording-Level Balanced Accuracy: {:.4}\n",
        test_eval.tap_level.balanced_accuracy, test_eval.recording_level.balanced_accuracy
    );

    let split_tap_counts = (splits.train.len(), splits.val.len(), splits.test.len());
    let artifact_size_bytes = std::fs::metadata(&best_checkpoint)
        .with_context(|| {
            format!(
                "Failed to read metadata for best checkpoint: {}",
                best_checkpoint.display()
            )
        })?
        .len();

    let mut outcome = TrainingOutcome {
        platform,
        class_weights: *class_weights,
        best_epoch: early_stopping.best_epoch,
        epochs_run,
        best_val_recording_macro_f1: early_stopping.best_macro_f1,
        artifact_path: best_checkpoint,
        artifact_size_bytes,
        val_evaluation: best_val_eval,
        test_evaluation: test_eval,
        epoch_history,
        test_predictions,
        report_files: Vec::new(),
        init_mode: if config.model.use_pretrained {
            "pretrained".to_string()
        } else {
            "random".to_string()
        },
        pretrained_source: None,
        split_seed: config.dataset.split_seed,
        train_fruit_ids: unique_fruit_ids(splits.train),
        val_fruit_ids: unique_fruit_ids(splits.val),
        test_fruit_ids,
        excluded_fruit_ids: Vec::new(),
    };

    if export_reports {
        outcome.report_files =
            export_training_reports(&outcome, config, split_tap_counts, checkpoint_dir)?;
    }

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::super::types::TapSample;
    use super::*;
    use crate::config::Config;
    use crate::dataset::RipenessLabel;
    use crate::model::{DurianMobileNetV4, PoolingMode};
    use crate::training::{collate_tap_batch_3ch, evaluate_model};
    use approx::assert_relative_eq;
    use burn::optim::AdamWConfig;
    use burn::tensor::Device;
    use std::fs;
    use std::sync::Mutex;
    use tempfile::tempdir;

    static MODEL_INIT_LOCK: Mutex<()> = Mutex::new(());

    fn seeded_test_model(
        seed: u64,
        pooling: PoolingMode,
        head_proj_dim: usize,
        num_classes: usize,
        dropout: f64,
        device: &Device,
    ) -> DurianMobileNetV4 {
        let _guard = MODEL_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        device.seed(seed);
        DurianMobileNetV4::new(pooling, head_proj_dim, num_classes, dropout, device)
    }

    fn make_patterned_mel(seed_id: u32) -> Vec<f32> {
        (0..16_384)
            .map(|j| (((j + seed_id as usize * 37) % 100) as f32) / 100.0)
            .collect()
    }

    fn make_test_sample(
        id: u32,
        label: RipenessLabel,
        mel_data: Vec<f32>,
        physics_feats: [f32; 4],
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

    #[test]
    fn test_train_model_on_splits_end_to_end_checkpoint_restore() {
        let device = Device::flex().autodiff(); // Use autodiff device for training
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        // Create synthetic TapSample datasets for Train/Val/Test
        // 18 samples: 6 per class, split into 12 train / 3 val / 3 test
        let mut train_samples = Vec::new();
        let mut val_samples = Vec::new();
        let mut test_samples = Vec::new();

        for class_idx in 0..3 {
            let label = match class_idx {
                0 => RipenessLabel::Unripe,
                1 => RipenessLabel::Ripe,
                _ => RipenessLabel::Overripe,
            };

            for sample_idx in 0..6 {
                let mel_data = vec![0.5f32; 16_384]; // 128 * 128
                let physics_feats = [0.5f32; 4];

                let sample = TapSample {
                    fruit_id: (class_idx * 6 + sample_idx + 1) as u32,
                    sample_num: (sample_idx + 1) as u32,
                    tap_index: 0,
                    mel_data,
                    physics_feats,
                    label,
                };

                // Split: first 4 to train, next 1 to val, last 1 to test
                if sample_idx < 4 {
                    train_samples.push(sample);
                } else if sample_idx == 4 {
                    val_samples.push(sample);
                } else {
                    test_samples.push(sample);
                }
            }
        }

        // Verify we have 12 train, 3 val, 3 test samples
        assert_eq!(train_samples.len(), 12);
        assert_eq!(val_samples.len(), 3);
        assert_eq!(test_samples.len(), 3);

        // Create a minimal config for training
        let mut config = Config::default();
        config.training.epochs = 2; // Set to 2 epochs for fast test execution
        let class_weights = [1.0f32, 1.0, 1.0]; // Balanced weights for test

        let model = seeded_test_model(101, PoolingMode::GlobalAvg, 256, 3, 0.3, &device);

        // Compute normalization stats from training data
        let norm_stats = crate::training::compute_channel_norm_stats(&train_samples);

        // Call train_model_on_splits
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };
        let result = train_model_on_splits(
            model,
            &splits,
            &norm_stats,
            &class_weights,
            &config,
            &checkpoint_dir,
            &device,
        );

        // Verify the function exists and returns expected type
        assert!(
            result.is_ok(),
            "train_model_on_splits should complete successfully"
        );

        let outcome = result.unwrap();

        // Verify TrainingOutcome structure
        assert_eq!(outcome.class_weights, class_weights);
        assert!(outcome.epochs_run >= 1, "Should run at least 1 epoch");
        assert!(
            outcome.best_epoch >= 1 && outcome.best_epoch <= outcome.epochs_run,
            "Best epoch should be within epochs_run"
        );
        assert!(
            outcome.best_val_recording_macro_f1 >= 0.0
                && outcome.best_val_recording_macro_f1 <= 1.0,
            "Val Macro F1 should be in [0, 1]"
        );

        // Verify checkpoint file exists and is < 20 MB
        assert!(
            outcome.artifact_path.exists(),
            "Checkpoint .burnpack file should exist"
        );
        assert!(
            outcome.artifact_size_bytes > 0,
            "Checkpoint should have non-zero size"
        );
        assert!(
            outcome.artifact_size_bytes < 20_000_000,
            "Checkpoint should be < 20.0 MB, got {} bytes",
            outcome.artifact_size_bytes
        );

        // Verify test evaluation has finite metrics
        let tap_report = &outcome.test_evaluation.tap_level;
        let rec_report = &outcome.test_evaluation.recording_level;

        assert!(
            tap_report.macro_f1.is_finite(),
            "Tap-level Macro F1 should be finite"
        );
        assert!(
            tap_report.balanced_accuracy.is_finite(),
            "Tap-level Balanced Accuracy should be finite"
        );
        assert!(
            rec_report.macro_f1.is_finite(),
            "Recording-level Macro F1 should be finite"
        );
        assert!(
            rec_report.balanced_accuracy.is_finite(),
            "Recording-level Balanced Accuracy should be finite"
        );

        // All metrics should be in [0, 1]
        assert!(tap_report.macro_f1 >= 0.0 && tap_report.macro_f1 <= 1.0);
        assert!(tap_report.balanced_accuracy >= 0.0 && tap_report.balanced_accuracy <= 1.0);
        assert!(rec_report.macro_f1 >= 0.0 && rec_report.macro_f1 <= 1.0);
        assert!(rec_report.balanced_accuracy >= 0.0 && rec_report.balanced_accuracy <= 1.0);
    }

    #[test]
    fn test_durian_mobilenetv4_freeze_unfreeze_and_gradient_split() {
        let device = Device::flex().autodiff();
        let model = seeded_test_model(102, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);

        let samples: Vec<TapSample> = (0..4)
            .map(|i| TapSample {
                fruit_id: (i + 1) as u32,
                sample_num: (i + 1) as u32,
                tap_index: 0,
                mel_data: (0..16_384)
                    .map(|j| ((i * 17 + j) % 100) as f32 / 100.0)
                    .collect(),
                physics_feats: [0.2, 0.4, 0.6, 0.8],
                label: match i % 3 {
                    0 => RipenessLabel::Unripe,
                    1 => RipenessLabel::Ripe,
                    _ => RipenessLabel::Overripe,
                },
            })
            .collect();
        let norm_stats = super::super::batch::compute_channel_norm_stats(&samples);
        let targets: Vec<usize> = samples.iter().map(|s| s.label as usize).collect();

        // Stage 1: freeze backbone -> backbone stem weights must remain unchanged after step
        let mut frozen_model = model.freeze_backbone();
        let before_stem: Vec<f32> = frozen_model
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();
        let before_head: Vec<f32> = frozen_model
            .head
            .fc_out
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();

        let batch = collate_tap_batch_3ch(&samples, &norm_stats, &device);
        let logits = frozen_model.forward(batch.mel_specs, batch.phys_feats);
        let loss = weighted_cross_entropy_loss(logits, &targets, &[1.0, 1.0, 1.0], 0.05, &device);
        let grads = loss.backward();
        let (bb_grads_frozen, head_grads_frozen) =
            split_gradients_by_backbone(grads, &frozen_model);
        assert_eq!(
            bb_grads_frozen.len(),
            0,
            "Frozen backbone must have 0 grads"
        );
        assert!(
            !head_grads_frozen.is_empty(),
            "Unfrozen head must have non-zero grads"
        );

        let mut head_optim = AdamWConfig::new().init();
        frozen_model.head = head_optim.step(1e-2, frozen_model.head, head_grads_frozen);

        let after_stem_frozen: Vec<f32> = frozen_model
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();
        let after_head_frozen: Vec<f32> = frozen_model
            .head
            .fc_out
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();
        assert_eq!(
            before_stem, after_stem_frozen,
            "Backbone weights must stay invariant when frozen"
        );
        assert_ne!(
            before_head, after_head_frozen,
            "Head weights must update when unfrozen"
        );

        // Stage 2: unfreeze backbone -> backbone stem weights must change after step
        let mut unfrozen_model = frozen_model.unfreeze_backbone();
        let before_stem_unfrozen: Vec<f32> = unfrozen_model
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();

        let batch = collate_tap_batch_3ch(&samples, &norm_stats, &device);
        let logits = unfrozen_model.forward(batch.mel_specs, batch.phys_feats);
        let loss = weighted_cross_entropy_loss(logits, &targets, &[1.0, 1.0, 1.0], 0.05, &device);
        let grads = loss.backward();
        let (bb_grads_unfrozen, head_grads_unfrozen) =
            split_gradients_by_backbone(grads, &unfrozen_model);
        assert!(
            !bb_grads_unfrozen.is_empty(),
            "Unfrozen backbone must have non-zero grads"
        );
        assert!(
            !head_grads_unfrozen.is_empty(),
            "Unfrozen head must have non-zero grads"
        );

        let mut backbone_optim = AdamWConfig::new().init();
        unfrozen_model.backbone =
            backbone_optim.step(1e-3, unfrozen_model.backbone, bb_grads_unfrozen);

        let after_stem_unfrozen: Vec<f32> = unfrozen_model
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();
        assert_ne!(
            before_stem_unfrozen, after_stem_unfrozen,
            "Backbone weights must change when unfrozen"
        );
    }

    #[test]
    fn test_stage2_differential_lr_scales_backbone_step_size() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let init_path = temp_dir.path().join("init_diff_lr.mpk");

        let base_model = seeded_test_model(103, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        base_model
            .save_mpk(&init_path)
            .expect("Failed to save base checkpoint");

        let mut model_low_bb = seeded_test_model(104, PoolingMode::GlobalAvg, 64, 3, 0.0, &device)
            .load_mpk(&init_path, &device)
            .expect("Failed to load checkpoint for low-LR model");
        let mut model_full_bb = seeded_test_model(105, PoolingMode::GlobalAvg, 64, 3, 0.0, &device)
            .load_mpk(&init_path, &device)
            .expect("Failed to load checkpoint for full-LR model");

        let samples: Vec<TapSample> = (0..4)
            .map(|i| TapSample {
                fruit_id: (i + 1) as u32,
                sample_num: (i + 1) as u32,
                tap_index: 0,
                mel_data: (0..16_384)
                    .map(|j| ((i * 23 + j) % 97) as f32 / 97.0)
                    .collect(),
                physics_feats: [0.15, 0.35, 0.55, 0.75],
                label: match i % 3 {
                    0 => RipenessLabel::Unripe,
                    1 => RipenessLabel::Ripe,
                    _ => RipenessLabel::Overripe,
                },
            })
            .collect();
        let norm_stats = super::super::batch::compute_channel_norm_stats(&samples);
        let targets: Vec<usize> = samples.iter().map(|s| s.label as usize).collect();

        let init_stem: Vec<f32> = model_low_bb
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();

        let head_lr = 1e-2_f64;

        // Model A: 0.1x differential backbone LR
        let batch_a = collate_tap_batch_3ch(&samples, &norm_stats, &device);
        let loss_a = weighted_cross_entropy_loss(
            model_low_bb.forward(batch_a.mel_specs, batch_a.phys_feats),
            &targets,
            &[1.0, 1.0, 1.0],
            0.05,
            &device,
        );
        let (bb_g_a, head_g_a) = split_gradients_by_backbone(loss_a.backward(), &model_low_bb);
        let mut bb_opt_a = AdamWConfig::new().with_weight_decay(0.0).init();
        let mut head_opt_a = AdamWConfig::new().with_weight_decay(0.0).init();
        model_low_bb.backbone = bb_opt_a.step(head_lr * 0.1, model_low_bb.backbone, bb_g_a);
        model_low_bb.head = head_opt_a.step(head_lr, model_low_bb.head, head_g_a);

        // Model B: 1.0x full backbone LR
        let batch_b = collate_tap_batch_3ch(&samples, &norm_stats, &device);
        let loss_b = weighted_cross_entropy_loss(
            model_full_bb.forward(batch_b.mel_specs, batch_b.phys_feats),
            &targets,
            &[1.0, 1.0, 1.0],
            0.05,
            &device,
        );
        let (bb_g_b, head_g_b) = split_gradients_by_backbone(loss_b.backward(), &model_full_bb);
        let mut bb_opt_b = AdamWConfig::new().with_weight_decay(0.0).init();
        let mut head_opt_b = AdamWConfig::new().with_weight_decay(0.0).init();
        model_full_bb.backbone = bb_opt_b.step(head_lr, model_full_bb.backbone, bb_g_b);
        model_full_bb.head = head_opt_b.step(head_lr, model_full_bb.head, head_g_b);

        let stem_a: Vec<f32> = model_low_bb
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();
        let stem_b: Vec<f32> = model_full_bb
            .backbone
            .conv_stem
            .conv
            .weight
            .val()
            .to_data()
            .iter::<f32>()
            .collect();

        let delta_low: f32 = init_stem
            .iter()
            .zip(stem_a.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();
        let delta_full: f32 = init_stem
            .iter()
            .zip(stem_b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();

        assert!(
            delta_low > 0.0,
            "Differential backbone step must be non-zero"
        );
        assert!(
            delta_full > delta_low * 5.0,
            "1.0x backbone LR delta ({}) must be much larger than 0.1x delta ({})",
            delta_full,
            delta_low
        );
    }

    #[test]
    fn test_train_model_on_splits_two_stage_and_trailing_b1_skip() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints_two_stage");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        // 5 train samples with batch_size = 4 produces chunks [4, 1], exercising trailing B==1 skip
        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(
                id,
                label,
                vec![0.4 + (label as usize as f32) * 0.1; 16_384],
                [0.3, 0.4, 0.5, 0.6],
            )
        };

        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Unripe),
            make_sample(3, RipenessLabel::Ripe),
            make_sample(4, RipenessLabel::Ripe),
            make_sample(5, RipenessLabel::Overripe),
        ];
        let val_samples = vec![
            make_sample(10, RipenessLabel::Unripe),
            make_sample(11, RipenessLabel::Ripe),
            make_sample(12, RipenessLabel::Overripe),
        ];
        let test_samples = vec![
            make_sample(20, RipenessLabel::Unripe),
            make_sample(21, RipenessLabel::Ripe),
            make_sample(22, RipenessLabel::Overripe),
        ];

        let mut config = Config::default();
        config.model.use_pretrained = true;
        config.training.epochs = 2;
        config.training.stage1_epochs = 1;
        config.training.stage2_min_epochs = 1;
        config.training.batch_size = 4;
        config.training.early_stopping_patience = 1;

        let model = seeded_test_model(106, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        let norm_stats = super::super::batch::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        let outcome = train_model_on_splits(
            model,
            &splits,
            &norm_stats,
            &[1.0, 1.0, 1.0],
            &config,
            &checkpoint_dir,
            &device,
        )
        .expect("Two-stage training with trailing B==1 batch should succeed");

        assert_eq!(outcome.epochs_run, 2);
        assert_eq!(outcome.epoch_history.len(), 2);
        assert!(outcome.artifact_path.exists());
        // All 3 held-out test recordings must be evaluated despite B==1 skipping in Train
        assert_eq!(outcome.test_predictions.len(), 3);
    }

    #[test]
    fn test_train_model_on_splits_random_init_runs_end_to_end() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints_random_init");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(
                id,
                label,
                vec![0.3 + (label as usize as f32) * 0.15; 16_384],
                [0.25, 0.5, 0.75, 0.9],
            )
        };

        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Unripe),
            make_sample(3, RipenessLabel::Ripe),
            make_sample(4, RipenessLabel::Ripe),
            make_sample(5, RipenessLabel::Overripe),
            make_sample(6, RipenessLabel::Overripe),
        ];
        let val_samples = vec![
            make_sample(10, RipenessLabel::Unripe),
            make_sample(11, RipenessLabel::Ripe),
            make_sample(12, RipenessLabel::Overripe),
        ];
        let test_samples = vec![
            make_sample(20, RipenessLabel::Unripe),
            make_sample(21, RipenessLabel::Ripe),
            make_sample(22, RipenessLabel::Overripe),
        ];

        let mut config = Config::default();
        config.model.use_pretrained = false;
        // Stage 1 epochs should be bypassed to 0 when use_pretrained is false
        config.training.stage1_epochs = 5;
        config.training.epochs = 2;
        config.training.batch_size = 3;
        config.training.early_stopping_patience = 5;

        let model = seeded_test_model(107, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        let norm_stats = super::super::batch::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        let outcome = train_model_on_splits(
            model,
            &splits,
            &norm_stats,
            &[1.0, 1.0, 1.0],
            &config,
            &checkpoint_dir,
            &device,
        )
        .expect("RandomInit single-stage training should succeed end-to-end");

        assert_eq!(outcome.epochs_run, 2);
        assert_eq!(outcome.epoch_history.len(), 2);
        assert!(outcome.artifact_path.exists());
        assert!(outcome.test_evaluation.recording_level.macro_f1.is_finite());
        assert_eq!(outcome.test_predictions.len(), 3);
    }

    #[test]
    fn test_single_best_checkpoint_pruning_across_improving_epochs() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(
                id,
                label,
                vec![0.3 + (label as usize as f32) * 0.15; 16_384],
                [0.25, 0.5, 0.75, 0.9],
            )
        };

        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Unripe),
            make_sample(3, RipenessLabel::Ripe),
            make_sample(4, RipenessLabel::Ripe),
            make_sample(5, RipenessLabel::Overripe),
            make_sample(6, RipenessLabel::Overripe),
        ];
        let val_samples = vec![
            make_sample(10, RipenessLabel::Unripe),
            make_sample(11, RipenessLabel::Ripe),
            make_sample(12, RipenessLabel::Overripe),
        ];
        let test_samples = vec![
            make_sample(20, RipenessLabel::Unripe),
            make_sample(21, RipenessLabel::Ripe),
            make_sample(22, RipenessLabel::Overripe),
        ];

        let mut config = Config::default();
        config.model.use_pretrained = false;
        config.training.epochs = 3;
        config.training.batch_size = 3;
        config.training.early_stopping_patience = 10;

        let model = seeded_test_model(108, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        let norm_stats = super::super::batch::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        let outcome = train_model_on_splits(
            model,
            &splits,
            &norm_stats,
            &[1.0, 1.0, 1.0],
            &config,
            &checkpoint_dir,
            &device,
        )
        .expect("Training should succeed");

        assert!(
            outcome.artifact_path.exists(),
            "Best checkpoint should exist"
        );

        let checkpoint_files: Vec<_> = fs::read_dir(&checkpoint_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("mpk"))
            .collect();

        assert_eq!(
            checkpoint_files.len(),
            1,
            "Only the single best checkpoint should remain after pruning"
        );

        let best_name = outcome.artifact_path.file_name().unwrap().to_str().unwrap();
        assert!(
            best_name.starts_with("model_epoch_"),
            "Best checkpoint should have correct naming"
        );
    }

    #[test]
    fn test_evaluate_best_epoch_improvement_tie_breaking_by_higher_val_tap_macro_f1() {
        let mut early_stopping = EarlyStopping::new(3);

        let action1 = evaluate_best_epoch_improvement(&mut early_stopping, 1, 0.75, 0.70, -1.0);
        assert_eq!(action1, EarlyStoppingAction::Improved);
        assert_eq!(early_stopping.best_epoch, 1);

        // Within 1e-5 of best rec F1, strictly higher tap F1 must win tie-break
        let action2 =
            evaluate_best_epoch_improvement(&mut early_stopping, 2, 0.75 + 5e-6, 0.80, 0.70);
        assert_eq!(action2, EarlyStoppingAction::Improved);
        assert_eq!(early_stopping.best_epoch, 2);
        assert_eq!(early_stopping.patience_counter, 0);

        // Within 1e-5 of best rec F1, lower tap F1 must NOT displace earlier epoch
        let action3 =
            evaluate_best_epoch_improvement(&mut early_stopping, 3, 0.75 + 5e-6, 0.65, 0.80);
        assert_eq!(action3, EarlyStoppingAction::Continue);
        assert_eq!(early_stopping.best_epoch, 2);
        assert_eq!(early_stopping.patience_counter, 1);
    }

    #[test]
    fn test_evaluate_best_epoch_improvement_exact_tie_retains_earlier_epoch() {
        let mut early_stopping = EarlyStopping::new(3);

        let action1 = evaluate_best_epoch_improvement(&mut early_stopping, 1, 0.75, 0.70, -1.0);
        assert_eq!(action1, EarlyStoppingAction::Improved);
        assert_eq!(early_stopping.best_epoch, 1);

        // Exact tie on both rec F1 and tap F1 must retain earlier epoch 1
        let action2 = evaluate_best_epoch_improvement(&mut early_stopping, 2, 0.75, 0.70, 0.70);
        assert_eq!(action2, EarlyStoppingAction::Continue);
        assert_eq!(early_stopping.best_epoch, 1);
        assert_eq!(early_stopping.patience_counter, 1);
    }

    #[test]
    fn test_prune_superseded_checkpoint_ignores_not_found_and_removes_prior_only() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let prev_ckpt = temp_dir.path().join("model_epoch_1.mpk");
        let new_ckpt = temp_dir.path().join("model_epoch_2.mpk");
        let foreign_ckpt = temp_dir.path().join("model_epoch_99.mpk");

        fs::write(&prev_ckpt, b"old best").unwrap();
        fs::write(&new_ckpt, b"new best").unwrap();
        fs::write(&foreign_ckpt, b"foreign").unwrap();

        // Removes prior run-owned checkpoint while preserving new best and foreign checkpoint
        prune_superseded_checkpoint(Some(&prev_ckpt), &new_ckpt).unwrap();
        assert!(!prev_ckpt.exists());
        assert!(new_ckpt.exists());
        assert_eq!(fs::read(&foreign_ckpt).unwrap(), b"foreign");

        // Externally removed prior checkpoint (ErrorKind::NotFound) must be ignored cleanly
        let missing_prev = temp_dir.path().join("model_epoch_1_gone.mpk");
        prune_superseded_checkpoint(Some(&missing_prev), &new_ckpt).unwrap();
        assert!(new_ckpt.exists());

        // Same path must never be deleted
        prune_superseded_checkpoint(Some(&new_ckpt), &new_ckpt).unwrap();
        assert!(new_ckpt.exists());
    }

    #[test]
    fn test_prune_superseded_checkpoint_fails_strictly_on_unexpected_io_error() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        // Directory at prev_ckpt guarantees remove_file fails with non-NotFound I/O error
        let prev_ckpt_dir = temp_dir.path().join("model_epoch_1.mpk");
        fs::create_dir(&prev_ckpt_dir).unwrap();
        let new_ckpt = temp_dir.path().join("model_epoch_2.mpk");
        fs::write(&new_ckpt, b"new best weights").unwrap();

        let err = prune_superseded_checkpoint(Some(&prev_ckpt_dir), &new_ckpt)
            .expect_err("Unexpected non-NotFound deletion I/O error must fail strictly");
        let msg = err.to_string();
        assert!(
            msg.contains("model_epoch_1.mpk"),
            "Error must name stale path: {}",
            msg
        );
        assert!(
            msg.contains("model_epoch_2.mpk"),
            "Error must name preserved new best: {}",
            msg
        );
        assert_eq!(
            fs::read(&new_ckpt).unwrap(),
            b"new best weights",
            "New best checkpoint must remain preserved on disk"
        );
    }

    #[test]
    fn test_checkpoint_pruning_preserves_foreign_checkpoints() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        let foreign_checkpoint = checkpoint_dir.join("foreign_model.mpk");
        fs::write(&foreign_checkpoint, b"foreign checkpoint data")
            .expect("Failed to write foreign checkpoint");

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(id, label, vec![0.5; 16_384], [0.5; 4])
        };

        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Ripe),
            make_sample(3, RipenessLabel::Overripe),
        ];
        let val_samples = vec![make_sample(10, RipenessLabel::Ripe)];
        let test_samples = vec![make_sample(20, RipenessLabel::Unripe)];

        let mut config = Config::default();
        config.model.use_pretrained = false;
        config.training.epochs = 2;
        config.training.batch_size = 2;

        let model = seeded_test_model(109, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let norm_stats = super::super::batch::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        train_model_on_splits(
            model,
            &splits,
            &norm_stats,
            &[1.0, 1.0, 1.0],
            &config,
            &checkpoint_dir,
            &device,
        )
        .expect("Training should succeed");

        assert!(
            foreign_checkpoint.exists(),
            "Foreign checkpoint should be preserved and not deleted"
        );
    }

    #[test]
    fn test_train_model_on_splits_internal_obeys_enable_augmentation_on_small_splits() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(id, label, make_patterned_mel(id), [(id as f32) * 0.1; 4])
        };

        // 6 train samples (< 32, 2 per class), 2 val, 1 test
        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Unripe),
            make_sample(3, RipenessLabel::Ripe),
            make_sample(4, RipenessLabel::Ripe),
            make_sample(5, RipenessLabel::Overripe),
            make_sample(6, RipenessLabel::Overripe),
        ];
        let val_samples = vec![
            make_sample(10, RipenessLabel::Ripe),
            make_sample(11, RipenessLabel::Unripe),
        ];
        let test_samples = vec![make_sample(20, RipenessLabel::Overripe)];

        assert!(
            train_samples.len() < 32,
            "Test requires small training split < 32 samples"
        );

        let norm_stats = crate::training::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        let base_model = seeded_test_model(110, PoolingMode::GlobalAvg, 64, 3, 0.0, &device);

        // Run 1: enable_augmentation = true
        let mut config_aug_on = Config::default();
        config_aug_on.model.use_pretrained = false;
        config_aug_on.training.epochs = 2;
        config_aug_on.training.batch_size = 2;
        config_aug_on.training.enable_augmentation = true;
        config_aug_on.dataset.split_seed = 12345;

        let outcome_aug_on = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &splits,
                norm_stats: &norm_stats,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_aug_on,
                checkpoint_dir: &checkpoint_dir.join("aug_on"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_aug_on.model.use_pretrained,
            },
        )
        .expect("Training with augmentation enabled should succeed");

        // Run 2: enable_augmentation = false (same seed & initial weights)
        let mut config_aug_off = Config::default();
        config_aug_off.model.use_pretrained = false;
        config_aug_off.training.epochs = 2;
        config_aug_off.training.batch_size = 2;
        config_aug_off.training.enable_augmentation = false;
        config_aug_off.dataset.split_seed = 12345;

        let outcome_aug_off = train_model_on_splits_internal(
            base_model,
            &SplitTrainingParams {
                splits: &splits,
                norm_stats: &norm_stats,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_aug_off,
                checkpoint_dir: &checkpoint_dir.join("aug_off"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_aug_off.model.use_pretrained,
            },
        )
        .expect("Training with augmentation disabled should succeed");

        assert_eq!(outcome_aug_on.epochs_run, 2);
        assert_eq!(outcome_aug_off.epochs_run, 2);
        let loss_diff = outcome_aug_on
            .epoch_history
            .iter()
            .zip(outcome_aug_off.epoch_history.iter())
            .map(|(a, b)| (a.train_loss - b.train_loss).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            loss_diff > 1e-6,
            "Small split (< 32) must obey enable_augmentation toggle, but aug_on and aug_off produced identical losses"
        );
        assert!(outcome_aug_on
            .test_evaluation
            .tap_level
            .macro_f1
            .is_finite());
        assert!(outcome_aug_off
            .test_evaluation
            .tap_level
            .macro_f1
            .is_finite());
    }

    #[test]
    fn test_train_model_on_splits_internal_skips_trailing_b_eq_1_batches() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path();

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(id, label, make_patterned_mel(id), [(id as f32) * 0.1; 4])
        };

        // Case 1: N_train=7, batch_size=3 -> batches [3, 3, 1].
        // Behaviorally probe every sample without relying on internal shuffle seed math:
        // exactly 1 sample (the trailing B==1 slot) leaves train_loss unchanged when mutated.
        let train_samples_7 = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Ripe),
            make_sample(3, RipenessLabel::Overripe),
            make_sample(4, RipenessLabel::Unripe),
            make_sample(5, RipenessLabel::Ripe),
            make_sample(6, RipenessLabel::Overripe),
            make_sample(7, RipenessLabel::Unripe),
        ];
        let val_samples = vec![make_sample(10, RipenessLabel::Ripe)];
        let test_samples = vec![make_sample(20, RipenessLabel::Unripe)];

        let norm_stats = crate::training::compute_channel_norm_stats(&train_samples_7);
        let splits_7 = DataSplits {
            train: &train_samples_7,
            val: &val_samples,
            test: &test_samples,
        };

        let mut config_b1_skip = Config::default();
        config_b1_skip.model.use_pretrained = false;
        config_b1_skip.training.epochs = 1;
        config_b1_skip.training.batch_size = 3;
        config_b1_skip.training.enable_augmentation = false;
        config_b1_skip.dataset.split_seed = 42;

        let base_model = seeded_test_model(111, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let outcome_b1 = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &splits_7,
                norm_stats: &norm_stats,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_b1_skip,
                checkpoint_dir: &checkpoint_dir.join("b1_skip"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_b1_skip.model.use_pretrained,
            },
        )
        .expect("Training with trailing B==1 batch should succeed without BatchNorm panic");
        let base_loss_7 = outcome_b1.epoch_history[0].train_loss;

        let mut skipped_count = 0usize;
        for idx in 0..train_samples_7.len() {
            let mut mutated = train_samples_7.clone();
            mutated[idx].mel_data = vec![0.99; 16_384];
            mutated[idx].physics_feats = [9.0; 4];
            let splits_mut = DataSplits {
                train: &mutated,
                val: &val_samples,
                test: &test_samples,
            };
            let outcome_mut = train_model_on_splits_internal(
                base_model.clone(),
                &SplitTrainingParams {
                    splits: &splits_mut,
                    norm_stats: &norm_stats,
                    class_weights: &[1.0, 1.0, 1.0],
                    config: &config_b1_skip,
                    checkpoint_dir: &checkpoint_dir.join(format!("b1_probe_{}", idx)),
                    device: &device,
                    platform: PlatformTarget::Android,
                    export_reports: false,
                    has_pretrained_backbone: config_b1_skip.model.use_pretrained,
                },
            )
            .expect("Probing trailing B==1 sample should succeed");
            if (outcome_mut.epoch_history[0].train_loss - base_loss_7).abs() <= 1e-6 {
                skipped_count += 1;
            }
        }
        assert_eq!(
            skipped_count, 1,
            "Exactly 1 sample (the trailing B==1 slot) must be skipped for N_train=7, batch_size=3"
        );

        // Case 2: N_train=5, batch_size=3 -> batches [3, 2].
        // Every single sample (including both in the trailing B==2 batch) must contribute to loss.
        let train_samples_5 = train_samples_7[..5].to_vec();
        let norm_stats_5 = crate::training::compute_channel_norm_stats(&train_samples_5);
        let splits_5 = DataSplits {
            train: &train_samples_5,
            val: &val_samples,
            test: &test_samples,
        };
        let outcome_b2_base = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &splits_5,
                norm_stats: &norm_stats_5,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_b1_skip,
                checkpoint_dir: &checkpoint_dir.join("b2_base"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_b1_skip.model.use_pretrained,
            },
        )
        .expect("Unaugmented training with trailing B==2 batch should succeed");
        let base_loss_5 = outcome_b2_base.epoch_history[0].train_loss;

        for idx in 0..train_samples_5.len() {
            let mut mutated = train_samples_5.clone();
            mutated[idx].mel_data = vec![0.99; 16_384];
            mutated[idx].physics_feats = [9.0; 4];
            let splits_mut = DataSplits {
                train: &mutated,
                val: &val_samples,
                test: &test_samples,
            };
            let outcome_mut = train_model_on_splits_internal(
                base_model.clone(),
                &SplitTrainingParams {
                    splits: &splits_mut,
                    norm_stats: &norm_stats_5,
                    class_weights: &[1.0, 1.0, 1.0],
                    config: &config_b1_skip,
                    checkpoint_dir: &checkpoint_dir.join(format!("b2_probe_{}", idx)),
                    device: &device,
                    platform: PlatformTarget::Android,
                    export_reports: false,
                    has_pretrained_backbone: config_b1_skip.model.use_pretrained,
                },
            )
            .expect("Mutated trailing B==2 control run should succeed");
            let diff = (outcome_mut.epoch_history[0].train_loss - base_loss_5).abs();
            assert!(
                diff > 1e-6,
                "Sample {} must not be dropped when trailing batch has B==2 (base={}, mut={}, diff={:.6e})",
                idx,
                base_loss_5,
                outcome_mut.epoch_history[0].train_loss,
                diff
            );
        }

        let mut config_b2_aug = config_b1_skip.clone();
        config_b2_aug.training.enable_augmentation = true;
        let outcome_b2_aug = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &splits_5,
                norm_stats: &norm_stats_5,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_b2_aug,
                checkpoint_dir: &checkpoint_dir.join("b2_keep_aug"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_b2_aug.model.use_pretrained,
            },
        )
        .expect("Augmented training with trailing B==2 batch should succeed");
        assert!(outcome_b2_aug.epoch_history[0].train_loss > 0.0);
        assert!(outcome_b2_aug
            .test_evaluation
            .tap_level
            .macro_f1
            .is_finite());

        // Case 3: Singleton N_train=1 split is NOT skipped
        let train_singleton = vec![make_sample(1, RipenessLabel::Ripe)];
        let norm_stats_1 = crate::training::compute_channel_norm_stats(&train_singleton);
        let splits_1 = DataSplits {
            train: &train_singleton,
            val: &val_samples,
            test: &test_samples,
        };
        let outcome_1 = train_model_on_splits_internal(
            base_model,
            &SplitTrainingParams {
                splits: &splits_1,
                norm_stats: &norm_stats_1,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_b1_skip,
                checkpoint_dir: &checkpoint_dir.join("singleton_1"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_b1_skip.model.use_pretrained,
            },
        )
        .expect("Singleton N_train=1 split should not skip its only batch");
        assert!(outcome_1.epoch_history[0].train_loss > 0.0);
    }

    #[test]
    fn test_train_model_on_splits_internal_dual_independent_rng_streams() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path();

        let val_samples = vec![make_test_sample(
            10,
            RipenessLabel::Ripe,
            make_patterned_mel(10),
            [0.5; 4],
        )];
        let test_samples = vec![make_test_sample(
            20,
            RipenessLabel::Unripe,
            make_patterned_mel(20),
            [0.5; 4],
        )];

        // Part A & B: Single full batch (batch_size == N_train) of identical samples with lr = 0.0
        // eliminates BatchNorm mini-batch + shuffle confounding so Epoch 1 vs Epoch 2 loss
        // divergence isolates per-epoch aug_rng advancement (kills frozen aug_seed mutant).
        let shared_mel = make_patterned_mel(3);
        let homogeneous_train: Vec<TapSample> = (1..=6)
            .map(|id| make_test_sample(id, RipenessLabel::Ripe, shared_mel.clone(), [0.5; 4]))
            .collect();
        let homo_norm = crate::training::compute_channel_norm_stats(&homogeneous_train);
        let homo_splits = DataSplits {
            train: &homogeneous_train,
            val: &val_samples,
            test: &test_samples,
        };

        let base_model = seeded_test_model(112, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);

        let mut config_full_batch = Config::default();
        config_full_batch.model.use_pretrained = false;
        config_full_batch.training.epochs = 2;
        config_full_batch.training.batch_size = homogeneous_train.len();
        config_full_batch.training.learning_rate = 0.0;
        config_full_batch.training.weight_decay = 0.0;
        config_full_batch.dataset.split_seed = 42;

        // Control: enable_augmentation = false yields identical Epoch 1 and Epoch 2 train_loss
        let mut config_off_ctrl = config_full_batch.clone();
        config_off_ctrl.training.enable_augmentation = false;
        let outcome_off_ctrl = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &homo_splits,
                norm_stats: &homo_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_off_ctrl,
                checkpoint_dir: &checkpoint_dir.join("off_ctrl"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_off_ctrl.model.use_pretrained,
            },
        )
        .expect("Unaugmented single-batch control run should succeed");
        assert_relative_eq!(
            outcome_off_ctrl.epoch_history[0].train_loss,
            outcome_off_ctrl.epoch_history[1].train_loss,
            epsilon = 1e-5
        );

        // Augmented: two seeded runs reproduce identically, while Epoch 1 != Epoch 2
        let mut config_aug = config_full_batch;
        config_aug.training.enable_augmentation = true;
        let outcome_aug_1 = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &homo_splits,
                norm_stats: &homo_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_aug,
                checkpoint_dir: &checkpoint_dir.join("aug_run1"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_aug.model.use_pretrained,
            },
        )
        .expect("First seeded augmented run should succeed");
        let outcome_aug_2 = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &homo_splits,
                norm_stats: &homo_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_aug,
                checkpoint_dir: &checkpoint_dir.join("aug_run2"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_aug.model.use_pretrained,
            },
        )
        .expect("Second seeded augmented run should succeed");

        assert_eq!(outcome_aug_1.epoch_history.len(), 2);
        for (e1, e2) in outcome_aug_1
            .epoch_history
            .iter()
            .zip(outcome_aug_2.epoch_history.iter())
        {
            assert_relative_eq!(e1.train_loss, e2.train_loss, epsilon = 1e-5);
        }

        let epoch_loss_delta = (outcome_aug_1.epoch_history[0].train_loss
            - outcome_aug_1.epoch_history[1].train_loss)
            .abs();
        assert!(
            epoch_loss_delta > 1e-5,
            "Epoch 2 augmentation must differ from Epoch 1 on identical single-batch inputs (delta={:.6e})",
            epoch_loss_delta
        );

        // Part C: Toggling enable_augmentation preserves exact Epoch 2 batch shuffle ordering.
        // With N_train=7, batch_size=3 (chunks [3, 3, 1]) and lr=0.0, Epoch 2 skips one unique
        // sample; that exact same sample must remain skipped when enable_augmentation is toggled on.
        let distinct_train: Vec<TapSample> = (1..=7)
            .map(|id| {
                let label = match id % 3 {
                    0 => RipenessLabel::Overripe,
                    1 => RipenessLabel::Unripe,
                    _ => RipenessLabel::Ripe,
                };
                make_test_sample(id, label, make_patterned_mel(id), [(id as f32) * 0.1; 4])
            })
            .collect();
        let distinct_norm = crate::training::compute_channel_norm_stats(&distinct_train);
        let distinct_splits = DataSplits {
            train: &distinct_train,
            val: &val_samples,
            test: &test_samples,
        };

        let mut config_order = Config::default();
        config_order.model.use_pretrained = false;
        config_order.training.epochs = 2;
        config_order.training.batch_size = 3;
        config_order.training.learning_rate = 0.0;
        config_order.training.weight_decay = 0.0;
        config_order.dataset.split_seed = 42;
        config_order.training.enable_augmentation = false;

        let base_off = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &distinct_splits,
                norm_stats: &distinct_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_order,
                checkpoint_dir: &checkpoint_dir.join("order_off_base"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_order.model.use_pretrained,
            },
        )
        .expect("Baseline unaugmented order run should succeed");
        let base_off_e2 = base_off.epoch_history[1].train_loss;

        let mut skipped_e2_indices = Vec::new();
        for idx in 0..distinct_train.len() {
            let mut mutated = distinct_train.clone();
            mutated[idx].mel_data = vec![0.99; 16_384];
            mutated[idx].physics_feats = [9.0; 4];
            let splits_mut = DataSplits {
                train: &mutated,
                val: &val_samples,
                test: &test_samples,
            };
            let out = train_model_on_splits_internal(
                base_model.clone(),
                &SplitTrainingParams {
                    splits: &splits_mut,
                    norm_stats: &distinct_norm,
                    class_weights: &[1.0, 1.0, 1.0],
                    config: &config_order,
                    checkpoint_dir: &checkpoint_dir.join(format!("order_off_probe_{}", idx)),
                    device: &device,
                    platform: PlatformTarget::Android,
                    export_reports: false,
                    has_pretrained_backbone: config_order.model.use_pretrained,
                },
            )
            .expect("Order probe run should succeed");
            if (out.epoch_history[1].train_loss - base_off_e2).abs() <= 1e-6 {
                skipped_e2_indices.push(idx);
            }
        }
        assert_eq!(
            skipped_e2_indices.len(),
            1,
            "Exactly 1 sample must land in Epoch 2 trailing B==1 slot"
        );
        let skipped_e2 = skipped_e2_indices[0];
        let active_e2 = (skipped_e2 + 1) % distinct_train.len();

        let mut config_order_aug = config_order;
        config_order_aug.training.enable_augmentation = true;
        let base_on = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &distinct_splits,
                norm_stats: &distinct_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_order_aug,
                checkpoint_dir: &checkpoint_dir.join("order_on_base"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_order_aug.model.use_pretrained,
            },
        )
        .expect("Baseline augmented order run should succeed");
        let base_on_e2 = base_on.epoch_history[1].train_loss;

        let mut mutated_skipped = distinct_train.clone();
        mutated_skipped[skipped_e2].mel_data = vec![0.99; 16_384];
        mutated_skipped[skipped_e2].physics_feats = [9.0; 4];
        let out_on_skipped = train_model_on_splits_internal(
            base_model.clone(),
            &SplitTrainingParams {
                splits: &DataSplits {
                    train: &mutated_skipped,
                    val: &val_samples,
                    test: &test_samples,
                },
                norm_stats: &distinct_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_order_aug,
                checkpoint_dir: &checkpoint_dir.join("order_on_skipped"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_order_aug.model.use_pretrained,
            },
        )
        .expect("Augmented order check on skipped sample should succeed");
        assert_relative_eq!(
            out_on_skipped.epoch_history[1].train_loss,
            base_on_e2,
            epsilon = 1e-6
        );

        let mut mutated_active = distinct_train.clone();
        mutated_active[active_e2].mel_data = vec![0.99; 16_384];
        mutated_active[active_e2].physics_feats = [9.0; 4];
        let out_on_active = train_model_on_splits_internal(
            base_model,
            &SplitTrainingParams {
                splits: &DataSplits {
                    train: &mutated_active,
                    val: &val_samples,
                    test: &test_samples,
                },
                norm_stats: &distinct_norm,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_order_aug,
                checkpoint_dir: &checkpoint_dir.join("order_on_active"),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                has_pretrained_backbone: config_order_aug.model.use_pretrained,
            },
        )
        .expect("Augmented order check on active sample should succeed");
        assert!(
            (out_on_active.epoch_history[1].train_loss - base_on_e2).abs() > 1e-6,
            "Mutating an active Epoch 2 sample must change augmented Epoch 2 loss"
        );
    }

    #[test]
    fn test_train_model_on_splits_internal_immutable_norm_stats_and_unaugmented_eval() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path();

        let make_sample = |id: u32, label: RipenessLabel| {
            make_test_sample(id, label, make_patterned_mel(id), [(id as f32) * 0.1; 4])
        };

        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Ripe),
            make_sample(3, RipenessLabel::Overripe),
            make_sample(4, RipenessLabel::Unripe),
            make_sample(5, RipenessLabel::Ripe),
            make_sample(6, RipenessLabel::Overripe),
        ];
        let val_samples = vec![
            make_sample(10, RipenessLabel::Unripe),
            make_sample(11, RipenessLabel::Ripe),
            make_sample(12, RipenessLabel::Overripe),
        ];
        let test_samples = vec![
            make_sample(20, RipenessLabel::Unripe),
            make_sample(21, RipenessLabel::Ripe),
            make_sample(22, RipenessLabel::Overripe),
        ];

        let norm_stats = crate::training::compute_channel_norm_stats(&train_samples);
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        let mut config_enabled = Config::default();
        config_enabled.model.use_pretrained = false;
        config_enabled.training.epochs = 2;
        config_enabled.training.batch_size = 3;
        config_enabled.training.enable_augmentation = true;

        let enabled_dir = checkpoint_dir.join("enabled");
        std::fs::create_dir_all(&enabled_dir).unwrap();
        let model_enabled = seeded_test_model(113, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let outcome_enabled = train_model_on_splits_internal(
            model_enabled,
            &SplitTrainingParams {
                splits: &splits,
                norm_stats: &norm_stats,
                class_weights: &[1.0, 1.0, 1.0],
                config: &config_enabled,
                checkpoint_dir: &enabled_dir,
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: true,
                has_pretrained_backbone: config_enabled.model.use_pretrained,
            },
        )
        .expect("Training with augmentation enabled should succeed");

        assert_eq!(outcome_enabled.epochs_run, 2);
        assert!(outcome_enabled.artifact_size_bytes > 0);
        let metrics_raw = std::fs::read_to_string(enabled_dir.join("metrics.json")).unwrap();
        let metrics_json: serde_json::Value = serde_json::from_str(&metrics_raw).unwrap();
        assert_eq!(
            metrics_json["artifact_size_bytes"].as_u64(),
            Some(outcome_enabled.artifact_size_bytes),
            "metrics.json must record the real non-zero checkpoint size"
        );

        // Reload saved best checkpoint and compare against standalone unaugmented evaluate_model
        // using the original pre-Epoch-1 unaugmented norm_stats.
        let reloaded_model = seeded_test_model(114, PoolingMode::GlobalAvg, 32, 3, 0.0, &device)
            .load_mpk(&outcome_enabled.artifact_path, &device)
            .expect("Saved best checkpoint must reload cleanly");
        let standalone_eval = evaluate_model(
            &reloaded_model,
            &test_samples,
            &norm_stats,
            config_enabled.training.batch_size,
            &device,
        );
        assert_eq!(
            outcome_enabled.test_evaluation.tap_level.confusion,
            standalone_eval.tap_level.confusion,
            "In-loop test evaluation must match standalone unaugmented evaluate_model"
        );
        assert_eq!(
            outcome_enabled.test_evaluation.recording_level.confusion,
            standalone_eval.recording_level.confusion,
            "In-loop recording evaluation must match standalone unaugmented evaluate_model"
        );
        assert_relative_eq!(
            outcome_enabled.test_evaluation.tap_level.macro_f1,
            standalone_eval.tap_level.macro_f1,
            epsilon = 1e-6
        );
        assert_relative_eq!(
            outcome_enabled.test_evaluation.recording_level.macro_f1,
            standalone_eval.recording_level.macro_f1,
            epsilon = 1e-6
        );
    }

    #[test]
    fn test_stage2_min_epochs_guards_early_stopping_relative_to_stage1_completion() {
        let device = Device::flex().autodiff();
        let dir = tempdir().unwrap();

        let make_sample = |fruit_id: u32, label: RipenessLabel| TapSample {
            mel_data: vec![0.35; 128 * 128],
            physics_feats: [0.4, 0.5, 0.6, 0.7],
            label,
            fruit_id,
            sample_num: fruit_id,
            tap_index: 0,
        };
        let train_samples = vec![
            make_sample(1, RipenessLabel::Unripe),
            make_sample(2, RipenessLabel::Ripe),
            make_sample(3, RipenessLabel::Overripe),
            make_sample(4, RipenessLabel::Unripe),
        ];
        let val_samples = vec![
            make_sample(11, RipenessLabel::Unripe),
            make_sample(12, RipenessLabel::Ripe),
        ];
        let test_samples = val_samples.clone();
        let splits = DataSplits {
            train: &train_samples,
            val: &val_samples,
            test: &test_samples,
        };

        // Zero learning rates guarantee Val F1 stays flat after Epoch 1 so patience=1
        // requests EarlyStoppingAction::Stop on Epoch 2 (Stage 1) and Epoch 4 (Stage 2).
        // With stage1_epochs=2 and stage2_min_epochs=2, stopping must not happen before
        // Epoch 4 (effective_stage1_epochs + stage2_min_epochs), and must stop at Epoch 4.
        let mut config = Config::default();
        config.model.use_pretrained = false;
        config.training.epochs = 6;
        config.training.batch_size = 2;
        config.training.learning_rate = 0.0;
        config.training.stage1_learning_rate = 0.0;
        config.training.stage1_epochs = 2;
        config.training.stage2_min_epochs = 2;
        config.training.early_stopping_patience = 1;
        config.training.enable_augmentation = false;

        let model = seeded_test_model(401, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let outcome = train_model_on_splits_internal(
            model,
            &SplitTrainingParams {
                splits: &splits,
                norm_stats: &ChannelNormStats::identity(),
                class_weights: &[1.0, 1.0, 1.0],
                config: &config,
                checkpoint_dir: dir.path(),
                device: &device,
                platform: PlatformTarget::Android,
                export_reports: false,
                // warm-start backbone active despite config.model.use_pretrained == false
                has_pretrained_backbone: true,
            },
        )
        .expect("Training with warm-start two-stage guard must succeed");

        assert_eq!(
            outcome.epochs_run, 4,
            "Early stopping must not fire during Stage 1 or before stage1_epochs + stage2_min_epochs"
        );
    }

    #[test]
    fn test_train_model_on_splits_rejects_empty_train_split() {
        let device = Device::flex().autodiff();
        let dir = tempdir().unwrap();

        let sample = TapSample {
            mel_data: vec![0.25; 128 * 128],
            physics_feats: [0.3, 0.4, 0.5, 0.6],
            label: RipenessLabel::Ripe,
            fruit_id: 1,
            sample_num: 1,
            tap_index: 0,
        };
        let mut config = Config::default();
        config.model.use_pretrained = false;
        config.training.epochs = 1;
        config.training.batch_size = 2;

        let empty_train = DataSplits {
            train: &[],
            val: std::slice::from_ref(&sample),
            test: std::slice::from_ref(&sample),
        };
        let model1 = seeded_test_model(402, PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let err1 = train_model_on_splits_internal(
            model1,
            &SplitTrainingParams {
                splits: &empty_train,
                norm_stats: &ChannelNormStats::identity(),
                class_weights: &[1.0, 1.0, 1.0],
                config: &config,
                checkpoint_dir: dir.path(),
                device: &device,
                platform: PlatformTarget::Iphone,
                export_reports: false,
                has_pretrained_backbone: config.model.use_pretrained,
            },
        )
        .expect_err("Empty train split must fail fast");
        assert!(err1.to_string().contains("non-empty train split"));
    }
}
