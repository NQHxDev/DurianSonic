use super::batch::collate_tap_batch_3ch;
use super::evaluation::{evaluate_model, evaluate_model_with_details};
use super::loss::weighted_cross_entropy_loss;
use super::optim::{
    compute_stage_learning_rates, split_gradients_by_backbone, EarlyStopping, EarlyStoppingAction,
};
use super::reports::export_training_reports;
use super::types::{
    DataSplits, DualLevelEvaluation, EpochHistoryEntry, TapSample, TrainingOutcome,
};
use crate::augment::{
    apply_noise_floor_augment_with_rng, apply_spec_augment_with_rng, apply_spectral_tilt_with_rng,
};
use crate::dataset::PlatformTarget;
use crate::dsp::ChannelNormStats;
use crate::model::DurianMobileNetV4;
use anyhow::{Context, Result};
use burn::tensor::Device;
use std::path::{Path, PathBuf};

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
        splits,
        norm_stats,
        class_weights,
        config,
        checkpoint_dir,
        device,
        inferred_platform,
        true,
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

/// Internal training loop with explicit platform control and optional report export.
///
/// Used by `run_platform_training` for accurate platform identity regardless of output path.
#[allow(clippy::too_many_arguments)]
pub(super) fn train_model_on_splits_internal(
    mut model: DurianMobileNetV4,
    splits: &DataSplits,
    norm_stats: &ChannelNormStats,
    class_weights: &[f32; 3],
    config: &crate::config::Config,
    checkpoint_dir: &Path,
    device: &Device,
    platform: PlatformTarget,
    export_reports: bool,
) -> Result<TrainingOutcome> {
    use burn::optim::{AdamWConfig, GradientsParams};
    use ndarray::Array2;
    use rand::seq::SliceRandom;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let epochs = config.training.epochs;
    let batch_size = config.training.batch_size;
    let patience = config.training.early_stopping_patience;
    let label_smoothing = config.training.label_smoothing;
    let learning_rate = config.training.learning_rate;
    let stage1_learning_rate = config.training.stage1_learning_rate;
    let weight_decay = config.training.weight_decay;
    let stage2_min_epochs = config.training.stage2_min_epochs;

    // Two-Stage Fine-Tuning is active when pretrained weights are used; RandomInit
    // trains backbone and head jointly from Epoch 1 with multiplier 1.0.
    let effective_stage1_epochs = if config.model.use_pretrained {
        config.training.stage1_epochs.min(epochs)
    } else {
        0
    };
    let effective_backbone_lr_multiplier = if config.model.use_pretrained {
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
    let mut best_checkpoint_path: Option<PathBuf> = None;
    let mut best_val_eval: Option<DualLevelEvaluation> = None;
    let mut epoch_history: Vec<EpochHistoryEntry> = Vec::with_capacity(epochs);
    let mut epochs_run = 0;
    let total_batches = splits.train.len().div_ceil(batch_size.max(1));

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
        "      Effective loss weights (post-oversampling): [{:.3}, {:.3}, {:.3}]\n",
        effective_loss_weights[0], effective_loss_weights[1], effective_loss_weights[2]
    );
    let _ = std::io::stdout().flush();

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

        // Deterministic epoch shuffling with seeded RNG
        let seed = config.dataset.split_seed + (epoch as u64) * 1009;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut train_indices: Vec<usize> = (0..splits.train.len()).collect();
        train_indices.shuffle(&mut rng);

        // Training phase - iterate over shuffled batches
        let mut epoch_train_loss = 0.0f32;
        let mut num_batches = 0;
        let apply_on_the_fly_aug = false;

        for (batch_idx, batch_indices) in train_indices.chunks(batch_size).enumerate() {
            // Skip trailing B==1 batches during training to avoid BatchNorm variance singularity
            if batch_indices.len() == 1 && splits.train.len() > 1 {
                tracing::debug!("Skipping B==1 trailing batch at index {}", batch_idx);
                continue;
            }

            let batch_samples: Vec<TapSample> = batch_indices
                .iter()
                .map(|&idx| {
                    let mut sample = splits.train[idx].clone();
                    // Apply class-independent, symmetric, deterministic on-the-fly device-robust
                    // augmentations across ALL 3 classes equally (no pitch shift or time stretch):
                    // 1) Spectral tilt (±3.0 dB, 50%): simulates microphone frequency-response/EQ shift
                    // 2) Noise-floor / soft noise-gate (40%): simulates gated mics & noisy orchards
                    // 3) SpecAugment (30%): prevents memorizing localized time-frequency artifacts
                    if apply_on_the_fly_aug {
                        let do_tilt = rng.random_range(0..100) < 50;
                        let do_floor = rng.random_range(0..100) < 40;
                        let do_spec = rng.random_range(0..100) < 30;
                        if do_tilt || do_floor || do_spec {
                            let mel_vec = std::mem::take(&mut sample.mel_data);
                            if let Ok(mut spec_2d) = Array2::from_shape_vec((128, 128), mel_vec) {
                                if do_tilt {
                                    apply_spectral_tilt_with_rng(
                                        &mut spec_2d,
                                        3.0,
                                        config.dsp.top_db,
                                        &mut rng,
                                    );
                                }
                                if do_floor {
                                    apply_noise_floor_augment_with_rng(
                                        &mut spec_2d,
                                        config.dsp.top_db,
                                        &mut rng,
                                    );
                                }
                                if do_spec {
                                    apply_spec_augment_with_rng(&mut spec_2d, 8, 10, 0.0, &mut rng);
                                }
                                sample.mel_data = spec_2d.into_raw_vec_and_offset().0;
                            }
                        }
                    }
                    sample
                })
                .collect();

            // Create batch tensors with 3-channel spectrograms
            let batch = collate_tap_batch_3ch(&batch_samples, norm_stats, device);
            let targets: Vec<usize> = batch_samples.iter().map(|s| s.label as usize).collect();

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

        // Validation phase - evaluate on val set in inference mode (frozen BatchNorm & Dropout)
        let val_eval = evaluate_model(&model, splits.val, norm_stats, batch_size, device);

        println!();

        tracing::info!(
            "Epoch {} - Val Tap Macro F1: {:.4}, Val Recording Macro F1: {:.4}",
            epoch,
            val_eval.tap_level.macro_f1,
            val_eval.recording_level.macro_f1
        );

        // Early stopping check with tap-level Macro F1 tie-breaker
        let previous_best_f1 = early_stopping.best_macro_f1;
        let rec_f1 = val_eval.recording_level.macro_f1;
        let tap_f1 = val_eval.tap_level.macro_f1;
        let action = evaluate_best_epoch_improvement(
            &mut early_stopping,
            epoch,
            rec_f1,
            tap_f1,
            best_val_tap_f1,
        );
        let epoch_secs = epoch_start.elapsed().as_secs_f32();
        let is_best = action == EarlyStoppingAction::Improved;

        epoch_history.push(EpochHistoryEntry {
            epoch,
            learning_rate: head_lr,
            train_loss: avg_train_loss,
            val_tap_macro_f1: val_eval.tap_level.macro_f1,
            val_tap_balanced_accuracy: val_eval.tap_level.balanced_accuracy,
            val_tap_overall_accuracy: val_eval.tap_level.overall_accuracy,
            val_recording_macro_f1: val_eval.recording_level.macro_f1,
            val_recording_balanced_accuracy: val_eval.recording_level.balanced_accuracy,
            val_recording_overall_accuracy: val_eval.recording_level.overall_accuracy,
            is_best,
        });

        match action {
            EarlyStoppingAction::Improved => {
                best_val_tap_f1 = tap_f1;
                best_val_eval = Some(val_eval.clone());
                tracing::info!(
                    "Epoch {} - New best Val Recording Macro F1: {:.4} (Tap F1: {:.4}, previous Rec F1: {:.4})",
                    epoch,
                    val_eval.recording_level.macro_f1,
                    val_eval.tap_level.macro_f1,
                    previous_best_f1
                );

                // Save checkpoint using Burn 0.22.1 store API.
                // Note: splits.test remains strictly held-out during training and is evaluated
                // exactly once after training completes and the best checkpoint is restored.
                let checkpoint_name = format!("model_epoch_{}.mpk", epoch);
                let checkpoint_path = checkpoint_dir.join(&checkpoint_name);
                model
                    .save_mpk(&checkpoint_path)
                    .with_context(|| format!("Failed to save checkpoint at epoch {}", epoch))?;

                // Single-best-checkpoint retention: remove prior run-owned best checkpoint
                prune_superseded_checkpoint(best_checkpoint_path.as_deref(), &checkpoint_path)?;

                best_checkpoint_path = Some(checkpoint_path.clone());
                tracing::info!("Checkpoint saved: {}", checkpoint_path.display());

                // User-facing progress line
                println!(
                    "\r      Epoch {:02}/{:02} [{:5.1}s] | Train Loss: {:.4} | Val Tap F1: {:.4} | Val Rec F1: {:.4} (Acc: {:5.1}%) | * BEST (saved)",
                    epoch,
                    epochs,
                    epoch_secs,
                    avg_train_loss,
                    val_eval.tap_level.macro_f1,
                    val_eval.recording_level.macro_f1,
                    val_eval.recording_level.overall_accuracy * 100.0
                );
            }
            EarlyStoppingAction::Continue => {
                tracing::info!(
                    "Epoch {} - No improvement (patience: {}/{})",
                    epoch,
                    early_stopping.patience_counter,
                    patience
                );
                // User-facing progress line
                println!(
                    "\r      Epoch {:02}/{:02} [{:5.1}s] | Train Loss: {:.4} | Val Tap F1: {:.4} | Val Rec F1: {:.4} (Acc: {:5.1}%) | Patience: {}/{}",
                    epoch,
                    epochs,
                    epoch_secs,
                    avg_train_loss,
                    val_eval.tap_level.macro_f1,
                    val_eval.recording_level.macro_f1,
                    val_eval.recording_level.overall_accuracy * 100.0,
                    early_stopping.patience_counter,
                    patience
                );
            }
            EarlyStoppingAction::Stop => {
                // Block early stopping during Stage 1 (backbone frozen)
                if is_stage1 {
                    tracing::info!(
                        "Early stopping blocked in Stage 1 (epoch {}). Continuing training...",
                        epoch
                    );
                    println!(
                        "\r      Epoch {:02}/{:02} [{:5.1}s] | Train Loss: {:.4} | Val Tap F1: {:.4} | Val Rec F1: {:.4} (Acc: {:5.1}%) | Patience: {}/{} [Stage 1 - no halt]",
                        epoch,
                        epochs,
                        epoch_secs,
                        avg_train_loss,
                        val_eval.tap_level.macro_f1,
                        val_eval.recording_level.macro_f1,
                        val_eval.recording_level.overall_accuracy * 100.0,
                        early_stopping.patience_counter,
                        patience
                    );
                    continue;
                }

                // Block early stopping before stage2_min_epochs in Stage 2
                let epochs_since_stage2_start = epoch.saturating_sub(effective_stage1_epochs);
                if effective_stage1_epochs > 0 && epochs_since_stage2_start < stage2_min_epochs {
                    tracing::info!(
                        "Early stopping blocked in Stage 2 (epoch {}, only {} epochs since stage start, min required: {})",
                        epoch, epochs_since_stage2_start, stage2_min_epochs
                    );
                    println!(
                        "\r      Epoch {:02}/{:02} [{:5.1}s] | Train Loss: {:.4} | Val Tap F1: {:.4} | Val Rec F1: {:.4} (Acc: {:5.1}%) | Patience: {}/{} [Stage 2 min epochs: {}/{}]",
                        epoch,
                        epochs,
                        epoch_secs,
                        avg_train_loss,
                        val_eval.tap_level.macro_f1,
                        val_eval.recording_level.macro_f1,
                        val_eval.recording_level.overall_accuracy * 100.0,
                        early_stopping.patience_counter,
                        patience,
                        epochs_since_stage2_start,
                        stage2_min_epochs
                    );
                    continue;
                }

                tracing::info!(
                    "Early stopping triggered at epoch {} (patience exhausted)",
                    epoch
                );
                // User-facing progress line
                println!(
                    "\r      Epoch {:02}/{:02} [{:5.1}s] | Train Loss: {:.4} | Val Tap F1: {:.4} | Val Rec F1: {:.4} (Acc: {:5.1}%) | STOP (patience {}/{})",
                    epoch,
                    epochs,
                    epoch_secs,
                    avg_train_loss,
                    val_eval.tap_level.macro_f1,
                    val_eval.recording_level.macro_f1,
                    val_eval.recording_level.overall_accuracy * 100.0,
                    early_stopping.patience_counter,
                    patience
                );
                break;
            }
        }
    }

    // Restore best checkpoint using Burn 0.22.1 store API
    let best_path = best_checkpoint_path
        .ok_or_else(|| anyhow::anyhow!("No checkpoint was saved during training"))?;
    tracing::info!(
        "Restoring best checkpoint (epoch {}, Val Rec F1: {:.4}) and evaluating on Test set...",
        early_stopping.best_epoch,
        early_stopping.best_macro_f1
    );
    println!(
        "\n      Restoring best checkpoint (epoch {}, Val Rec F1: {:.4}) and evaluating on Test set...",
        early_stopping.best_epoch, early_stopping.best_macro_f1
    );
    let _ = std::io::stdout().flush();
    tracing::info!("Restoring best checkpoint: {}", best_path.display());
    model = model
        .load_mpk(&best_path, device)
        .with_context(|| "Failed to restore best checkpoint")?;

    // Final evaluation on held-out test set using the restored best checkpoint
    tracing::info!("Evaluating restored best checkpoint on held-out test set...");
    let (test_eval, test_predictions) =
        evaluate_model_with_details(&model, splits.test, norm_stats, batch_size, device);
    let val_evaluation = best_val_eval
        .unwrap_or_else(|| evaluate_model(&model, splits.val, norm_stats, batch_size, device));

    tracing::info!(
        "Test Results - Tap Macro F1: {:.4}, Recording Macro F1: {:.4}",
        test_eval.tap_level.macro_f1,
        test_eval.recording_level.macro_f1
    );

    // Get artifact size from saved checkpoint
    let artifact_size_bytes = std::fs::metadata(&best_path)
        .with_context(|| format!("Failed to get file size for {}", best_path.display()))?
        .len();

    let mut outcome = TrainingOutcome {
        platform,
        class_weights: *class_weights,
        best_epoch: early_stopping.best_epoch,
        epochs_run,
        best_val_recording_macro_f1: early_stopping.best_macro_f1,
        artifact_path: best_path,
        artifact_size_bytes,
        val_evaluation,
        test_evaluation: test_eval,
        epoch_history,
        test_predictions,
        report_files: Vec::new(),
        // Default values - will be overridden by run_platform_training
        init_mode: "unknown".to_string(),
        pretrained_source: None,
        split_seed: 42,
        train_fruit_ids: Vec::new(),
        val_fruit_ids: Vec::new(),
        test_fruit_ids: Vec::new(),
        excluded_fruit_ids: Vec::new(),
    };

    if export_reports {
        let files = export_training_reports(
            &outcome,
            config,
            (splits.train.len(), splits.val.len(), splits.test.len()),
            checkpoint_dir,
        )?;
        outcome.report_files = files;
    }

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::dataset::RipenessLabel;
    use crate::model::DurianMobileNetV4;
    use burn::tensor::Device;
    use std::fs;
    use tempfile::tempdir;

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

        // Initialize model
        use crate::model::PoolingMode;
        let model = DurianMobileNetV4::new(
            PoolingMode::GlobalAvg,
            256, // head_proj_dim
            3,   // num_classes (Unripe, Ripe, Overripe)
            0.3, // dropout
            &device,
        );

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

        // Verify checkpoint file exists and is < 2 MB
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
        use crate::model::PoolingMode;
        use burn::optim::AdamWConfig;

        let device = Device::flex().autodiff();
        let model = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device);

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
            "Head weights must update in Stage 1"
        );

        // Stage 2: unfreeze backbone -> both backbone and head receive gradients
        let unfrozen_model = frozen_model.unfreeze_backbone();
        let batch2 = collate_tap_batch_3ch(&samples, &norm_stats, &device);
        let logits2 = unfrozen_model.forward(batch2.mel_specs, batch2.phys_feats);
        let loss2 = weighted_cross_entropy_loss(logits2, &targets, &[1.0, 1.0, 1.0], 0.05, &device);
        let grads2 = loss2.backward();
        let (bb_grads_unfrozen, head_grads_unfrozen) =
            split_gradients_by_backbone(grads2, &unfrozen_model);
        assert!(
            !bb_grads_unfrozen.is_empty(),
            "Unfrozen backbone must receive gradients in Stage 2"
        );
        assert!(
            !head_grads_unfrozen.is_empty(),
            "Head must receive gradients in Stage 2"
        );
    }

    #[test]
    fn test_stage2_differential_lr_scales_backbone_step_size() {
        use crate::model::PoolingMode;
        use burn::optim::AdamWConfig;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let init_path = temp_dir.path().join("init_diff_lr.mpk");

        let base_model = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        base_model
            .save_mpk(&init_path)
            .expect("Failed to save base checkpoint");

        let mut model_low_bb = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device)
            .load_mpk(&init_path, &device)
            .expect("Failed to load checkpoint for low-LR model");
        let mut model_full_bb = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device)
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
        use crate::model::PoolingMode;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints_two_stage");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        // 5 train samples with batch_size = 4 produces chunks [4, 1], exercising trailing B==1 skip
        let make_sample = |id: u32, label: RipenessLabel| TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data: vec![0.4 + (label as usize as f32) * 0.1; 16_384],
            physics_feats: [0.3, 0.4, 0.5, 0.6],
            label,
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

        let model = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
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
        use crate::model::PoolingMode;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let checkpoint_dir = temp_dir.path().join("checkpoints_random_init");
        fs::create_dir_all(&checkpoint_dir).expect("Failed to create checkpoint dir");

        let make_sample = |id: u32, label: RipenessLabel| TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data: vec![0.3 + (label as usize as f32) * 0.15; 16_384],
            physics_feats: [0.25, 0.5, 0.75, 0.9],
            label,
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

        let model = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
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

        let make_sample = |id: u32, label: RipenessLabel| TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data: vec![0.3 + (label as usize as f32) * 0.15; 16_384],
            physics_feats: [0.25, 0.5, 0.75, 0.9],
            label,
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

        let model =
            DurianMobileNetV4::new(crate::model::PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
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

        let make_sample = |id: u32, label: RipenessLabel| TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data: vec![0.5; 16_384],
            physics_feats: [0.5; 4],
            label,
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

        let model =
            DurianMobileNetV4::new(crate::model::PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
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
}
