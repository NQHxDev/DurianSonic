//! Layer 0: Optimizers, learning rate schedules, early stopping, and Stage 2 helpers.
//!
//! This module provides training control structures including gradient descent optimizers,
//! learning rate scheduling strategies, early stopping logic based on validation metrics,
//! and Two-Stage Fine-Tuning helpers for differential learning rates.

/// Gradient descent optimizer (placeholder)
pub struct GradientDescent {
    learning_rate: f64,
}

impl GradientDescent {
    pub fn new(learning_rate: f64) -> Self {
        Self { learning_rate }
    }

    /// Update weights based on gradients (placeholder implementation)
    pub fn update(&mut self, weights: &[f64], gradients: &[f64]) -> Vec<f64> {
        weights
            .iter()
            .zip(gradients.iter())
            .map(|(w, g)| w - self.learning_rate * g)
            .collect()
    }
}

/// Learning rate schedule strategies
#[derive(Debug, Clone)]
pub enum LearningRateSchedule {
    /// Constant learning rate
    Constant { rate: f64 },

    /// Exponential decay: rate = initial_rate * decay_rate^(epoch / decay_steps)
    ExponentialDecay {
        initial_rate: f64,
        decay_rate: f64,
        decay_steps: usize,
    },

    /// Step decay: rate = initial_rate * drop_rate^floor(epoch / epochs_drop)
    StepDecay {
        initial_rate: f64,
        drop_rate: f64,
        epochs_drop: usize,
    },
}

impl LearningRateSchedule {
    /// Get learning rate for a given epoch (placeholder implementation)
    pub fn get_rate(&self, epoch: usize) -> f64 {
        match self {
            Self::Constant { rate } => *rate,
            Self::ExponentialDecay {
                initial_rate,
                decay_rate,
                decay_steps,
            } => {
                let power = epoch as f64 / *decay_steps as f64;
                initial_rate * decay_rate.powf(power)
            }
            Self::StepDecay {
                initial_rate,
                drop_rate,
                epochs_drop,
            } => {
                let drops = (epoch / epochs_drop) as u32;
                initial_rate * drop_rate.powi(drops as i32)
            }
        }
    }
}

/// Early stopping action returned by EarlyStopping::step
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyStoppingAction {
    /// Validation metric improved, checkpoint saved
    Improved,
    /// No improvement but patience remaining
    Continue,
    /// Patience exhausted, stop training
    Stop,
}

/// Early stopping controller based on validation recording-level Macro F1.
///
/// Tracks best validation metric and triggers stop when patience is exhausted.
#[derive(Debug, Clone)]
pub struct EarlyStopping {
    pub patience: usize,
    pub best_macro_f1: f32,
    pub best_epoch: usize,
    pub patience_counter: usize,
}

impl EarlyStopping {
    /// Creates new early stopping with given patience.
    ///
    /// Initializes best_macro_f1 to -1.0 so Epoch 1 always saves a checkpoint.
    pub fn new(patience: usize) -> Self {
        Self {
            patience,
            best_macro_f1: -1.0,
            best_epoch: 0,
            patience_counter: 0,
        }
    }

    /// Updates state with new validation metric.
    ///
    /// Returns Improved if metric improved (resets patience counter),
    /// Continue if no improvement but patience remains,
    /// Stop if patience exhausted.
    pub fn step(&mut self, epoch: usize, val_recording_macro_f1: f32) -> EarlyStoppingAction {
        if val_recording_macro_f1 > self.best_macro_f1 {
            self.best_macro_f1 = val_recording_macro_f1;
            self.best_epoch = epoch;
            self.patience_counter = 0;
            EarlyStoppingAction::Improved
        } else {
            self.patience_counter += 1;
            if self.patience_counter >= self.patience {
                EarlyStoppingAction::Stop
            } else {
                EarlyStoppingAction::Continue
            }
        }
    }
}

/// Extract separate backbone and head gradients from a backward pass for differential LR.
///
/// During Stage 2 of Two-Stage Fine-Tuning, we apply different learning rates via
/// two independent `AdamW` optimizers:
/// - Backbone: `head_lr * backbone_lr_multiplier` (default `0.1x`)
/// - Head: `head_lr` (full rate)
///
/// Uses Burn 0.22.1's `GradientsParams::from_module(&mut grads, &submodule)` to
/// partition gradients cleanly by submodule without cloning gradient tensors.
pub(super) fn split_gradients_by_backbone(
    mut grads: burn::tensor::Gradients,
    model: &crate::model::DurianMobileNetV4,
) -> (burn::optim::GradientsParams, burn::optim::GradientsParams) {
    let backbone_grads = burn::optim::GradientsParams::from_module(&mut grads, &model.backbone);
    let head_grads = burn::optim::GradientsParams::from_module(&mut grads, &model.head);
    (backbone_grads, head_grads)
}

/// Compute `(head_lr, backbone_lr)` for a 1-indexed `epoch` under Two-Stage Fine-Tuning.
///
/// - Stage 1 (`1..=effective_stage1_epochs`): head trains at `stage1_learning_rate`, backbone is frozen (`0.0`).
/// - Stage 2 (`(effective_stage1_epochs + 1)..=total_epochs`): 3-epoch linear warmup (`0.50x -> 0.75x -> 1.00x`
///   when Stage 2 spans >= 6 epochs) to prevent unfreeze shock on fresh backbone AdamW moments and BatchNorm
///   statistics, followed by cosine annealing decay from `learning_rate` down to `0.05 * learning_rate`,
///   with `backbone_lr = head_lr * effective_backbone_lr_multiplier`.
/// - Single-stage (`effective_stage1_epochs == 0`, e.g. `RandomInit`): 3-epoch linear warmup
///   followed by cosine annealing, with `backbone_lr = head_lr * effective_backbone_lr_multiplier`.
pub(super) fn compute_stage_learning_rates(
    epoch: usize,
    total_epochs: usize,
    effective_stage1_epochs: usize,
    stage1_learning_rate: f64,
    learning_rate: f64,
    effective_backbone_lr_multiplier: f64,
) -> (f64, f64) {
    if effective_stage1_epochs > 0 && epoch <= effective_stage1_epochs {
        return (stage1_learning_rate, 0.0);
    }

    let head_lr = if effective_stage1_epochs > 0 {
        let stage2_total = total_epochs.saturating_sub(effective_stage1_epochs).max(1);
        let stage2_epoch = epoch.saturating_sub(effective_stage1_epochs).max(1);
        let stage2_warmup = if stage2_total >= 6 { 3usize } else { 0usize };

        if stage2_total <= 1 {
            learning_rate
        } else if stage2_warmup > 0 && stage2_epoch <= stage2_warmup {
            let alpha = stage2_epoch as f64 / stage2_warmup as f64;
            learning_rate * (0.25 + 0.75 * alpha)
        } else {
            let decay_start = stage2_warmup.max(1);
            let decay_span = stage2_total.saturating_sub(decay_start).max(1);
            let progress = stage2_epoch.saturating_sub(decay_start) as f64 / decay_span as f64;
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            learning_rate * (0.05 + 0.95 * cosine)
        }
    } else {
        let warmup_epochs = 3usize.min(total_epochs);
        if epoch <= warmup_epochs && warmup_epochs > 1 {
            let alpha = epoch as f64 / warmup_epochs as f64;
            learning_rate * (0.3 + 0.7 * alpha)
        } else if total_epochs > warmup_epochs {
            let progress = (epoch - warmup_epochs) as f64 / (total_epochs - warmup_epochs) as f64;
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            learning_rate * (0.05 + 0.95 * cosine)
        } else {
            learning_rate
        }
    };

    let backbone_lr = head_lr * effective_backbone_lr_multiplier;
    (head_lr, backbone_lr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_descent_basic() {
        let mut optimizer = GradientDescent::new(0.1);
        let weights = vec![1.0, 2.0, 3.0];
        let gradients = vec![0.5, 0.5, 0.5];

        let updated = optimizer.update(&weights, &gradients);

        assert_eq!(updated, vec![0.95, 1.95, 2.95]);
    }

    #[test]
    fn test_constant_schedule() {
        let schedule = LearningRateSchedule::Constant { rate: 0.01 };

        assert_eq!(schedule.get_rate(0), 0.01);
        assert_eq!(schedule.get_rate(100), 0.01);
    }

    #[test]
    fn test_exponential_decay() {
        let schedule = LearningRateSchedule::ExponentialDecay {
            initial_rate: 0.1,
            decay_rate: 0.95,
            decay_steps: 100,
        };

        let rate_0 = schedule.get_rate(0);
        let rate_100 = schedule.get_rate(100);

        assert!(rate_0 > rate_100);
        assert!((rate_0 - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_step_decay() {
        let schedule = LearningRateSchedule::StepDecay {
            initial_rate: 0.1,
            drop_rate: 0.5,
            epochs_drop: 10,
        };

        assert_eq!(schedule.get_rate(0), 0.1);
        assert_eq!(schedule.get_rate(9), 0.1);
        assert_eq!(schedule.get_rate(10), 0.05);
        assert_eq!(schedule.get_rate(20), 0.025);
    }

    #[test]
    fn test_two_stage_config_fields_exist() {
        let config = crate::config::Config::default();

        assert_eq!(config.training.stage1_epochs, 5);
        assert!((config.training.stage1_learning_rate - 0.001).abs() < 1e-12);
        assert!((config.training.backbone_lr_multiplier - 0.1).abs() < 1e-12);
        assert_eq!(config.training.stage2_min_epochs, 5);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_compute_stage_learning_rates_schedule() {
        // Stage 1: head trains at stage1_lr while backbone LR is frozen at 0.0
        for epoch in 1..=5 {
            let (head_lr, backbone_lr) =
                compute_stage_learning_rates(epoch, 25, 5, 1e-3, 5e-4, 0.1);
            assert!((head_lr - 1e-3).abs() < 1e-12);
            assert_eq!(backbone_lr, 0.0);
        }

        // Stage 2 warmup (stage2_total = 20 >= 6 -> 3-epoch linear warmup from 0.5x to 1.0x)
        let (h6, b6) = compute_stage_learning_rates(6, 25, 5, 1e-3, 5e-4, 0.1);
        let (h7, b7) = compute_stage_learning_rates(7, 25, 5, 1e-3, 5e-4, 0.1);
        let (h8, b8) = compute_stage_learning_rates(8, 25, 5, 1e-3, 5e-4, 0.1);
        assert!((h6 - 5e-4 * 0.5).abs() < 1e-12);
        assert!((h7 - 5e-4 * 0.75).abs() < 1e-12);
        assert!((h8 - 5e-4).abs() < 1e-12);
        assert!((b6 - h6 * 0.1).abs() < 1e-12);
        assert!((b7 - h7 * 0.1).abs() < 1e-12);
        assert!((b8 - h8 * 0.1).abs() < 1e-12);

        // Stage 2 cosine decay approaches 0.05 * learning_rate at final epoch
        let (h_mid, b_mid) = compute_stage_learning_rates(16, 25, 5, 1e-3, 5e-4, 0.1);
        let (h_end, b_end) = compute_stage_learning_rates(25, 25, 5, 1e-3, 5e-4, 0.1);
        assert!(h_mid < h8 && h_mid > h_end);
        assert!((h_end - 5e-4 * 0.05).abs() < 1e-12);
        assert!((b_mid - h_mid * 0.1).abs() < 1e-12);
        assert!((b_end - h_end * 0.1).abs() < 1e-12);

        // Single-stage RandomInit bypass (effective_stage1_epochs == 0, multiplier == 1.0)
        let (rh1, rb1) = compute_stage_learning_rates(1, 10, 0, 1e-3, 1e-3, 1.0);
        let (rh3, rb3) = compute_stage_learning_rates(3, 10, 0, 1e-3, 1e-3, 1.0);
        let (rh10, rb10) = compute_stage_learning_rates(10, 10, 0, 1e-3, 1e-3, 1.0);
        assert!(rh1 < rh3);
        assert!((rh3 - 1e-3).abs() < 1e-12);
        assert!((rh10 - 1e-3 * 0.05).abs() < 1e-12);
        assert!((rb1 - rh1).abs() < 1e-12);
        assert!((rb3 - rh3).abs() < 1e-12);
        assert!((rb10 - rh10).abs() < 1e-12);
    }
}
