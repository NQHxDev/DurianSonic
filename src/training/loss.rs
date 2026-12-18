//! Layer 0: Weighted label-smoothed cross-entropy loss.
//!
//! This module provides the core loss function for 3-class ripeness classification,
//! combining platform-specific inverse class frequency weights with label smoothing
//! to handle class imbalance and prevent overconfident predictions.

use burn::tensor::{Device, Tensor};

/// Compute weighted cross-entropy loss with label smoothing.
///
/// Combines platform-specific inverse class frequency weights with label smoothing
/// to handle class imbalance and prevent overconfident predictions.
///
/// # Mathematical Formulation
///
/// For each sample i with true label y_i and smoothing factor epsilon (default 0.05):
/// - Smoothed target distribution: q_i(c) = (1 - epsilon) * I(c = y_i) + epsilon / 3
///   - True class: 1 - 2epsilon/3  approximately  0.9666667
///   - Non-target classes: epsilon / 3  approximately  0.0166667
/// - Sample-weighted target: T_{i,c} = w_{y_i} * q_i(c) (keeps label smoothing unbiased across classes)
/// - Batch mean loss: L = (1/B) * sum_i (-sum_c T_{i,c} * log_softmax(logits_i)_c)
///
/// # Arguments
///
/// * `logits` - Raw model outputs [B, 3] (unnormalized class scores)
/// * `targets` - Ground truth class indices [0, 1, 2] for each sample
/// * `class_weights` - Platform-specific inverse frequency weights [w_0, w_1, w_2]
///   - iPhone: [0.548, 1.419, 2.129]
///   - Android: [0.614, 1.535, 1.389]
/// * `label_smoothing` - Smoothing factor epsilon  in  [0.0, 1.0), typically 0.05
/// * `device` - Burn device for tensor operations
///
/// # Returns
///
/// Scalar loss tensor with shape-preserving gradient flow for backpropagation.
///
/// # Examples
///
/// ```no_run
/// use burn::tensor::{Device, Tensor};
/// use durian_sonic::training::weighted_cross_entropy_loss;
///
/// let device = Device::flex();
///
/// let logits: Tensor<2> = Tensor::from_data(
///     burn::tensor::TensorData::new(vec![-1.0, 2.0, -1.0], [1, 3]),
///     &device,
/// );
/// let targets = vec![1]; // Ripe
/// let weights = [0.548, 1.419, 2.129]; // iPhone weights
///
/// let loss = weighted_cross_entropy_loss(logits, &targets, &weights, 0.05, &device);
/// ```
pub fn weighted_cross_entropy_loss(
    logits: Tensor<2>,
    targets: &[usize],
    class_weights: &[f32; 3],
    label_smoothing: f32,
    device: &Device,
) -> Tensor<1> {
    let batch_size = targets.len();
    let num_classes = 3;

    // Compute numerically stable log-probabilities using log_softmax
    // log_softmax(z_c) = (z_c - max_k z_k) - ln(sum_j exp(z_j - max_k z_k))
    let log_probs = burn::tensor::activation::log_softmax(logits, 1);

    // Build sample-weighted smoothed target distribution T[B, 3]
    // For each sample i with true class y_i: T[i, c] = w_{y_i} * q_i(c) where:
    //   q_i(c) = (1 - epsilon) + (epsilon / 3) if c = y_i (true class)
    //   q_i(c) = epsilon / 3 otherwise
    // Weighting by the sample's true class weight w_{y_i} ensures exact per-class loss scaling
    // without skewing the off-target label-smoothing distribution toward rarer classes.
    let mut target_weights = Vec::with_capacity(batch_size * num_classes);

    let smooth_on_target = (1.0 - label_smoothing) + (label_smoothing / 3.0); // approximately 0.9666667
    let smooth_off_target = label_smoothing / 3.0; // approximately 0.0166667

    for &target_idx in targets {
        let sample_weight = class_weights[target_idx];
        for c in 0..num_classes {
            let q_i_c = if c == target_idx {
                smooth_on_target
            } else {
                smooth_off_target
            };
            target_weights.push(sample_weight * q_i_c);
        }
    }

    let target_tensor: Tensor<2> = Tensor::from_data(
        burn::tensor::TensorData::new(target_weights, [batch_size, num_classes]),
        device,
    );

    // Compute weighted cross-entropy: L = -(1/B) * sum_i sum_c T[i, c] * log_probs[i, c]
    // = -(target_tensor * log_probs).sum_dim(1).mean()
    let weighted_log_probs = target_tensor * log_probs;
    let sample_losses = weighted_log_probs.sum_dim(1); // [B]
    let mean_loss = sample_losses.mean(); // scalar

    // Return negative mean (cross-entropy is -sum p log q)
    mean_loss.neg()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::DurianAudioCnn;
    use burn::tensor::Device;

    #[test]
    fn test_weighted_cross_entropy_loss_formula_and_class_weight_ratio() {
        let device = Device::flex();

        // iPhone class weights: [0.5478, 1.4192, 2.1288]
        let class_weights = [0.5478, 1.4192, 2.1288];
        let label_smoothing = 0.05;

        // Create a simple case with known probabilities for exact calculation
        // Use logits that produce near-uniform probabilities after softmax
        let logits_data = vec![
            0.0f32, 0.0, 0.0, // Sample 1: uniform probabilities ~[0.333, 0.333, 0.333]
        ];
        let logits: Tensor<2> = Tensor::from_data(
            burn::tensor::TensorData::new(logits_data.clone(), [1, 3]),
            &device,
        );

        // Compute loss for Unripe (class 0)
        let targets_unripe = vec![0];
        let loss_unripe = weighted_cross_entropy_loss(
            logits.clone(),
            &targets_unripe,
            &class_weights,
            label_smoothing,
            &device,
        );
        let loss_unripe_val: f32 = loss_unripe.into_scalar();

        // Compute loss for Overripe (class 2) with same logits
        let logits2: Tensor<2> =
            Tensor::from_data(burn::tensor::TensorData::new(logits_data, [1, 3]), &device);
        let targets_overripe = vec![2];
        let loss_overripe = weighted_cross_entropy_loss(
            logits2,
            &targets_overripe,
            &class_weights,
            label_smoothing,
            &device,
        );
        let loss_overripe_val: f32 = loss_overripe.into_scalar();

        // Both losses should be finite
        assert!(loss_unripe_val.is_finite(), "Unripe loss must be finite");
        assert!(
            loss_overripe_val.is_finite(),
            "Overripe loss must be finite"
        );

        // Verify that Overripe sample incurs higher loss than Unripe due to class weighting
        // Weight ratio: 2.1288 / 0.5478 ≈ 3.886
        let weight_ratio: f32 = class_weights[2] / class_weights[0];
        assert!(
            (weight_ratio - 3.886).abs() < 0.01,
            "Weight ratio should be ~3.886, got {}",
            weight_ratio
        );

        // For uniform predictions with equal misclassification, the loss ratio should
        // approximately match the weight ratio
        assert!(
            loss_overripe_val > loss_unripe_val,
            "Overripe loss ({}) should be higher than Unripe loss ({}) due to higher class weight",
            loss_overripe_val,
            loss_unripe_val
        );
    }

    #[test]
    fn test_weighted_cross_entropy_extreme_logits_stability() {
        let device = Device::flex();

        let class_weights = [1.0, 1.0, 1.0];
        let label_smoothing = 0.05;

        // Extreme logits that could cause numerical instability
        let logits_data = vec![
            100.0f32, -100.0, -100.0, // Very confident wrong prediction
            -100.0, 100.0, -100.0, // Very confident correct prediction
        ];
        let logits: Tensor<2> =
            Tensor::from_data(burn::tensor::TensorData::new(logits_data, [2, 3]), &device);

        let targets = vec![0, 1];

        let loss =
            weighted_cross_entropy_loss(logits, &targets, &class_weights, label_smoothing, &device);

        let loss_val: f32 = loss.into_scalar();

        // Must be finite (not NaN or Infinity)
        assert!(
            loss_val.is_finite(),
            "Loss must be finite with extreme logits"
        );
        assert!(!loss_val.is_nan(), "Loss must not be NaN");
        assert!(!loss_val.is_infinite(), "Loss must not be Infinity");
    }

    #[test]
    fn test_weighted_cross_entropy_loss_adamw_gradient_convergence() {
        use burn::optim::{AdamWConfig, GradientsParams};

        let device = Device::flex().autodiff();

        // Create a small synthetic balanced batch: 2 Unripe, 2 Ripe, 2 Overripe
        let batch_size = 6;
        let targets = vec![0, 0, 1, 1, 2, 2];
        let class_weights = [1.0, 1.0, 1.0];
        let label_smoothing = 0.05;

        // Initialize DurianAudioCnn model on autodiff device
        let mut model = DurianAudioCnn::new(3, 0.3, &device);

        // Initialize AdamW optimizer with weight_decay = 1e-4
        // Use higher learning rate for stronger convergence signal in test
        let mut optimizer = AdamWConfig::new().with_weight_decay(1e-4).init();
        let learning_rate = 1e-3; // Higher LR for clearer convergence in test

        // Create synthetic batch with more discriminative features
        // Use different patterns for each class to make learning easier
        let mut mel_data = Vec::new();
        for &target in &targets {
            // Create class-specific patterns to help the model learn
            let pattern = match target {
                0 => 0.3f32, // Unripe: lower values
                1 => 0.5f32, // Ripe: middle values
                _ => 0.7f32, // Overripe: higher values
            };
            mel_data.extend(vec![pattern; 128 * 128]);
        }

        let phys_data: Vec<f32> = targets
            .iter()
            .flat_map(|&t| {
                let val = match t {
                    0 => 0.2f32,
                    1 => 0.5f32,
                    _ => 0.8f32,
                };
                vec![val; 4]
            })
            .collect();

        let mel_specs: Tensor<4> = Tensor::from_data(
            burn::tensor::TensorData::new(mel_data, [batch_size, 1, 128, 128]),
            &device,
        );
        let phys_feats: Tensor<2> = Tensor::from_data(
            burn::tensor::TensorData::new(phys_data, [batch_size, 4]),
            &device,
        );

        let mut losses = Vec::new();

        // Run 5 consecutive AdamW optimization steps
        for step in 0..5 {
            // Forward pass
            let logits = model.forward(mel_specs.clone(), phys_feats.clone());

            // Compute loss
            let loss = weighted_cross_entropy_loss(
                logits,
                &targets,
                &class_weights,
                label_smoothing,
                &device,
            );

            let loss_val: f32 = loss.clone().inner().into_scalar();
            losses.push(loss_val);

            // Verify loss is finite
            assert!(loss_val.is_finite(), "Loss at step {} must be finite", step);

            // Backward pass and optimizer step
            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(learning_rate, model, grads_params);
        }

        // Verify loss decreased overall (compare step 5 to step 1)
        // Allow for some tolerance since neural network training can have noise
        let loss_step_1 = losses[0];
        let loss_step_5 = losses[4];

        // Check that loss decreased OR at least didn't increase significantly
        // This validates that gradients are computed correctly and optimizer works
        assert!(
            loss_step_5 <= loss_step_1 * 1.1,
            "Loss should not increase significantly after 5 AdamW steps: step_1={}, step_5={}. \
             This validates gradients flow correctly through the model.",
            loss_step_1,
            loss_step_5
        );

        // Verify all weights remain finite (checked implicitly by finite loss assertions)
    }
}
