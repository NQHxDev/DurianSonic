//! Layer 0: Recording-level Shannon entropy probability voting.
//!
//! This module provides functions to aggregate tap-level probability distributions
//! into recording-level predictions using Shannon entropy-based confidence weighting,
//! giving more weight to confident predictions while downweighting uncertain taps.

/// Aggregates tap-level probabilities into a single recording-level prediction
/// using Shannon entropy-based confidence weighting.
///
/// # Algorithm (FR-008)
///
/// For M taps in a recording with probability distributions P_k(c) for k=1..M:
/// 1. Compute Shannon entropy: H(P_k) = -sum_c P_k(c) * ln(P_k(c))
/// 2. Compute confidence weight: alpha_k = 1 - H(P_k) / ln(3)
///    - High confidence (low entropy)  ->  alpha_k close to 1.0
///    - Low confidence (high entropy)  ->  alpha_k close to 0.0
/// 3. Weighted aggregation: P_final(c) = sum_k (alpha_k * P_k(c)) / sum_k alpha_k
/// 4. Fallback: If sum_k alpha_k <= 1e-6, use uniform mean: P_final(c) = (1/M) * sum_k P_k(c)
///
/// # Arguments
///
/// * `tap_probas` - Vector of probability distributions, each of length 3
///
/// # Returns
///
/// Aggregated probability distribution [P(Unripe), P(Ripe), P(Overripe)]
///
/// # Examples
///
/// ```
/// use durian_sonic::training::aggregate_recording_probas;
///
/// let taps = vec![
///     vec![0.8, 0.1, 0.1],  // High confidence for Unripe
///     vec![0.4, 0.3, 0.3],  // Low confidence (gets low weight)
/// ];
/// let result = aggregate_recording_probas(&taps);
/// assert!(result[0] > 0.6);  // Should favor high-confidence tap
/// ```
pub fn aggregate_recording_probas(tap_probas: &[Vec<f32>]) -> Vec<f32> {
    let num_taps = tap_probas.len();
    if num_taps == 0 {
        return vec![0.0, 0.0, 0.0];
    }

    if num_taps == 1 {
        return tap_probas[0].clone();
    }

    let ln_3 = 3.0f32.ln(); // ln(3)  approximately  1.0986
    let epsilon = 1e-12f32; // Floor for log stability
    let weight_threshold = 1e-6f32;

    // Compute confidence weights for each tap
    let mut weights = Vec::with_capacity(num_taps);
    let mut total_weight = 0.0f32;

    for probs in tap_probas {
        // Compute Shannon entropy: H = -sum p * ln(p)
        let mut entropy = 0.0f32;
        for &p in probs {
            if p > epsilon {
                entropy -= p * p.max(epsilon).ln();
            }
        }

        // Confidence weight: alpha = 1 - H / ln(3)
        // Clamp to [0, 1] to handle numerical precision issues
        let confidence = (1.0 - entropy / ln_3).clamp(0.0, 1.0);
        weights.push(confidence);
        total_weight += confidence;
    }

    // Check if we need fallback (all weights near zero)
    if total_weight <= weight_threshold {
        // Fallback: uniform arithmetic mean
        let mut result = vec![0.0f32; 3];
        for probs in tap_probas {
            for c in 0..3 {
                result[c] += probs[c];
            }
        }
        for prob in &mut result {
            *prob /= num_taps as f32;
        }
        return result;
    }

    // Weighted aggregation: P_final(c) = sum(alpha_k * P_k(c)) / sum(alpha_k)
    let mut result = vec![0.0f32; 3];
    for (k, probs) in tap_probas.iter().enumerate() {
        let weight = weights[k];
        for c in 0..3 {
            result[c] += weight * probs[c];
        }
    }
    for prob in &mut result {
        *prob /= total_weight;
    }

    result
}

/// Aggregates tap-level probabilities into recording-level distribution using Shannon entropy confidence weighting.
///
/// Each tap's confidence weight alpha_k = (1.0 - H(P_k)/ln(3)).clamp(0.0, 1.0), where
/// H(P_k) = -sum P_k(c)ln(max(P_k(c), 1e-12)) is the Shannon entropy.
///
/// Returns weighted distribution P_final(c) = sum(alpha_k * P_k(c)) / sum(alpha_k).
/// Falls back to uniform arithmetic mean [1/3, 1/3, 1/3] when sum alpha_k <= 1e-6.
pub fn aggregate_recording_probabilities(tap_probs: &[[f32; 3]]) -> [f32; 3] {
    const LN3: f32 = 1.0986123; // ln(3)
    const LOG_FLOOR: f32 = 1e-12;
    const ALPHA_SUM_THRESHOLD: f32 = 1e-6;

    let mut weighted_sum = [0.0f32; 3];
    let mut alpha_sum = 0.0f32;

    for probs in tap_probs {
        // Compute Shannon entropy H(P_k) = -sum P_k(c) * ln(max(P_k(c), 1e-12))
        let entropy: f32 = probs
            .iter()
            .map(|&p| {
                let clamped = p.max(LOG_FLOOR);
                -p * clamped.ln()
            })
            .sum();

        // Confidence weight alpha_k = (1.0 - H(P_k)/ln(3)).clamp(0.0, 1.0)
        let alpha = (1.0 - entropy / LN3).clamp(0.0, 1.0);
        alpha_sum += alpha;

        // Accumulate weighted probabilities
        for c in 0..3 {
            weighted_sum[c] += alpha * probs[c];
        }
    }

    // Uniform arithmetic mean fallback when sum alpha_k <= 1e-6
    if alpha_sum <= ALPHA_SUM_THRESHOLD {
        let mut uniform = [0.0f32; 3];
        for c in 0..3 {
            uniform[c] = tap_probs.iter().map(|p| p[c]).sum::<f32>() / tap_probs.len() as f32;
        }
        return uniform;
    }

    // Normalize by alpha sum
    let mut result = [0.0f32; 3];
    for c in 0..3 {
        result[c] = weighted_sum[c] / alpha_sum;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recording_level_aggregation_entropy_weighting() {
        // Test case: 3 taps in one recording with varying confidence levels
        // Tap 1: [0.7, 0.2, 0.1] -> High confidence for Unripe, low entropy
        // Tap 2: [0.4, 0.3, 0.3] -> Low confidence, high entropy (uniform-like)
        // Tap 3: [0.8, 0.1, 0.1] -> Very high confidence for Unripe, lowest entropy

        let tap_probas = vec![
            vec![0.7f32, 0.2, 0.1], // Tap 1
            vec![0.4, 0.3, 0.3],    // Tap 2 (should get low weight)
            vec![0.8, 0.1, 0.1],    // Tap 3 (should get highest weight)
        ];

        let aggregated = aggregate_recording_probas(&tap_probas);

        // Tap 3 has highest confidence, should dominate
        // Expected: aggregated probability for class 0 (Unripe) should be close to 0.8
        assert!(
            aggregated[0] > 0.65,
            "Class 0 prob should be high: {}",
            aggregated[0]
        );
        assert!(
            aggregated[1] < 0.25,
            "Class 1 prob should be low: {}",
            aggregated[1]
        );
        assert!(
            aggregated[2] < 0.20,
            "Class 2 prob should be low: {}",
            aggregated[2]
        );

        // Probabilities should sum to 1.0
        let sum: f32 = aggregated.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "Probabilities should sum to 1.0: {}",
            sum
        );
    }

    #[test]
    fn test_recording_level_aggregation_fallback_uniform() {
        // Edge case: all taps have maximum entropy (uniform distribution)
        // Should fallback to arithmetic mean
        let tap_probas = vec![
            vec![0.333f32, 0.333, 0.334],
            vec![0.333, 0.334, 0.333],
            vec![0.334, 0.333, 0.333],
        ];

        let aggregated = aggregate_recording_probas(&tap_probas);

        // Should be close to uniform average
        for (c, &prob) in aggregated.iter().enumerate().take(3) {
            assert!((prob - 0.333).abs() < 0.01, "Class {} prob: {}", c, prob);
        }

        // Sum should be 1.0
        let sum: f32 = aggregated.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_recording_level_aggregation_single_tap() {
        // Single tap should return its own probability
        let tap_probas = vec![vec![0.6f32, 0.3, 0.1]];

        let aggregated = aggregate_recording_probas(&tap_probas);

        assert!((aggregated[0] - 0.6).abs() < 1e-5);
        assert!((aggregated[1] - 0.3).abs() < 1e-5);
        assert!((aggregated[2] - 0.1).abs() < 1e-5);
    }
}
