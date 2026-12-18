//! Layer 1: Classification metrics and confusion matrix.
//!
//! This module provides the ConfusionMatrix3x3 structure for tracking and computing
//! evaluation metrics for 3-class ripeness classification (Unripe, Ripe, Overripe).

use super::types::EvaluationReport;

/// 3x3 Confusion matrix for ripeness classification (Unripe, Ripe, Overripe).
///
/// Tracks predicted vs actual class counts: `counts[actual][predicted]`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConfusionMatrix3x3 {
    pub counts: [[usize; 3]; 3],
}

impl ConfusionMatrix3x3 {
    /// Creates a new empty confusion matrix with all counts initialized to zero.
    pub fn new() -> Self {
        Self {
            counts: [[0; 3]; 3],
        }
    }

    /// Records a single prediction: increments `counts[actual][predicted]`.
    ///
    /// # Arguments
    /// * `actual` - Ground truth class index (0=Unripe, 1=Ripe, 2=Overripe)
    /// * `predicted` - Model predicted class index (0=Unripe, 1=Ripe, 2=Overripe)
    pub fn record(&mut self, actual: usize, predicted: usize) {
        self.counts[actual][predicted] += 1;
    }

    /// Computes evaluation metrics from the confusion matrix.
    ///
    /// All divisions by zero are guarded and return 0.0 (not NaN).
    pub fn compute_report(&self) -> EvaluationReport {
        let mut per_class_precision = [0.0f32; 3];
        let mut per_class_recall = [0.0f32; 3];
        let mut per_class_f1 = [0.0f32; 3];

        let mut total_correct = 0;
        let mut total_samples = 0;

        for c in 0..3 {
            // Compute row sum (actual class c)
            let row_sum: usize = self.counts[c].iter().sum();

            // Compute column sum (predicted class c)
            let col_sum: usize = (0..3).map(|r| self.counts[r][c]).sum();

            // Precision = TP / (TP + FP) = counts[c][c] / col_sum
            per_class_precision[c] = if col_sum > 0 {
                self.counts[c][c] as f32 / col_sum as f32
            } else {
                0.0
            };

            // Recall = TP / (TP + FN) = counts[c][c] / row_sum
            per_class_recall[c] = if row_sum > 0 {
                self.counts[c][c] as f32 / row_sum as f32
            } else {
                0.0
            };

            // F1 = 2 * P * R / (P + R)
            let p = per_class_precision[c];
            let r = per_class_recall[c];
            per_class_f1[c] = if p + r > 0.0 {
                2.0 * p * r / (p + r)
            } else {
                0.0
            };

            total_correct += self.counts[c][c];
            total_samples += row_sum;
        }

        // Macro F1 = average F1 across classes
        let macro_f1 = (per_class_f1[0] + per_class_f1[1] + per_class_f1[2]) / 3.0;

        // Balanced Accuracy = average recall across classes
        let balanced_accuracy =
            (per_class_recall[0] + per_class_recall[1] + per_class_recall[2]) / 3.0;

        // Overall Accuracy = total correct / total samples
        let overall_accuracy = if total_samples > 0 {
            total_correct as f32 / total_samples as f32
        } else {
            0.0
        };

        // Critical FP_R rate = (FP_unripe->ripe + FP_overripe->ripe) / (total_unripe + total_overripe)
        let fp_unripe_to_ripe = self.counts[0][1];
        let fp_overripe_to_ripe = self.counts[2][1];
        let total_unripe = self.counts[0].iter().sum::<usize>();
        let total_overripe = self.counts[2].iter().sum::<usize>();
        let critical_fp_ripe_rate = if total_unripe + total_overripe > 0 {
            (fp_unripe_to_ripe + fp_overripe_to_ripe) as f32
                / (total_unripe + total_overripe) as f32
        } else {
            0.0
        };

        EvaluationReport {
            confusion: self.counts,
            per_class_precision,
            per_class_recall,
            per_class_f1,
            macro_f1,
            balanced_accuracy,
            overall_accuracy,
            critical_fp_ripe_rate,
        }
    }
}

impl Default for ConfusionMatrix3x3 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_confusion_matrix_3x3_basic_operations() {
        let mut cm = ConfusionMatrix3x3::new();

        // Record some predictions: 2 Unripe correct, 1 Unripe->Ripe, 2 Ripe correct, 1 Overripe->Ripe
        cm.record(0, 0); // Unripe -> Unripe (correct)
        cm.record(0, 0); // Unripe -> Unripe (correct)
        cm.record(0, 1); // Unripe -> Ripe (FP_R)
        cm.record(1, 1); // Ripe -> Ripe (correct)
        cm.record(1, 1); // Ripe -> Ripe (correct)
        cm.record(2, 1); // Overripe -> Ripe (FP_R)

        // Verify counts matrix
        let counts = cm.counts;
        assert_eq!(counts[0][0], 2); // Unripe->Unripe
        assert_eq!(counts[0][1], 1); // Unripe->Ripe
        assert_eq!(counts[0][2], 0); // Unripe->Overripe
        assert_eq!(counts[1][0], 0); // Ripe->Unripe
        assert_eq!(counts[1][1], 2); // Ripe->Ripe
        assert_eq!(counts[1][2], 0); // Ripe->Overripe
        assert_eq!(counts[2][0], 0); // Overripe->Unripe
        assert_eq!(counts[2][1], 1); // Overripe->Ripe
        assert_eq!(counts[2][2], 0); // Overripe->Overripe

        // Compute report
        let report = cm.compute_report();

        // Verify confusion matrix in report matches
        assert_eq!(report.confusion, counts);

        // Verify per-class metrics
        // Unripe: precision = 2/2 = 1.0, recall = 2/3 ≈ 0.667, F1 ≈ 0.8
        assert!((report.per_class_precision[0] - 1.0).abs() < 0.01);
        assert!((report.per_class_recall[0] - 0.6667).abs() < 0.01);
        assert!((report.per_class_f1[0] - 0.8).abs() < 0.01);

        // Ripe: precision = 2/4 = 0.5, recall = 2/2 = 1.0, F1 ≈ 0.667
        assert!((report.per_class_precision[1] - 0.5).abs() < 0.01);
        assert!((report.per_class_recall[1] - 1.0).abs() < 0.01);
        assert!((report.per_class_f1[1] - 0.6667).abs() < 0.01);

        // Overripe: precision = 0/0 = 0.0, recall = 0/1 = 0.0, F1 = 0.0
        assert_eq!(report.per_class_precision[2], 0.0);
        assert_eq!(report.per_class_recall[2], 0.0);
        assert_eq!(report.per_class_f1[2], 0.0);

        // Macro F1 = (0.8 + 0.667 + 0.0) / 3 ≈ 0.489
        assert!((report.macro_f1 - 0.489).abs() < 0.01);

        // Balanced Accuracy = (0.667 + 1.0 + 0.0) / 3 ≈ 0.556
        assert!((report.balanced_accuracy - 0.556).abs() < 0.01);

        // Overall Accuracy = 4/6 ≈ 0.667
        assert!((report.overall_accuracy - 0.6667).abs() < 0.01);

        // Critical FP_R rate = (1 + 1) / (3 + 1) = 2/4 = 0.5
        assert!((report.critical_fp_ripe_rate - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_confusion_matrix_zero_denominator_guards() {
        // Empty confusion matrix - all denominators are zero
        let cm = ConfusionMatrix3x3::new();
        let report = cm.compute_report();

        // All metrics should be 0.0, not NaN
        for c in 0..3 {
            assert_eq!(report.per_class_precision[c], 0.0);
            assert_eq!(report.per_class_recall[c], 0.0);
            assert_eq!(report.per_class_f1[c], 0.0);
        }
        assert_eq!(report.macro_f1, 0.0);
        assert_eq!(report.balanced_accuracy, 0.0);
        assert_eq!(report.overall_accuracy, 0.0);
        assert_eq!(report.critical_fp_ripe_rate, 0.0);

        // Partial case: only class 1 has predictions, class 0 and 2 have zero row/col sums
        let mut cm2 = ConfusionMatrix3x3::new();
        cm2.record(1, 1);
        cm2.record(1, 1);
        let report2 = cm2.compute_report();

        // Class 0 and 2 should have 0.0 metrics (not NaN)
        assert_eq!(report2.per_class_precision[0], 0.0);
        assert_eq!(report2.per_class_recall[0], 0.0);
        assert_eq!(report2.per_class_precision[2], 0.0);
        assert_eq!(report2.per_class_recall[2], 0.0);

        // Class 1 should have precision=1.0, recall=1.0
        assert_eq!(report2.per_class_precision[1], 1.0);
        assert_eq!(report2.per_class_recall[1], 1.0);
    }
}
