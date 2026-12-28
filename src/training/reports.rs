//! Layer 3: Training report generation and artifact export.
//!
//! This module exports comprehensive training artifacts including confusion matrices,
//! training history, test predictions, metrics JSON, Markdown reports, and visualization
//! dashboards (SVG/PNG) into a structured output directory.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::dataset::PlatformTarget;

use super::types::TrainingOutcome;
use super::visualization::{render_confusion_matrix_png, render_confusion_matrix_svg};

/// Exports comprehensive training and evaluation artifacts (Confusion Matrix CSV,
/// Training History CSV, Test Predictions CSV, Metrics JSON, and Markdown Report)
/// into `report_dir`.
pub fn export_training_reports(
    outcome: &TrainingOutcome,
    config: &crate::config::Config,
    split_tap_counts: (usize, usize, usize),
    report_dir: &Path,
) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(report_dir).with_context(|| {
        format!(
            "Failed to create report directory: {}",
            report_dir.display()
        )
    })?;

    let platform_name = match outcome.platform {
        PlatformTarget::Iphone => "iPhone (iOS M4A)",
        PlatformTarget::Android => "Android (WAV PCM)",
    };
    let class_names = ["Unripe", "Ripe", "Overripe"];
    let mut generated_files = Vec::new();

    // 1. Export confusion_matrix.csv (Recording-Level & Tap-Level Confusion Matrices + Per-Class Metrics)
    let cm_csv_path = report_dir.join("confusion_matrix.csv");
    {
        let mut f = fs::File::create(&cm_csv_path)
            .with_context(|| format!("Failed to create {}", cm_csv_path.display()))?;
        let rec = &outcome.test_evaluation.recording_level;
        let tap = &outcome.test_evaluation.tap_level;

        writeln!(
            f,
            "# DurianSonic Evaluation Confusion Matrix & Classification Report ({})",
            platform_name
        )?;
        writeln!(
            f,
            "# Best Epoch,{},Total Epochs Run,{}",
            outcome.best_epoch, outcome.epochs_run
        )?;
        writeln!(f)?;

        // Recording-level confusion matrix (counts)
        writeln!(f, "Level,Actual_Class,Pred_Unripe,Pred_Ripe,Pred_Overripe,Total_Actual,Pred_Unripe_Pct,Pred_Ripe_Pct,Pred_Overripe_Pct")?;
        for (r_idx, &cls_name) in class_names.iter().enumerate() {
            let row = rec.confusion[r_idx];
            let row_sum: usize = row.iter().sum();
            let denom = row_sum.max(1) as f32;
            writeln!(
                f,
                "Test_Recording_Level,{},{},{},{},{},{:.2}%,{:.2}%,{:.2}%",
                cls_name,
                row[0],
                row[1],
                row[2],
                row_sum,
                (row[0] as f32 / denom) * 100.0,
                (row[1] as f32 / denom) * 100.0,
                (row[2] as f32 / denom) * 100.0
            )?;
        }
        for (r_idx, &cls_name) in class_names.iter().enumerate() {
            let row = tap.confusion[r_idx];
            let row_sum: usize = row.iter().sum();
            let denom = row_sum.max(1) as f32;
            writeln!(
                f,
                "Test_Tap_Level,{},{},{},{},{},{:.2}%,{:.2}%,{:.2}%",
                cls_name,
                row[0],
                row[1],
                row[2],
                row_sum,
                (row[0] as f32 / denom) * 100.0,
                (row[1] as f32 / denom) * 100.0,
                (row[2] as f32 / denom) * 100.0
            )?;
        }
        writeln!(f)?;

        // Per-class Precision / Recall / F1 table
        writeln!(f, "Level,Class,Support,Precision,Recall,F1_Score")?;
        for (c_idx, &cls_name) in class_names.iter().enumerate() {
            let support: usize = rec.confusion[c_idx].iter().sum();
            writeln!(
                f,
                "Test_Recording_Level,{},{},{:.4},{:.4},{:.4}",
                cls_name,
                support,
                rec.per_class_precision[c_idx],
                rec.per_class_recall[c_idx],
                rec.per_class_f1[c_idx]
            )?;
        }
        for (c_idx, &cls_name) in class_names.iter().enumerate() {
            let support: usize = tap.confusion[c_idx].iter().sum();
            writeln!(
                f,
                "Test_Tap_Level,{},{},{:.4},{:.4},{:.4}",
                cls_name,
                support,
                tap.per_class_precision[c_idx],
                tap.per_class_recall[c_idx],
                tap.per_class_f1[c_idx]
            )?;
        }
        writeln!(f)?;

        // Summary metrics table
        writeln!(
            f,
            "Level,Macro_F1,Balanced_Accuracy,Overall_Accuracy,Critical_FP_Ripe_Rate"
        )?;
        writeln!(
            f,
            "Test_Recording_Level,{:.4},{:.4},{:.4},{:.4}",
            rec.macro_f1, rec.balanced_accuracy, rec.overall_accuracy, rec.critical_fp_ripe_rate
        )?;
        writeln!(
            f,
            "Test_Tap_Level,{:.4},{:.4},{:.4},{:.4}",
            tap.macro_f1, tap.balanced_accuracy, tap.overall_accuracy, tap.critical_fp_ripe_rate
        )?;
        let val_rec = &outcome.val_evaluation.recording_level;
        writeln!(
            f,
            "Val_Recording_Level,{:.4},{:.4},{:.4},{:.4}",
            val_rec.macro_f1,
            val_rec.balanced_accuracy,
            val_rec.overall_accuracy,
            val_rec.critical_fp_ripe_rate
        )?;
    }
    generated_files.push(cm_csv_path);

    // 2. Export training_history.csv (Epoch-by-Epoch Learning Curves)
    let hist_csv_path = report_dir.join("training_history.csv");
    {
        let mut f = fs::File::create(&hist_csv_path)
            .with_context(|| format!("Failed to create {}", hist_csv_path.display()))?;
        writeln!(
            f,
            "epoch,learning_rate,train_loss,val_tap_macro_f1,val_tap_balanced_accuracy,val_tap_overall_accuracy,val_recording_macro_f1,val_recording_balanced_accuracy,val_recording_overall_accuracy,is_best_checkpoint"
        )?;
        for h in &outcome.epoch_history {
            writeln!(
                f,
                "{},{:.6},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{}",
                h.epoch,
                h.learning_rate,
                h.train_loss,
                h.val_tap_macro_f1,
                h.val_tap_balanced_accuracy,
                h.val_tap_overall_accuracy,
                h.val_recording_macro_f1,
                h.val_recording_balanced_accuracy,
                h.val_recording_overall_accuracy,
                h.is_best
            )?;
        }
    }
    generated_files.push(hist_csv_path);

    // 3. Export test_predictions.csv (Fruit-by-Fruit Test Recording Predictions & Probabilities)
    let pred_csv_path = report_dir.join("test_predictions.csv");
    {
        let mut f = fs::File::create(&pred_csv_path)
            .with_context(|| format!("Failed to create {}", pred_csv_path.display()))?;
        writeln!(
            f,
            "sample_num,fruit_id,num_taps,actual_class,predicted_class,is_correct,prob_unripe,prob_ripe,prob_overripe,confidence"
        )?;
        for p in &outcome.test_predictions {
            writeln!(
                f,
                "{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4}",
                p.sample_num,
                p.fruit_id,
                p.num_taps,
                p.actual_class,
                p.predicted_class,
                p.is_correct,
                p.prob_unripe,
                p.prob_ripe,
                p.prob_overripe,
                p.confidence
            )?;
        }
    }
    generated_files.push(pred_csv_path);

    // 4. Export metrics.json (Full Structured Machine-Readable Report)
    let json_path = report_dir.join("metrics.json");
    {
        let payload = serde_json::json!({
            "platform": platform_name,
            "best_epoch": outcome.best_epoch,
            "epochs_run": outcome.epochs_run,
            "best_val_recording_macro_f1": outcome.best_val_recording_macro_f1,
            "artifact_path": outcome.artifact_path.to_string_lossy(),
            "artifact_size_bytes": outcome.artifact_size_bytes,
            "artifact_size_mb": (outcome.artifact_size_bytes as f64) / 1_000_000.0,
            "class_weights": {
                "Unripe": outcome.class_weights[0],
                "Ripe": outcome.class_weights[1],
                "Overripe": outcome.class_weights[2],
            },
            "dataset_tap_windows": {
                "train_taps": split_tap_counts.0,
                "val_taps": split_tap_counts.1,
                "test_taps": split_tap_counts.2,
            },
            "hyperparameters": {
                "dsp": &config.dsp,
                "dataset": &config.dataset,
                "training": &config.training,
                "model": &config.model,
            },
            "validation_evaluation": &outcome.val_evaluation,
            "test_evaluation": &outcome.test_evaluation,
            "epoch_history": &outcome.epoch_history,
            "test_predictions": &outcome.test_predictions,
        });
        let json_str = serde_json::to_string_pretty(&payload)
            .with_context(|| "Failed to serialize metrics.json")?;
        fs::write(&json_path, json_str)
            .with_context(|| format!("Failed to write {}", json_path.display()))?;
    }
    generated_files.push(json_path);

    // 5. Export evaluation_report.md (Academic Markdown Report ready for presentation)
    let md_path = report_dir.join("evaluation_report.md");
    {
        let mut f = fs::File::create(&md_path)
            .with_context(|| format!("Failed to create {}", md_path.display()))?;
        let rec = &outcome.test_evaluation.recording_level;
        let tap = &outcome.test_evaluation.tap_level;
        let val_rec = &outcome.val_evaluation.recording_level;

        writeln!(
            f,
            "# Báo Cáo Kết Quả Huấn Luyện & Đánh Giá Mô Hình DurianSonic"
        )?;
        writeln!(f)?;
        writeln!(f, "- **Nền tảng (Platform):** {}", platform_name)?;
        writeln!(
            f,
            "- **Kiến trúc Mô hình:** `{}` (2D Log-Mel CNN 4-Band Frequency Pooling + 4D Acoustic Physics Branch)",
            config.model.architecture
        )?;
        writeln!(
            f,
            "- **Checkpoint tốt nhất:** `{}` (Epoch `{}/{}`)",
            outcome.artifact_path.display(),
            outcome.best_epoch,
            outcome.epochs_run
        )?;
        writeln!(
            f,
            "- **Kích thước Model:** `{:.2} MB` (`{}` bytes)",
            (outcome.artifact_size_bytes as f64) / 1_000_000.0,
            outcome.artifact_size_bytes
        )?;
        writeln!(
            f,
            "- **Số lượng cửa sổ xung gõ (0.8s Tap Windows):** Train = `{}` | Val = `{}` | Test = `{}`",
            split_tap_counts.0, split_tap_counts.1, split_tap_counts.2
        )?;
        writeln!(f)?;

        writeln!(f, "## 1. Tổng Hợp Chỉ Số Đánh Giá (Summary Metrics)")?;
        writeln!(f)?;
        writeln!(
            f,
            "| Cấp Độ Đánh Giá (Evaluation Level) | Macro F1-Score | Balanced Accuracy | Overall Accuracy | Critical FP Ripe Rate |"
        )?;
        writeln!(f, "| :--- | :---: | :---: | :---: | :---: |")?;
        writeln!(
            f,
            "| **Test Set — Recording-Level (Entropy Voting)** | **{:.4}** ({:.2}%) | **{:.4}** ({:.2}%) | **{:.4}** ({:.2}%) | **{:.4}** ({:.2}%) |",
            rec.macro_f1,
            rec.macro_f1 * 100.0,
            rec.balanced_accuracy,
            rec.balanced_accuracy * 100.0,
            rec.overall_accuracy,
            rec.overall_accuracy * 100.0,
            rec.critical_fp_ripe_rate,
            rec.critical_fp_ripe_rate * 100.0
        )?;
        writeln!(
            f,
            "| **Test Set — Tap-Level (Individual 0.8s Taps)** | {:.4} ({:.2}%) | {:.4} ({:.2}%) | {:.4} ({:.2}%) | {:.4} ({:.2}%) |",
            tap.macro_f1,
            tap.macro_f1 * 100.0,
            tap.balanced_accuracy,
            tap.balanced_accuracy * 100.0,
            tap.overall_accuracy,
            tap.overall_accuracy * 100.0,
            tap.critical_fp_ripe_rate,
            tap.critical_fp_ripe_rate * 100.0
        )?;
        writeln!(
            f,
            "| **Validation Set — Recording-Level (Best Epoch {})** | {:.4} ({:.2}%) | {:.4} ({:.2}%) | {:.4} ({:.2}%) | {:.4} ({:.2}%) |",
            outcome.best_epoch,
            val_rec.macro_f1,
            val_rec.macro_f1 * 100.0,
            val_rec.balanced_accuracy,
            val_rec.balanced_accuracy * 100.0,
            val_rec.overall_accuracy,
            val_rec.overall_accuracy * 100.0,
            val_rec.critical_fp_ripe_rate,
            val_rec.critical_fp_ripe_rate * 100.0
        )?;
        writeln!(f)?;

        writeln!(
            f,
            "## 2. Ma Trận Nhầm Lẫn Trên Tập Test — Cấp Độ Trái/Bản Thu (Recording-Level Confusion Matrix)"
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "![Biểu đồ Ma Trận Nhầm Lẫn (Confusion Matrix Heatmap)](confusion_matrix.png)"
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "| Nhãn Thực Tế \\ Dự Đoán | Dự đoán: Unripe | Dự đoán: Ripe | Dự đoán: Overripe | Tổng Mẫu Thực Tế |"
        )?;
        writeln!(f, "| :--- | :---: | :---: | :---: | :---: |")?;
        for (r_idx, &cls_name) in class_names.iter().enumerate() {
            let row = rec.confusion[r_idx];
            let row_sum: usize = row.iter().sum();
            let denom = row_sum.max(1) as f32;
            writeln!(
                f,
                "| **Thực tế: {}** | {} ({:.1}%) | {} ({:.1}%) | {} ({:.1}%) | **{}** |",
                cls_name,
                row[0],
                (row[0] as f32 / denom) * 100.0,
                row[1],
                (row[1] as f32 / denom) * 100.0,
                row[2],
                (row[2] as f32 / denom) * 100.0,
                row_sum
            )?;
        }
        writeln!(f)?;

        writeln!(
            f,
            "### Chỉ Số Chi Tiết Từng Lớp (Recording-Level Per-Class Metrics)"
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "| Lớp Độ Chín (Class) | Số Mẫu (Support) | Precision | Recall | F1-Score |"
        )?;
        writeln!(f, "| :--- | :---: | :---: | :---: | :---: |")?;
        for (c_idx, &cls_name) in class_names.iter().enumerate() {
            let support: usize = rec.confusion[c_idx].iter().sum();
            writeln!(
                f,
                "| **{}** | {} | {:.4} ({:.2}%) | {:.4} ({:.2}%) | **{:.4}** ({:.2}%) |",
                cls_name,
                support,
                rec.per_class_precision[c_idx],
                rec.per_class_precision[c_idx] * 100.0,
                rec.per_class_recall[c_idx],
                rec.per_class_recall[c_idx] * 100.0,
                rec.per_class_f1[c_idx],
                rec.per_class_f1[c_idx] * 100.0
            )?;
        }
        writeln!(f)?;

        writeln!(
            f,
            "## 3. Ma Trận Nhầm Lẫn Trên Tập Test — Cấp Độ Từng Cú Gõ (Tap-Level Confusion Matrix)"
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "| Nhãn Thực Tế \\ Dự Đoán | Dự đoán: Unripe | Dự đoán: Ripe | Dự đoán: Overripe | Tổng Xung Gõ |"
        )?;
        writeln!(f, "| :--- | :---: | :---: | :---: | :---: |")?;
        for (r_idx, &cls_name) in class_names.iter().enumerate() {
            let row = tap.confusion[r_idx];
            let row_sum: usize = row.iter().sum();
            let denom = row_sum.max(1) as f32;
            writeln!(
                f,
                "| **Thực tế: {}** | {} ({:.1}%) | {} ({:.1}%) | {} ({:.1}%) | **{}** |",
                cls_name,
                row[0],
                (row[0] as f32 / denom) * 100.0,
                row[1],
                (row[1] as f32 / denom) * 100.0,
                row[2],
                (row[2] as f32 / denom) * 100.0,
                row_sum
            )?;
        }
        writeln!(f)?;

        writeln!(
            f,
            "## 4. Thông Số Cấu Hình Huấn Luyện & DSP (Hyperparameters)"
        )?;
        writeln!(f)?;
        writeln!(f, "| Nhóm | Tham Số | Giá Trị |")?;
        writeln!(f, "| :--- | :--- | :--- |")?;
        writeln!(
            f,
            "| **DSP** | Sample Rate / Window / Pre-Onset | `{} Hz` / `{:.2}s` / `{:.2}s` |",
            config.dsp.sample_rate, config.dsp.window_sec, config.dsp.pre_onset_sec
        )?;
        writeln!(
            f,
            "| **DSP** | STFT (`n_fft` / `hop_length` / `n_mels`) | `{}` / `{}` / `{}` (`{:.0}–{:.0} Hz`, `top_db = {:.0} dB`) |",
            config.dsp.n_fft,
            config.dsp.hop_length,
            config.dsp.n_mels,
            config.dsp.fmin,
            config.dsp.fmax,
            config.dsp.top_db
        )?;
        writeln!(
            f,
            "| **Dataset** | Tỷ lệ chia theo `fruit_id` (Train / Val / Test) | `{:.0}% / {:.0}% / {:.0}%` (`seed = {}`) |",
            config.dataset.train_ratio * 100.0,
            config.dataset.val_ratio * 100.0,
            config.dataset.test_ratio * 100.0,
            config.dataset.split_seed
        )?;
        writeln!(
            f,
            "| **Training** | Optimizer / Base LR / Weight Decay | `AdamW (Cosine Warmup)` / `{}` / `{}` |",
            config.training.learning_rate, config.training.weight_decay
        )?;
        writeln!(
            f,
            "| **Training** | Batch Size / Max Epochs / Patience | `{}` / `{}` / `{}` |",
            config.training.batch_size,
            config.training.epochs,
            config.training.early_stopping_patience
        )?;
        writeln!(
            f,
            "| **Training** | Label Smoothing / Dropout | `{}` / `{}` |",
            config.training.label_smoothing, config.model.dropout
        )?;
        writeln!(
            f,
            "| **Training** | On-the-Fly Spectrogram Augmentation | `{}` |",
            config.training.augmentation_status_label()
        )?;
        writeln!(
            f,
            "| **Class Weights** | Raw Platform Inverse Frequency `[Unripe, Ripe, Overripe]` | `[{:.3}, {:.3}, {:.3}]` |",
            outcome.class_weights[0], outcome.class_weights[1], outcome.class_weights[2]
        )?;
        writeln!(f)?;

        writeln!(
            f,
            "## 5. Bảng Dự Đoán Chi Tiết Từng Bản Thu Trên Tập Test (Recording-Level Predictions)"
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "| Sample # | Fruit ID | Nhãn Thực Tế | Dự Đoán | Kết Quả | Số Cú Gõ | P(Unripe) | P(Ripe) | P(Overripe) | Độ Tự Tin |"
        )?;
        writeln!(
            f,
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )?;
        for p in &outcome.test_predictions {
            writeln!(
                f,
                "| `{:03}` | `{}` | {} | **{}** | {} | {} | {:.3} | {:.3} | {:.3} | {:.1}% |",
                p.sample_num,
                p.fruit_id,
                p.actual_class,
                p.predicted_class,
                if p.is_correct { "ĐÚNG" } else { "SAI" },
                p.num_taps,
                p.prob_unripe,
                p.prob_ripe,
                p.prob_overripe,
                p.confidence * 100.0
            )?;
        }
    }
    generated_files.push(md_path);

    // 6. Export confusion_matrix.svg (High-resolution vector Confusion Matrix image)
    let svg_path = report_dir.join("confusion_matrix.svg");
    render_confusion_matrix_svg(outcome, platform_name, &svg_path).with_context(|| {
        format!(
            "Failed to render confusion matrix SVG: {}. Check permissions and disk space.",
            svg_path.display()
        )
    })?;
    generated_files.push(svg_path);

    // 7. Export confusion_matrix.png (High-resolution raster PNG heatmap image)
    let png_path = report_dir.join("confusion_matrix.png");
    render_confusion_matrix_png(outcome, platform_name, &png_path).with_context(|| {
        format!(
            "Failed to render confusion matrix PNG: {}. Check permissions and disk space.",
            png_path.display()
        )
    })?;
    generated_files.push(png_path);

    Ok(generated_files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::training::types::{
        DualLevelEvaluation, EpochHistoryEntry, EvaluationReport, RecordingPredictionDetail,
    };
    use tempfile::tempdir;

    #[test]
    fn test_export_training_reports_generates_png_and_svg_images() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let report_dir = temp_dir.path().join("reports");

        let sample_eval = EvaluationReport {
            confusion: [[8, 1, 0], [1, 7, 1], [0, 1, 6]],
            per_class_precision: [0.8889, 0.7778, 0.8571],
            per_class_recall: [0.8889, 0.7778, 0.8571],
            per_class_f1: [0.8889, 0.7778, 0.8571],
            macro_f1: 0.8413,
            balanced_accuracy: 0.8413,
            overall_accuracy: 0.84,
            critical_fp_ripe_rate: 0.1111,
        };
        let dual_eval = DualLevelEvaluation {
            tap_level: sample_eval.clone(),
            recording_level: sample_eval,
        };

        let outcome = TrainingOutcome {
            platform: PlatformTarget::Iphone,
            class_weights: [0.548, 1.419, 2.129],
            best_epoch: 2,
            epochs_run: 4,
            best_val_recording_macro_f1: 0.8413,
            artifact_path: report_dir.join("model_epoch_2.mpk"),
            artifact_size_bytes: 11_000_000,
            val_evaluation: dual_eval.clone(),
            test_evaluation: dual_eval,
            epoch_history: vec![
                EpochHistoryEntry {
                    epoch: 1,
                    learning_rate: 0.001,
                    train_loss: 1.05,
                    val_tap_macro_f1: 0.72,
                    val_tap_balanced_accuracy: 0.71,
                    val_tap_overall_accuracy: 0.73,
                    val_recording_macro_f1: 0.75,
                    val_recording_balanced_accuracy: 0.74,
                    val_recording_overall_accuracy: 0.76,
                    is_best: true,
                },
                EpochHistoryEntry {
                    epoch: 2,
                    learning_rate: 0.0008,
                    train_loss: 0.62,
                    val_tap_macro_f1: 0.84,
                    val_tap_balanced_accuracy: 0.84,
                    val_tap_overall_accuracy: 0.84,
                    val_recording_macro_f1: 0.8413,
                    val_recording_balanced_accuracy: 0.8413,
                    val_recording_overall_accuracy: 0.84,
                    is_best: true,
                },
            ],
            test_predictions: vec![RecordingPredictionDetail {
                sample_num: 1,
                fruit_id: 10,
                actual_class: "Ripe".to_string(),
                predicted_class: "Ripe".to_string(),
                is_correct: true,
                num_taps: 5,
                prob_unripe: 0.05,
                prob_ripe: 0.90,
                prob_overripe: 0.05,
                confidence: 0.90,
            }],
            report_files: Vec::new(),
            init_mode: "imagenet_pretrained".to_string(),
            pretrained_source: Some("pretrained/mobilenetv4_conv_small.burnpack".to_string()),
            split_seed: 42,
            train_fruit_ids: vec![1, 2, 3],
            val_fruit_ids: vec![4, 5],
            test_fruit_ids: vec![10],
            excluded_fruit_ids: Vec::new(),
        };

        let config = Config::default();
        let files = export_training_reports(&outcome, &config, (120, 30, 25), &report_dir)
            .expect("export_training_reports should succeed");

        assert_eq!(files.len(), 7, "Should generate all 7 report artifacts");

        for expected in [
            "confusion_matrix.csv",
            "training_history.csv",
            "test_predictions.csv",
            "metrics.json",
            "evaluation_report.md",
            "confusion_matrix.svg",
            "confusion_matrix.png",
        ] {
            let p = report_dir.join(expected);
            assert!(p.exists(), "Expected artifact missing: {}", expected);
            assert!(
                fs::metadata(&p).unwrap().len() > 0,
                "Expected artifact empty: {}",
                expected
            );
        }

        // Verify SVG structure
        let svg = fs::read_to_string(report_dir.join("confusion_matrix.svg")).unwrap();
        assert!(svg.contains("<svg") && svg.contains("</svg>"));

        // Verify PNG magic signature
        let png = fs::read(report_dir.join("confusion_matrix.png")).unwrap();
        assert!(png.len() > 8);
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Verify metrics.json parses cleanly and records epoch metadata
        let metrics_raw = fs::read_to_string(report_dir.join("metrics.json")).unwrap();
        let metrics: serde_json::Value = serde_json::from_str(&metrics_raw).unwrap();
        assert_eq!(metrics["best_epoch"], 2);
        assert_eq!(metrics["epochs_run"], 4);

        // Verify evaluation_report.md formats best_epoch/epochs_run accurately
        let md = fs::read_to_string(report_dir.join("evaluation_report.md")).unwrap();
        assert!(md.contains("(Epoch `2/4`)"));
    }

    fn make_sample_training_outcome(
        platform: PlatformTarget,
        artifact_path: std::path::PathBuf,
    ) -> TrainingOutcome {
        let sample_eval = EvaluationReport {
            confusion: [[8, 1, 0], [1, 7, 1], [0, 1, 6]],
            per_class_precision: [0.8889, 0.7778, 0.8571],
            per_class_recall: [0.8889, 0.7778, 0.8571],
            per_class_f1: [0.8889, 0.7778, 0.8571],
            macro_f1: 0.8413,
            balanced_accuracy: 0.8413,
            overall_accuracy: 0.84,
            critical_fp_ripe_rate: 0.1111,
        };
        let dual_eval = DualLevelEvaluation {
            tap_level: sample_eval.clone(),
            recording_level: sample_eval,
        };

        TrainingOutcome {
            platform,
            class_weights: [0.548, 1.419, 2.129],
            best_epoch: 2,
            epochs_run: 4,
            best_val_recording_macro_f1: 0.8413,
            artifact_path,
            artifact_size_bytes: 11_000_000,
            val_evaluation: dual_eval.clone(),
            test_evaluation: dual_eval,
            epoch_history: vec![],
            test_predictions: vec![],
            report_files: vec![],
            init_mode: "kaiming".to_string(),
            pretrained_source: None,
            split_seed: 42,
            train_fruit_ids: vec![1, 2, 3],
            val_fruit_ids: vec![4, 5],
            test_fruit_ids: vec![6, 7],
            excluded_fruit_ids: vec![],
        }
    }

    #[test]
    fn test_export_training_reports_propagates_svg_error_strictly() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let report_dir = temp_dir.path().join("reports");
        fs::create_dir(&report_dir).unwrap();

        // Create a directory with the SVG filename to block writing
        let svg_blocker = report_dir.join("confusion_matrix.svg");
        fs::create_dir(&svg_blocker).unwrap();

        let outcome = make_sample_training_outcome(
            PlatformTarget::Android,
            report_dir.join("model_epoch_2.mpk"),
        );

        let config = Config::default();
        let result = export_training_reports(&outcome, &config, (120, 30, 25), &report_dir);

        assert!(result.is_err(), "Should propagate SVG write error");
    }

    #[test]
    fn test_export_training_reports_accurate_platform_identity_custom_path() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let report_dir = temp_dir.path().join("custom_experiment_output");

        let outcome = make_sample_training_outcome(
            PlatformTarget::Android,
            report_dir.join("model_epoch_2.mpk"),
        );

        let config = Config::default();
        export_training_reports(&outcome, &config, (120, 30, 25), &report_dir).unwrap();

        // Verify platform identity in confusion_matrix.csv
        let csv = fs::read_to_string(report_dir.join("confusion_matrix.csv")).unwrap();
        assert!(csv.contains("Android (WAV PCM)"));

        // Verify platform identity in metrics.json
        let metrics_raw = fs::read_to_string(report_dir.join("metrics.json")).unwrap();
        let metrics: serde_json::Value = serde_json::from_str(&metrics_raw).unwrap();
        assert_eq!(metrics["platform"], "Android (WAV PCM)");

        // Verify platform identity in evaluation_report.md
        let md = fs::read_to_string(report_dir.join("evaluation_report.md")).unwrap();
        assert!(md.contains("Android (WAV PCM)"));

        // Verify platform identity in SVG
        let svg = fs::read_to_string(report_dir.join("confusion_matrix.svg")).unwrap();
        assert!(svg.contains("Android (WAV PCM)"));
    }

    #[test]
    fn test_export_training_reports_persists_enable_augmentation_in_metrics_and_markdown() {
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let outcome = make_sample_training_outcome(
            PlatformTarget::Iphone,
            temp_dir.path().join("model_epoch_2.mpk"),
        );

        for (case_name, enabled, expected_status_token) in [
            ("reports_enabled", true, "`enabled (on-device)`"),
            ("reports_disabled", false, "`disabled`"),
        ] {
            let report_dir = temp_dir.path().join(case_name);
            let mut config = Config::default();
            config.training.enable_augmentation = enabled;

            export_training_reports(&outcome, &config, (120, 30, 25), &report_dir)
                .expect("export_training_reports should succeed");

            let metrics_raw = fs::read_to_string(report_dir.join("metrics.json")).unwrap();
            let metrics: serde_json::Value = serde_json::from_str(&metrics_raw).unwrap();
            assert_eq!(
                metrics["hyperparameters"]["training"]["enable_augmentation"], enabled,
                "metrics.json should persist enable_augmentation={}",
                enabled
            );

            let md = fs::read_to_string(report_dir.join("evaluation_report.md")).unwrap();
            let (_, section_4) = md
                .split_once("## 4.")
                .expect("evaluation_report.md should include Section 4 hyperparameters");
            let aug_line = section_4
                .lines()
                .find(|line| line.contains("On-the-Fly Spectrogram Augmentation"))
                .expect("Section 4 should contain an On-the-Fly Spectrogram Augmentation row");
            assert!(
                aug_line.contains(expected_status_token),
                "Section 4 augmentation row '{}' should contain {}",
                aug_line,
                expected_status_token
            );
        }
    }
}
