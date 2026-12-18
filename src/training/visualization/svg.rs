//! Layer 1: Vector SVG confusion matrix renderer.
//!
//! This module provides SVG rendering for dual-level confusion matrix dashboards,
//! including heatmaps, summary metrics, and per-class performance bars.

use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

use super::super::types::{EvaluationReport, TrainingOutcome};

/// Renders a high-resolution vector SVG dashboard containing both Recording-Level and Tap-Level
/// 3x3 Confusion Matrix heatmaps, summary KPI cards, and per-class Precision/Recall/F1 bars.
pub fn render_confusion_matrix_svg(
    outcome: &TrainingOutcome,
    platform_name: &str,
    svg_path: &Path,
) -> Result<()> {
    let rec = &outcome.test_evaluation.recording_level;
    let tap = &outcome.test_evaluation.tap_level;
    let classes = ["Unripe", "Ripe", "Overripe"];
    let mut s = String::with_capacity(16_384);

    writeln!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 760" width="1200" height="760" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">"##
    )?;
    writeln!(
        s,
        r##"  <rect width="1200" height="760" fill="#F8FAFC" rx="12"/>"##
    )?;

    // Header Banner
    writeln!(
        s,
        r##"  <rect x="24" y="20" width="1152" height="92" rx="10" fill="#0F172A"/>"##
    )?;
    writeln!(
        s,
        r##"  <text x="48" y="56" fill="#FFFFFF" font-size="22" font-weight="700">DurianSonic — Confusion Matrix &amp; Evaluation Report ({})</text>"##,
        platform_name
    )?;
    writeln!(
        s,
        r##"  <text x="48" y="86" fill="#94A3B8" font-size="14">Best Checkpoint: Epoch {}/{}  |  Rec Macro F1: {:.2}%  |  Balanced Acc: {:.2}%  |  Overall Acc: {:.2}%  |  Critical FP Ripe: {:.2}%</text>"##,
        outcome.best_epoch,
        outcome.epochs_run,
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0,
        rec.critical_fp_ripe_rate * 100.0
    )?;

    // Helper closure to draw a 3x3 matrix card
    let mut draw_matrix = |x0: i32,
                           y0: i32,
                           title: &str,
                           subtitle: &str,
                           report: &EvaluationReport|
     -> std::fmt::Result {
        writeln!(
            s,
            r##"  <rect x="{}" y="{}" width="560" height="430" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>"##,
            x0, y0
        )?;
        writeln!(
            s,
            r##"  <text x="{}" y="{}" fill="#0F172A" font-size="17" font-weight="700">{}</text>"##,
            x0 + 24,
            y0 + 34,
            title
        )?;
        writeln!(
            s,
            r##"  <text x="{}" y="{}" fill="#64748B" font-size="13">{}</text>"##,
            x0 + 24,
            y0 + 56,
            subtitle
        )?;

        // Column headers (Predicted)
        writeln!(
            s,
            r##"  <text x="{}" y="{}" fill="#334155" font-size="13" font-weight="700" text-anchor="middle">PREDICTED CLASS (NHÃN DỰ ĐOÁN)</text>"##,
            x0 + 330,
            y0 + 84
        )?;
        for (c, &cname) in classes.iter().enumerate() {
            let cx = x0 + 195 + (c as i32) * 125;
            writeln!(
                s,
                r##"  <text x="{}" y="{}" fill="#1E293B" font-size="14" font-weight="700" text-anchor="middle">{}</text>"##,
                cx,
                y0 + 108,
                cname
            )?;
        }

        // Rows (Actual)
        for (r, &rname) in classes.iter().enumerate() {
            let ry = y0 + 122 + (r as i32) * 92;
            let row_sum: usize = report.confusion[r].iter().sum();
            let denom = row_sum.max(1) as f32;

            // Row label
            writeln!(
                s,
                r##"  <text x="{}" y="{}" fill="#1E293B" font-size="14" font-weight="700" text-anchor="end">{}</text>"##,
                x0 + 120,
                ry + 38,
                rname
            )?;
            writeln!(
                s,
                r##"  <text x="{}" y="{}" fill="#64748B" font-size="11" text-anchor="end">(n = {})</text>"##,
                x0 + 120,
                ry + 56,
                row_sum
            )?;

            for (c, &count) in report.confusion[r].iter().enumerate() {
                let cx = x0 + 135 + (c as i32) * 125;
                let pct = (count as f32 / denom) * 100.0;
                let ratio = (count as f32 / denom).clamp(0.0, 1.0);

                let (bg_hex, fg_hex, sub_hex, border_hex) = if r == c {
                    if ratio >= 0.65 {
                        ("#10B981", "#FFFFFF", "#ECFDF5", "#059669")
                    } else if ratio >= 0.35 {
                        ("#34D399", "#064E3B", "#065F46", "#10B981")
                    } else {
                        ("#A7F3D0", "#064E3B", "#047857", "#34D399")
                    }
                } else if count == 0 {
                    ("#F8FAFC", "#94A3B8", "#CBD5E1", "#E2E8F0")
                } else if ratio >= 0.35 {
                    ("#FECDD3", "#881337", "#9F1239", "#FDA4AF")
                } else {
                    ("#FEF3C7", "#78350F", "#92400E", "#FDE68A")
                };

                writeln!(
                    s,
                    r##"  <rect x="{}" y="{}" width="115" height="80" rx="8" fill="{}" stroke="{}" stroke-width="1.5"/>"##,
                    cx, ry, bg_hex, border_hex
                )?;
                writeln!(
                    s,
                    r##"  <text x="{}" y="{}" fill="{}" font-size="24" font-weight="800" text-anchor="middle">{}</text>"##,
                    cx + 57,
                    ry + 38,
                    fg_hex,
                    count
                )?;
                writeln!(
                    s,
                    r##"  <text x="{}" y="{}" fill="{}" font-size="13" font-weight="600" text-anchor="middle">({:.1}%)</text>"##,
                    cx + 57,
                    ry + 62,
                    sub_hex,
                    pct
                )?;
            }
        }
        Ok(())
    };

    let rec_sub = format!(
        "Macro F1: {:.2}%  |  Balanced Acc: {:.2}%  |  Overall Acc: {:.2}%",
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0
    );
    draw_matrix(
        24,
        128,
        "1. Recording-Level Confusion Matrix (Cấp Độ Trái / File)",
        &rec_sub,
        rec,
    )?;

    let tap_sub = format!(
        "Macro F1: {:.2}%  |  Balanced Acc: {:.2}%  |  Overall Acc: {:.2}%",
        tap.macro_f1 * 100.0,
        tap.balanced_accuracy * 100.0,
        tap.overall_accuracy * 100.0
    );
    draw_matrix(
        616,
        128,
        "2. Tap-Level Confusion Matrix (Cấp Độ Từng Cú Gõ 0.8s)",
        &tap_sub,
        tap,
    )?;

    // Bottom Panel: Per-Class Precision / Recall / F1 Summary Table
    writeln!(
        s,
        r##"  <rect x="24" y="574" width="1152" height="164" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>"##
    )?;
    writeln!(
        s,
        r##"  <text x="48" y="606" fill="#0F172A" font-size="16" font-weight="700">3. Chỉ Số Chi Tiết Từng Lớp Độ Chín Trên Tập Test (Recording-Level Per-Class Precision / Recall / F1-Score)</text>"##
    )?;

    for (c, &cname) in classes.iter().enumerate() {
        let bx = 48 + (c as i32) * 376;
        let by = 622;
        let support: usize = rec.confusion[c].iter().sum();
        let p = rec.per_class_precision[c] * 100.0;
        let r = rec.per_class_recall[c] * 100.0;
        let f1 = rec.per_class_f1[c] * 100.0;

        writeln!(
            s,
            r##"  <rect x="{}" y="{}" width="352" height="96" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>"##,
            bx, by
        )?;
        writeln!(
            s,
            r##"  <text x="{}" y="{}" fill="#0F172A" font-size="15" font-weight="700">Lớp: {} (Support: {} mẫu)</text>"##,
            bx + 16,
            by + 26,
            cname,
            support
        )?;
        writeln!(
            s,
            r##"  <text x="{}" y="{}" fill="#334155" font-size="13" font-weight="600">Precision: {:.1}%   |   Recall: {:.1}%   |   F1: {:.1}%</text>"##,
            bx + 16,
            by + 50,
            p,
            r,
            f1
        )?;
        writeln!(
            s,
            r##"  <rect x="{}" y="{}" width="320" height="12" rx="6" fill="#E2E8F0"/>"##,
            bx + 16,
            by + 66
        )?;
        let bar_w = ((f1 / 100.0) * 320.0).round() as i32;
        writeln!(
            s,
            r##"  <rect x="{}" y="{}" width="{}" height="12" rx="6" fill="#2563EB"/>"##,
            bx + 16,
            by + 66,
            bar_w.max(4)
        )?;
    }

    writeln!(s, "</svg>")?;
    fs::write(svg_path, s)
        .with_context(|| format!("Failed to write SVG to {}", svg_path.display()))?;
    Ok(())
}
