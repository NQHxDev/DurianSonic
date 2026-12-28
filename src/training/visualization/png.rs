//! Layer 1: Rasterized PNG confusion matrix renderer.
//!
//! This module provides pure-Rust PNG encoding and bitmap text rendering for
//! dual-level confusion matrix dashboards. All text is rendered using a 5x7
//! ASCII bitmap font (imported from `super::fonts`), with no external font
//! dependencies.

use std::path::Path;

use anyhow::{Context, Result};

use super::super::types::{EvaluationReport, TrainingOutcome};
use super::fonts::glyph_5x7;

const CLASS_LABELS: [&str; 3] = ["UNRIPE", "RIPE", "OVERRIPE"];

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    const fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }
}

struct RgbCanvas {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 3]>,
}

impl RgbCanvas {
    fn new(width: usize, height: usize, background: [u8; 3]) -> Self {
        Self {
            width,
            height,
            pixels: vec![background; width * height],
        }
    }

    fn fill_rect(&mut self, rect: Rect, color: [u8; 3]) {
        let x_end = (rect.x + rect.w).min(self.width);
        let y_end = (rect.y + rect.h).min(self.height);
        for y in rect.y.min(self.height)..y_end {
            let row_offset = y * self.width;
            for x in rect.x.min(self.width)..x_end {
                self.pixels[row_offset + x] = color;
            }
        }
    }

    fn stroke_rect(&mut self, rect: Rect, thickness: usize, color: [u8; 3]) {
        self.fill_rect(Rect::new(rect.x, rect.y, rect.w, thickness), color);
        self.fill_rect(
            Rect::new(
                rect.x,
                (rect.y + rect.h).saturating_sub(thickness),
                rect.w,
                thickness,
            ),
            color,
        );
        self.fill_rect(Rect::new(rect.x, rect.y, thickness, rect.h), color);
        self.fill_rect(
            Rect::new(
                (rect.x + rect.w).saturating_sub(thickness),
                rect.y,
                thickness,
                rect.h,
            ),
            color,
        );
    }

    fn draw_text(&mut self, x0: usize, y0: usize, text: &str, scale: usize, color: [u8; 3]) {
        let char_step = 6 * scale;
        for (idx, ch) in text.chars().enumerate() {
            let cx = x0 + idx * char_step;
            let bitmap = glyph_5x7(ch);
            for (row_idx, &row_bits) in bitmap.iter().enumerate() {
                for col_idx in 0..5 {
                    if (row_bits >> (4 - col_idx)) & 1 == 1 {
                        self.fill_rect(
                            Rect::new(cx + col_idx * scale, y0 + row_idx * scale, scale, scale),
                            color,
                        );
                    }
                }
            }
        }
    }

    fn draw_text_centered(
        &mut self,
        center_x: usize,
        y0: usize,
        text: &str,
        scale: usize,
        color: [u8; 3],
    ) {
        let total_w = text.chars().count() * (6 * scale);
        let x0 = center_x.saturating_sub(total_w / 2);
        self.draw_text(x0, y0, text, scale, color);
    }

    fn draw_confusion_panel(
        &mut self,
        x0: usize,
        y0: usize,
        title: &str,
        sub: &str,
        report: &EvaluationReport,
    ) {
        let panel_rect = Rect::new(x0, y0, 560, 430);
        self.fill_rect(panel_rect, [255, 255, 255]);
        self.stroke_rect(panel_rect, 2, [203, 213, 225]);
        self.draw_text(x0 + 20, y0 + 20, title, 2, [15, 23, 42]);
        self.draw_text(x0 + 20, y0 + 44, sub, 2, [100, 116, 139]);
        self.draw_text_centered(x0 + 330, y0 + 74, "PREDICTED CLASS", 2, [51, 65, 85]);

        for (c, &cname) in CLASS_LABELS.iter().enumerate() {
            let cx = x0 + 192 + c * 125;
            self.draw_text_centered(cx, y0 + 98, cname, 2, [15, 23, 42]);
        }

        for (r, &rname) in CLASS_LABELS.iter().enumerate() {
            let ry = y0 + 120 + r * 94;
            let row_sum: usize = report.confusion[r].iter().sum();
            let denom = row_sum.max(1) as f32;

            self.draw_text(x0 + 16, ry + 24, rname, 2, [15, 23, 42]);
            let n_str = format!("(N={})", row_sum);
            self.draw_text(x0 + 16, ry + 46, &n_str, 2, [100, 116, 139]);

            for (c, &count) in report.confusion[r].iter().enumerate() {
                let cx = x0 + 135 + c * 125;
                let pct = (count as f32 / denom) * 100.0;
                let ratio = (count as f32 / denom).clamp(0.0, 1.0);

                let (bg, fg, border) = if r == c {
                    if ratio >= 0.65 {
                        ([16, 185, 129], [255, 255, 255], [5, 150, 105])
                    } else if ratio >= 0.35 {
                        ([52, 211, 153], [6, 78, 59], [16, 185, 129])
                    } else {
                        ([167, 243, 208], [6, 78, 59], [52, 211, 153])
                    }
                } else if count == 0 {
                    ([248, 250, 252], [148, 163, 184], [226, 232, 240])
                } else if ratio >= 0.35 {
                    ([254, 205, 211], [136, 19, 55], [253, 164, 175])
                } else {
                    ([254, 243, 199], [120, 53, 15], [253, 230, 138])
                };

                let cell_rect = Rect::new(cx, ry, 115, 82);
                self.fill_rect(cell_rect, bg);
                self.stroke_rect(cell_rect, 2, border);

                let count_str = format!("{}", count);
                self.draw_text_centered(cx + 57, ry + 18, &count_str, 3, fg);
                let pct_str = format!("{:.1}%", pct);
                self.draw_text_centered(cx + 57, ry + 52, &pct_str, 2, fg);
            }
        }
    }
}

/// Renders a 1200×760 RGB bitmap dashboard with both Recording-Level and Tap-Level
/// 3x3 Confusion Matrices, then encodes it as a valid PNG file.
pub fn render_confusion_matrix_png(
    outcome: &TrainingOutcome,
    platform_name: &str,
    png_path: &Path,
) -> Result<()> {
    let mut canvas = RgbCanvas::new(1200, 760, [248, 250, 252]); // #F8FAFC background

    let rec = &outcome.test_evaluation.recording_level;
    let tap = &outcome.test_evaluation.tap_level;

    // Header Banner
    canvas.fill_rect(Rect::new(24, 20, 1152, 88), [15, 23, 42]);
    let header_title = format!("DURIANSONIC - CONFUSION MATRIX ({})", platform_name);
    canvas.draw_text(48, 36, &header_title, 3, [255, 255, 255]);
    let header_sub = format!(
        "BEST EPOCH: {}/{} | REC MACRO F1: {:.1}% | BALANCED ACC: {:.1}% | OVERALL ACC: {:.1}%",
        outcome.best_epoch,
        outcome.epochs_run,
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0
    );
    canvas.draw_text(48, 74, &header_sub, 2, [148, 163, 184]);

    let rec_sub = format!(
        "F1: {:.1}% | BAL ACC: {:.1}% | ACC: {:.1}%",
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0
    );
    canvas.draw_confusion_panel(24, 124, "1. RECORDING-LEVEL MATRIX (FRUIT)", &rec_sub, rec);

    let tap_sub = format!(
        "F1: {:.1}% | BAL ACC: {:.1}% | ACC: {:.1}%",
        tap.macro_f1 * 100.0,
        tap.balanced_accuracy * 100.0,
        tap.overall_accuracy * 100.0
    );
    canvas.draw_confusion_panel(616, 124, "2. TAP-LEVEL MATRIX (0.8S TAPS)", &tap_sub, tap);

    // Bottom Per-Class Summary Panel
    let summary_rect = Rect::new(24, 570, 1152, 166);
    canvas.fill_rect(summary_rect, [255, 255, 255]);
    canvas.stroke_rect(summary_rect, 2, [203, 213, 225]);
    canvas.draw_text(
        44,
        588,
        "3. PER-CLASS PRECISION / RECALL / F1-SCORE (TEST SET RECORDING-LEVEL)",
        2,
        [15, 23, 42],
    );

    for (c, &cname) in CLASS_LABELS.iter().enumerate() {
        let bx = 44 + c * 376;
        let by = 618;
        let support: usize = rec.confusion[c].iter().sum();
        let p = rec.per_class_precision[c] * 100.0;
        let r = rec.per_class_recall[c] * 100.0;
        let f1 = rec.per_class_f1[c] * 100.0;

        let card_rect = Rect::new(bx, by, 356, 98);
        canvas.fill_rect(card_rect, [248, 250, 252]);
        canvas.stroke_rect(card_rect, 2, [226, 232, 240]);
        let title_str = format!("{} (N={})", cname, support);
        canvas.draw_text(bx + 16, by + 16, &title_str, 2, [15, 23, 42]);
        let metrics_str = format!("P:{:.0}% R:{:.0}% F1:{:.1}%", p, r, f1);
        canvas.draw_text(bx + 16, by + 42, &metrics_str, 2, [51, 65, 85]);

        canvas.fill_rect(Rect::new(bx + 16, by + 70, 320, 14), [226, 232, 240]);
        let bar_w = ((f1 / 100.0) * 320.0).round() as usize;
        canvas.fill_rect(
            Rect::new(bx + 16, by + 70, bar_w.clamp(4, 320), 14),
            [37, 99, 235],
        );
    }

    encode_rgb_png(
        png_path,
        canvas.width as u32,
        canvas.height as u32,
        &canvas.pixels,
    )
}

/// Pure-Rust valid PNG encoder for RGB pixel buffers.
fn encode_rgb_png(path: &Path, width: u32, height: u32, pixels: &[[u8; 3]]) -> Result<()> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn write_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let row_bytes = (width as usize) * 3 + 1;
    let mut raw_scanlines = Vec::with_capacity(row_bytes * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        let row_start = y * (width as usize);
        for pixel in &pixels[row_start..row_start + (width as usize)] {
            raw_scanlines.extend_from_slice(pixel);
        }
    }

    let mut zlib_data = Vec::with_capacity(raw_scanlines.len() + 256);
    zlib_data.push(0x78);
    zlib_data.push(0x01);

    let chunks: Vec<&[u8]> = raw_scanlines.chunks(65_535).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        zlib_data.push(if is_last { 0x01 } else { 0x00 });
        let len = chunk.len() as u16;
        let nlen = !len;
        zlib_data.extend_from_slice(&len.to_le_bytes());
        zlib_data.extend_from_slice(&nlen.to_le_bytes());
        zlib_data.extend_from_slice(chunk);
    }

    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in &raw_scanlines {
        a = (a + byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    let adler = (b << 16) | a;
    zlib_data.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib_data.len() + 128);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);
    ihdr.push(2);
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &zlib_data);
    write_chunk(&mut png, b"IEND", &[]);

    std::fs::write(path, png)
        .with_context(|| format!("Failed to write PNG to {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::PlatformTarget;
    use crate::training::types::{DualLevelEvaluation, EvaluationReport};
    use std::path::PathBuf;
    use tempfile::tempdir;

    fn ieee_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    #[test]
    fn test_render_confusion_matrix_png_valid_chunks_and_zero_matrix() {
        let dir = tempdir().unwrap();
        let out_path = dir.path().join("cm.png");

        let zero_report = EvaluationReport {
            confusion: [[0; 3]; 3],
            macro_f1: 0.0,
            balanced_accuracy: 0.0,
            overall_accuracy: 0.0,
            per_class_precision: [0.0; 3],
            per_class_recall: [0.0; 3],
            per_class_f1: [0.0; 3],
            critical_fp_ripe_rate: 0.0,
        };
        let zero_eval = DualLevelEvaluation {
            tap_level: zero_report.clone(),
            recording_level: zero_report,
        };
        let outcome = TrainingOutcome {
            platform: PlatformTarget::Android,
            class_weights: [1.0, 1.0, 1.0],
            best_epoch: 1,
            epochs_run: 1,
            best_val_recording_macro_f1: 0.0,
            artifact_path: PathBuf::from("model_epoch_1.mpk"),
            artifact_size_bytes: 0,
            val_evaluation: zero_eval.clone(),
            test_evaluation: zero_eval,
            epoch_history: vec![],
            test_predictions: vec![],
            report_files: vec![],
            init_mode: "random_init".to_string(),
            pretrained_source: None,
            split_seed: 42,
            train_fruit_ids: vec![],
            val_fruit_ids: vec![],
            test_fruit_ids: vec![],
            excluded_fruit_ids: vec![],
        };

        render_confusion_matrix_png(&outcome, "Test Platform", &out_path)
            .expect("Zero confusion matrix PNG render must succeed");

        let bytes = std::fs::read(&out_path).unwrap();
        assert!(bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));

        // Walk every PNG chunk and verify CRC32 integrity + IHDR dimensions (1200x760).
        let mut cursor = 8usize;
        let mut saw_ihdr = false;
        let mut saw_idat = false;
        let mut saw_iend = false;

        while cursor + 12 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
            let chunk_type = &bytes[cursor + 4..cursor + 8];
            let data_start = cursor + 8;
            let data_end = data_start + len;
            let stored_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
            let computed_crc = ieee_crc32(&bytes[cursor + 4..data_end]);
            assert_eq!(
                stored_crc, computed_crc,
                "Chunk {:?} CRC mismatch",
                chunk_type
            );

            match chunk_type {
                b"IHDR" => {
                    saw_ihdr = true;
                    let width =
                        u32::from_be_bytes(bytes[data_start..data_start + 4].try_into().unwrap());
                    let height = u32::from_be_bytes(
                        bytes[data_start + 4..data_start + 8].try_into().unwrap(),
                    );
                    assert_eq!((width, height), (1200, 760));
                }
                b"IDAT" => saw_idat = true,
                b"IEND" => saw_iend = true,
                _ => {}
            }
            cursor = data_end + 4;
        }

        assert_eq!(cursor, bytes.len());
        assert!(saw_ihdr && saw_idat && saw_iend);
    }
}
