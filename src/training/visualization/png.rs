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

/// Renders a 1200×760 RGB bitmap dashboard with both Recording-Level and Tap-Level
/// 3x3 Confusion Matrices, then encodes it as a valid PNG file.
#[allow(clippy::too_many_arguments)]
pub fn render_confusion_matrix_png(
    outcome: &TrainingOutcome,
    platform_name: &str,
    png_path: &Path,
) -> Result<()> {
    let width = 1200usize;
    let height = 760usize;
    let mut pixels = vec![[248u8, 250, 252]; width * height]; // #F8FAFC background

    fn fill_rect(
        buf: &mut [[u8; 3]],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        color: [u8; 3],
    ) {
        let x_end = (x0 + w).min(width);
        let y_end = (y0 + h).min(height);
        for y in y0.min(height)..y_end {
            let row_offset = y * width;
            for x in x0.min(width)..x_end {
                buf[row_offset + x] = color;
            }
        }
    }

    fn stroke_rect(
        buf: &mut [[u8; 3]],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        thickness: usize,
        color: [u8; 3],
    ) {
        fill_rect(buf, width, height, x0, y0, w, thickness, color);
        fill_rect(
            buf,
            width,
            height,
            x0,
            (y0 + h).saturating_sub(thickness),
            w,
            thickness,
            color,
        );
        fill_rect(buf, width, height, x0, y0, thickness, h, color);
        fill_rect(
            buf,
            width,
            height,
            (x0 + w).saturating_sub(thickness),
            y0,
            thickness,
            h,
            color,
        );
    }

    fn draw_text(
        buf: &mut [[u8; 3]],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        text: &str,
        scale: usize,
        color: [u8; 3],
    ) {
        let char_step = 6 * scale;
        for (idx, ch) in text.chars().enumerate() {
            let cx = x0 + idx * char_step;
            let bitmap = glyph_5x7(ch);
            for (row_idx, &row_bits) in bitmap.iter().enumerate() {
                for col_idx in 0..5 {
                    if (row_bits >> (4 - col_idx)) & 1 == 1 {
                        fill_rect(
                            buf,
                            width,
                            height,
                            cx + col_idx * scale,
                            y0 + row_idx * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
        }
    }

    fn draw_text_centered(
        buf: &mut [[u8; 3]],
        width: usize,
        height: usize,
        center_x: usize,
        y0: usize,
        text: &str,
        scale: usize,
        color: [u8; 3],
    ) {
        let total_w = text.chars().count() * (6 * scale);
        let x0 = center_x.saturating_sub(total_w / 2);
        draw_text(buf, width, height, x0, y0, text, scale, color);
    }

    let rec = &outcome.test_evaluation.recording_level;
    let tap = &outcome.test_evaluation.tap_level;
    let classes = ["UNRIPE", "RIPE", "OVERRIPE"];

    // Header Banner
    fill_rect(&mut pixels, width, height, 24, 20, 1152, 88, [15, 23, 42]);
    let header_title = format!("DURIANSONIC - CONFUSION MATRIX ({})", platform_name);
    draw_text(
        &mut pixels,
        width,
        height,
        48,
        36,
        &header_title,
        3,
        [255, 255, 255],
    );
    let header_sub = format!(
        "BEST EPOCH: {}/{} | REC MACRO F1: {:.1}% | BALANCED ACC: {:.1}% | OVERALL ACC: {:.1}%",
        outcome.best_epoch,
        outcome.epochs_run,
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0
    );
    draw_text(
        &mut pixels,
        width,
        height,
        48,
        74,
        &header_sub,
        2,
        [148, 163, 184],
    );

    // Draw a 3x3 confusion matrix panel
    let mut draw_panel =
        |x0: usize, y0: usize, title: &str, sub: &str, report: &EvaluationReport| {
            fill_rect(
                &mut pixels,
                width,
                height,
                x0,
                y0,
                560,
                430,
                [255, 255, 255],
            );
            stroke_rect(
                &mut pixels,
                width,
                height,
                x0,
                y0,
                560,
                430,
                2,
                [203, 213, 225],
            );
            draw_text(
                &mut pixels,
                width,
                height,
                x0 + 20,
                y0 + 20,
                title,
                2,
                [15, 23, 42],
            );
            draw_text(
                &mut pixels,
                width,
                height,
                x0 + 20,
                y0 + 44,
                sub,
                2,
                [100, 116, 139],
            );

            draw_text_centered(
                &mut pixels,
                width,
                height,
                x0 + 330,
                y0 + 74,
                "PREDICTED CLASS",
                2,
                [51, 65, 85],
            );

            for (c, &cname) in classes.iter().enumerate() {
                let cx = x0 + 192 + c * 125;
                draw_text_centered(
                    &mut pixels,
                    width,
                    height,
                    cx,
                    y0 + 98,
                    cname,
                    2,
                    [15, 23, 42],
                );
            }

            for (r, &rname) in classes.iter().enumerate() {
                let ry = y0 + 120 + r * 94;
                let row_sum: usize = report.confusion[r].iter().sum();
                let denom = row_sum.max(1) as f32;

                draw_text(
                    &mut pixels,
                    width,
                    height,
                    x0 + 16,
                    ry + 24,
                    rname,
                    2,
                    [15, 23, 42],
                );
                let n_str = format!("(N={})", row_sum);
                draw_text(
                    &mut pixels,
                    width,
                    height,
                    x0 + 16,
                    ry + 46,
                    &n_str,
                    2,
                    [100, 116, 139],
                );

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

                    fill_rect(&mut pixels, width, height, cx, ry, 115, 82, bg);
                    stroke_rect(&mut pixels, width, height, cx, ry, 115, 82, 2, border);

                    let count_str = format!("{}", count);
                    draw_text_centered(
                        &mut pixels,
                        width,
                        height,
                        cx + 57,
                        ry + 18,
                        &count_str,
                        3,
                        fg,
                    );
                    let pct_str = format!("{:.1}%", pct);
                    draw_text_centered(
                        &mut pixels,
                        width,
                        height,
                        cx + 57,
                        ry + 52,
                        &pct_str,
                        2,
                        fg,
                    );
                }
            }
        };

    let rec_sub = format!(
        "F1: {:.1}% | BAL ACC: {:.1}% | ACC: {:.1}%",
        rec.macro_f1 * 100.0,
        rec.balanced_accuracy * 100.0,
        rec.overall_accuracy * 100.0
    );
    draw_panel(24, 124, "1. RECORDING-LEVEL MATRIX (FRUIT)", &rec_sub, rec);

    let tap_sub = format!(
        "F1: {:.1}% | BAL ACC: {:.1}% | ACC: {:.1}%",
        tap.macro_f1 * 100.0,
        tap.balanced_accuracy * 100.0,
        tap.overall_accuracy * 100.0
    );
    draw_panel(616, 124, "2. TAP-LEVEL MATRIX (0.8S TAPS)", &tap_sub, tap);

    // Bottom Per-Class Summary Panel
    fill_rect(
        &mut pixels,
        width,
        height,
        24,
        570,
        1152,
        166,
        [255, 255, 255],
    );
    stroke_rect(
        &mut pixels,
        width,
        height,
        24,
        570,
        1152,
        166,
        2,
        [203, 213, 225],
    );
    draw_text(
        &mut pixels,
        width,
        height,
        44,
        588,
        "3. PER-CLASS PRECISION / RECALL / F1-SCORE (TEST SET RECORDING-LEVEL)",
        2,
        [15, 23, 42],
    );

    for (c, &cname) in classes.iter().enumerate() {
        let bx = 44 + c * 376;
        let by = 618;
        let support: usize = rec.confusion[c].iter().sum();
        let p = rec.per_class_precision[c] * 100.0;
        let r = rec.per_class_recall[c] * 100.0;
        let f1 = rec.per_class_f1[c] * 100.0;

        fill_rect(&mut pixels, width, height, bx, by, 356, 98, [248, 250, 252]);
        stroke_rect(
            &mut pixels,
            width,
            height,
            bx,
            by,
            356,
            98,
            2,
            [226, 232, 240],
        );
        let title_str = format!("{} (N={})", cname, support);
        draw_text(
            &mut pixels,
            width,
            height,
            bx + 16,
            by + 16,
            &title_str,
            2,
            [15, 23, 42],
        );
        let metrics_str = format!("P:{:.0}% R:{:.0}% F1:{:.1}%", p, r, f1);
        draw_text(
            &mut pixels,
            width,
            height,
            bx + 16,
            by + 42,
            &metrics_str,
            2,
            [51, 65, 85],
        );

        fill_rect(
            &mut pixels,
            width,
            height,
            bx + 16,
            by + 70,
            320,
            14,
            [226, 232, 240],
        );
        let bar_w = ((f1 / 100.0) * 320.0).round() as usize;
        fill_rect(
            &mut pixels,
            width,
            height,
            bx + 16,
            by + 70,
            bar_w.clamp(4, 320),
            14,
            [37, 99, 235],
        );
    }

    encode_rgb_png(png_path, width as u32, height as u32, &pixels)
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
