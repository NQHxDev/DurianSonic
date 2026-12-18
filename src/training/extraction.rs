//! Layer 1: DSP tap extraction and minority oversampling.
//!
//! This module provides functions to extract tap samples from audio waveforms using
//! onset detection, with train-only minority class oversampling for class balance.

use std::path::Path;

use anyhow::{Context, Result};
use tracing::warn;

use crate::dataset::{AudioMetadataRecord, RipenessLabel};
use crate::dsp::{
    build_mel_filterbank, decode_audio_to_mono, detect_onset_centers, extract_tap_features,
    normalize_peak, ImpulseConfig, SpectrogramConfig,
};

use super::types::TapSample;

/// Extract tap samples from a single waveform with train-only minority oversampling.
///
/// # Train-Only Onset-Window Minority Oversampling
/// - `is_train=false` (Val/Test): 1x canonical window per peak, zero augmentation
/// - `is_train=true` (Train):
///   - Unripe: 1x canonical
///   - Ripe: 2x (1 canonical + 1 replica with jitter+noise+SpecAugment)
///   - Overripe: 3x (1 canonical + 2 replicas with jitter+tilt+SpecAugment)
///
/// # Zero-Onset Fallback
/// If `detect_onset_centers` returns 0 peaks, extracts 1 canonical 0.8s window
/// at max-RMS frame and logs a warning.
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::extract_tap_samples_from_waveform;
/// use durian_sonic::config::DspConfig;
/// use durian_sonic::dsp::build_mel_filterbank;
/// use durian_sonic::dataset::RipenessLabel;
///
/// let samples = vec![0.0; 50_000];
/// let dsp_cfg = DspConfig::default();
/// let mel_basis = build_mel_filterbank(22_050, 1024, 128, 50.0, 8000.0);
///
/// let taps = extract_tap_samples_from_waveform(
///     &samples,
///     1,
///     1,
///     RipenessLabel::Ripe,
///     &dsp_cfg,
///     &mel_basis,
///     true,
/// );
/// ```
pub fn extract_tap_samples_from_waveform(
    samples: &[f32],
    fruit_id: u32,
    sample_num: u32,
    label: RipenessLabel,
    dsp_config: &crate::config::DspConfig,
    mel_basis: &ndarray::Array2<f32>,
    is_train: bool,
) -> Vec<TapSample> {
    let impulse_cfg = ImpulseConfig::from(dsp_config);
    let spec_cfg = SpectrogramConfig::from(dsp_config);
    let mut centers = detect_onset_centers(samples, &impulse_cfg);

    // Keep at most the top-12 highest-RMS onset peaks per recording (in chronological order)
    // to reject low-energy handling/ambient noise bumps in ~31s recordings and match the
    // ~12 taps/recording design specification (~3,370 canonical taps on iPhone).
    const MAX_TAPS_PER_RECORDING: usize = 12;
    if centers.len() > MAX_TAPS_PER_RECORDING {
        let pre_len = impulse_cfg.pre_onset_samples();
        let mut scored_centers: Vec<(usize, f32)> = centers
            .into_iter()
            .map(|c| {
                let start = c.saturating_sub(pre_len / 2);
                let end = (c + pre_len).min(samples.len());
                let slice = &samples[start..end];
                let rms = if slice.is_empty() {
                    0.0
                } else {
                    (slice.iter().map(|&x| x * x).sum::<f32>() / slice.len() as f32).sqrt()
                };
                (c, rms)
            })
            .collect();
        scored_centers.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored_centers.truncate(MAX_TAPS_PER_RECORDING);
        scored_centers.sort_by_key(|&(c, _)| c);
        centers = scored_centers.into_iter().map(|(c, _)| c).collect();
    }

    // Zero-onset fallback: extract 1 canonical window at max-RMS frame
    if centers.is_empty() {
        warn!(
            "Recording sample_num={} has 0 detected onset peaks, using max-RMS fallback",
            sample_num
        );

        let win_len = impulse_cfg.window_samples();
        if samples.len() < win_len {
            centers.push(samples.len() / 2);
        } else {
            // Find max-RMS 256-sample frame
            let frame_size = 256;
            let mut max_rms = 0.0;
            let mut max_idx = 0;
            for i in (0..samples.len().saturating_sub(frame_size)).step_by(frame_size) {
                let rms: f32 = samples[i..i + frame_size]
                    .iter()
                    .map(|&x| x * x)
                    .sum::<f32>()
                    / frame_size as f32;
                if rms > max_rms {
                    max_rms = rms;
                    max_idx = i + frame_size / 2;
                }
            }
            centers.push(max_idx);
        }
    }

    let max_jitter_samples = (0.025 * impulse_cfg.target_sr as f32).round() as usize; // 551 samples at 22,050 Hz
    let win_len = impulse_cfg.window_samples();
    let pre_len = impulse_cfg.pre_onset_samples();

    let mut result = Vec::new();

    for (tap_index, &center_sample) in centers.iter().enumerate() {
        // Determine replication count based on class
        let replicas = if is_train {
            match label {
                RipenessLabel::Unripe => 1,
                RipenessLabel::Ripe => 2,
                RipenessLabel::Overripe => 3,
            }
        } else {
            1 // Val/Test: strictly 1x canonical, zero augmentation
        };

        for replica_idx in 0..replicas {
            let feats = if replica_idx == 0 {
                // Canonical window (unaugmented)
                let raw_start = center_sample.saturating_sub(pre_len);
                let window = if samples.len() < win_len {
                    let copy_start = raw_start.min(samples.len());
                    let available = samples.len() - copy_start;
                    let mut padded = vec![0.0; win_len];
                    padded[..available].copy_from_slice(&samples[copy_start..]);
                    normalize_peak(&padded)
                } else {
                    let start = raw_start.min(samples.len() - win_len);
                    normalize_peak(&samples[start..start + win_len])
                };
                extract_tap_features(&window, &spec_cfg, mel_basis)
            } else {
                // Minority oversampled replica: For now, extract from slightly jittered window
                // TODO: Re-enable apply_onset_jitter and add_background_noise when available
                // Broader cross-device augmentations (spectral tilt, noise-floor/gating, SpecAugment)
                // are applied symmetrically to all 3 classes on-the-fly during training.
                match label {
                    RipenessLabel::Ripe | RipenessLabel::Overripe => {
                        // Temporary: use same window with small offset instead of jitter
                        let offset =
                            (replica_idx as isize * 100).min(max_jitter_samples as isize) as usize;
                        let jittered_center = center_sample
                            .saturating_add(offset)
                            .min(samples.len().saturating_sub(1));
                        let raw_start = jittered_center.saturating_sub(pre_len);
                        let window = if samples.len() < win_len {
                            let copy_start = raw_start.min(samples.len());
                            let available = samples.len() - copy_start;
                            let mut padded = vec![0.0; win_len];
                            padded[..available].copy_from_slice(&samples[copy_start..]);
                            normalize_peak(&padded)
                        } else {
                            let start = raw_start.min(samples.len() - win_len);
                            normalize_peak(&samples[start..start + win_len])
                        };
                        extract_tap_features(&window, &spec_cfg, mel_basis)
                    }
                    RipenessLabel::Unripe => unreachable!("Unripe only has 1 replica"),
                }
            };

            // Flatten mel_spec in row-major order
            let mel_data: Vec<f32> = feats.mel_spec.iter().copied().collect();

            result.push(TapSample {
                fruit_id,
                sample_num,
                tap_index,
                mel_data,
                physics_feats: feats.physics_features,
                label,
            });
        }
    }

    result
}

/// Extract tap samples from a dataset split with precomputed Mel filterbank.
///
/// Precomputes `mel_basis` once before iterating over all recordings for efficiency.
///
/// # Arguments
///
/// * `records` - Metadata records for the split
/// * `audio_dir` - Directory containing audio files
/// * `impulse_cfg` - Impulse detection configuration
/// * `spec_cfg` - Spectrogram configuration
/// * `is_train` - Whether to apply train-only minority oversampling
///
/// # Returns
///
/// Vector of all extracted TapSamples preserving fruit_id disjointness
pub fn extract_dataset_tap_samples(
    records: &[AudioMetadataRecord],
    audio_dir: &Path,
    dsp_config: &crate::config::DspConfig,
    is_train: bool,
) -> Result<Vec<TapSample>> {
    let impulse_cfg = ImpulseConfig::from(dsp_config);
    let spec_cfg = SpectrogramConfig::from(dsp_config);

    // Precompute mel_basis once
    let mel_basis = build_mel_filterbank(
        spec_cfg.sample_rate,
        spec_cfg.n_fft,
        spec_cfg.n_mels,
        spec_cfg.fmin,
        spec_cfg.fmax,
    );

    let mut all_samples = Vec::new();
    let total_files = records.len();
    let split_label = if is_train {
        "Train (oversampled)"
    } else {
        "Eval (canonical)   "
    };
    let start_time = std::time::Instant::now();

    for (file_idx, record) in records.iter().enumerate() {
        let audio_path = audio_dir.join(&record.filename);
        let waveform = decode_audio_to_mono(&audio_path, impulse_cfg.target_sr)
            .with_context(|| format!("Failed to decode {}", audio_path.display()))?;

        // Parse ripeness string to RipenessLabel enum
        let label = match record.ripeness.to_lowercase().as_str() {
            "unripe" => RipenessLabel::Unripe,
            "ripe" => RipenessLabel::Ripe,
            "overripe" => RipenessLabel::Overripe,
            _ => anyhow::bail!("Invalid ripeness label: {}", record.ripeness),
        };

        let taps = extract_tap_samples_from_waveform(
            &waveform,
            record.fruit_id,
            record.sample_num,
            label,
            dsp_config,
            &mel_basis,
            is_train,
        );

        all_samples.extend(taps);

        use std::io::Write;
        print!(
            "\r      Extracting {}: {:3}/{:3} files ({:4} taps) [{:.1}s]",
            split_label,
            file_idx + 1,
            total_files,
            all_samples.len(),
            start_time.elapsed().as_secs_f32()
        );
        let _ = std::io::stdout().flush();
    }

    if total_files > 0 {
        tracing::debug!("Extraction complete");
    }

    Ok(all_samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{build_mel_filterbank, SpectrogramConfig};

    #[test]
    fn test_extract_tap_samples_train_vs_eval_mode() {
        let dsp_config = crate::config::DspConfig::default();
        let spec_cfg = SpectrogramConfig::from(&dsp_config);
        let mel_basis = build_mel_filterbank(
            spec_cfg.sample_rate,
            spec_cfg.n_fft,
            spec_cfg.n_mels,
            spec_cfg.fmin,
            spec_cfg.fmax,
        );

        // Create synthetic waveform with 3 clear peaks
        let sr = dsp_config.sample_rate;
        let duration_samples = (sr as f32 * 2.5) as usize; // 2.5 seconds
        let mut waveform = vec![0.0f32; duration_samples];

        // Insert 3 impulse peaks at 0.5s, 1.0s, 1.5s intervals
        let peak_positions = vec![
            (sr as f32 * 0.5) as usize,
            (sr as f32 * 1.0) as usize,
            (sr as f32 * 1.5) as usize,
        ];

        for &pos in &peak_positions {
            if pos < waveform.len() {
                waveform[pos] = 0.9;
                // Add some decay
                for j in 1..100 {
                    if pos + j < waveform.len() {
                        waveform[pos + j] = 0.9 * (-(j as f32) / 50.0).exp();
                    }
                }
            }
        }

        // Test each ripeness class
        for (label, expected_train_multiplier) in [
            (RipenessLabel::Unripe, 1),
            (RipenessLabel::Ripe, 2),
            (RipenessLabel::Overripe, 3),
        ] {
            // Eval mode: should return exactly K samples (no oversampling)
            let eval_samples = extract_tap_samples_from_waveform(
                &waveform,
                1,
                1,
                label,
                &dsp_config,
                &mel_basis,
                false, // is_train=false
            );

            // Train mode: should return K * multiplier samples
            let train_samples = extract_tap_samples_from_waveform(
                &waveform,
                1,
                1,
                label,
                &dsp_config,
                &mel_basis,
                true, // is_train=true
            );

            // Verify eval mode returns unaugmented samples only
            assert!(
                !eval_samples.is_empty(),
                "Should extract at least 1 tap for {:?}",
                label
            );
            let num_onsets = eval_samples.len();

            // Verify train mode applies correct multiplier
            assert_eq!(
                train_samples.len(),
                num_onsets * expected_train_multiplier,
                "Train mode should produce {}x samples for {:?}",
                expected_train_multiplier,
                label
            );

            // Verify all samples have correct metadata
            for sample in &train_samples {
                assert_eq!(sample.fruit_id, 1);
                assert_eq!(sample.sample_num, 1);
                assert_eq!(sample.label, label);
                assert_eq!(sample.mel_data.len(), 16_384);
                assert_eq!(sample.physics_feats.len(), 4);
            }
        }
    }

    #[test]
    fn test_extract_tap_samples_zero_onset_fallback() {
        let dsp_config = crate::config::DspConfig::default();
        let spec_cfg = SpectrogramConfig::from(&dsp_config);
        let mel_basis = build_mel_filterbank(
            spec_cfg.sample_rate,
            spec_cfg.n_fft,
            spec_cfg.n_mels,
            spec_cfg.fmin,
            spec_cfg.fmax,
        );

        // Create waveform with no clear peaks (white noise below threshold)
        let duration_samples = dsp_config.sample_rate; // 1 second
        let waveform: Vec<f32> = (0..duration_samples)
            .map(|i| (i as f32 * 0.001).sin() * 0.01)
            .collect(); // Very weak signal

        // Test eval mode (is_train=false): should produce exactly 1 canonical sample
        let samples_eval = extract_tap_samples_from_waveform(
            &waveform,
            99,
            42,
            RipenessLabel::Ripe,
            &dsp_config,
            &mel_basis,
            false, // is_train=false
        );

        // Should use max-RMS fallback and extract exactly 1 canonical sample
        assert_eq!(
            samples_eval.len(),
            1,
            "Zero-onset fallback in eval mode should produce exactly 1 sample"
        );

        let sample = &samples_eval[0];
        assert_eq!(sample.fruit_id, 99);
        assert_eq!(sample.sample_num, 42);
        assert_eq!(sample.tap_index, 0);
        assert_eq!(sample.mel_data.len(), 16_384);

        // Verify mel_data is in [0.0, 1.0] bounds
        for &val in &sample.mel_data {
            assert!(
                (0.0..=1.0).contains(&val),
                "mel_data value {} must be in [0.0, 1.0]",
                val
            );
        }

        // Verify physics_feats is in [0.0, 1.0] bounds
        for &val in &sample.physics_feats {
            assert!(
                (0.0..=1.0).contains(&val),
                "physics_feats value {} must be in [0.0, 1.0]",
                val
            );
        }

        // Test train mode with different classes to verify minority oversampling multipliers
        for (label, expected_multiplier) in [
            (RipenessLabel::Unripe, 1),
            (RipenessLabel::Ripe, 2),
            (RipenessLabel::Overripe, 3),
        ] {
            let samples_train = extract_tap_samples_from_waveform(
                &waveform,
                99,
                42,
                label,
                &dsp_config,
                &mel_basis,
                true, // is_train=true
            );

            assert_eq!(
                samples_train.len(),
                expected_multiplier,
                "Zero-onset fallback in train mode should produce {}x samples for {:?}",
                expected_multiplier,
                label
            );

            // Verify all samples have correct bounds
            for sample in &samples_train {
                for &val in &sample.mel_data {
                    assert!((0.0..=1.0).contains(&val), "mel_data must be in [0.0, 1.0]");
                }
                for &val in &sample.physics_feats {
                    assert!(
                        (0.0..=1.0).contains(&val),
                        "physics_feats must be in [0.0, 1.0]"
                    );
                }
            }
        }
    }
}
