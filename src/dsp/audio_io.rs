//! Multi-format audio decoding and anti-aliased mono sample-rate conversion.
//!
//! Layer 0 standalone base stage (zero intra-DSP production dependencies).

use anyhow::{anyhow, Context, Result};
use std::path::Path;

/// Resample mono audio from source to target sample rate.
///
/// Uses rubato FFT resampling with anti-aliasing filter and automatic
/// startup delay trimming. Identity passthrough when src_sr == target_sr.
///
/// # Arguments
///
/// * `samples` - Input mono waveform
/// * `src_sr` - Source sample rate (must be > 0)
/// * `target_sr` - Target sample rate (must be > 0)
///
/// # Returns
///
/// Resampled waveform with length round(N_src * target_sr / src_sr)
///
/// # Errors
///
/// Returns error if samples is empty, or if src_sr or target_sr is 0
///
/// # Examples
///
/// ```
/// use durian_sonic::dsp::resample_mono;
///
/// let samples = vec![0.5, -0.3, 0.8];
/// let resampled = resample_mono(&samples, 22_050, 22_050).unwrap();
/// assert_eq!(resampled.len(), samples.len());
/// ```
pub fn resample_mono(samples: &[f32], src_sr: u32, target_sr: u32) -> Result<Vec<f32>> {
    anyhow::ensure!(!samples.is_empty(), "Input samples cannot be empty");
    anyhow::ensure!(src_sr > 0, "Source sample rate must be > 0");
    anyhow::ensure!(target_sr > 0, "Target sample rate must be > 0");

    if src_sr == target_sr {
        return Ok(samples.to_vec());
    }

    use rubato::{audioadapter_buffers::direct::InterleavedSlice, Fft, FixedSync, Resampler};

    let mut resampler = Fft::<f32>::new(
        src_sr as usize,
        target_sr as usize,
        1024,
        1,
        FixedSync::Both,
    )
    .context("Failed to create FFT resampler")?;

    let input_adapter = InterleavedSlice::new(samples, 1, samples.len())
        .context("Failed to create input adapter")?;

    let output = resampler
        .process_all(&input_adapter, samples.len(), None)
        .context("Failed to resample audio")?;

    let expected_len =
        ((samples.len() as f64) * (target_sr as f64) / (src_sr as f64)).round() as usize;
    let mut resampled = output.take_data();

    if resampled.len() > expected_len {
        resampled.truncate(expected_len);
    } else if resampled.len() < expected_len {
        resampled.resize(expected_len, 0.0);
    }

    Ok(resampled)
}

/// Decode multi-format audio file to mono at target sample rate.
///
/// Supports iPhone .m4a (AAC-LC in ISO/MP4) and Android .wav (16-bit PCM Stereo 48kHz)
/// via symphonia. Multi-channel frames are downmixed to mono by arithmetic mean.
///
/// # Arguments
///
/// * `path` - Path to audio file
/// * `target_sr` - Target mono sample rate (must be > 0)
///
/// # Returns
///
/// Mono waveform at target_sr Hz
///
/// # Errors
///
/// Returns error if target_sr is 0, file does not exist, codec is unsupported,
/// or decoded stream is empty
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::dsp::decode_audio_to_mono;
/// use std::path::Path;
///
/// let samples = decode_audio_to_mono(
///     Path::new("data/sound_iphone/durian_001_unripe_iphone.m4a"),
///     22_050
/// ).unwrap();
/// assert!(!samples.is_empty());
/// ```
pub fn decode_audio_to_mono(path: &Path, target_sr: u32) -> Result<Vec<f32>> {
    anyhow::ensure!(target_sr > 0, "Target sample rate must be > 0");

    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open audio file: {}", path.display()))?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .with_context(|| format!("Failed to probe audio format: {}", path.display()))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("No default audio track found in '{}'", path.display()))?;

    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .ok_or_else(|| anyhow!("No codec parameters available in '{}'", path.display()))?;

    let audio_params = codec_params
        .audio()
        .ok_or_else(|| anyhow!("Not an audio codec in '{}'", path.display()))?;

    let src_sr = audio_params
        .sample_rate
        .ok_or_else(|| anyhow!("Unknown source sample rate in '{}'", path.display()))?;

    anyhow::ensure!(
        src_sr > 0,
        "Source sample rate must be > 0 in '{}'",
        path.display()
    );

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .with_context(|| format!("Failed to create audio decoder for '{}'", path.display()))?;

    let mut mono_samples = Vec::new();
    let mut interleaved_buf = Vec::new();

    while let Some(packet) = format
        .next_packet()
        .with_context(|| format!("Failed to read audio packet from '{}'", path.display()))?
    {
        if packet.track_id != track_id {
            continue;
        }

        let decoded = decoder
            .decode(&packet)
            .with_context(|| format!("Failed to decode audio packet from '{}'", path.display()))?;

        interleaved_buf.clear();
        decoded.copy_to_vec_interleaved(&mut interleaved_buf);

        let channels = decoded.spec().channels().count();
        anyhow::ensure!(
            channels > 0,
            "Decoded audio packet in '{}' reports 0 channels",
            path.display()
        );

        if channels == 1 {
            mono_samples.extend_from_slice(&interleaved_buf);
        } else {
            for chunk in interleaved_buf.chunks(channels) {
                let mono_sample: f32 = chunk.iter().sum::<f32>() / channels as f32;
                mono_samples.push(mono_sample);
            }
        }
    }

    anyhow::ensure!(
        !mono_samples.is_empty(),
        "Decoded audio stream is empty in '{}'",
        path.display()
    );

    if src_sr == target_sr {
        Ok(mono_samples)
    } else {
        resample_mono(&mono_samples, src_sr, target_sr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_mono_identity_passthrough() {
        let samples = vec![0.5, -0.3, 0.8, -0.2, 0.1];
        let result = resample_mono(&samples, 22_050, 22_050).unwrap();
        assert_eq!(result.len(), samples.len());
        assert_eq!(result, samples);
    }

    #[test]
    fn test_resample_mono_downsample_48k_to_22k() {
        let sr_src = 48_000;
        let sr_target = 22_050;
        let duration = 0.1;
        let freq = 440.0;

        let n_src = (sr_src as f32 * duration) as usize;
        let samples: Vec<f32> = (0..n_src)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr_src as f32).sin())
            .collect();

        let result = resample_mono(&samples, sr_src, sr_target).unwrap();

        let expected_len = ((n_src as f64) * (sr_target as f64) / (sr_src as f64)).round() as usize;
        assert_eq!(result.len(), expected_len);

        for &val in &result {
            assert!(val.is_finite());
        }

        // Constitution §III: verify the 440 Hz sinusoid frequency content survives 48k -> 22.05k resampling
        // via Goertzel/DFT magnitude at 440 Hz vs off-frequency 1000 Hz on the steady-state interior.
        let interior = &result[200..result.len().saturating_sub(200)];
        let dft_mag = |target_hz: f32| -> f32 {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (i, &x) in interior.iter().enumerate() {
                let angle = 2.0 * std::f32::consts::PI * target_hz * i as f32 / sr_target as f32;
                re += x * angle.cos();
                im -= x * angle.sin();
            }
            (re * re + im * im).sqrt() / interior.len() as f32
        };
        let mag_440 = dft_mag(440.0);
        let mag_1000 = dft_mag(1000.0);
        assert!(
            mag_440 > 0.4 && mag_440 > mag_1000 * 10.0,
            "440 Hz signal should be preserved after resampling (mag_440={}, mag_1000={})",
            mag_440,
            mag_1000
        );
    }

    #[test]
    fn test_resample_mono_downsample_44k_to_22k() {
        let sr_src = 44_100;
        let sr_target = 22_050;
        let samples: Vec<f32> = (0..4410).map(|i| (i as f32 / 100.0).sin()).collect();

        let result = resample_mono(&samples, sr_src, sr_target).unwrap();
        let expected_len =
            ((samples.len() as f64) * (sr_target as f64) / (sr_src as f64)).round() as usize;

        assert_eq!(result.len(), expected_len);
        for &val in &result {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_resample_mono_error_empty_input() {
        let empty: Vec<f32> = vec![];
        let result = resample_mono(&empty, 48_000, 22_050);
        assert!(result.is_err());
    }

    #[test]
    fn test_resample_mono_error_zero_src_sr() {
        let samples = vec![0.5, 0.3, 0.1];
        let result = resample_mono(&samples, 0, 22_050);
        assert!(result.is_err());
    }

    #[test]
    fn test_resample_mono_error_zero_target_sr() {
        let samples = vec![0.5, 0.3, 0.1];
        let result = resample_mono(&samples, 48_000, 0);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_audio_to_mono_error_zero_target_sr() {
        let result = decode_audio_to_mono(
            Path::new("data/sound_iphone/durian_001_unripe_iphone.m4a"),
            0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_audio_to_mono_error_nonexistent_file() {
        let result = decode_audio_to_mono(Path::new("nonexistent_file.m4a"), 22_050);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_audio_to_mono_error_corrupted_file() {
        use std::io::Write;
        let temp_dir = tempfile::tempdir().unwrap();
        let corrupted_path = temp_dir.path().join("corrupted.wav");

        let mut file = std::fs::File::create(&corrupted_path).unwrap();
        file.write_all(b"not a valid audio file").unwrap();

        let result = decode_audio_to_mono(&corrupted_path, 22_050);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_audio_to_mono_iphone_m4a() {
        let path = Path::new("data/sound_iphone/durian_001_unripe_iphone.m4a");
        if !path.exists() {
            return;
        }

        let result = decode_audio_to_mono(path, 22_050);
        assert!(result.is_ok());

        let samples = result.unwrap();
        assert!(!samples.is_empty());

        for &val in &samples {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_decode_audio_to_mono_android_wav() {
        let path = Path::new("data/sound_android/durian_001_unripe_android.wav");
        if !path.exists() {
            return;
        }

        let result = decode_audio_to_mono(path, 22_050);
        assert!(result.is_ok());

        let samples = result.unwrap();
        assert!(!samples.is_empty());

        for &val in &samples {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_decode_stereo_arithmetic_mean_downmix() {
        let path = Path::new("data/sound_android/durian_001_unripe_android.wav");
        if !path.exists() {
            return;
        }

        let mono = decode_audio_to_mono(path, 22_050).unwrap();

        assert!(!mono.is_empty());
        for &sample in &mono {
            assert!(sample.is_finite());
            assert!((-1.0..=1.0).contains(&sample));
        }
    }

    #[test]
    fn test_decode_audio_to_mono_zero_sample_stream_error() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        let mut temp_file = NamedTempFile::new().unwrap();

        let mut wav_data = Vec::new();
        wav_data.extend_from_slice(b"RIFF");
        wav_data.extend_from_slice(&36u32.to_le_bytes());
        wav_data.extend_from_slice(b"WAVE");
        wav_data.extend_from_slice(b"fmt ");
        wav_data.extend_from_slice(&16u32.to_le_bytes());
        wav_data.extend_from_slice(&1u16.to_le_bytes());
        wav_data.extend_from_slice(&1u16.to_le_bytes());
        wav_data.extend_from_slice(&22_050u32.to_le_bytes());
        wav_data.extend_from_slice(&88_200u32.to_le_bytes());
        wav_data.extend_from_slice(&4u16.to_le_bytes());
        wav_data.extend_from_slice(&32u16.to_le_bytes());
        wav_data.extend_from_slice(b"data");
        wav_data.extend_from_slice(&0u32.to_le_bytes());

        temp_file.write_all(&wav_data).unwrap();
        temp_file.flush().unwrap();

        let result = decode_audio_to_mono(temp_file.path(), 22_050);
        assert!(
            result.is_err(),
            "Should return error for 0-sample audio stream"
        );
    }

    #[test]
    fn test_decode_synthetic_stereo_wav_arithmetic_mean_downmix() {
        use std::io::Write;
        use tempfile::Builder;

        let mut temp_file = Builder::new().suffix(".wav").tempfile().unwrap();
        let num_frames: usize = 64;
        let data_bytes = (num_frames * 2 * 2) as u32;

        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // Stereo
        wav.extend_from_slice(&22_050u32.to_le_bytes());
        wav.extend_from_slice(&(22_050u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());

        // Left = +16384 (~+0.5), Right = -8192 (~-0.25) -> mean = +4096 / 32768 = +0.125
        for _ in 0..num_frames {
            wav.extend_from_slice(&16_384i16.to_le_bytes());
            wav.extend_from_slice(&(-8_192i16).to_le_bytes());
        }

        temp_file.write_all(&wav).unwrap();
        temp_file.flush().unwrap();

        let mono = decode_audio_to_mono(temp_file.path(), 22_050).unwrap();
        assert_eq!(mono.len(), num_frames);
        for &s in &mono {
            assert!(
                (s - 0.125).abs() < 1e-3,
                "Expected stereo arithmetic mean ~0.125, got {}",
                s
            );
        }
    }
}
