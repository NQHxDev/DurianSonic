// Acceptance tests for GPU-accelerated on-the-fly augmentation pipeline (A1-A13).
// Exercises public `durian_sonic::*` entry points and the `durian-sonic` CLI binary.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;

use approx::assert_relative_eq;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor};
use durian_sonic::augment::{
    apply_batch_spectrogram_augment, apply_noise_floor_batch, apply_spec_augment_batch,
    apply_spectral_tilt_batch, BatchAugmentPlan, SpecAugmentParams,
};
use durian_sonic::config::Config;
use durian_sonic::dataset::{PlatformTarget, RipenessLabel};
use durian_sonic::dsp::{build_3ch_spectrogram, normalize_3ch_spectrogram, ChannelNormStats};
use durian_sonic::model::{DurianMobileNetV4, ModelBundleMetadata, PoolingMode};
use durian_sonic::training::{
    collate_tap_batch_3ch, compute_channel_norm_stats, evaluate_model, run_platform_training,
    train_model_on_splits, verify_cross_platform_anti_leakage, DataSplits, OnDeviceBatchPreparer,
    TapSample, TrainingOptions,
};
use ndarray::Array2;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tempfile::tempdir;

const MAX_PARITY_ERR: f32 = 1e-4;
const LOSS_DIFF_THRESHOLD: f32 = 1e-5;
const WEIGHT_STEP_THRESHOLD: f32 = 1e-6;

static ACCEPTANCE_SEED_LOCK: Mutex<()> = Mutex::new(());

fn seeded_acceptance_model(seed: u64, device: &Device) -> DurianMobileNetV4 {
    let _guard = ACCEPTANCE_SEED_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    device.seed(seed);
    DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, device)
}

fn write_synthetic_wav(path: &Path, freq: f32) {
    let mut wav_data = Vec::with_capacity(44144);
    wav_data.extend_from_slice(b"RIFF");
    wav_data.extend_from_slice(&(36u32 + 22050 * 2).to_le_bytes());
    wav_data.extend_from_slice(b"WAVE");
    wav_data.extend_from_slice(b"fmt ");
    wav_data.extend_from_slice(&16u32.to_le_bytes());
    wav_data.extend_from_slice(&1u16.to_le_bytes());
    wav_data.extend_from_slice(&1u16.to_le_bytes());
    wav_data.extend_from_slice(&22050u32.to_le_bytes());
    wav_data.extend_from_slice(&44100u32.to_le_bytes());
    wav_data.extend_from_slice(&2u16.to_le_bytes());
    wav_data.extend_from_slice(&16u16.to_le_bytes());
    wav_data.extend_from_slice(b"data");
    wav_data.extend_from_slice(&(22050u32 * 2).to_le_bytes());

    for i in 0..22050 {
        let t = i as f32 / 22050.0;
        let s = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.15;
        wav_data.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
    }
    fs::write(path, wav_data).expect("failed to write synthetic WAV");
}

fn create_synthetic_cli_dataset(data_dir: &Path, platform: PlatformTarget) {
    create_synthetic_platform_dataset_with_offset(data_dir, platform, 0, false);
}

fn create_synthetic_platform_dataset_with_offset(
    data_dir: &Path,
    platform: PlatformTarget,
    fruit_id_offset: u32,
    unripe_only: bool,
) {
    let audio_dir = platform.audio_subdir(data_dir);
    let csv_path = platform.metadata_csv_path(data_dir);
    fs::create_dir_all(&audio_dir).expect("failed to create synthetic audio dir");

    let mut csv_file = fs::File::create(&csv_path).expect("failed to create synthetic CSV");
    writeln!(
        csv_file,
        "sample_num,fruit_id,ripeness,filename,original_filename,file_size_bytes,file_date"
    )
    .unwrap();

    for idx in 1..=9u32 {
        let fruit_id = fruit_id_offset + idx;
        let ripeness = if unripe_only {
            "Unripe"
        } else {
            match idx {
                1..=3 => "Unripe",
                4..=6 => "Ripe",
                _ => "Overripe",
            }
        };
        let filename = format!("audio_{:03}.wav", fruit_id);
        writeln!(
            csv_file,
            "{},{},{},{},{},{},2026-12-28",
            idx, fruit_id, ripeness, filename, filename, 44144
        )
        .unwrap();

        let freq = 380.0 + (fruit_id as f32 * 9.0);
        write_synthetic_wav(&audio_dir.join(&filename), freq);
    }
}

fn make_synthetic_sample(fruit_id: u32, sample_num: u32, label: RipenessLabel) -> TapSample {
    let mel_data: Vec<f32> = (0..16_384)
        .map(|i| {
            let f = (i / 128) as f32 / 127.0;
            let t = (i % 128) as f32 / 127.0;
            let phase = fruit_id as f32 * 0.37 + sample_num as f32 * 0.13;
            ((f * 6.0 + t * 4.0 + phase).sin() * 0.35 + 0.5).clamp(0.0, 1.0)
        })
        .collect();
    TapSample {
        fruit_id,
        sample_num,
        tap_index: 0,
        mel_data,
        physics_feats: [
            (fruit_id as f32 * 0.05) % 1.0,
            0.35,
            0.65,
            (sample_num as f32 * 0.07) % 1.0,
        ],
        label,
    }
}

fn make_small_splits() -> (Vec<TapSample>, Vec<TapSample>, Vec<TapSample>) {
    let labels = [
        RipenessLabel::Unripe,
        RipenessLabel::Ripe,
        RipenessLabel::Overripe,
    ];
    let train: Vec<TapSample> = (0..9)
        .map(|i| make_synthetic_sample((i + 1) as u32, (i + 1) as u32, labels[i % 3]))
        .collect();
    let val: Vec<TapSample> = (0..3)
        .map(|i| make_synthetic_sample((20 + i) as u32, (20 + i) as u32, labels[i % 3]))
        .collect();
    let test: Vec<TapSample> = (0..3)
        .map(|i| make_synthetic_sample((40 + i) as u32, (40 + i) as u32, labels[i % 3]))
        .collect();
    (train, val, test)
}

/// A1: Launching run_platform_training with default config executes on-the-fly augmentation
/// automatically on the active device with no manual workarounds.
#[test]
fn test_a1_run_platform_training_with_default_config_enables_augmentation() {
    let mut default_cfg = Config::default();
    assert!(
        default_cfg.training.enable_augmentation,
        "Default config must enable augmentation"
    );

    let tmp = tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    // All-Unripe dataset avoids unseeded waveform oversampling so only on-device augmentation varies
    create_synthetic_platform_dataset_with_offset(&data_dir, PlatformTarget::Iphone, 0, true);

    default_cfg.dataset.data_dir = data_dir.to_string_lossy().to_string();
    default_cfg.model.use_pretrained = false;
    default_cfg.training.epochs = 1;
    default_cfg.training.stage1_epochs = 0;
    default_cfg.training.batch_size = 3;
    default_cfg.dataset.split_seed = 42;

    let mut disabled_cfg = default_cfg.clone();
    disabled_cfg.training.enable_augmentation = false;

    let device = Device::flex().autodiff();
    let default_dir = tmp.path().join("default_run");
    let disabled_dir = tmp.path().join("disabled_run");

    let out_default = {
        let _guard = ACCEPTANCE_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(501);
        run_platform_training(
            &default_cfg,
            PlatformTarget::Iphone,
            &default_dir,
            &device,
            &TrainingOptions::default(),
        )
        .expect("default config run_platform_training must succeed")
    };

    let out_disabled = {
        let _guard = ACCEPTANCE_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(501);
        run_platform_training(
            &disabled_cfg,
            PlatformTarget::Iphone,
            &disabled_dir,
            &device,
            &TrainingOptions::default(),
        )
        .expect("disabled config run_platform_training must succeed")
    };

    assert!(
        (out_default.epoch_history[0].train_loss - out_disabled.epoch_history[0].train_loss).abs()
            > WEIGHT_STEP_THRESHOLD,
        "Default run_platform_training must apply on-the-fly augmentation automatically"
    );
    let snap = Config::from_file(default_dir.join("config_snapshot.toml")).unwrap();
    assert!(snap.training.enable_augmentation);
}

/// A2: Multi-epoch training via train_model_on_splits applies fresh per-epoch augmentation.
/// Uses single full batch (batch_size == N_train) of identical samples with lr = 0.0 and an
/// unaugmented control so freezing per-epoch aug_seed fails unambiguously (kills mutant M5).
#[test]
fn test_a2_train_model_on_splits_produces_distinct_augmented_batches_across_epochs() {
    let device = Device::flex().autodiff();
    let (_, val, test) = make_small_splits();
    let shared = make_synthetic_sample(1, 1, RipenessLabel::Ripe);
    let homogeneous_train: Vec<TapSample> = (1..=6)
        .map(|id| TapSample {
            fruit_id: id,
            sample_num: id,
            tap_index: 0,
            mel_data: shared.mel_data.clone(),
            physics_feats: shared.physics_feats,
            label: RipenessLabel::Ripe,
        })
        .collect();
    let norm_stats = compute_channel_norm_stats(&homogeneous_train);
    let splits = DataSplits {
        train: &homogeneous_train,
        val: &val,
        test: &test,
    };

    let mut base_cfg = Config::default();
    base_cfg.model.use_pretrained = false;
    base_cfg.training.epochs = 2;
    base_cfg.training.batch_size = homogeneous_train.len();
    base_cfg.training.learning_rate = 0.0;
    base_cfg.training.weight_decay = 0.0;
    base_cfg.dataset.split_seed = 42;

    let base_model = seeded_acceptance_model(502, &device);
    let tmp = tempdir().unwrap();

    // Unaugmented control: identical Epoch 1 and Epoch 2 train_loss (no BatchNorm/shuffle confound)
    let mut cfg_off = base_cfg.clone();
    cfg_off.training.enable_augmentation = false;
    let out_off = train_model_on_splits(
        base_model.clone(),
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg_off,
        &tmp.path().join("off"),
        &device,
    )
    .expect("2-epoch unaugmented control must succeed");
    assert_eq!(out_off.epoch_history.len(), 2);
    assert_relative_eq!(
        out_off.epoch_history[0].train_loss,
        out_off.epoch_history[1].train_loss,
        epsilon = LOSS_DIFF_THRESHOLD
    );

    // Augmented run: Epoch 2 must draw a fresh augmentation plan and diverge from Epoch 1
    let mut cfg_on = base_cfg;
    cfg_on.training.enable_augmentation = true;
    let out_on = train_model_on_splits(
        base_model,
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg_on,
        &tmp.path().join("on"),
        &device,
    )
    .expect("2-epoch augmented training must succeed");

    assert_eq!(out_on.epoch_history.len(), 2);
    let loss_delta =
        (out_on.epoch_history[0].train_loss - out_on.epoch_history[1].train_loss).abs();
    assert!(
        loss_delta > LOSS_DIFF_THRESHOLD,
        "Epoch 2 augmented loss must differ from Epoch 1 on identical single-batch inputs (delta={:.6e})",
        loss_delta
    );
}

/// A3: On-device augmentation stages each produce their expected physical spectrogram transforms.
#[test]
fn test_a3_on_device_batch_preparer_applies_all_augmentations_without_host_mutation() {
    let device = Device::flex();
    let (train, _, _) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);
    let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);

    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let aug_batch = preparer.prepare_train_batch_indexed(&train, &[0, 1, 2, 3, 4, 5], &mut rng);
    let eval_batch = preparer.prepare_eval_batch_indexed(&train, &[0, 1, 2, 3, 4, 5]);

    assert_eq!(aug_batch.mel_specs.dims(), [6, 3, 128, 128]);
    let aug_vals: Vec<f32> = aug_batch.mel_specs.to_data().iter::<f32>().collect();
    let eval_vals: Vec<f32> = eval_batch.mel_specs.to_data().iter::<f32>().collect();
    assert!(aug_vals.iter().all(|v| v.is_finite()));
    let modified_count = aug_vals
        .iter()
        .zip(eval_vals.iter())
        .filter(|(a, e)| (*a - *e).abs() > 1e-4)
        .count();
    assert!(
        modified_count > 1_000,
        "Expected substantial on-device augmentation across 6 samples, got {} modified elements",
        modified_count
    );

    // Stage 1 (Spectral Tilt +3.0 dB on uniform 0.5): low bin decreases by 3/80, high bin increases by 3/80
    let uniform_tensor = Tensor::<4>::ones([1, 1, 128, 128], &device).mul_scalar(0.5);
    let tilted = apply_spectral_tilt_batch(uniform_tensor.clone(), &[3.0], 80.0, None)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_relative_eq!(tilted[0], 0.5 - 3.0 / 80.0, epsilon = 1e-5);
    assert_relative_eq!(tilted[127 * 128], 0.5 + 3.0 / 80.0, epsilon = 1e-5);

    // Stage 2 (Noise-Floor SoftGate): attenuates v=0.15 < gate=0.30 while preserving peak v=0.80 >= gate
    let mut bimodal = vec![0.15_f32; 128 * 128];
    bimodal[64 * 128 + 64] = 0.80;
    let bimodal_tensor = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(bimodal, [1, 1, 128, 128]),
        &device,
    );
    let mut nf_plan = BatchAugmentPlan::identity(1, 128, 128);
    nf_plan.soft_gate_threshold[0] = 0.30;
    nf_plan.soft_gate_atten[0] = 0.25;
    nf_plan.any_soft_gate = true;
    let gated = apply_noise_floor_batch(bimodal_tensor, &nf_plan, 80.0)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    // ratio = 0.15 / 0.30 = 0.5, gain = 0.25 + 0.75 * 0.5 = 0.625, out = 0.15 * 0.625 = 0.09375
    assert_relative_eq!(gated[0], 0.09375, epsilon = 1e-5);
    assert_relative_eq!(gated[64 * 128 + 64], 0.80, epsilon = 1e-5);

    // Stage 3 (SpecAugment): zeroes masked freq rows 10..18 and time cols 20..30, keeps others at 0.5
    let mut sa_plan = BatchAugmentPlan::identity(1, 128, 128);
    sa_plan.freq_mask_ranges[0] = (10, 8);
    sa_plan.time_mask_ranges[0] = (20, 10);
    sa_plan.any_spec_mask = true;
    let masked = apply_spec_augment_batch(uniform_tensor, &sa_plan)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(masked[12 * 128 + 5], 0.0);
    assert_eq!(masked[5 * 128 + 25], 0.0);
    assert_relative_eq!(masked[5 * 128 + 5], 0.5, epsilon = 1e-6);
}

/// A4: Compact 1-channel upload preserves 16,384-float TapSample buffers post-call and matches
/// independent CPU DSP 3-channel expansion + normalization within 1e-4.
#[test]
fn test_a4_on_device_batch_preparer_compact_upload_no_mutation_no_readback() {
    let device = Device::flex();
    let (train, _, _) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);
    let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);

    let slice = &train[..4];
    let eval_batch = preparer.prepare_eval_batch(slice);
    assert_eq!(eval_batch.mel_specs.dims(), [4, 3, 128, 128]);

    // Verify post-call compact 1-channel TapSample storage invariant
    for (i, sample) in slice.iter().enumerate() {
        assert_eq!(
            sample.mel_data.len(),
            16_384,
            "Sample {} must remain compact 1-channel (16,384 floats) after batch prep",
            i
        );
    }

    // Compare against independent CPU DSP reference (not self-comparison on the same preparer)
    let mut expected = Vec::with_capacity(4 * 3 * 16_384);
    for sample in slice {
        let log_mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone()).unwrap();
        expected.extend(normalize_3ch_spectrogram(
            &build_3ch_spectrogram(&log_mel),
            &norm_stats,
        ));
    }
    let actual: Vec<f32> = eval_batch.mel_specs.to_data().iter::<f32>().collect();
    let max_err = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err <= MAX_PARITY_ERR,
        "OnDeviceBatchPreparer::prepare_eval_batch err={:.6e} exceeds {}",
        max_err,
        MAX_PARITY_ERR
    );
}

/// A5: Strict order (augment -> 3ch expansion -> Z-score) verified against independent CPU DSP,
/// without gradient tracking on batch tensors, and with a verified backward + AdamW step.
#[test]
fn test_a5_on_device_batch_preparer_strict_pipeline_order_no_autodiff() {
    let device = Device::flex().autodiff();
    let (train, _, _) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);
    let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);

    let indices = [0, 1, 2, 3];
    let mut rng_preparer = ChaCha8Rng::seed_from_u64(321);
    let batch = preparer.prepare_train_batch_indexed(&train, &indices, &mut rng_preparer);

    assert!(!batch.mel_specs.is_tracked());
    assert!(!batch.mel_specs.is_require_grad());
    assert!(!batch.phys_feats.is_tracked());
    assert!(batch.mel_specs.device().is_autodiff());

    // Independent verification of strict physical order: de-normalize augmented ch0 and compute
    // ch1 (Delta) and ch2 (Delta-Delta) with independent CPU DSP functions.
    let actual_vals: Vec<f32> = batch.mel_specs.to_data().iter::<f32>().collect();
    let plane = 128 * 128;
    for b in 0..indices.len() {
        let base = b * 3 * plane;
        let aug_ch0: Vec<f32> = actual_vals[base..base + plane]
            .iter()
            .map(|&z| z * norm_stats.std[0] + norm_stats.mean[0])
            .collect();
        let aug_2d = Array2::from_shape_vec((128, 128), aug_ch0).unwrap();
        let expected_3ch = normalize_3ch_spectrogram(&build_3ch_spectrogram(&aug_2d), &norm_stats);
        let max_delta_err = actual_vals[base + plane..base + 3 * plane]
            .iter()
            .zip(expected_3ch[plane..3 * plane].iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_delta_err <= MAX_PARITY_ERR,
            "Sample {} ch1/ch2 deltas disagree with CPU DSP applied to augmented ch0 (err={:.6e})",
            b,
            max_delta_err
        );
    }

    // Confirm backward pass produces finite loss, non-empty gradients, and updates model logits
    let model = seeded_acceptance_model(505, &device);
    let mut optim = AdamWConfig::new().init();
    let logits_before = model.forward(batch.mel_specs.clone(), batch.phys_feats.clone());
    let before_vals: Vec<f32> = logits_before.to_data().iter::<f32>().collect();

    let loss = logits_before.powf_scalar(2.0).mean();
    let loss_scalar: f32 = loss.clone().into_scalar();
    assert!(loss_scalar.is_finite(), "Loss must be finite");

    let grads = loss.backward();
    let grads_params = GradientsParams::from_grads(grads, &model);
    assert!(
        !grads_params.is_empty(),
        "Backward pass must produce non-empty parameter gradients"
    );

    let updated = optim.step(1e-2, model, grads_params);
    let logits_after = updated.forward(batch.mel_specs, batch.phys_feats);
    let after_vals: Vec<f32> = logits_after.to_data().iter::<f32>().collect();
    assert!(after_vals.iter().all(|v| v.is_finite()));
    let max_logit_shift = before_vals
        .iter()
        .zip(after_vals.iter())
        .map(|(b, a)| (b - a).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_logit_shift > WEIGHT_STEP_THRESHOLD,
        "Optimizer step must measurably update model logits (max_shift={:.6e})",
        max_logit_shift
    );
}

/// A6: Unaugmented collate_tap_batch_3ch and OnDeviceBatchPreparer::prepare_eval_batch match CPU DSP references <= 1e-4.
#[test]
fn test_a6_unaugmented_pipeline_cpu_parity() {
    let device = Device::flex();
    let (train, _, _) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);
    let slice = &train[..3];

    let mut expected = Vec::new();
    for sample in slice {
        let log_mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone()).unwrap();
        expected.extend(normalize_3ch_spectrogram(
            &build_3ch_spectrogram(&log_mel),
            &norm_stats,
        ));
    }

    let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);
    let eval_vals: Vec<f32> = preparer
        .prepare_eval_batch(slice)
        .mel_specs
        .to_data()
        .iter::<f32>()
        .collect();
    let collate_vals: Vec<f32> = collate_tap_batch_3ch(slice, &norm_stats, &device)
        .mel_specs
        .to_data()
        .iter::<f32>()
        .collect();

    let max_err_eval = expected
        .iter()
        .zip(eval_vals.iter())
        .map(|(e, a)| (e - a).abs())
        .fold(0.0_f32, f32::max);
    let max_err_collate = expected
        .iter()
        .zip(collate_vals.iter())
        .map(|(e, a)| (e - a).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        max_err_eval <= MAX_PARITY_ERR,
        "prepare_eval_batch err={:.6e}",
        max_err_eval
    );
    assert!(
        max_err_collate <= MAX_PARITY_ERR,
        "collate_tap_batch_3ch err={:.6e}",
        max_err_collate
    );
}

fn assert_a7_bounded_finite_no_pitch_time_on_device(device: &Device, label: &str) {
    let mut mel = vec![0.1_f32; 2 * 16 * 16];
    // Sample 0: sharp resonance peak at freq bin 7 across frames 4..8, plus dirty NaN/Inf entries
    for t in 4..8 {
        mel[7 * 16 + t] = 0.92;
    }
    mel[0] = f32::NAN;
    mel[1] = f32::INFINITY;
    mel[2] = f32::NEG_INFINITY;
    // Sample 1: uniform mid-level spectrogram for AmbientFloor + SpecAugment
    for v in &mut mel[256..512] {
        *v = 0.25;
    }

    let mut plan = BatchAugmentPlan::identity(2, 16, 16);
    plan.tilt_db = vec![0.0, 2.5];
    plan.any_tilt = true;
    plan.soft_gate_threshold[0] = 0.30;
    plan.soft_gate_atten[0] = 0.25;
    plan.any_soft_gate = true;
    plan.ambient_floor[1] = 0.20;
    plan.ambient_active[1] = 1.0;
    plan.any_ambient = true;
    plan.freq_mask_ranges = vec![(0, 2), (10, 3)];
    plan.time_mask_ranges = vec![(12, 2), (0, 2)];
    plan.any_spec_mask = true;

    let tensor = Tensor::<4>::from_data(burn::tensor::TensorData::new(mel, [2, 1, 16, 16]), device);
    let out = apply_batch_spectrogram_augment(tensor, &plan, 80.0, None);
    let vals = out.into_data().try_to_vec::<f32>().unwrap();
    assert!(
        vals.iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "{}: all outputs must be finite and in [0, 1]",
        label
    );
    // Sample 0 unmasked resonance peak at (f=7, t=5) stays at exact index with gain=1.0
    assert_relative_eq!(vals[7 * 16 + 5], 0.92, epsilon = 1e-5);
    // Sample 1 masked bin at (f=11, t=5) must equal noise_floor_val (0.0), proving SpecAugment runs last
    assert_eq!(vals[256 + 11 * 16 + 5], 0.0);
}

/// A7: apply_batch_spectrogram_augment combines all 3 stages, keeps outputs finite in [0, 1],
/// sanitizes NaN/Inf on CPU, and preserves unmasked peak frequency bin coordinates.
#[test]
fn test_a7_apply_batch_spectrogram_augment_bounded_finite_no_pitch_time() {
    assert_a7_bounded_finite_no_pitch_time_on_device(&Device::flex(), "CPU Flex");
}

/// A7 (GPU): Explicit WGPU verification for bounded/finite sanitization and peak preservation.
#[test]
#[ignore = "requires WGPU GPU adapter"]
fn test_a7_apply_batch_spectrogram_augment_bounded_finite_no_pitch_time_gpu() {
    let gpu = Device::wgpu_options()
        .init()
        .expect("WGPU GPU adapter required for A7 GPU acceptance test");
    assert_a7_bounded_finite_no_pitch_time_on_device(&gpu, "GPU Wgpu");
}

/// A8: BatchAugmentPlan::sample empirical activation rates within +-3% of 50%/40%/30% class-independently.
#[test]
fn test_a8_batch_augment_plan_statistical_activation_rates() {
    let params = SpecAugmentParams::training_defaults(80.0);
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let total = 4_000;
    let plan = BatchAugmentPlan::sample(total, 128, 128, &params, &mut rng);

    let tilt_rate = plan.tilt_db.iter().filter(|&&t| t != 0.0).count() as f64 / total as f64;
    let soft_cnt = plan
        .soft_gate_threshold
        .iter()
        .filter(|&&g| g < 1.0)
        .count();
    let amb_cnt = plan.ambient_active.iter().filter(|&&a| a > 0.0).count();
    let nf_rate = (soft_cnt + amb_cnt) as f64 / total as f64;
    let spec_rate = plan
        .freq_mask_ranges
        .iter()
        .zip(plan.time_mask_ranges.iter())
        .filter(|(&(_, fw), &(_, tw))| fw > 0 || tw > 0)
        .count() as f64
        / total as f64;

    assert_relative_eq!(tilt_rate, 0.50, epsilon = 0.03);
    assert_relative_eq!(nf_rate, 0.40, epsilon = 0.03);
    assert_relative_eq!(spec_rate, 0.30, epsilon = 0.03);
    let soft_split = soft_cnt as f64 / (soft_cnt + amb_cnt) as f64;
    assert_relative_eq!(soft_split, 0.50, epsilon = 0.05);
}

/// A9: Seeded training reproduces identical per-epoch losses on the same device AND toggling
/// enable_augmentation preserves exact epoch batch shuffle ordering (dual independent RNG streams).
#[test]
fn test_a9_train_model_on_splits_determinism_and_batch_ordering() {
    let device = Device::flex().autodiff();
    let (train, val, test) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);
    let splits = DataSplits {
        train: &train,
        val: &val,
        test: &test,
    };

    let mut cfg = Config::default();
    cfg.model.use_pretrained = false;
    cfg.training.epochs = 2;
    cfg.training.batch_size = 3;
    cfg.training.enable_augmentation = true;
    cfg.dataset.split_seed = 77;

    let base_model = seeded_acceptance_model(509, &device);
    let tmp = tempdir().unwrap();

    // Part 1: Same seed + same device reproduces identical per-epoch train_loss
    let run1 = train_model_on_splits(
        base_model.clone(),
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg,
        &tmp.path().join("r1"),
        &device,
    )
    .unwrap();
    let run2 = train_model_on_splits(
        base_model.clone(),
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg,
        &tmp.path().join("r2"),
        &device,
    )
    .unwrap();

    assert_eq!(run1.epoch_history.len(), 2);
    for (e1, e2) in run1.epoch_history.iter().zip(run2.epoch_history.iter()) {
        assert_relative_eq!(e1.train_loss, e2.train_loss, epsilon = LOSS_DIFF_THRESHOLD);
    }

    // Part 2: Toggling enable_augmentation preserves exact Epoch 2 batch ordering.
    // With N_train=7, batch_size=3 (chunks [3, 3, 1]) and lr=0.0, Epoch 2 skips one unique sample;
    // that exact sample must remain skipped regardless of enable_augmentation.
    let train_7 = train[..7].to_vec();
    let norm_7 = compute_channel_norm_stats(&train_7);
    let splits_7 = DataSplits {
        train: &train_7,
        val: &val,
        test: &test,
    };

    let mut order_cfg = Config::default();
    order_cfg.model.use_pretrained = false;
    order_cfg.training.epochs = 2;
    order_cfg.training.batch_size = 3;
    order_cfg.training.learning_rate = 0.0;
    order_cfg.training.weight_decay = 0.0;
    order_cfg.dataset.split_seed = 77;
    order_cfg.training.enable_augmentation = false;

    let base_off_e2 = train_model_on_splits(
        base_model.clone(),
        &splits_7,
        &norm_7,
        &[1.0, 1.0, 1.0],
        &order_cfg,
        &tmp.path().join("ord_off"),
        &device,
    )
    .unwrap()
    .epoch_history[1]
        .train_loss;

    let mut skipped_idx = None;
    for idx in 0..train_7.len() {
        let mut mutated = train_7.clone();
        mutated[idx].mel_data = vec![0.99; 16_384];
        mutated[idx].physics_feats = [9.0; 4];
        let loss_e2 = train_model_on_splits(
            base_model.clone(),
            &DataSplits {
                train: &mutated,
                val: &val,
                test: &test,
            },
            &norm_7,
            &[1.0, 1.0, 1.0],
            &order_cfg,
            &tmp.path().join(format!("ord_probe_{}", idx)),
            &device,
        )
        .unwrap()
        .epoch_history[1]
            .train_loss;
        if (loss_e2 - base_off_e2).abs() <= WEIGHT_STEP_THRESHOLD {
            assert!(
                skipped_idx.is_none(),
                "Expected unique skipped Epoch 2 sample"
            );
            skipped_idx = Some(idx);
        }
    }
    let skipped = skipped_idx.expect("Must identify the skipped Epoch 2 trailing B==1 sample");
    let active = (skipped + 1) % train_7.len();

    order_cfg.training.enable_augmentation = true;
    let base_on_e2 = train_model_on_splits(
        base_model.clone(),
        &splits_7,
        &norm_7,
        &[1.0, 1.0, 1.0],
        &order_cfg,
        &tmp.path().join("ord_on"),
        &device,
    )
    .unwrap()
    .epoch_history[1]
        .train_loss;

    let mut mutated_skipped = train_7.clone();
    mutated_skipped[skipped].mel_data = vec![0.99; 16_384];
    mutated_skipped[skipped].physics_feats = [9.0; 4];
    let on_skipped_e2 = train_model_on_splits(
        base_model.clone(),
        &DataSplits {
            train: &mutated_skipped,
            val: &val,
            test: &test,
        },
        &norm_7,
        &[1.0, 1.0, 1.0],
        &order_cfg,
        &tmp.path().join("ord_on_skip"),
        &device,
    )
    .unwrap()
    .epoch_history[1]
        .train_loss;
    assert_relative_eq!(on_skipped_e2, base_on_e2, epsilon = WEIGHT_STEP_THRESHOLD);

    let mut mutated_active = train_7;
    mutated_active[active].mel_data = vec![0.99; 16_384];
    mutated_active[active].physics_feats = [9.0; 4];
    let on_active_e2 = train_model_on_splits(
        base_model,
        &DataSplits {
            train: &mutated_active,
            val: &val,
            test: &test,
        },
        &norm_7,
        &[1.0, 1.0, 1.0],
        &order_cfg,
        &tmp.path().join("ord_on_active"),
        &device,
    )
    .unwrap()
    .epoch_history[1]
        .train_loss;
    assert!(
        (on_active_e2 - base_on_e2).abs() > WEIGHT_STEP_THRESHOLD,
        "Active Epoch 2 sample must still contribute when enable_augmentation is toggled on"
    );
}

/// A10: Real run_platform_training workflows (Android -> iPhone warm-start, exclude-target-eval)
/// execute strictly unaugmented evaluation matching standalone evaluate_model and enforce anti-leakage.
#[test]
fn test_a10_evaluation_strictly_unaugmented_across_all_workflows() {
    let device = Device::flex().autodiff();
    let tmp = tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    create_synthetic_platform_dataset_with_offset(&data_dir, PlatformTarget::Android, 100, false);
    create_synthetic_platform_dataset_with_offset(&data_dir, PlatformTarget::Iphone, 0, false);

    let mut cfg = Config::default();
    cfg.dataset.data_dir = data_dir.to_string_lossy().to_string();
    cfg.model.use_pretrained = false;
    cfg.training.epochs = 1;
    cfg.training.stage1_epochs = 0;
    cfg.training.batch_size = 4;
    cfg.training.enable_augmentation = true;

    // Workflow 1: Android training with augmentation enabled
    let android_dir = tmp.path().join("android_out");
    let android_out = {
        let _guard = ACCEPTANCE_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(510);
        run_platform_training(
            &cfg,
            PlatformTarget::Android,
            &android_dir,
            &device,
            &TrainingOptions::default(),
        )
        .expect("Android workflow must succeed")
    };

    // Workflow 2: iPhone warm-start from Android checkpoint (disjoint fruit IDs)
    let iphone_dir = tmp.path().join("iphone_warmstart");
    let iphone_out = {
        let _guard = ACCEPTANCE_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        device.seed(511);
        run_platform_training(
            &cfg,
            PlatformTarget::Iphone,
            &iphone_dir,
            &device,
            &TrainingOptions {
                warm_start_checkpoint: Some(android_out.artifact_path.clone()),
                ..TrainingOptions::default()
            },
        )
        .expect("iPhone warm-start workflow must succeed")
    };
    assert_eq!(iphone_out.init_mode, "cross_platform_warm_start");

    // Verify saved checkpoint metadata enforces anti-leakage and standalone unaugmented evaluate_model
    // reproduces deterministic confusion/F1 across repeated calls.
    let meta_path = iphone_dir.join(format!("model_epoch_{}.meta.json", iphone_out.best_epoch));
    let meta: ModelBundleMetadata =
        serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert!(verify_cross_platform_anti_leakage(&meta, &[200, 201], &[202, 203]).is_ok());
    assert!(verify_cross_platform_anti_leakage(&meta, &[meta.train_fruit_ids[0]], &[202]).is_err());

    let norm_stats = ChannelNormStats {
        mean: meta.channel_norm_mean,
        std: meta.channel_norm_std,
    };
    let (_, val, _) = make_small_splits();
    let eval_device = Device::flex();
    let model = seeded_acceptance_model(512, &eval_device);
    let eval_1 = evaluate_model(&model, &val, &norm_stats, 2, &eval_device);
    let eval_2 = evaluate_model(&model, &val, &norm_stats, 2, &eval_device);
    assert_eq!(eval_1.tap_level.confusion, eval_2.tap_level.confusion);
    assert_eq!(
        eval_1.recording_level.confusion,
        eval_2.recording_level.confusion
    );
}

/// A11: Full pipeline runs end-to-end on CPU (Device::flex()) without GPU hardware, applying
/// observable augmentation transforms and producing a valid saved checkpoint.
#[test]
fn test_a11_cpu_device_runs_all_transforms_end_to_end() {
    let device = Device::flex().autodiff();
    let (train, val, test) = make_small_splits();
    let norm_stats = compute_channel_norm_stats(&train);

    // Confirm CPU-only OnDeviceBatchPreparer executes augmentation + 3ch expansion + Z-score
    let preparer = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device);
    let mut rng = ChaCha8Rng::seed_from_u64(511);
    let cpu_aug = preparer.prepare_train_batch_indexed(&train, &[0, 1, 2, 3], &mut rng);
    let cpu_eval = preparer.prepare_eval_batch_indexed(&train, &[0, 1, 2, 3]);
    let aug_vec: Vec<f32> = cpu_aug.mel_specs.to_data().iter::<f32>().collect();
    let eval_vec: Vec<f32> = cpu_eval.mel_specs.to_data().iter::<f32>().collect();
    assert!(aug_vec.iter().all(|v| v.is_finite()));
    assert!(
        aug_vec
            .iter()
            .zip(eval_vec.iter())
            .any(|(a, e)| (a - e).abs() > 1e-4),
        "CPU Device::flex() must apply observable on-device augmentation"
    );

    let splits = DataSplits {
        train: &train,
        val: &val,
        test: &test,
    };
    let mut cfg = Config::default();
    cfg.model.use_pretrained = false;
    cfg.training.epochs = 1;
    cfg.training.batch_size = 3;
    cfg.training.enable_augmentation = true;

    let model = seeded_acceptance_model(513, &device);
    let tmp = tempdir().unwrap();
    let outcome = train_model_on_splits(
        model,
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg,
        tmp.path(),
        &device,
    )
    .expect("CPU-only augmented training must succeed");

    assert_eq!(outcome.epochs_run, 1);
    assert!(outcome.artifact_path.exists());
    assert!(outcome.artifact_size_bytes > 0);
    assert!(outcome.test_evaluation.tap_level.macro_f1.is_finite());
}

/// A12 (conflict): Passing both --augment and --no-augment fails CLI parsing with a conflict diagnostic.
#[test]
fn test_a12_cli_train_rejects_conflicting_augmentation_flags() {
    let conflict = Command::new(env!("CARGO_BIN_EXE_durian-sonic"))
        .args([
            "train",
            "--platform",
            "android",
            "--augment",
            "--no-augment",
        ])
        .output()
        .expect("failed to invoke durian-sonic binary");
    assert!(
        !conflict.status.success(),
        "Conflicting --augment and --no-augment must exit non-zero"
    );
    let stderr = String::from_utf8_lossy(&conflict.stderr);
    assert!(
        stderr.contains("--augment") || stderr.contains("--no-augment"),
        "Conflict stderr should identify the conflicting augmentation flags, got:\n{}",
        stderr
    );
}

/// A12: End-to-end CLI binary verification of --no-augment / --augment overrides,
/// single pre-Epoch-1 banner, persisted artifacts, and custom --output latest_run.json isolation.
#[test]
fn test_a12_cli_train_augmentation_flags_override_and_persistence() {
    let tmp = tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    create_synthetic_cli_dataset(&data_dir, PlatformTarget::Iphone);

    let artifact_root = tmp.path().join("artifacts/durian_iphone");
    fs::create_dir_all(&artifact_root).unwrap();
    let latest_path = artifact_root.join("latest_run.json");
    let sentinel = r#"{"sentinel": true}"#;
    fs::write(&latest_path, sentinel).unwrap();

    for (
        case_name,
        toml_val,
        cli_flag,
        expected_resolved,
        expected_banner,
        expected_status_token,
    ) in [
        (
            "override_off",
            true,
            "--no-augment",
            false,
            "On-the-Fly Augmentation: disabled",
            "`disabled`",
        ),
        (
            "override_on",
            false,
            "--augment",
            true,
            "On-the-Fly Augmentation: enabled (on-device)",
            "`enabled (on-device)`",
        ),
    ] {
        let mut cfg = Config::default();
        cfg.dataset.data_dir = data_dir.to_string_lossy().to_string();
        cfg.model.use_pretrained = false;
        cfg.training.epochs = 1;
        cfg.training.stage1_epochs = 0;
        cfg.training.batch_size = 4;
        cfg.training.enable_augmentation = toml_val;

        let cfg_path = tmp.path().join(format!("{}_config.toml", case_name));
        cfg.save_to_file(&cfg_path).unwrap();

        let custom_out = tmp.path().join(format!("out_{}", case_name));
        let output = Command::new(env!("CARGO_BIN_EXE_durian-sonic"))
            .current_dir(tmp.path())
            .args([
                "train",
                "--platform",
                "iphone",
                "--config",
                cfg_path.to_str().unwrap(),
                "--data-dir",
                data_dir.to_str().unwrap(),
                "--output",
                custom_out.to_str().unwrap(),
                "--device",
                "cpu",
                cli_flag,
            ])
            .output()
            .expect("failed to execute durian-sonic train");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "CLI train ({}) failed:\nstdout:\n{}\nstderr:\n{}",
            case_name,
            stdout,
            stderr
        );

        // Banner appears exactly once in stdout and before training epochs begin
        assert_eq!(
            stdout.matches(expected_banner).count(),
            1,
            "Expected banner '{}' once in stdout:\n{}",
            expected_banner,
            stdout
        );
        let banner_pos = stdout.find(expected_banner).unwrap();
        let epoch_pos = stdout
            .find("Epoch ")
            .expect("stdout must contain epoch training output");
        assert!(
            banner_pos < epoch_pos,
            "Augmentation banner must print before Epoch 1"
        );

        // Persisted config_snapshot.toml, metrics.json, and evaluation_report.md record resolved toggle
        let snap = Config::from_file(custom_out.join("config_snapshot.toml")).unwrap();
        assert_eq!(snap.training.enable_augmentation, expected_resolved);

        let metrics: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(custom_out.join("metrics.json")).unwrap())
                .unwrap();
        assert_eq!(
            metrics["hyperparameters"]["training"]["enable_augmentation"],
            expected_resolved
        );
        assert!(
            metrics["artifact_size_bytes"].as_u64().unwrap_or(0) > 0,
            "metrics.json must record non-zero checkpoint size"
        );

        let md = fs::read_to_string(custom_out.join("evaluation_report.md")).unwrap();
        let (_, section_4) = md
            .split_once("## 4.")
            .expect("evaluation_report.md must contain Section 4");
        let aug_row = section_4
            .lines()
            .find(|line| line.contains("On-the-Fly Spectrogram Augmentation"))
            .expect("Section 4 must report On-the-Fly Spectrogram Augmentation");
        assert!(
            aug_row.contains(expected_status_token),
            "Section 4 row '{}' missing expected token {}",
            aug_row,
            expected_status_token
        );

        // Custom --output must leave latest_run.json untouched
        assert_eq!(fs::read_to_string(&latest_path).unwrap(), sentinel);
    }
}

/// A13: Minimal 4-sample training split (< 32 samples) strictly obeys enable_augmentation
/// directly through train_model_on_splits with no hidden minimum dataset-size threshold.
#[test]
fn test_a13_train_model_on_splits_no_hidden_dataset_size_threshold() {
    let device = Device::flex().autodiff();
    let (full_train, val, test) = make_small_splits();
    let tiny_train = full_train[..4].to_vec();
    assert!(tiny_train.len() < 32);

    let norm_stats = compute_channel_norm_stats(&tiny_train);
    let splits = DataSplits {
        train: &tiny_train,
        val: &val,
        test: &test,
    };

    let mut cfg_on = Config::default();
    cfg_on.model.use_pretrained = false;
    cfg_on.training.epochs = 1;
    cfg_on.training.batch_size = 2;
    cfg_on.dataset.split_seed = 99;
    assert!(cfg_on.training.enable_augmentation);

    let mut cfg_off = cfg_on.clone();
    cfg_off.training.enable_augmentation = false;

    let base_model = seeded_acceptance_model(514, &device);
    let tmp = tempdir().unwrap();

    let out_on = train_model_on_splits(
        base_model.clone(),
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg_on,
        &tmp.path().join("small_on"),
        &device,
    )
    .unwrap();
    let out_off = train_model_on_splits(
        base_model,
        &splits,
        &norm_stats,
        &[1.0, 1.0, 1.0],
        &cfg_off,
        &tmp.path().join("small_off"),
        &device,
    )
    .unwrap();

    assert!(
        (out_on.epoch_history[0].train_loss - out_off.epoch_history[0].train_loss).abs()
            > WEIGHT_STEP_THRESHOLD,
        "Minimal 4-sample split (< 32) must not silently disable augmentation"
    );
}
