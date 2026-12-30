use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;

use burn::tensor::{Device, Int, Tensor};
use durian_sonic::augment::{
    apply_noise_floor_augment_with_rng, apply_spec_augment_with_rng, apply_spectral_tilt_with_rng,
    SpecAugmentParams,
};
use durian_sonic::dataset::RipenessLabel;
use durian_sonic::dsp::{
    build_3ch_spectrogram, build_mel_filterbank, extract_tap_features, extract_tap_impulses,
    normalize_3ch_spectrogram, ChannelNormStats, ImpulseConfig, SpectrogramConfig,
};
use durian_sonic::model::DurianMobileNetV4;
use durian_sonic::training::{
    GradientDescent, LearningRateSchedule, OnDeviceBatchPreparer, TapSample,
};
use ndarray::Array2;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn benchmark_gradient_descent(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_descent");

    group.bench_function("update_weights_small", |b| {
        let mut optimizer = GradientDescent::new(0.01);
        let weights = vec![1.0, 2.0, 3.0];
        let gradients = vec![0.1, 0.2, 0.3];

        b.iter(|| optimizer.update(black_box(&weights), black_box(&gradients)));
    });

    group.bench_function("update_weights_large", |b| {
        let mut optimizer = GradientDescent::new(0.01);
        let weights = vec![1.0; 1000];
        let gradients = vec![0.1; 1000];

        b.iter(|| optimizer.update(black_box(&weights), black_box(&gradients)));
    });

    group.finish();
}

fn benchmark_learning_rate_schedules(c: &mut Criterion) {
    let mut group = c.benchmark_group("learning_rate_schedules");

    group.bench_function("constant_schedule", |b| {
        let schedule = LearningRateSchedule::Constant { rate: 0.01 };

        b.iter(|| schedule.get_rate(black_box(100)));
    });

    group.bench_function("exponential_decay", |b| {
        let schedule = LearningRateSchedule::ExponentialDecay {
            initial_rate: 0.1,
            decay_rate: 0.95,
            decay_steps: 100,
        };

        b.iter(|| schedule.get_rate(black_box(500)));
    });

    group.bench_function("step_decay", |b| {
        let schedule = LearningRateSchedule::StepDecay {
            initial_rate: 0.1,
            drop_rate: 0.5,
            epochs_drop: 10,
        };

        b.iter(|| schedule.get_rate(black_box(50)));
    });

    group.finish();
}

fn benchmark_model_training(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_training");

    // Benchmark: DurianMobileNetV4::forward (single-tap inference)
    // Target: < 8.0 ms per tap on CPU (Constitution §IV)
    group.bench_function("forward_pass", |b| {
        let device = Device::flex();

        // Initialize model
        let model = DurianMobileNetV4::new(
            durian_sonic::model::PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        // Create synthetic input tensors [1, 3, 128, 128] and [1, 4]
        let mel_data = vec![0.5f32; 3 * 128 * 128];
        let phys_data = vec![0.3f32, 0.5f32, 0.7f32, 0.9f32];

        let mel_spec = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(mel_data, [1, 3, 128, 128]),
            &device,
        );
        let phys_feats =
            Tensor::<2>::from_data(burn::tensor::TensorData::new(phys_data, [1, 4]), &device);

        b.iter(|| {
            let _logits = model.forward(black_box(mel_spec.clone()), black_box(phys_feats.clone()));
        });
    });

    group.finish();
}

fn benchmark_dsp_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("dsp_pipeline");

    // Create synthetic 0.8s tap window (17,640 samples at 22,050 Hz)
    let cfg = SpectrogramConfig::default();
    let impulse_cfg = ImpulseConfig::default();
    let win_len = impulse_cfg.window_samples();
    let sr = impulse_cfg.target_sr;
    let freq = 600.0;

    let mut tap_window = Vec::with_capacity(win_len);
    for i in 0..win_len {
        let t = i as f32 / sr as f32;
        let decay = (-t * 2.0).exp();
        tap_window.push((2.0 * std::f32::consts::PI * freq * t).sin() * decay * 0.5);
    }

    // Pre-build mel_basis for reuse across batch
    let mel_basis =
        build_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax);

    // Benchmark: extract_tap_features (single-pass STFT + Log-Mel + 4 physics features)
    // Target: < 4.0 ms per tap (SC-005)
    group.bench_function("dsp_extract_tap_features", |b| {
        b.iter(|| {
            extract_tap_features(
                black_box(&tap_window),
                black_box(&cfg),
                black_box(&mel_basis),
            )
        });
    });

    // Benchmark: extract_tap_impulses (onset detection + windowing on full recording)
    let full_recording = vec![0.3; 220_500]; // 10s synthetic recording
    group.bench_function("dsp_extract_tap_impulses", |b| {
        b.iter(|| extract_tap_impulses(black_box(&full_recording), black_box(&impulse_cfg)));
    });

    group.finish();
}

// Retained as the pre-feature CPU baseline (per-sample Array2 clone + CPU 3-channel upload)
// to measure end-to-end batch-preparation speedup of OnDeviceBatchPreparer.
fn legacy_cpu_augment_and_collate_3ch(
    samples: &[TapSample],
    indices: &[usize],
    norm_stats: &ChannelNormStats,
    device: &Device,
    rng: &mut ChaCha8Rng,
) -> (Tensor<4>, Tensor<2>, Tensor<1, Int>) {
    let batch_size = indices.len();
    let params = SpecAugmentParams::training_defaults(80.0);
    let mut mel_flat = Vec::with_capacity(batch_size * 3 * 128 * 128);
    let mut phys_flat = Vec::with_capacity(batch_size * 4);
    let mut labels = Vec::with_capacity(batch_size);

    for &idx in indices {
        let sample = &samples[idx];
        let mut mel = Array2::from_shape_vec((128, 128), sample.mel_data.clone())
            .expect("mel_data must be 128x128");
        if rng.random_range(0..100) < params.tilt_prob_pct {
            apply_spectral_tilt_with_rng(&mut mel, params.max_tilt_db, params.top_db, rng);
        }
        if rng.random_range(0..100) < params.noise_floor_prob_pct {
            apply_noise_floor_augment_with_rng(&mut mel, params.top_db, rng);
        }
        if rng.random_range(0..100) < params.spec_mask_prob_pct {
            apply_spec_augment_with_rng(
                &mut mel,
                params.max_freq_mask,
                params.max_time_mask,
                params.noise_floor_val,
                rng,
            );
        }
        let channels = build_3ch_spectrogram(&mel);
        mel_flat.extend(normalize_3ch_spectrogram(&channels, norm_stats));
        phys_flat.extend_from_slice(&sample.physics_feats);
        labels.push(sample.label as i64);
    }

    let mel_specs = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(mel_flat, [batch_size, 3, 128, 128]),
        device,
    );
    let phys_feats = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(phys_flat, [batch_size, 4]),
        device,
    );
    let targets =
        Tensor::<1, Int>::from_data(burn::tensor::TensorData::new(labels, [batch_size]), device);
    (mel_specs, phys_feats, targets)
}

fn benchmark_batch_preparation(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_preparation");

    let create_samples = |n: usize| -> Vec<TapSample> {
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let mel_data: Vec<f32> = (0..128 * 128)
                .map(|j| (((i * 7 + j) % 100) as f32) / 100.0)
                .collect();
            let physics_feats = [0.1, 0.2, 0.3, 0.4];
            let label = match i % 3 {
                0 => RipenessLabel::Unripe,
                1 => RipenessLabel::Ripe,
                _ => RipenessLabel::Overripe,
            };
            samples.push(TapSample {
                fruit_id: 1,
                sample_num: i as u32,
                tap_index: i,
                mel_data,
                physics_feats,
                label,
            });
        }
        samples
    };

    let norm_stats = ChannelNormStats {
        mean: [0.5, 0.0, 0.0],
        std: [0.3, 0.1, 0.1],
    };

    let gpu_device_opt = Device::wgpu_options().init().ok();
    if gpu_device_opt.is_none() {
        eprintln!("Skipping GPU batch_preparation benchmarks (no GPU adapter available)");
    }

    for batch_size in [32, 64] {
        let samples = create_samples(batch_size);
        let indices: Vec<usize> = (0..batch_size).collect();

        let device_cpu = Device::flex();
        let preparer_cpu = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device_cpu);

        group.bench_function(format!("legacy_cpu_augmented_b{}", batch_size), |b| {
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            b.iter(|| {
                legacy_cpu_augment_and_collate_3ch(
                    black_box(&samples),
                    black_box(&indices),
                    black_box(&norm_stats),
                    black_box(&device_cpu),
                    &mut rng,
                )
            });
        });

        group.bench_function(format!("cpu_eval_indexed_b{}", batch_size), |b| {
            b.iter(|| {
                preparer_cpu.prepare_eval_batch_indexed(black_box(&samples), black_box(&indices))
            });
        });

        group.bench_function(format!("cpu_train_indexed_b{}", batch_size), |b| {
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            b.iter(|| {
                preparer_cpu.prepare_train_batch_indexed(
                    black_box(&samples),
                    black_box(&indices),
                    &mut rng,
                )
            });
        });

        if let Some(ref device_gpu) = gpu_device_opt {
            let device_gpu_ad = device_gpu.clone().autodiff();
            let preparer_gpu = OnDeviceBatchPreparer::new(&norm_stats, 80.0, &device_gpu_ad);

            group.bench_function(
                format!("legacy_cpu_to_gpu_augmented_b{}", batch_size),
                |b| {
                    let mut rng = ChaCha8Rng::seed_from_u64(42);
                    b.iter(|| {
                        let batch = legacy_cpu_augment_and_collate_3ch(
                            black_box(&samples),
                            black_box(&indices),
                            black_box(&norm_stats),
                            black_box(&device_gpu_ad),
                            &mut rng,
                        );
                        // Synchronize WGPU queue so Criterion measures kernel completion, not host enqueue
                        let _ = device_gpu.sync();
                        batch
                    });
                },
            );

            group.bench_function(format!("gpu_eval_indexed_b{}", batch_size), |b| {
                b.iter(|| {
                    let batch = preparer_gpu
                        .prepare_eval_batch_indexed(black_box(&samples), black_box(&indices));
                    let _ = device_gpu.sync();
                    batch
                });
            });

            group.bench_function(format!("gpu_train_indexed_b{}", batch_size), |b| {
                let mut rng = ChaCha8Rng::seed_from_u64(42);
                b.iter(|| {
                    let batch = preparer_gpu.prepare_train_batch_indexed(
                        black_box(&samples),
                        black_box(&indices),
                        &mut rng,
                    );
                    let _ = device_gpu.sync();
                    batch
                });
            });
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    benchmark_gradient_descent,
    benchmark_learning_rate_schedules,
    benchmark_model_training,
    benchmark_dsp_pipeline,
    benchmark_batch_preparation
);

criterion_main!(benches);
