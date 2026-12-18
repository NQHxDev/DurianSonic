//! Deterministic 1-epoch CPU parity driver for training module refactoring validation.

use anyhow::{Context, Result};
use burn::tensor::Device;
use durian_sonic::config::Config;
use durian_sonic::dataset::RipenessLabel;
use durian_sonic::dsp::ChannelNormStats;
use durian_sonic::model::DurianMobileNetV4;
use durian_sonic::training::{train_model_on_splits, DataSplits, TapSample};
use std::path::PathBuf;

fn generate_synthetic_tap_samples(count: usize, seed: u64) -> Vec<TapSample> {
    let mut samples = Vec::with_capacity(count);

    for i in 0..count {
        let label = match i % 3 {
            0 => RipenessLabel::Unripe,
            1 => RipenessLabel::Ripe,
            _ => RipenessLabel::Overripe,
        };

        let mel_data: Vec<f32> = (0..16384)
            .map(|j| {
                let val = ((seed as f64 + i as f64 * 1.1 + j as f64 * 0.001).sin() + 1.0) / 2.0;
                val as f32
            })
            .collect();

        let physics_feats: [f32; 4] = [
            ((seed as f64 + i as f64 * 1.3).cos() + 1.0) as f32 / 2.0,
            ((seed as f64 + i as f64 * 1.7).sin() + 1.0) as f32 / 2.0,
            ((seed as f64 + i as f64 * 2.1).cos() + 1.0) as f32 / 2.0,
            ((seed as f64 + i as f64 * 2.3).sin() + 1.0) as f32 / 2.0,
        ];

        samples.push(TapSample {
            fruit_id: (i % 100 + 1) as u32,
            sample_num: (i % 50 + 1) as u32,
            tap_index: i % 10,
            mel_data,
            physics_feats,
            label,
        });
    }

    samples
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut fixture_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture-dir" => {
                fixture_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let fixture_dir = fixture_dir.context("Missing required --fixture-dir argument")?;
    let out_dir = out_dir.context("Missing required --out-dir argument")?;

    std::fs::create_dir_all(&fixture_dir)?;
    std::fs::create_dir_all(&out_dir)?;

    println!("Parity Driver: Deterministic 1-epoch CPU training");
    println!("  Fixture dir: {}", fixture_dir.display());
    println!("  Output dir:  {}", out_dir.display());

    let seed = 42u64;

    println!("\n[1/4] Generating synthetic DataSplits (seed={})...", seed);
    let all_samples = generate_synthetic_tap_samples(300, seed);

    let train_samples = &all_samples[0..180];
    let val_samples = &all_samples[180..240];
    let test_samples = &all_samples[240..300];

    let splits = DataSplits {
        train: train_samples,
        val: val_samples,
        test: test_samples,
    };

    println!("  Train: {} samples", splits.train.len());
    println!("  Val:   {} samples", splits.val.len());
    println!("  Test:  {} samples", splits.test.len());

    let norm_stats = ChannelNormStats {
        mean: [0.5, 0.5, 0.5],
        std: [0.2, 0.2, 0.2],
    };

    let class_weights = [0.548, 1.419, 2.129];
    let device = Device::flex().autodiff();

    let mut config = Config::default();
    config.training.epochs = 1;
    config.training.batch_size = 32;
    config.training.learning_rate = 0.001;
    config.training.stage1_learning_rate = 0.0001;
    config.training.weight_decay = 0.0001;
    config.training.label_smoothing = 0.05;
    config.training.early_stopping_patience = 10;
    config.training.stage1_epochs = 0;
    config.training.stage2_min_epochs = 0;
    config.training.backbone_lr_multiplier = 0.1;
    config.model.dropout = 0.0;
    config.model.use_pretrained = false;

    println!("\n[2/4] Initializing model (RandomInit)...");
    let model = DurianMobileNetV4::from_config_random(&config.model, &device);

    println!("\n[3/4] Running 1-epoch deterministic training (CPU)...");
    let outcome = train_model_on_splits(
        model,
        &splits,
        &norm_stats,
        &class_weights,
        &config,
        &out_dir,
        &device,
    )?;

    println!("\n[4/4] Training complete!");
    println!("  Best checkpoint: {}", outcome.artifact_path.display());
    println!(
        "  Test tap-level accuracy: {:.2}%",
        outcome.test_evaluation.tap_level.overall_accuracy * 100.0
    );
    println!(
        "  Test tap-level F1: {:.4}",
        outcome.test_evaluation.tap_level.macro_f1
    );

    println!("\nVerifying output artifacts:");

    let checkpoint_exists = outcome.artifact_path.exists();
    let checkpoint_name = outcome
        .artifact_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    println!(
        "  {} {} (checkpoint)",
        if checkpoint_exists { "✓" } else { "✗" },
        checkpoint_name
    );
    if !checkpoint_exists {
        anyhow::bail!("Missing checkpoint: {}", outcome.artifact_path.display());
    }

    let expected_files = [
        "metrics.json",
        "confusion_matrix.csv",
        "training_history.csv",
        "test_predictions.csv",
        "evaluation_report.md",
        "confusion_matrix.svg",
        "confusion_matrix.png",
    ];

    for file in &expected_files {
        let path = out_dir.join(file);
        let exists = path.exists();
        println!("  {} {}", if exists { "✓" } else { "✗" }, file);
        if !exists {
            anyhow::bail!("Missing expected artifact: {}", file);
        }
    }

    println!("\n✓ Parity driver completed successfully");
    Ok(())
}
