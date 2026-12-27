use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use durian_sonic::config::Config;
use durian_sonic::dataset::{
    compute_class_weights, extract_physical_fruit_tag, load_and_verify_metadata,
    stratified_group_split_by_fruit, PlatformTarget,
};
use durian_sonic::training::{
    prepare_training_run_dir, prepare_training_run_dir_under, resolve_warm_start_checkpoint,
    run_platform_training, ResolvedRunDir, ResolvedWarmStart, RunOutputMode, TrainingOptions,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "durian-sonic")]
#[command(about = "DurianSonic - Durian ripeness classification via acoustic analysis", long_about = None)]
#[command(arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify dataset integrity and anti-leakage splits
    VerifyDataset {
        /// Override data directory path
        #[arg(long)]
        data_dir: Option<PathBuf>,

        /// Path to configuration file
        #[arg(long, default_value = "configs/default.toml")]
        config: PathBuf,
    },
    /// Train platform-specific model (durian_iphone.mpk or durian_android.mpk)
    Train {
        /// Target platform: "iphone" or "android"
        #[arg(long)]
        platform: String,

        /// Path to configuration file
        #[arg(long, default_value = "configs/default.toml")]
        config: PathBuf,

        /// Override data directory path
        #[arg(long)]
        data_dir: Option<PathBuf>,

        /// Output directory path. Default: artifacts/durian_{platform}/{YYYY-MM-DD_HH-MM-SS} (timestamped, updates latest_run.json). Explicit path: writes directly without timestamp subfolder, preserves foreign files, skips latest_run.json update
        #[arg(long)]
        output: Option<PathBuf>,

        /// Compute device: "auto" (probe GPU, fallback CPU), "gpu" (force GPU), "cpu" (force CPU)
        #[arg(long, default_value = "auto")]
        device: String,

        /// Path to source checkpoint for warm-start transfer. Accepts: (1) platform artifact root directory (e.g., artifacts/durian_android), (2) latest_run.json file, or (3) direct .mpk checkpoint file or stem
        #[arg(long)]
        warm_start: Option<PathBuf>,

        /// Target platform ("iphone" or "android") whose Val/Test fruits to exclude from source Train split
        #[arg(long)]
        exclude_target_eval: Option<String>,
    },
    /// Prepare pretrained MobileNetV4 backbone from safetensors
    PrepareBackbone {
        /// Input safetensors file path
        #[arg(long)]
        input: PathBuf,

        /// Output path stem for .burnpack + .manifest.json (e.g., "weights/mobilenetv4_small")
        #[arg(long)]
        output: PathBuf,

        /// Source repository identifier (e.g., "timm/mobilenetv4_conv_small.e2400_r224_in1k@abc123")
        #[arg(long)]
        source_repo: String,

        /// Force overwrite existing files even if SHA-256 matches
        #[arg(long)]
        force: bool,
    },
}

fn print_confusion_matrix(cm: &[[usize; 3]; 3]) {
    println!("              Unripe  Ripe  Overripe");
    println!(
        "    Unripe    {:6}  {:4}  {:8}",
        cm[0][0], cm[0][1], cm[0][2]
    );
    println!(
        "    Ripe      {:6}  {:4}  {:8}",
        cm[1][0], cm[1][1], cm[1][2]
    );
    println!(
        "    Overripe  {:6}  {:4}  {:8}",
        cm[2][0], cm[2][1], cm[2][2]
    );
}

fn main() -> Result<()> {
    // Initialize tracing subscriber for logging (filter out noisy third-party symphonia logs)
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("durian_sonic=info,symphonia=error,warn")
            }),
        )
        .with_target(false)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Some(Commands::VerifyDataset { data_dir, config }) => {
            verify_dataset_command(data_dir, config)?;
        }
        Some(Commands::Train {
            platform,
            config,
            data_dir,
            output,
            device,
            warm_start,
            exclude_target_eval,
        }) => {
            train_command(
                platform,
                config,
                data_dir,
                output,
                device,
                warm_start,
                exclude_target_eval,
            )?;
        }
        Some(Commands::PrepareBackbone {
            input,
            output,
            source_repo,
            force,
        }) => {
            prepare_backbone_command(input, output, source_repo, force)?;
        }
        None => {
            // This branch is unreachable because arg_required_else_help = true
            // causes clap to display help and exit before reaching here
            unreachable!("clap should have exited due to arg_required_else_help")
        }
    }

    Ok(())
}

fn verify_dataset_command(data_dir_override: Option<PathBuf>, config_path: PathBuf) -> Result<()> {
    // Load configuration
    if !config_path.exists() {
        eprintln!(
            "Error: Configuration file does not exist: {}",
            config_path.display()
        );
        std::process::exit(1);
    }

    let mut config = match Config::from_file(&config_path) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!(
                "Error: Failed to load or validate configuration file '{}': {}",
                config_path.display(),
                e
            );
            std::process::exit(1);
        }
    };

    // Override data_dir if provided
    if let Some(override_dir) = data_dir_override {
        config.dataset.data_dir = override_dir
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid data directory path"))?
            .to_string();
    }

    let data_dir = PathBuf::from(&config.dataset.data_dir);

    println!("DurianSonic Dataset Verification");
    println!("------------------------------------------\n");

    // Verify both platforms
    for platform in [PlatformTarget::Iphone, PlatformTarget::Android] {
        let platform_name = match platform {
            PlatformTarget::Iphone => "iPhone",
            PlatformTarget::Android => "Android",
        };

        println!("Platform: {}", platform_name);
        println!("--------\n");

        let csv_path = platform.metadata_csv_path(&data_dir);
        let audio_dir = platform.audio_subdir(&data_dir);

        // Load and verify metadata with SHA-256 checking
        println!(
            "Loading and verifying metadata from: {}",
            csv_path.display()
        );
        let (records, report) = load_and_verify_metadata(&csv_path, &audio_dir, true)?;

        println!("  Total files: {}", report.total_files);
        println!("  Unique fruits: {}", report.unique_fruits);
        println!(
            "  Class counts: [Unripe: {}, Ripe: {}, Overripe: {}]",
            report.class_counts[0], report.class_counts[1], report.class_counts[2]
        );
        println!("  Total bytes: {} bytes\n", report.total_bytes);

        // Compute class weights
        let weights = compute_class_weights(&report.class_counts);
        println!(
            "  Class weights: [{:.3}, {:.3}, {:.3}]\n",
            weights[0], weights[1], weights[2]
        );

        // Perform stratified group split
        tracing::info!("Performing anti-leakage stratified group split...");
        let splits = stratified_group_split_by_fruit(
            &records,
            config.dataset.train_ratio,
            config.dataset.val_ratio,
            config.dataset.split_seed,
        )?;

        // Verify zero fruit_id overlap
        let train_fruits: HashSet<u32> = splits.train.iter().map(|r| r.fruit_id).collect();
        let val_fruits: HashSet<u32> = splits.val.iter().map(|r| r.fruit_id).collect();
        let test_fruits: HashSet<u32> = splits.test.iter().map(|r| r.fruit_id).collect();

        let train_val_overlap = train_fruits.intersection(&val_fruits).count();
        let train_test_overlap = train_fruits.intersection(&test_fruits).count();
        let val_test_overlap = val_fruits.intersection(&test_fruits).count();

        let train_tags: HashSet<u32> = splits
            .train
            .iter()
            .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
            .collect();
        let val_tags: HashSet<u32> = splits
            .val
            .iter()
            .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
            .collect();
        let test_tags: HashSet<u32> = splits
            .test
            .iter()
            .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
            .collect();

        let train_val_tag_overlap = train_tags.intersection(&val_tags).count();
        let train_test_tag_overlap = train_tags.intersection(&test_tags).count();
        let val_test_tag_overlap = val_tags.intersection(&test_tags).count();

        println!(
            "  Train: {} files from {} fruits",
            splits.train.len(),
            train_fruits.len()
        );
        println!(
            "  Val:   {} files from {} fruits",
            splits.val.len(),
            val_fruits.len()
        );
        println!(
            "  Test:  {} files from {} fruits",
            splits.test.len(),
            test_fruits.len()
        );

        println!("\nAnti-leakage verification:");
        println!(
            "  Train/Val overlap: {} fruits ({} physical _T tags)",
            train_val_overlap, train_val_tag_overlap
        );
        println!(
            "  Train/Test overlap: {} fruits ({} physical _T tags)",
            train_test_overlap, train_test_tag_overlap
        );
        println!(
            "  Val/Test overlap: {} fruits ({} physical _T tags)",
            val_test_overlap, val_test_tag_overlap
        );

        if train_val_overlap == 0
            && train_test_overlap == 0
            && val_test_overlap == 0
            && train_val_tag_overlap == 0
            && train_test_tag_overlap == 0
            && val_test_tag_overlap == 0
        {
            println!("  Status: PASS - Zero fruit_id & physical _T tag leakage across splits\n");
        } else {
            eprintln!("  Status: FAIL - Physical fruit leakage detected!\n");
            std::process::exit(1);
        }

        println!();
    }

    println!("------------------------------------------");
    println!("Dataset verification complete: ALL CHECKS PASSED");

    Ok(())
}

fn parse_platform_arg(flag_name: &str, value: &str) -> Result<PlatformTarget> {
    match value.to_lowercase().as_str() {
        "iphone" => Ok(PlatformTarget::Iphone),
        "android" => Ok(PlatformTarget::Android),
        _ => anyhow::bail!(
            "Invalid {} platform '{}'. Must be 'iphone' or 'android'.",
            flag_name,
            value
        ),
    }
}

fn format_run_directory_banner(run_dir: &Path, mode: RunOutputMode) -> String {
    let mode_label = match mode {
        RunOutputMode::DefaultTimestamped => "default timestamped",
        RunOutputMode::CustomOutput => "custom output",
    };
    format!("Run Directory: {} ({})", run_dir.display(), mode_label)
}

fn select_compute_device(device_str: &str) -> Result<(burn::tensor::Device, &'static str, String)> {
    match device_str.to_lowercase().as_str() {
        "cpu" => Ok((
            burn::tensor::Device::flex().autodiff(),
            "cpu (forced)",
            "Device: CPU (forced)".to_string(),
        )),
        "gpu" => match burn::tensor::Device::wgpu_options().init() {
            Ok(gpu_device) => Ok((
                gpu_device.autodiff(),
                "gpu (forced)",
                "Device: GPU (forced) - initialized successfully".to_string(),
            )),
            Err(e) => anyhow::bail!(
                "Failed to initialize GPU device: {:?}. GPU was forced but not available; use --device cpu or --device auto instead.",
                e
            ),
        },
        "auto" => {
            let is_ci = std::env::var("CI").is_ok() || std::env::var("GITHUB_ACTIONS").is_ok();
            if is_ci {
                Ok((
                    burn::tensor::Device::flex().autodiff(),
                    "cpu (ci)",
                    "Device: CPU (CI environment detected, skipping GPU probe)".to_string(),
                ))
            } else {
                match burn::tensor::Device::wgpu_options().init() {
                    Ok(gpu_device) => Ok((
                        gpu_device.autodiff(),
                        "gpu (auto)",
                        "Device: GPU (auto-detected Metal/Vulkan/DX12)".to_string(),
                    )),
                    Err(_) => Ok((
                        burn::tensor::Device::flex().autodiff(),
                        "cpu (auto-fallback)",
                        "Device: CPU (auto-fallback, no GPU available)".to_string(),
                    )),
                }
            }
        }
        _ => anyhow::bail!(
            "Invalid --device '{}'. Must be 'auto', 'gpu', or 'cpu'.",
            device_str
        ),
    }
}

struct ValidatedTrainSetup {
    platform: PlatformTarget,
    exclude_target_eval_platform: Option<PlatformTarget>,
    resolved_warm_start: Option<ResolvedWarmStart>,
    device: burn::tensor::Device,
    compute_device_label: &'static str,
    device_announcement: String,
    resolved_run: ResolvedRunDir,
}

fn validate_and_prepare_train_setup(
    platform_str: &str,
    exclude_target_eval: Option<&str>,
    warm_start: Option<&Path>,
    device_str: &str,
    artifact_root_override: Option<&Path>,
    output_override: Option<&Path>,
) -> Result<ValidatedTrainSetup> {
    // Validate all flags, warm-start, and compute device BEFORE creating run directories (FR-004, FR-013)
    let platform = parse_platform_arg("--platform", platform_str)?;
    let exclude_target_eval_platform = match exclude_target_eval {
        Some(target_str) => Some(parse_platform_arg("--exclude-target-eval", target_str)?),
        None => None,
    };

    let resolved_warm_start = match warm_start {
        Some(warm_start_path) => {
            tracing::info!(
                "Resolving warm-start checkpoint: {}",
                warm_start_path.display()
            );
            Some(
                resolve_warm_start_checkpoint(warm_start_path)
                    .context("Failed to resolve warm-start checkpoint")?,
            )
        }
        None => None,
    };

    let (device, compute_device_label, device_announcement) = select_compute_device(device_str)?;

    let resolved_run = match artifact_root_override {
        Some(root) => prepare_training_run_dir_under(root, output_override)?,
        None => prepare_training_run_dir(platform, output_override)?,
    };

    Ok(ValidatedTrainSetup {
        platform,
        exclude_target_eval_platform,
        resolved_warm_start,
        device,
        compute_device_label,
        device_announcement,
        resolved_run,
    })
}

fn train_command(
    platform_str: String,
    config_path: PathBuf,
    data_dir_override: Option<PathBuf>,
    output_override: Option<PathBuf>,
    device_str: String,
    warm_start: Option<PathBuf>,
    exclude_target_eval: Option<String>,
) -> Result<()> {
    // Load configuration
    if !config_path.exists() {
        eprintln!(
            "Error: Configuration file does not exist: {}",
            config_path.display()
        );
        std::process::exit(1);
    }

    let mut config = match Config::from_file(&config_path) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!(
                "Error: Failed to load or validate configuration file '{}': {}",
                config_path.display(),
                e
            );
            std::process::exit(1);
        }
    };

    // Override data_dir if provided
    if let Some(override_dir) = data_dir_override {
        config.dataset.data_dir = override_dir
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid data directory path"))?
            .to_string();
    }

    // Validate flags, warm-start, and compute device BEFORE creating run directory
    let setup = match validate_and_prepare_train_setup(
        &platform_str,
        exclude_target_eval.as_deref(),
        warm_start.as_deref(),
        &device_str,
        None,
        output_override.as_deref(),
    ) {
        Ok(setup) => setup,
        Err(e) => {
            eprintln!("Error: {:#}", e);
            std::process::exit(1);
        }
    };

    let platform = setup.platform;
    let output_path = setup.resolved_run.run_dir.clone();
    let platform_label = match platform {
        PlatformTarget::Iphone => "iPhone",
        PlatformTarget::Android => "Android",
    };
    let platform_msg = format!("Platform: {}", platform_label);
    let config_msg = format!("Configuration: {}", config_path.display());
    let run_dir_msg = format_run_directory_banner(&output_path, setup.resolved_run.output_mode);

    println!("DurianSonic Model Training");
    println!("------------------------------------------\n");
    tracing::info!("{}", platform_msg);
    println!("{}", platform_msg);
    tracing::info!("{}", config_msg);
    println!("{}", config_msg);
    tracing::info!("{}", run_dir_msg);
    println!("{}", run_dir_msg);
    tracing::info!("{}", setup.device_announcement);
    println!("{}", setup.device_announcement);

    if let Some(ref resolved) = setup.resolved_warm_start {
        let checkpoint_msg = format!(
            "Warm-Start Checkpoint: {}",
            resolved.checkpoint_path.display()
        );
        tracing::info!("{}", checkpoint_msg);
        println!("{}", checkpoint_msg);
        if let Some(ref latest_ref) = resolved.resolved_from_latest_ref {
            let ref_msg = format!("  (resolved from: {})", latest_ref.display());
            tracing::info!("{}", ref_msg);
            println!("{}", ref_msg);
        }
    }
    println!();

    let options = TrainingOptions {
        warm_start_checkpoint: warm_start.clone(),
        exclude_target_eval_platform: setup.exclude_target_eval_platform,
        source_config_path: Some(config_path.clone()),
        compute_device: Some(setup.compute_device_label.to_string()),
        resolved_run: Some(setup.resolved_run),
        resolved_warm_start: setup.resolved_warm_start,
    };

    tracing::info!("Starting training...");
    println!("Starting training...\n");

    // Run training
    let outcome = run_platform_training(&config, platform, &output_path, &setup.device, &options)?;

    // Print results
    println!("\n------------------------------------------");
    println!("Training Complete\n");

    println!("Platform Class Weights:");
    println!(
        "  Unripe: {:.3}, Ripe: {:.3}, Overripe: {:.3}\n",
        outcome.class_weights[0], outcome.class_weights[1], outcome.class_weights[2]
    );

    println!("Training Summary:");
    println!("  Best Epoch: {}", outcome.best_epoch);
    println!("  Epochs Run: {}", outcome.epochs_run);
    println!(
        "  Best Val Recording Macro F1: {:.4}\n",
        outcome.best_val_recording_macro_f1
    );

    println!("Model Artifact:");
    println!("  Path: {}", outcome.artifact_path.display());
    println!(
        "  Size: {} bytes ({:.2} MB)",
        outcome.artifact_size_bytes,
        outcome.artifact_size_bytes as f64 / 1_000_000.0
    );
    if outcome.artifact_size_bytes <= config.model.max_model_size_bytes {
        println!(
            "  Status: PASS (<= {:.1} MB budget)\n",
            config.model.max_model_size_bytes as f64 / 1_000_000.0
        );
    } else {
        println!(
            "  Status: FAIL (> {:.1} MB budget)\n",
            config.model.max_model_size_bytes as f64 / 1_000_000.0
        );
    }

    println!("Test Evaluation (Tap-Level):");
    let tap = &outcome.test_evaluation.tap_level;
    println!("  Macro F1: {:.4}", tap.macro_f1);
    println!("  Balanced Accuracy: {:.4}", tap.balanced_accuracy);
    println!("  Overall Accuracy: {:.4}", tap.overall_accuracy);
    println!("  Critical FP Ripe Rate: {:.4}", tap.critical_fp_ripe_rate);

    println!("\n  Confusion Matrix (Actual \\ Predicted):");
    print_confusion_matrix(&tap.confusion);

    println!("\n  Per-Class Metrics:");
    println!(
        "    Unripe   - Precision: {:.4}, Recall: {:.4}, F1: {:.4}",
        tap.per_class_precision[0], tap.per_class_recall[0], tap.per_class_f1[0]
    );
    println!(
        "    Ripe     - Precision: {:.4}, Recall: {:.4}, F1: {:.4}",
        tap.per_class_precision[1], tap.per_class_recall[1], tap.per_class_f1[1]
    );
    println!(
        "    Overripe - Precision: {:.4}, Recall: {:.4}, F1: {:.4}\n",
        tap.per_class_precision[2], tap.per_class_recall[2], tap.per_class_f1[2]
    );

    println!("Test Evaluation (Recording-Level with Entropy Weighting):");
    let rec = &outcome.test_evaluation.recording_level;
    println!("  Macro F1: {:.4}", rec.macro_f1);
    println!("  Balanced Accuracy: {:.4}", rec.balanced_accuracy);
    println!("  Overall Accuracy: {:.4}", rec.overall_accuracy);
    println!("  Critical FP Ripe Rate: {:.4}", rec.critical_fp_ripe_rate);

    println!("\n  Confusion Matrix (Actual \\ Predicted):");
    print_confusion_matrix(&rec.confusion);

    println!("\n  Per-Class Metrics:");
    println!(
        "    Unripe   - Precision: {:.4}, Recall: {:.4}, F1: {:.4}",
        rec.per_class_precision[0], rec.per_class_recall[0], rec.per_class_f1[0]
    );
    println!(
        "    Ripe     - Precision: {:.4}, Recall: {:.4}, F1: {:.4}",
        rec.per_class_precision[1], rec.per_class_recall[1], rec.per_class_f1[1]
    );
    println!(
        "    Overripe - Precision: {:.4}, Recall: {:.4}, F1: {:.4}\n",
        rec.per_class_precision[2], rec.per_class_recall[2], rec.per_class_f1[2]
    );

    // Check quality thresholds
    if rec.macro_f1 >= 0.85 && rec.balanced_accuracy >= 0.85 {
        println!("Quality Status: PASS (Macro F1 >= 0.85 and Balanced Accuracy >= 0.85)");
    } else {
        println!("Quality Status: FAIL (Target: Macro F1 >= 0.85 and Balanced Accuracy >= 0.85)");
    }

    if !outcome.report_files.is_empty() {
        println!("\nExported Report & Metric Files:");
        for file_path in &outcome.report_files {
            println!("  - {}", file_path.display());
        }
    }

    // Print updated latest_run.json path for default timestamped runs
    if let Some(ref artifact_root) = options.resolved_run.and_then(|r| r.artifact_root) {
        let latest_run_path = artifact_root.join("latest_run.json");
        let msg = format!("\nUpdated: {}", latest_run_path.display());
        tracing::info!("{}", msg);
        println!("{}", msg);
    }

    println!("\n------------------------------------------");

    Ok(())
}

fn prepare_backbone_command(
    input: PathBuf,
    output: PathBuf,
    source_repo: String,
    force: bool,
) -> Result<()> {
    use durian_sonic::model::MobileNetV4Backbone;
    use std::fs;

    let burnpack_path = if output.extension().and_then(|s| s.to_str()) == Some("burnpack") {
        output.clone()
    } else {
        output.with_extension("burnpack")
    };
    let manifest_path = burnpack_path.with_extension("manifest.json");

    println!("DurianSonic Backbone Preparation");
    println!("------------------------------------------");
    println!("Input safetensors: {}", input.display());
    println!("Output package: {}", burnpack_path.display());
    println!("Output manifest: {}", manifest_path.display());
    println!("Source: {}", source_repo);
    println!("Force overwrite: {}\n", force);

    let device = burn::tensor::Device::flex();

    // 1. Idempotent skip when existing .burnpack + .manifest.json pass strict SHA-256 verification
    if !force && burnpack_path.exists() && manifest_path.exists() {
        println!("Output files already exist. Validating integrity...");
        match MobileNetV4Backbone::load_pretrained_package(&burnpack_path, &manifest_path, &device)
        {
            Ok(_) => {
                println!(
                    "PASS: Existing pretrained package verified. Skipping conversion (use --force to overwrite)."
                );
                return Ok(());
            }
            Err(e) => {
                println!("WARN: Existing package failed validation: {}", e);
                println!("Proceeding with conversion...\n");
            }
        }
    }

    // 2. Verify input file exists before conversion
    if !input.is_file() {
        eprintln!(
            "Error: Input safetensors file not found: {}",
            input.display()
        );
        std::process::exit(1);
    }

    // 3. Create output directory if needed
    if let Some(parent) = burnpack_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory: {}", parent.display())
            })?;
            println!("Created output directory: {}", parent.display());
        }
    }

    // 4. Convert safetensors to verified .burnpack + .manifest.json
    println!("Converting safetensors to burnpack format...");

    let manifest = MobileNetV4Backbone::prepare_from_safetensors_with_source(
        &input,
        &burnpack_path,
        &manifest_path,
        &source_repo,
        &device,
    )
    .with_context(|| "Failed to prepare backbone from safetensors")?;

    println!("\nPASS: Successfully prepared MobileNetV4 backbone:");
    println!("  - Package: {}", burnpack_path.display());
    println!("  - Manifest: {}", manifest_path.display());
    println!("  - Mapped tensors: {}", manifest.applied_tensors.len());
    println!("  - Backbone parameters: {}", manifest.num_parameters);
    println!("  - Package SHA-256: {}", manifest.package_sha256);

    if let Ok(metadata) = fs::metadata(&burnpack_path) {
        println!(
            "  - Burnpack size: {} bytes ({:.2} MB)",
            metadata.len(),
            metadata.len() as f64 / 1_000_000.0
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_train_subcommand_parsing_and_platform_validation() {
        // Test valid iPhone platform (lowercase)
        let args = vec!["durian-sonic", "train", "--platform", "iphone"];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse 'train --platform iphone'");

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::Train {
                    platform, config, ..
                }) => {
                    assert_eq!(platform, "iphone");
                    assert_eq!(config, PathBuf::from("configs/default.toml"));
                }
                _ => panic!("Expected Train command"),
            }
        }

        // Test valid Android platform (lowercase)
        let args = vec!["durian-sonic", "train", "--platform", "android"];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse 'train --platform android'");

        // Test case-insensitive parsing (uppercase)
        let args = vec!["durian-sonic", "train", "--platform", "IPHONE"];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse 'train --platform IPHONE'");

        // Test case-insensitive parsing (mixed case)
        let args = vec!["durian-sonic", "train", "--platform", "Android"];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse 'train --platform Android'");

        // Test custom config path
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "iphone",
            "--config",
            "configs/custom.toml",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse with custom config");

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::Train { config, .. }) => {
                    assert_eq!(config, PathBuf::from("configs/custom.toml"));
                }
                _ => panic!("Expected Train command"),
            }
        }

        // Test custom output path
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "iphone",
            "--output",
            "models/my_model",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse with custom output");

        // Test custom data directory
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "android",
            "--data-dir",
            "/path/to/data",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse with custom data directory");

        // Test missing required --platform flag
        let args = vec!["durian-sonic", "train"];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_err(), "Should fail without --platform flag");

        // Note: Invalid platform strings like "banana" are accepted by clap parser
        // but rejected at runtime in train_command() with std::process::exit(1)
        // This test validates the CLI parsing layer, not runtime validation
    }

    #[test]
    fn test_cli_prepare_backbone_subcommand_parsing() {
        // Test valid PrepareBackbone command with all required flags
        let args = vec![
            "durian-sonic",
            "prepare-backbone",
            "--input",
            "weights/model.safetensors",
            "--output",
            "weights/mobilenetv4_small",
            "--source-repo",
            "timm/mobilenetv4_conv_small.e2400_r224_in1k@abc123",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(
            cli.is_ok(),
            "Should parse 'prepare-backbone' with required flags"
        );

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::PrepareBackbone {
                    input,
                    output,
                    source_repo,
                    force,
                }) => {
                    assert_eq!(input, PathBuf::from("weights/model.safetensors"));
                    assert_eq!(output, PathBuf::from("weights/mobilenetv4_small"));
                    assert_eq!(
                        source_repo,
                        "timm/mobilenetv4_conv_small.e2400_r224_in1k@abc123"
                    );
                    assert!(!force, "force should default to false");
                }
                _ => panic!("Expected PrepareBackbone command"),
            }
        }

        // Test with --force flag
        let args = vec![
            "durian-sonic",
            "prepare-backbone",
            "--input",
            "weights/model.safetensors",
            "--output",
            "weights/mobilenetv4_small",
            "--source-repo",
            "timm/mobilenetv4@abc",
            "--force",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse with --force flag");

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::PrepareBackbone { force, .. }) => {
                    assert!(force, "force should be true when flag is present");
                }
                _ => panic!("Expected PrepareBackbone command"),
            }
        }

        // Test missing required --input flag
        let args = vec![
            "durian-sonic",
            "prepare-backbone",
            "--output",
            "weights/out",
            "--source-repo",
            "repo",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_err(), "Should fail without --input flag");

        // Test missing required --output flag
        let args = vec![
            "durian-sonic",
            "prepare-backbone",
            "--input",
            "weights/in",
            "--source-repo",
            "repo",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_err(), "Should fail without --output flag");

        // Test missing required --source-repo flag
        let args = vec![
            "durian-sonic",
            "prepare-backbone",
            "--input",
            "weights/in",
            "--output",
            "weights/out",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_err(), "Should fail without --source-repo flag");
    }

    // T033: CLI unit tests for --warm-start flag parsing
    #[test]
    fn test_cli_warm_start_flag_parsing() {
        // Test with platform root directory
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "android",
            "--warm-start",
            "artifacts/durian_android",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse --warm-start with platform root");

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::Train { warm_start, .. }) => {
                    assert_eq!(warm_start, Some(PathBuf::from("artifacts/durian_android")));
                }
                _ => panic!("Expected Train command"),
            }
        }

        // Test with direct .mpk file
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "iphone",
            "--warm-start",
            "artifacts/durian_iphone/2026-12-26_17-13-42/model_epoch_45.mpk",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(cli.is_ok(), "Should parse --warm-start with .mpk file");

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::Train { warm_start, .. }) => {
                    assert_eq!(
                        warm_start,
                        Some(PathBuf::from(
                            "artifacts/durian_iphone/2026-12-26_17-13-42/model_epoch_45.mpk"
                        ))
                    );
                }
                _ => panic!("Expected Train command"),
            }
        }

        // Test with latest_run.json file
        let args = vec![
            "durian-sonic",
            "train",
            "--platform",
            "android",
            "--warm-start",
            "artifacts/durian_android/latest_run.json",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(
            cli.is_ok(),
            "Should parse --warm-start with latest_run.json"
        );

        if let Ok(parsed) = cli {
            match parsed.command {
                Some(Commands::Train { warm_start, .. }) => {
                    assert_eq!(
                        warm_start,
                        Some(PathBuf::from("artifacts/durian_android/latest_run.json"))
                    );
                }
                _ => panic!("Expected Train command"),
            }
        }
    }

    #[test]
    fn test_cli_warm_start_without_platform_fails() {
        // --warm-start requires --platform
        let args = vec![
            "durian-sonic",
            "train",
            "--warm-start",
            "artifacts/durian_android",
        ];
        let cli = Cli::try_parse_from(args);
        assert!(
            cli.is_err(),
            "Should fail when --warm-start is used without --platform"
        );
    }

    #[test]
    fn test_cli_train_default_output_is_none_and_banner_formatting() {
        let args = vec!["durian-sonic", "train", "--platform", "android"];
        let cli = Cli::try_parse_from(args).expect("Should parse default train args");

        match cli.command {
            Some(Commands::Train { output, .. }) => {
                assert!(
                    output.is_none(),
                    "Omitting --output must default to None for timestamped isolation"
                );
            }
            _ => panic!("Expected Train command"),
        }

        let default_banner = format_run_directory_banner(
            Path::new("artifacts/durian_android/2026-12-26_17-13-42"),
            RunOutputMode::DefaultTimestamped,
        );
        assert_eq!(
            default_banner,
            "Run Directory: artifacts/durian_android/2026-12-26_17-13-42 (default timestamped)"
        );
        assert!(!default_banner.contains(".mpk"));

        let custom_banner =
            format_run_directory_banner(Path::new("/tmp/custom_exp"), RunOutputMode::CustomOutput);
        assert_eq!(
            custom_banner,
            "Run Directory: /tmp/custom_exp (custom output)"
        );
        assert!(!custom_banner.contains(".mpk"));
    }

    #[test]
    fn test_cli_warm_start_and_flags_fail_fast_before_run_directory_creation() {
        let temp_dir = tempfile::tempdir().unwrap();
        let artifact_root = temp_dir.path().join("durian_iphone");
        std::fs::create_dir_all(&artifact_root).unwrap();

        // 1. Missing warm-start path must fail before creating any run directory
        let missing_ws = temp_dir.path().join("does_not_exist.mpk");
        let err_ws = validate_and_prepare_train_setup(
            "iphone",
            None,
            Some(&missing_ws),
            "cpu",
            Some(&artifact_root),
            None,
        );
        assert!(err_ws.is_err(), "Invalid --warm-start must fail fast");
        assert_eq!(
            std::fs::read_dir(&artifact_root).unwrap().count(),
            0,
            "No timestamped run directory may be created when --warm-start fails"
        );

        // 2. Legacy root without latest_run.json must fail before creating any run directory
        let legacy_root = temp_dir.path().join("legacy_android");
        std::fs::create_dir_all(&legacy_root).unwrap();
        std::fs::write(legacy_root.join("model_epoch_14.mpk"), b"legacy").unwrap();
        let err_legacy = validate_and_prepare_train_setup(
            "iphone",
            None,
            Some(&legacy_root),
            "cpu",
            Some(&artifact_root),
            None,
        );
        assert!(
            err_legacy.is_err(),
            "Legacy root missing latest_run.json must fail fast"
        );
        assert_eq!(std::fs::read_dir(&artifact_root).unwrap().count(), 0);

        // 3. Invalid --exclude-target-eval must fail before creating any run directory
        let err_exclude = validate_and_prepare_train_setup(
            "android",
            Some("banana"),
            None,
            "cpu",
            Some(&artifact_root),
            None,
        );
        assert!(
            err_exclude.is_err(),
            "Invalid --exclude-target-eval must fail fast"
        );
        assert_eq!(std::fs::read_dir(&artifact_root).unwrap().count(), 0);

        // 4. Invalid --device must fail before creating any run directory
        let err_device = validate_and_prepare_train_setup(
            "android",
            None,
            None,
            "tpu",
            Some(&artifact_root),
            None,
        );
        assert!(err_device.is_err(), "Invalid --device must fail fast");
        assert_eq!(std::fs::read_dir(&artifact_root).unwrap().count(), 0);
    }
}
