use super::batch::compute_channel_norm_stats;
use super::extraction::extract_dataset_tap_samples;
use super::reports::export_training_reports;
use super::run_dir::{
    format_local_rfc3339, normalize_path_slashes, platform_slug, resolve_warm_start_checkpoint,
    write_file_atomic, write_latest_run_reference, write_run_initialization_artifacts,
};
use super::trainer::{train_model_on_splits_internal, SplitTrainingParams};
use super::types::{
    DataSplits, LatestRunMetricsSummary, LatestRunReference, RunInvocationContext, RunOutputMode,
    TrainingOptions, TrainingOutcome,
};
use crate::dataset::{extract_physical_fruit_tag, PlatformTarget};
use crate::model::DurianMobileNetV4;
use anyhow::{Context, Result};
use burn::tensor::Device;
use jiff::ZonedDateTime;
use std::path::{Path, PathBuf};

/// Verify cross-platform transfer has zero data leakage.
///
/// Ensures that source platform's training fruits do not appear in target platform's
/// validation or test sets. This is critical for honest evaluation of cross-platform
/// transfer learning performance (Android -> iPhone).
///
/// # Arguments
/// - `source_meta`: Metadata from source platform checkpoint (.meta.json)
/// - `target_val_fruit_ids`: Unique fruit_ids in target platform's validation split
/// - `target_test_fruit_ids`: Unique fruit_ids in target platform's test split
///
/// # Returns
/// - `Ok(())`: No leakage detected, safe to proceed with warm-start transfer
/// - `Err`: Overlap detected, reports overlapping fruit_ids and count
///
/// # Anti-Leakage Contract
/// ```text
/// source.train_fruit_ids ∩ (target_val ∪ target_test) == ∅
/// ```
///
/// # Examples
/// ```no_run
/// use durian_sonic::training::verify_cross_platform_anti_leakage;
/// use durian_sonic::model::ModelBundleMetadata;
///
/// let source_meta = ModelBundleMetadata {
///     schema_version: 2,
///     architecture: "mobilenetv4_conv_small".to_string(),
///     input_channels: 3,
///     input_height: 128,
///     input_width: 128,
///     num_classes: 3,
///     pooling_mode: "freq_preserve".to_string(),
///     freq_bands: Some(4),
///     head_proj_dim: 128,
///     physics_features_dim: 4,
///     num_parameters: 2_720_000,
///     artifact_size_bytes: 10_900_000,
///     channel_norm_mean: [0.0, 0.0, 0.0],
///     channel_norm_std: [1.0, 1.0, 1.0],
///     init_mode: "imagenet_pretrained".to_string(),
///     pretrained_source: Some("pretrained/mobilenetv4_conv_small.burnpack".to_string()),
///     trained_platform: "android".to_string(),
///     split_seed: 42,
///     train_fruit_ids: vec![1, 2, 3],
///     val_fruit_ids: vec![4, 5],
///     test_fruit_ids: vec![6, 7],
///     excluded_fruit_ids: vec![],
/// };
///
/// let target_val = vec![10, 11];
/// let target_test = vec![20, 21];
///
/// verify_cross_platform_anti_leakage(&source_meta, &target_val, &target_test)
///     .expect("No leakage");
/// ```
pub fn verify_cross_platform_anti_leakage(
    source_meta: &crate::model::ModelBundleMetadata,
    target_val_fruit_ids: &[u32],
    target_test_fruit_ids: &[u32],
) -> Result<()> {
    use std::collections::HashSet;

    // Build sets for efficient intersection
    let source_train_set: HashSet<u32> = source_meta.train_fruit_ids.iter().copied().collect();
    let target_eval_set: HashSet<u32> = target_val_fruit_ids
        .iter()
        .chain(target_test_fruit_ids.iter())
        .copied()
        .collect();

    // Find overlapping fruit_ids
    let overlaps: Vec<u32> = source_train_set
        .intersection(&target_eval_set)
        .copied()
        .collect();

    if !overlaps.is_empty() {
        anyhow::bail!(
            "Cross-platform data leakage detected: {} fruit_id(s) from source train appear in target val/test: {:?}. \
             Source platform must be retrained with --exclude-target-eval to filter these fruits.",
            overlaps.len(),
            overlaps
        );
    }

    Ok(())
}

/// Run end-to-end platform training workflow.
///
/// Loads platform metadata, computes class weights from raw counts,
/// partitions by fruit_id, extracts tap samples with train-only oversampling,
/// and delegates to train_model_on_splits.
///
/// # Arguments
/// - `config`: Configuration with DSP, dataset, training, and model parameters
/// - `platform`: Target platform (iPhone or Android)
/// - `output_path`: Destination run directory where snapshots, checkpoints, metadata, and reports are written
/// - `device`: Autodiff-enabled backend device for training (e.g., `Device::flex().autodiff()`)
/// - `options`: `TrainingOptions` controlling warm-start, target-eval exclusion, and run tracking
///
/// # Returns
/// `TrainingOutcome` with platform, class weights, best epoch, artifact path/size, and test evaluation
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::{run_platform_training, TrainingOptions};
/// use durian_sonic::config::Config;
/// use durian_sonic::dataset::PlatformTarget;
/// use burn::tensor::Device;
/// use std::path::Path;
///
/// let config = Config::default();
/// let platform = PlatformTarget::Iphone;
/// let output = Path::new("artifacts/durian_iphone/2026-12-28_10-00-00");
/// let device = Device::flex().autodiff();
/// let options = TrainingOptions::default();
///
/// let outcome = run_platform_training(
///     &config,
///     platform,
///     output,
///     &device,
///     &options,
/// );
/// ```
pub fn run_platform_training(
    config: &crate::config::Config,
    platform: PlatformTarget,
    output_path: &Path,
    device: &Device,
    options: &TrainingOptions,
) -> Result<TrainingOutcome> {
    use crate::dataset::{
        compute_class_weights, load_and_verify_metadata, stratified_group_split_by_fruit,
    };

    // Resolve warm-start checkpoint before creating run directory or writing snapshots (FR-013)
    let resolved_warm_start = if let Some(ref pre_resolved) = options.resolved_warm_start {
        Some(pre_resolved.clone())
    } else if let Some(ref raw_input) = options.warm_start_checkpoint {
        let resolved = resolve_warm_start_checkpoint(raw_input)?;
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
        Some(resolved)
    } else {
        None
    };

    // Validate resolved_run invariants before creating directories or writing snapshots
    if let Some(ref resolved) = options.resolved_run {
        anyhow::ensure!(
            resolved.run_dir == output_path,
            "ResolvedRunDir.run_dir ('{}') does not match output_path ('{}')",
            resolved.run_dir.display(),
            output_path.display()
        );
        if resolved.output_mode == RunOutputMode::DefaultTimestamped {
            anyhow::ensure!(
                resolved.run_id.is_some() && resolved.artifact_root.is_some(),
                "Invalid ResolvedRunDir: DefaultTimestamped mode requires both run_id and artifact_root"
            );
        }
    }

    // Ensure run directory exists before dataset loading and announce destination (FR-004)
    std::fs::create_dir_all(output_path).with_context(|| {
        format!(
            "Failed to create run directory '{}'. Check directory permissions and disk space.",
            output_path.display()
        )
    })?;

    let (run_id, output_mode, started_at) = match &options.resolved_run {
        Some(resolved) => (
            resolved.run_id.clone(),
            resolved.output_mode,
            resolved.started_at.clone(),
        ),
        None => (
            None,
            RunOutputMode::CustomOutput,
            format_local_rfc3339(&ZonedDateTime::now()),
        ),
    };

    let mode_label = match output_mode {
        RunOutputMode::DefaultTimestamped => "default timestamped",
        RunOutputMode::CustomOutput => "custom output",
    };
    tracing::info!("Run Directory: {} ({})", output_path.display(), mode_label);
    if options.resolved_run.is_none() {
        println!("Run Directory: {} ({})", output_path.display(), mode_label);
    }

    // Persist effective config snapshot and launch context before dataset loading (FR-008)
    let warm_start_input = options
        .warm_start_checkpoint
        .as_ref()
        .or_else(|| resolved_warm_start.as_ref().map(|r| &r.input_path))
        .map(|p| normalize_path_slashes(p));
    let resolved_warm_start_checkpoint = resolved_warm_start
        .as_ref()
        .map(|r| normalize_path_slashes(&r.checkpoint_path));

    let run_context = RunInvocationContext {
        schema_version: 1,
        run_id: run_id.clone(),
        target_platform: platform_slug(platform).to_string(),
        started_at: started_at.clone(),
        output_mode,
        run_dir: normalize_path_slashes(output_path),
        source_config_path: options
            .source_config_path
            .as_deref()
            .map(normalize_path_slashes),
        compute_device: options.compute_device.clone().unwrap_or_default(),
        warm_start_input,
        resolved_warm_start_checkpoint,
        exclude_target_eval_platform: options
            .exclude_target_eval_platform
            .map(|p| platform_slug(p).to_string()),
    };
    write_run_initialization_artifacts(output_path, config, &run_context)?;

    let data_dir = PathBuf::from(&config.dataset.data_dir);

    // Resolve platform-specific paths
    let csv_path = platform.metadata_csv_path(&data_dir);
    let audio_dir = platform.audio_subdir(&data_dir);

    // Load and verify metadata
    use std::io::Write;
    tracing::info!("Loading and verifying dataset metadata (SHA-256)...");
    println!("[1/3] Loading and verifying dataset metadata (SHA-256)...");
    let _ = std::io::stdout().flush();

    let (records, integrity_report) = load_and_verify_metadata(&csv_path, &audio_dir, true)
        .context("Failed to load and verify platform metadata")?;

    // Compute class weights from raw metadata counts (before tap slicing)
    let class_weights = compute_class_weights(&integrity_report.class_counts);

    // Partition records by fruit_id with stratified group split
    let splits = stratified_group_split_by_fruit(
        &records,
        config.dataset.train_ratio,
        config.dataset.val_ratio,
        config.dataset.split_seed,
    )?;

    // Collect fruit_ids from splits for metadata tracking
    let mut train_fruit_ids: Vec<u32> = splits.train.iter().map(|r| r.fruit_id).collect();
    train_fruit_ids.sort_unstable();
    train_fruit_ids.dedup();

    let mut val_fruit_ids: Vec<u32> = splits.val.iter().map(|r| r.fruit_id).collect();
    val_fruit_ids.sort_unstable();
    val_fruit_ids.dedup();

    let mut test_fruit_ids: Vec<u32> = splits.test.iter().map(|r| r.fruit_id).collect();
    test_fruit_ids.sort_unstable();
    test_fruit_ids.dedup();

    // Handle --exclude-target-eval: load target platform and filter source train split
    let mut excluded_fruit_ids: Vec<u32> = Vec::new();
    let train_records_filtered = if let Some(target_platform) = options.exclude_target_eval_platform
    {
        tracing::info!(
            "Filtering source train split: excluding {:?} Val/Test fruits for leak-free transfer",
            target_platform
        );
        println!(
            "      Filtering source train split: excluding {:?} Val/Test fruits for leak-free transfer",
            target_platform
        );

        // Load target platform metadata
        let target_csv_path = target_platform.metadata_csv_path(&data_dir);
        let target_audio_dir = target_platform.audio_subdir(&data_dir);
        let (target_records, _) =
            load_and_verify_metadata(&target_csv_path, &target_audio_dir, false).with_context(
                || {
                    format!(
                        "Failed to load target platform {:?} metadata",
                        target_platform
                    )
                },
            )?;

        // Split target platform to get Val/Test fruit_ids
        let target_splits = stratified_group_split_by_fruit(
            &target_records,
            config.dataset.train_ratio,
            config.dataset.val_ratio,
            config.dataset.split_seed,
        )?;

        let mut target_val_fruits: Vec<u32> =
            target_splits.val.iter().map(|r| r.fruit_id).collect();
        target_val_fruits.sort_unstable();
        target_val_fruits.dedup();

        let mut target_test_fruits: Vec<u32> =
            target_splits.test.iter().map(|r| r.fruit_id).collect();
        target_test_fruits.sort_unstable();
        target_test_fruits.dedup();

        // Combine target Val+Test fruits
        let mut target_eval_fruits = target_val_fruits;
        target_eval_fruits.extend(&target_test_fruits);
        target_eval_fruits.sort_unstable();
        target_eval_fruits.dedup();

        // Filter source train records: exclude any fruit_id in target Val/Test
        let filtered: Vec<_> = splits
            .train
            .iter()
            .filter(|r| !target_eval_fruits.contains(&r.fruit_id))
            .cloned()
            .collect();

        let filtered_count = splits.train.len() - filtered.len();
        excluded_fruit_ids = target_eval_fruits;

        // Update train_fruit_ids to reflect filtered set
        train_fruit_ids = filtered.iter().map(|r| r.fruit_id).collect();
        train_fruit_ids.sort_unstable();
        train_fruit_ids.dedup();

        tracing::info!(
            "      Excluded {} source train records covering {} target eval fruits",
            filtered_count,
            excluded_fruit_ids.len()
        );
        println!(
            "      Excluded {} source train records covering {} target eval fruits",
            filtered_count,
            excluded_fruit_ids.len()
        );

        filtered
    } else {
        splits.train.to_vec()
    };

    tracing::info!(
        "Verified {} files ({} unique fruits) | Class weights: [{:.3}, {:.3}, {:.3}]",
        integrity_report.total_files,
        integrity_report.unique_fruits,
        class_weights[0],
        class_weights[1],
        class_weights[2]
    );
    println!(
        "      Verified {} files ({} unique fruits) | Class weights: [{:.3}, {:.3}, {:.3}]",
        integrity_report.total_files,
        integrity_report.unique_fruits,
        class_weights[0],
        class_weights[1],
        class_weights[2]
    );
    tracing::info!(
        "Anti-leakage split: Train={} files, Val={} files, Test={} files",
        train_records_filtered.len(),
        splits.val.len(),
        splits.test.len()
    );
    println!(
        "      Anti-leakage split: Train={} files, Val={} files, Test={} files\n",
        train_records_filtered.len(),
        splits.val.len(),
        splits.test.len()
    );
    tracing::info!(
        "Extracting DSP tap features (22.05 kHz, Log-Mel 128x128 + 4 physics features)..."
    );
    println!(
        "[2/3] Extracting DSP tap features (22.05 kHz, Log-Mel 128x128 + 4 physics features)..."
    );
    let _ = std::io::stdout().flush();

    // Extract tap samples with train-only oversampling
    let train_samples = extract_dataset_tap_samples(
        &train_records_filtered,
        &audio_dir,
        &config.dsp,
        true, // is_train
    )
    .context("Failed to extract Train tap samples")?;

    let val_samples = extract_dataset_tap_samples(
        &splits.val,
        &audio_dir,
        &config.dsp,
        false, // is_train
    )
    .context("Failed to extract Validation tap samples")?;

    let test_samples = extract_dataset_tap_samples(
        &splits.test,
        &audio_dir,
        &config.dsp,
        false, // is_train
    )
    .context("Failed to extract Test tap samples")?;

    // Assert zero fruit_id overlap across splits
    let train_fruits: std::collections::HashSet<u32> =
        train_samples.iter().map(|s| s.fruit_id).collect();
    let val_fruits: std::collections::HashSet<u32> =
        val_samples.iter().map(|s| s.fruit_id).collect();
    let test_fruits: std::collections::HashSet<u32> =
        test_samples.iter().map(|s| s.fruit_id).collect();

    anyhow::ensure!(
        train_fruits.is_disjoint(&val_fruits),
        "Train and Val splits have overlapping fruit_ids"
    );
    anyhow::ensure!(
        train_fruits.is_disjoint(&test_fruits),
        "Train and Test splits have overlapping fruit_ids"
    );
    anyhow::ensure!(
        val_fruits.is_disjoint(&test_fruits),
        "Val and Test splits have overlapping fruit_ids"
    );

    // Assert zero physical `_T<digits>` fruit tag overlap across splits
    let train_tags: std::collections::HashSet<u32> = train_records_filtered
        .iter()
        .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
        .collect();
    let val_tags: std::collections::HashSet<u32> = splits
        .val
        .iter()
        .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
        .collect();
    let test_tags: std::collections::HashSet<u32> = splits
        .test
        .iter()
        .filter_map(|r| extract_physical_fruit_tag(&r.original_filename))
        .collect();

    anyhow::ensure!(
        train_tags.is_disjoint(&val_tags),
        "Train and Val splits have overlapping physical _T fruit tags"
    );
    anyhow::ensure!(
        train_tags.is_disjoint(&test_tags),
        "Train and Test splits have overlapping physical _T fruit tags"
    );
    anyhow::ensure!(
        val_tags.is_disjoint(&test_tags),
        "Val and Test splits have overlapping physical _T fruit tags"
    );

    // Compute 3-channel normalization stats from Train split only
    println!("[2.5/3] Computing 3-channel normalization statistics from Train split...");
    let norm_stats = compute_channel_norm_stats(&train_samples);
    println!(
        "      Channel stats: mean=[{:.3}, {:.3}, {:.3}], std=[{:.3}, {:.3}, {:.3}]",
        norm_stats.mean[0],
        norm_stats.mean[1],
        norm_stats.mean[2],
        norm_stats.std[0],
        norm_stats.std[1],
        norm_stats.std[2]
    );

    // Initialize model: standard from_config or warm-start transfer
    let (model, init_mode, pretrained_source) = if let Some(ref resolved_ws) = resolved_warm_start {
        let checkpoint_path = &resolved_ws.checkpoint_path;
        let meta_path = &resolved_ws.metadata_path;

        println!(
            "[2.6/3] Cross-platform warm-start: loading backbone from {:?}...",
            checkpoint_path
        );

        // Load source checkpoint metadata for anti-leakage verification
        let source_meta: crate::model::ModelBundleMetadata = if meta_path.exists() {
            let meta_json = std::fs::read_to_string(meta_path).with_context(|| {
                format!(
                    "Failed to read source metadata from '{}'. Check file permissions.",
                    meta_path.display()
                )
            })?;
            serde_json::from_str(&meta_json).with_context(|| {
                format!(
                    "Failed to parse source metadata from '{}'. Re-run source training to regenerate valid metadata.",
                    meta_path.display()
                )
            })?
        } else {
            anyhow::bail!(
                "Warm-start checkpoint missing metadata file: '{}'. Cross-platform transfer requires .meta.json.",
                meta_path.display()
            );
        };

        // Verify zero leakage: source train_fruit_ids must be disjoint from target val+test
        verify_cross_platform_anti_leakage(&source_meta, &val_fruit_ids, &test_fruit_ids)
            .with_context(|| {
                format!(
                    "Cross-platform anti-leakage gate failed for checkpoint '{}'",
                    checkpoint_path.display()
                )
            })?;

        println!(
            "      Anti-leakage verification: PASS (source train disjoint from target val+test)"
        );

        // Create fresh target model and load backbone from source
        let fresh_model = DurianMobileNetV4::from_config_random(&config.model, device);
        let transferred_model = fresh_model
            .load_backbone_from_checkpoint(checkpoint_path, device)
            .with_context(|| {
                format!(
                    "Failed to load backbone from warm-start checkpoint '{}'",
                    checkpoint_path.display()
                )
            })?;

        println!(
            "      Transferred backbone weights from {} (head remains fresh for target platform)",
            checkpoint_path.display()
        );

        (
            transferred_model,
            "cross_platform_warm_start".to_string(),
            Some(normalize_path_slashes(checkpoint_path)),
        )
    } else {
        // Standard initialization: strictly load verified ImageNet pretrained weights when enabled
        let init_mode = if config.model.use_pretrained {
            "imagenet_pretrained".to_string()
        } else {
            "random_init".to_string()
        };
        let pretrained_src = if config.model.use_pretrained {
            Some(config.model.pretrained_path.clone())
        } else {
            None
        };
        let initialized_model = DurianMobileNetV4::try_from_config(&config.model, device)
            .with_context(|| {
                if config.model.use_pretrained {
                    format!(
                        "Failed to load pretrained MobileNetV4 backbone from '{}'",
                        config.model.pretrained_path
                    )
                } else {
                    "Failed to initialize DurianMobileNetV4".to_string()
                }
            })?;
        if config.model.use_pretrained {
            println!(
                "[2.6/3] Loaded verified ImageNet pretrained MobileNetV4 backbone from '{}' ({} total params)",
                config.model.pretrained_path,
                initialized_model.num_params_count()
            );
        } else {
            println!(
                "[2.6/3] Initialized DurianMobileNetV4 from scratch ({} total params)",
                initialized_model.num_params_count()
            );
        }
        (initialized_model, init_mode, pretrained_src)
    };

    let model_num_parameters = model.num_params_count();

    // Train the model (single-pass report export performed below after metadata enrichment)
    let splits = DataSplits {
        train: &train_samples,
        val: &val_samples,
        test: &test_samples,
    };
    let has_pretrained_backbone = config.model.use_pretrained || resolved_warm_start.is_some();
    let mut outcome = train_model_on_splits_internal(
        model,
        &SplitTrainingParams {
            splits: &splits,
            norm_stats: &norm_stats,
            class_weights: &class_weights,
            config,
            checkpoint_dir: output_path,
            device,
            platform,
            export_reports: false,
            has_pretrained_backbone,
        },
    )?;

    // Enrich outcome with cross-platform transfer metadata
    outcome.platform = platform;
    outcome.init_mode = init_mode;
    outcome.pretrained_source = pretrained_source;
    outcome.train_fruit_ids = train_fruit_ids;
    outcome.val_fruit_ids = val_fruit_ids;
    outcome.test_fruit_ids = test_fruit_ids;
    outcome.excluded_fruit_ids = excluded_fruit_ids;
    outcome.split_seed = config.dataset.split_seed;

    // Export enriched training reports strictly (FR-010, FR-011)
    outcome.report_files = export_training_reports(
        &outcome,
        config,
        (train_samples.len(), val_samples.len(), test_samples.len()),
        output_path,
    )
    .with_context(|| {
        format!(
            "Failed to export training reports into '{}'. Check directory permissions and disk space; saved checkpoint preserved at '{}'.",
            output_path.display(),
            outcome.artifact_path.display()
        )
    })?;

    // Save ModelBundleMetadata atomically as .meta.json (FR-010)
    let meta_path = outcome.artifact_path.with_extension("meta.json");
    let metadata = crate::model::ModelBundleMetadata {
        schema_version: 2,
        architecture: config.model.architecture.clone(),
        input_channels: config.model.input_channels,
        input_height: config.model.input_height,
        input_width: config.model.input_width,
        num_classes: config.model.num_classes,
        pooling_mode: config.model.pooling_mode.clone(),
        freq_bands: if config.model.pooling_mode == "freq_preserve" {
            Some(config.model.freq_bands)
        } else {
            None
        },
        head_proj_dim: config.model.head_proj_dim,
        physics_features_dim: config.model.physics_features_dim,
        num_parameters: model_num_parameters,
        artifact_size_bytes: outcome.artifact_size_bytes,
        channel_norm_mean: [norm_stats.mean[0], norm_stats.mean[1], norm_stats.mean[2]],
        channel_norm_std: [norm_stats.std[0], norm_stats.std[1], norm_stats.std[2]],
        init_mode: outcome.init_mode.clone(),
        pretrained_source: outcome.pretrained_source.clone(),
        trained_platform: format!("{:?}", outcome.platform),
        split_seed: outcome.split_seed,
        train_fruit_ids: outcome.train_fruit_ids.clone(),
        val_fruit_ids: outcome.val_fruit_ids.clone(),
        test_fruit_ids: outcome.test_fruit_ids.clone(),
        excluded_fruit_ids: outcome.excluded_fruit_ids.clone(),
    };

    let meta_json = serde_json::to_string_pretty(&metadata)
        .context("Failed to serialize ModelBundleMetadata")?;
    write_file_atomic(&meta_path, meta_json.as_bytes()).with_context(|| {
        format!(
            "Failed to persist model metadata '{}'. Check directory permissions and disk space; saved checkpoint preserved at '{}'.",
            meta_path.display(),
            outcome.artifact_path.display()
        )
    })?;

    tracing::info!("Saved model bundle metadata: {}", meta_path.display());

    // Atomically update latest_run.json strictly on completed default timestamped runs (FR-009)
    if let Some(ref resolved) = options.resolved_run {
        if resolved.output_mode == RunOutputMode::DefaultTimestamped {
            let (completed_run_id, artifact_root) =
                match (&resolved.run_id, &resolved.artifact_root) {
                    (Some(id), Some(root)) => (id, root),
                    _ => anyhow::bail!(
                        "Invalid ResolvedRunDir: DefaultTimestamped mode requires both run_id and artifact_root to update latest_run.json"
                    ),
                };
            {
                let checkpoint_name = outcome
                    .artifact_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid checkpoint filename in '{}'.",
                            outcome.artifact_path.display()
                        )
                    })?;
                let meta_name =
                    meta_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Invalid metadata filename in '{}'.",
                                meta_path.display()
                            )
                        })?;

                let reference = LatestRunReference {
                    schema_version: 1,
                    platform: platform_slug(platform).to_string(),
                    run_id: completed_run_id.clone(),
                    started_at: resolved.started_at.clone(),
                    completed_at: format_local_rfc3339(&ZonedDateTime::now()),
                    best_epoch: outcome.best_epoch,
                    epochs_run: outcome.epochs_run,
                    checkpoint_rel_path: format!("{}/{}", completed_run_id, checkpoint_name),
                    metadata_rel_path: format!("{}/{}", completed_run_id, meta_name),
                    config_snapshot_rel_path: format!("{}/config_snapshot.toml", completed_run_id),
                    run_context_rel_path: format!("{}/run_context.json", completed_run_id),
                    metrics: LatestRunMetricsSummary {
                        val_recording_macro_f1: outcome.val_evaluation.recording_level.macro_f1,
                        val_recording_balanced_accuracy: outcome
                            .val_evaluation
                            .recording_level
                            .balanced_accuracy,
                        val_recording_overall_accuracy: outcome
                            .val_evaluation
                            .recording_level
                            .overall_accuracy,
                        test_recording_macro_f1: outcome.test_evaluation.recording_level.macro_f1,
                        test_recording_balanced_accuracy: outcome
                            .test_evaluation
                            .recording_level
                            .balanced_accuracy,
                        test_recording_overall_accuracy: outcome
                            .test_evaluation
                            .recording_level
                            .overall_accuracy,
                        test_recording_critical_fp_ripe_rate: outcome
                            .test_evaluation
                            .recording_level
                            .critical_fp_ripe_rate,
                        test_tap_macro_f1: outcome.test_evaluation.tap_level.macro_f1,
                        artifact_size_bytes: outcome.artifact_size_bytes,
                    },
                };

                let latest_path = write_latest_run_reference(artifact_root, &reference)?;
                tracing::info!("Updated latest run reference: {}", latest_path.display());
            }
        }
    }

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn test_run_platform_training_end_to_end_synthetic_dataset() {
        use crate::config::Config;
        use crate::dataset::PlatformTarget;
        use std::fs;
        use std::io::Write;
        use tempfile::tempdir;

        let device = Device::flex().autodiff(); // Use autodiff device for training

        // Create a temporary directory structure for synthetic dataset
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let data_dir = temp_dir.path().join("data");
        let audio_dir = data_dir.join("sound_iphone");
        let artifacts_dir = temp_dir.path().join("artifacts");

        fs::create_dir_all(&audio_dir).expect("Failed to create audio dir");
        fs::create_dir_all(&artifacts_dir).expect("Failed to create artifacts dir");

        // Create synthetic metadata CSV with disjoint fruit_ids across splits
        // 9 recordings: 3 Unripe (fruit_id 1,2,3), 3 Ripe (4,5,6), 3 Overripe (7,8,9)
        let csv_path = data_dir.join("metadata_iphone.csv"); // Match expected filename
        let mut csv_file = fs::File::create(&csv_path).expect("Failed to create CSV");
        writeln!(
            csv_file,
            "sample_num,fruit_id,ripeness,filename,original_filename,file_size_bytes,file_date"
        )
        .unwrap();

        // Create 9 synthetic recordings with disjoint fruit_ids
        for fruit_id in 1..=9 {
            let ripeness = match fruit_id {
                1..=3 => "Unripe",
                4..=6 => "Ripe",
                _ => "Overripe",
            };
            let filename = format!("audio_{:03}.wav", fruit_id);
            writeln!(
                csv_file,
                "{},{},{},{},{},{},2026-11-27",
                fruit_id,
                fruit_id,
                ripeness,
                filename,
                filename,
                44144 // actual size of WAV file (12 + 24 + 8 + 44100 bytes)
            )
            .unwrap();

            // Create a minimal synthetic per-fruit 1-second sine-wave WAV file
            let audio_path = audio_dir.join(format!("audio_{:03}.wav", fruit_id));

            // Create a minimal valid WAV file (44 bytes header + 22050 samples * 2 bytes)
            let mut wav_data = Vec::new();

            // RIFF header
            wav_data.extend_from_slice(b"RIFF");
            let file_size: u32 = 36 + 22050 * 2; // 44 byte header - 8 + data
            wav_data.extend_from_slice(&file_size.to_le_bytes());
            wav_data.extend_from_slice(b"WAVE");

            // fmt chunk
            wav_data.extend_from_slice(b"fmt ");
            wav_data.extend_from_slice(&16u32.to_le_bytes()); // chunk size
            wav_data.extend_from_slice(&1u16.to_le_bytes()); // PCM format
            wav_data.extend_from_slice(&1u16.to_le_bytes()); // mono
            wav_data.extend_from_slice(&22050u32.to_le_bytes()); // sample rate
            wav_data.extend_from_slice(&44100u32.to_le_bytes()); // byte rate (sample_rate * channels * bytes_per_sample)
            wav_data.extend_from_slice(&2u16.to_le_bytes()); // block align (channels * bytes_per_sample)
            wav_data.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

            // data chunk
            wav_data.extend_from_slice(b"data");
            let data_size: u32 = 22050 * 2; // 22050 samples * 2 bytes
            wav_data.extend_from_slice(&data_size.to_le_bytes());

            // Audio data with unique content per fruit_id (simple sine wave with different frequency)
            // This ensures each file has a unique SHA-256 hash
            let frequency = 440.0 + (fruit_id as f32 * 10.0); // Different frequency per fruit
            for i in 0..22050 {
                let t = i as f32 / 22050.0;
                let sample = (2.0 * std::f32::consts::PI * frequency * t).sin() * 0.1;
                let sample_i16 = (sample * 32767.0) as i16;
                wav_data.extend_from_slice(&sample_i16.to_le_bytes());
            }

            fs::write(&audio_path, wav_data).expect("Failed to write audio file");
        }

        // Create a minimal config pointing to our synthetic dataset
        let mut config = Config::default();
        config.dataset.data_dir = data_dir.to_string_lossy().to_string();
        config.model.use_pretrained = false; // Do not require gitignored pretrained weights in CI
        config.training.epochs = 2; // Run only 2 epochs for speed
        config.training.batch_size = 4;
        config.training.early_stopping_patience = 1;

        let output_path = artifacts_dir.join("model_test.mpk");

        // Create default training options
        let options = TrainingOptions::default();

        // Run platform training with synthetic dataset
        let result = run_platform_training(
            &config,
            PlatformTarget::Iphone,
            &output_path,
            &device,
            &options,
        );

        // Verify training completes successfully
        assert!(
            result.is_ok(),
            "Platform training should complete successfully with synthetic dataset: {:?}",
            result.err()
        );
    }

    fn make_source_metadata(train_fruit_ids: Vec<u32>) -> crate::model::ModelBundleMetadata {
        crate::model::ModelBundleMetadata {
            schema_version: 2,
            architecture: "mobilenetv4_conv_small".to_string(),
            input_channels: 3,
            input_height: 128,
            input_width: 128,
            num_classes: 3,
            pooling_mode: "freq_preserve".to_string(),
            freq_bands: Some(4),
            head_proj_dim: 128,
            physics_features_dim: 4,
            num_parameters: 2_720_000,
            artifact_size_bytes: 10_900_000,
            channel_norm_mean: [0.0, 0.0, 0.0],
            channel_norm_std: [1.0, 1.0, 1.0],
            init_mode: "imagenet_pretrained".to_string(),
            pretrained_source: Some("pretrained/mobilenetv4_conv_small.burnpack".to_string()),
            trained_platform: "android".to_string(),
            split_seed: 42,
            train_fruit_ids,
            val_fruit_ids: vec![100, 101],
            test_fruit_ids: vec![200, 201],
            excluded_fruit_ids: vec![],
        }
    }

    #[test]
    fn test_verify_cross_platform_anti_leakage_pass() {
        let source_meta = make_source_metadata(vec![1, 2, 3, 4, 5]);
        let result = verify_cross_platform_anti_leakage(&source_meta, &[10, 11], &[20, 21]);
        assert!(
            result.is_ok(),
            "Disjoint fruit_ids must pass anti-leakage gate"
        );
    }

    #[test]
    fn test_verify_cross_platform_anti_leakage_fail_val_overlap() {
        let source_meta = make_source_metadata(vec![1, 2, 3, 10]);
        let err = verify_cross_platform_anti_leakage(&source_meta, &[10, 11], &[20, 21])
            .expect_err("Overlap with target_val_fruit_ids must fail");
        let msg = err.to_string();
        assert!(msg.contains("1 fruit_id(s)"), "Unexpected error: {}", msg);
        assert!(
            msg.contains("10"),
            "Error should report overlapping id 10: {}",
            msg
        );
    }

    #[test]
    fn test_verify_cross_platform_anti_leakage_fail_test_overlap() {
        let source_meta = make_source_metadata(vec![1, 2, 3, 21]);
        let err = verify_cross_platform_anti_leakage(&source_meta, &[10, 11], &[20, 21])
            .expect_err("Overlap with target_test_fruit_ids must fail");
        let msg = err.to_string();
        assert!(msg.contains("1 fruit_id(s)"), "Unexpected error: {}", msg);
        assert!(
            msg.contains("21"),
            "Error should report overlapping id 21: {}",
            msg
        );
    }

    #[test]
    fn test_verify_cross_platform_anti_leakage_fail_multiple_overlaps() {
        let source_meta = make_source_metadata(vec![1, 10, 11, 20, 30]);
        let err = verify_cross_platform_anti_leakage(&source_meta, &[10, 11], &[20, 21])
            .expect_err("Multiple overlaps across val and test must fail");
        let msg = err.to_string();
        assert!(msg.contains("3 fruit_id(s)"), "Unexpected error: {}", msg);
        assert!(msg.contains("10") && msg.contains("11") && msg.contains("20"));
    }

    fn create_synthetic_platform_dataset(
        data_dir: &Path,
        platform: PlatformTarget,
        fruit_id_offset: u32,
    ) {
        use std::fs;
        use std::io::Write;

        let audio_dir = platform.audio_subdir(data_dir);
        let csv_path = platform.metadata_csv_path(data_dir);
        fs::create_dir_all(&audio_dir).expect("Failed to create audio dir");

        let mut csv_file = fs::File::create(&csv_path).expect("Failed to create metadata CSV");
        writeln!(
            csv_file,
            "sample_num,fruit_id,ripeness,filename,original_filename,file_size_bytes,file_date"
        )
        .unwrap();

        for idx in 1..=9u32 {
            let fruit_id = fruit_id_offset + idx;
            let ripeness = match idx {
                1..=3 => "Unripe",
                4..=6 => "Ripe",
                _ => "Overripe",
            };
            let filename = format!("audio_{:03}.wav", fruit_id);
            writeln!(
                csv_file,
                "{},{},{},{},{},{},2026-12-26",
                idx, fruit_id, ripeness, filename, filename, 44144
            )
            .unwrap();

            let audio_path = audio_dir.join(&filename);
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

            let frequency = 380.0 + (fruit_id as f32 * 7.0);
            for i in 0..22050 {
                let t = i as f32 / 22050.0;
                let sample = (2.0 * std::f32::consts::PI * frequency * t).sin() * 0.15;
                wav_data.extend_from_slice(&((sample * 32767.0) as i16).to_le_bytes());
            }
            fs::write(&audio_path, wav_data).expect("Failed to write synthetic WAV");
        }
    }

    fn make_fast_test_config(data_dir: &Path) -> crate::config::Config {
        let mut config = crate::config::Config::default();
        config.dataset.data_dir = data_dir.to_string_lossy().to_string();
        config.model.use_pretrained = false;
        config.training.epochs = 2;
        config.training.stage1_epochs = 0;
        config.training.batch_size = 4;
        config.training.early_stopping_patience = 2;
        config
    }

    fn assert_all_11_run_artifacts_exist(run_dir: &Path, best_epoch: usize) {
        let expected_files = [
            "config_snapshot.toml".to_string(),
            "run_context.json".to_string(),
            format!("model_epoch_{}.mpk", best_epoch),
            format!("model_epoch_{}.meta.json", best_epoch),
            "confusion_matrix.csv".to_string(),
            "confusion_matrix.png".to_string(),
            "confusion_matrix.svg".to_string(),
            "evaluation_report.md".to_string(),
            "metrics.json".to_string(),
            "test_predictions.csv".to_string(),
            "training_history.csv".to_string(),
        ];

        for name in &expected_files {
            assert!(
                run_dir.join(name).is_file(),
                "Expected artifact '{}' in '{}'",
                name,
                run_dir.display()
            );
        }

        let mpk_count = std::fs::read_dir(run_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("mpk"))
            .count();
        assert_eq!(mpk_count, 1, "Run directory must retain single best .mpk");
    }

    #[test]
    fn test_consecutive_default_runs_isolate_11_artifacts_preserve_legacy_and_update_latest() {
        use super::super::run_dir::{prepare_training_run_dir_under, read_latest_run_reference};
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().unwrap();
        let data_dir = temp_dir.path().join("data");
        let artifact_root = temp_dir.path().join("durian_android");
        fs::create_dir_all(&artifact_root).unwrap();
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Android, 0);

        // Pre-existing legacy root-level files must remain untouched
        let legacy_mpk = artifact_root.join("model_epoch_14.mpk");
        let legacy_report = artifact_root.join("metrics.json");
        fs::write(&legacy_mpk, b"legacy android checkpoint bytes").unwrap();
        fs::write(&legacy_report, br#"{"legacy": true}"#).unwrap();

        let config = make_fast_test_config(&data_dir);

        // Run 1
        let resolved1 = prepare_training_run_dir_under(&artifact_root, None).unwrap();
        let options1 = TrainingOptions {
            source_config_path: Some(PathBuf::from("configs/default.toml")),
            compute_device: Some("cpu (forced)".to_string()),
            resolved_run: Some(resolved1.clone()),
            ..TrainingOptions::default()
        };
        let outcome1 = run_platform_training(
            &config,
            PlatformTarget::Android,
            &resolved1.run_dir,
            &device,
            &options1,
        )
        .expect("Run 1 must succeed");

        assert_all_11_run_artifacts_exist(&resolved1.run_dir, outcome1.best_epoch);
        let latest1 = read_latest_run_reference(&artifact_root.join("latest_run.json")).unwrap();
        assert_eq!(Some(latest1.run_id.clone()), resolved1.run_id);
        assert_eq!(latest1.platform, "android");
        assert_eq!(latest1.best_epoch, outcome1.best_epoch);

        let run1_ctx_bytes = fs::read(resolved1.run_dir.join("run_context.json")).unwrap();
        let run1_ckpt_bytes = fs::read(&outcome1.artifact_path).unwrap();

        // Run 2 immediately after (same or next second)
        let resolved2 = prepare_training_run_dir_under(&artifact_root, None).unwrap();
        assert_ne!(resolved1.run_dir, resolved2.run_dir);
        let options2 = TrainingOptions {
            source_config_path: Some(PathBuf::from("configs/default.toml")),
            compute_device: Some("cpu (forced)".to_string()),
            resolved_run: Some(resolved2.clone()),
            ..TrainingOptions::default()
        };
        let outcome2 = run_platform_training(
            &config,
            PlatformTarget::Android,
            &resolved2.run_dir,
            &device,
            &options2,
        )
        .expect("Run 2 must succeed");

        assert_all_11_run_artifacts_exist(&resolved2.run_dir, outcome2.best_epoch);
        assert_eq!(
            fs::read(resolved1.run_dir.join("run_context.json")).unwrap(),
            run1_ctx_bytes,
            "Run 1 context must not be overwritten by Run 2"
        );
        assert_eq!(
            fs::read(&outcome1.artifact_path).unwrap(),
            run1_ckpt_bytes,
            "Run 1 checkpoint must not be overwritten by Run 2"
        );

        let latest2 = read_latest_run_reference(&artifact_root.join("latest_run.json")).unwrap();
        assert_eq!(Some(latest2.run_id.clone()), resolved2.run_id);
        assert_eq!(latest2.best_epoch, outcome2.best_epoch);

        // Pre-existing legacy root files must remain byte-for-byte unchanged
        assert_eq!(
            fs::read(&legacy_mpk).unwrap(),
            b"legacy android checkpoint bytes"
        );
        assert_eq!(fs::read(&legacy_report).unwrap(), br#"{"legacy": true}"#);
    }

    #[test]
    fn test_custom_output_inside_root_preserves_foreign_mpk_skips_latest_and_keeps_platform_id() {
        use super::super::run_dir::prepare_training_run_dir_under;
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().unwrap();
        let data_dir = temp_dir.path().join("data");
        let artifact_root = temp_dir.path().join("root_bucket");
        // Custom folder inside artifact_root without "android" or "iphone" in its name
        let custom_dir = artifact_root.join("manual_exp_xyz");
        fs::create_dir_all(&custom_dir).unwrap();
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Android, 0);

        // Pre-existing foreign checkpoint & sentinel latest_run.json in root
        let foreign_mpk = custom_dir.join("model_epoch_99.mpk");
        fs::write(&foreign_mpk, b"foreign checkpoint payload").unwrap();
        let sentinel_latest = artifact_root.join("latest_run.json");
        fs::write(&sentinel_latest, b"{\"sentinel\": true}").unwrap();

        let config = make_fast_test_config(&data_dir);
        let resolved_custom =
            prepare_training_run_dir_under(&artifact_root, Some(&custom_dir)).unwrap();
        let options = TrainingOptions {
            compute_device: Some("cpu (forced)".to_string()),
            resolved_run: Some(resolved_custom),
            ..TrainingOptions::default()
        };

        let outcome = run_platform_training(
            &config,
            PlatformTarget::Android,
            &custom_dir,
            &device,
            &options,
        )
        .expect("Custom output training must succeed");

        assert_eq!(outcome.artifact_path.parent(), Some(custom_dir.as_path()));
        assert_eq!(
            fs::read(&foreign_mpk).unwrap(),
            b"foreign checkpoint payload",
            "Foreign checkpoint must be preserved"
        );
        assert_eq!(
            fs::read(&sentinel_latest).unwrap(),
            b"{\"sentinel\": true}",
            "Custom output run must NEVER create or modify latest_run.json"
        );

        // Verify path-independent Android identity across every platform-bearing output file
        let cm_csv = fs::read_to_string(custom_dir.join("confusion_matrix.csv")).unwrap();
        assert!(cm_csv.contains("Android (WAV PCM)"));

        let metrics_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(custom_dir.join("metrics.json")).unwrap())
                .unwrap();
        assert_eq!(metrics_json["platform"], "Android (WAV PCM)");
        assert!(metrics_json["artifact_path"]
            .as_str()
            .unwrap()
            .contains("model_epoch_"));

        let report_md = fs::read_to_string(custom_dir.join("evaluation_report.md")).unwrap();
        assert!(report_md.contains("Android (WAV PCM)"));
        assert!(report_md.contains("confusion_matrix.png"));

        let cm_svg = fs::read_to_string(custom_dir.join("confusion_matrix.svg")).unwrap();
        assert!(cm_svg.contains("Android (WAV PCM)"));

        let cm_png = fs::read(custom_dir.join("confusion_matrix.png")).unwrap();
        assert!(cm_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let meta_path = outcome.artifact_path.with_extension("meta.json");
        let meta_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
        assert_eq!(meta_json["trained_platform"], "Android");

        let run_ctx: RunInvocationContext =
            serde_json::from_str(&fs::read_to_string(custom_dir.join("run_context.json")).unwrap())
                .unwrap();
        assert_eq!(run_ctx.target_platform, "android");
        assert_eq!(run_ctx.output_mode, RunOutputMode::CustomOutput);
        assert!(run_ctx.run_id.is_none());
    }

    #[test]
    fn test_pre_training_snapshots_on_dataset_failure_and_programmatic_defaults() {
        use super::super::run_dir::prepare_training_run_dir_under;
        use crate::config::Config;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().unwrap();
        let missing_data_dir = temp_dir.path().join("missing_data");
        let artifact_root = temp_dir.path().join("durian_android");
        let config = make_fast_test_config(&missing_data_dir);

        // Default run that fails during dataset load must still have written snapshots and NOT latest_run.json
        let resolved = prepare_training_run_dir_under(&artifact_root, None).unwrap();
        let options = TrainingOptions {
            resolved_run: Some(resolved.clone()),
            ..TrainingOptions::default()
        };
        let err = run_platform_training(
            &config,
            PlatformTarget::Android,
            &resolved.run_dir,
            &device,
            &options,
        );
        assert!(err.is_err(), "Missing dataset must fail training");

        let snapshot_path = resolved.run_dir.join("config_snapshot.toml");
        let context_path = resolved.run_dir.join("run_context.json");
        assert!(snapshot_path.is_file());
        assert!(context_path.is_file());
        assert!(!artifact_root.join("latest_run.json").exists());

        let reloaded = Config::from_file(&snapshot_path).unwrap();
        assert_eq!(reloaded, config);

        let ctx: RunInvocationContext =
            serde_json::from_str(&std::fs::read_to_string(&context_path).unwrap()).unwrap();
        assert_eq!(ctx.compute_device, "unspecified");
        assert!(ctx.source_config_path.is_none());

        // Direct programmatic call with TrainingOptions::default() (resolved_run == None)
        let direct_dir = temp_dir.path().join("direct_programmatic_run");
        let err_direct = run_platform_training(
            &config,
            PlatformTarget::Iphone,
            &direct_dir,
            &device,
            &TrainingOptions::default(),
        );
        assert!(err_direct.is_err());
        assert!(direct_dir.join("config_snapshot.toml").is_file());
        let direct_ctx: RunInvocationContext = serde_json::from_str(
            &std::fs::read_to_string(direct_dir.join("run_context.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(direct_ctx.output_mode, RunOutputMode::CustomOutput);
        assert!(direct_ctx.run_id.is_none());
        assert_eq!(direct_ctx.compute_device, "unspecified");
        assert!(direct_ctx.source_config_path.is_none());
    }

    #[test]
    fn test_report_failure_propagates_strictly_preserves_mpk_and_keeps_prior_latest_run() {
        use super::super::run_dir::prepare_training_run_dir_under;
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().unwrap();
        let data_dir = temp_dir.path().join("data");
        let artifact_root = temp_dir.path().join("durian_android");
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Android, 0);
        let config = make_fast_test_config(&data_dir);

        // Run 1 succeeds and establishes latest_run.json
        let resolved1 = prepare_training_run_dir_under(&artifact_root, None).unwrap();
        let options1 = TrainingOptions {
            resolved_run: Some(resolved1.clone()),
            ..TrainingOptions::default()
        };
        run_platform_training(
            &config,
            PlatformTarget::Android,
            &resolved1.run_dir,
            &device,
            &options1,
        )
        .expect("Run 1 must succeed");
        let latest_path = artifact_root.join("latest_run.json");
        let run1_latest_bytes = fs::read(&latest_path).unwrap();

        // Run 2 fails during SVG report export (directory blocking confusion_matrix.svg)
        let resolved2 = prepare_training_run_dir_under(&artifact_root, None).unwrap();
        fs::create_dir(resolved2.run_dir.join("confusion_matrix.svg")).unwrap();
        let options2 = TrainingOptions {
            resolved_run: Some(resolved2.clone()),
            ..TrainingOptions::default()
        };
        let err = run_platform_training(
            &config,
            PlatformTarget::Android,
            &resolved2.run_dir,
            &device,
            &options2,
        )
        .expect_err("Report export failure must propagate strictly, never be swallowed");
        assert!(
            err.to_string()
                .contains("Failed to export training reports"),
            "Unexpected error: {}",
            err
        );

        // Best .mpk inside Run 2 must be preserved, zero .tmp leftovers, latest_run.json unchanged
        let run2_mpks: Vec<_> = fs::read_dir(&resolved2.run_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("mpk"))
            .collect();
        assert_eq!(run2_mpks.len(), 1, "Saved best .mpk must be preserved");
        assert_eq!(
            fs::read(&latest_path).unwrap(),
            run1_latest_bytes,
            "Prior latest_run.json must remain byte-for-byte unchanged on Run 2 failure"
        );
    }

    #[test]
    fn test_cross_platform_warm_start_programmatic_preresolved_and_anti_leakage() {
        use super::super::run_dir::prepare_training_run_dir_under;
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().unwrap();
        let data_dir = temp_dir.path().join("data");
        let android_root = temp_dir.path().join("durian_android");
        let iphone_root = temp_dir.path().join("durian_iphone");

        // Disjoint fruit_ids: Android 1..=9, iPhone 101..=109
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Android, 0);
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Iphone, 100);
        let config = make_fast_test_config(&data_dir);

        // 1. Complete source Android default run
        let android_run = prepare_training_run_dir_under(&android_root, None).unwrap();
        let android_opts = TrainingOptions {
            resolved_run: Some(android_run.clone()),
            ..TrainingOptions::default()
        };
        let android_outcome = run_platform_training(
            &config,
            PlatformTarget::Android,
            &android_run.run_dir,
            &device,
            &android_opts,
        )
        .expect("Source Android run must succeed");

        // 2. Programmatic warm-start from Android platform root (resolved_warm_start: None)
        let iphone_run1 = prepare_training_run_dir_under(&iphone_root, None).unwrap();
        let iphone_opts1 = TrainingOptions {
            warm_start_checkpoint: Some(android_root.clone()),
            resolved_run: Some(iphone_run1.clone()),
            resolved_warm_start: None,
            ..TrainingOptions::default()
        };
        let iphone_outcome1 = run_platform_training(
            &config,
            PlatformTarget::Iphone,
            &iphone_run1.run_dir,
            &device,
            &iphone_opts1,
        )
        .expect("Programmatic warm-start from platform root must succeed");
        assert_eq!(iphone_outcome1.init_mode, "cross_platform_warm_start");

        let ctx1: RunInvocationContext = serde_json::from_str(
            &fs::read_to_string(iphone_run1.run_dir.join("run_context.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            ctx1.warm_start_input.as_deref(),
            Some(normalize_path_slashes(&android_root).as_str())
        );
        assert_eq!(
            ctx1.resolved_warm_start_checkpoint.as_deref(),
            Some(normalize_path_slashes(&android_outcome.artifact_path).as_str())
        );

        // 3. Pre-resolved warm-start from latest_run.json (CLI pattern)
        let latest_ref_path = android_root.join("latest_run.json");
        let pre_resolved = resolve_warm_start_checkpoint(&latest_ref_path).unwrap();
        let iphone_run2 = prepare_training_run_dir_under(&iphone_root, None).unwrap();
        let iphone_opts2 = TrainingOptions {
            warm_start_checkpoint: Some(latest_ref_path.clone()),
            resolved_run: Some(iphone_run2.clone()),
            resolved_warm_start: Some(pre_resolved),
            ..TrainingOptions::default()
        };
        let iphone_outcome2 = run_platform_training(
            &config,
            PlatformTarget::Iphone,
            &iphone_run2.run_dir,
            &device,
            &iphone_opts2,
        )
        .expect("Pre-resolved warm-start from latest_run.json must succeed");
        assert_eq!(iphone_outcome2.init_mode, "cross_platform_warm_start");

        let ctx2: RunInvocationContext = serde_json::from_str(
            &fs::read_to_string(iphone_run2.run_dir.join("run_context.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            ctx2.warm_start_input.as_deref(),
            Some(normalize_path_slashes(&latest_ref_path).as_str())
        );
        assert_eq!(
            ctx2.resolved_warm_start_checkpoint.as_deref(),
            Some(normalize_path_slashes(&android_outcome.artifact_path).as_str())
        );

        // 4. Anti-leakage rejection when target iPhone dataset overlaps Android train_fruit_ids
        let leaky_data_dir = temp_dir.path().join("leaky_data");
        create_synthetic_platform_dataset(&leaky_data_dir, PlatformTarget::Iphone, 0);
        // Pick a split_seed that places one of Android's train_fruit_ids into iPhone's val/test
        let mut leaky_config = make_fast_test_config(&leaky_data_dir);
        leaky_config.dataset.split_seed = 999;
        let iphone_run3 = prepare_training_run_dir_under(&iphone_root, None).unwrap();
        let iphone_opts3 = TrainingOptions {
            warm_start_checkpoint: Some(android_root.clone()),
            resolved_run: Some(iphone_run3.clone()),
            ..TrainingOptions::default()
        };
        let err = run_platform_training(
            &leaky_config,
            PlatformTarget::Iphone,
            &iphone_run3.run_dir,
            &device,
            &iphone_opts3,
        )
        .expect_err("Overlapping fruit_ids must fail cross-platform anti-leakage gate");
        assert!(
            err.to_string()
                .contains("Cross-platform anti-leakage gate failed"),
            "Unexpected error: {}",
            err
        );
    }

    fn create_synthetic_unripe_platform_dataset(
        data_dir: &Path,
        platform: PlatformTarget,
        fruit_id_offset: u32,
    ) {
        use std::fs;
        use std::io::Write;

        let audio_dir = platform.audio_subdir(data_dir);
        let csv_path = platform.metadata_csv_path(data_dir);
        fs::create_dir_all(&audio_dir).expect("Failed to create audio dir");

        let mut csv_file = fs::File::create(&csv_path).expect("Failed to create metadata CSV");
        writeln!(
            csv_file,
            "sample_num,fruit_id,ripeness,filename,original_filename,file_size_bytes,file_date"
        )
        .unwrap();

        // All-Unripe recordings extract 1x canonical window per tap (zero unseeded waveform
        // oversampling), making pre-Epoch-1 ChannelNormStats and seeded training deterministic.
        for idx in 1..=9u32 {
            let fruit_id = fruit_id_offset + idx;
            let filename = format!("audio_{:03}.wav", fruit_id);
            writeln!(
                csv_file,
                "{},{},Unripe,{},{},{},2026-12-26",
                idx, fruit_id, filename, filename, 44144
            )
            .unwrap();

            let audio_path = audio_dir.join(&filename);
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

            let frequency = 380.0 + (fruit_id as f32 * 7.0);
            for i in 0..22050 {
                let t = i as f32 / 22050.0;
                let sample = (2.0 * std::f32::consts::PI * frequency * t).sin() * 0.15;
                wav_data.extend_from_slice(&((sample * 32767.0) as i16).to_le_bytes());
            }
            fs::write(&audio_path, wav_data).expect("Failed to write synthetic WAV");
        }
    }

    static PIPELINE_SEED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_run_platform_training_propagates_enable_augmentation_across_workflows() {
        use approx::assert_relative_eq;
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let data_dir = temp_dir.path().join("data");

        create_synthetic_unripe_platform_dataset(&data_dir, PlatformTarget::Iphone, 0);

        let mut config_enabled = make_fast_test_config(&data_dir);
        config_enabled.training.enable_augmentation = true;
        config_enabled.training.epochs = 1;
        config_enabled.training.batch_size = 3;

        let output_enabled = temp_dir.path().join("iphone_enabled");
        let outcome_enabled = {
            let _guard = PIPELINE_SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            device.seed(401);
            run_platform_training(
                &config_enabled,
                PlatformTarget::Iphone,
                &output_enabled,
                &device,
                &TrainingOptions::default(),
            )
            .expect("iPhone training with augmentation enabled should succeed")
        };

        let mut config_disabled = config_enabled.clone();
        config_disabled.training.enable_augmentation = false;

        let output_disabled = temp_dir.path().join("iphone_disabled");
        let outcome_disabled = {
            let _guard = PIPELINE_SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            device.seed(401);
            run_platform_training(
                &config_disabled,
                PlatformTarget::Iphone,
                &output_disabled,
                &device,
                &TrainingOptions::default(),
            )
            .expect("iPhone training with augmentation disabled should succeed")
        };

        assert_eq!(outcome_enabled.platform, PlatformTarget::Iphone);
        assert_eq!(outcome_disabled.platform, PlatformTarget::Iphone);
        assert!(
            (outcome_enabled.epoch_history[0].train_loss
                - outcome_disabled.epoch_history[0].train_loss)
                .abs()
                > 1e-6,
            "Enabling augmentation must alter training loss on identical seeded runs"
        );

        // Verify persisted toggle in config_snapshot.toml, metrics.json, and evaluation_report.md
        for (dir, expected_flag, expected_md_label, best_epoch) in [
            (
                &output_enabled,
                true,
                "`enabled (on-device)`",
                outcome_enabled.best_epoch,
            ),
            (
                &output_disabled,
                false,
                "`disabled`",
                outcome_disabled.best_epoch,
            ),
        ] {
            let snap = crate::config::Config::from_file(dir.join("config_snapshot.toml")).unwrap();
            assert_eq!(snap.training.enable_augmentation, expected_flag);
            let metrics: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(dir.join("metrics.json")).unwrap())
                    .unwrap();
            assert_eq!(
                metrics["hyperparameters"]["training"]["enable_augmentation"],
                expected_flag
            );
            let md = fs::read_to_string(dir.join("evaluation_report.md")).unwrap();
            assert!(md.contains("On-the-Fly Spectrogram Augmentation"));
            assert!(md.contains(expected_md_label));
            assert!(dir
                .join(format!("model_epoch_{}.meta.json", best_epoch))
                .exists());
        }

        // Pre-Epoch-1 ChannelNormStats come from unaugmented Train only, so they must match <= 1e-6
        let meta_on: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(output_enabled.join(format!(
                "model_epoch_{}.meta.json",
                outcome_enabled.best_epoch
            )))
            .unwrap(),
        )
        .unwrap();
        let meta_off: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(output_disabled.join(format!(
                "model_epoch_{}.meta.json",
                outcome_disabled.best_epoch
            )))
            .unwrap(),
        )
        .unwrap();
        for key in ["channel_norm_mean", "channel_norm_std"] {
            let on = meta_on[key].as_array().expect("3-element array");
            let off = meta_off[key].as_array().expect("3-element array");
            assert_eq!(on.len(), 3);
            assert_eq!(off.len(), 3);
            for c in 0..3 {
                let a = on[c].as_f64().unwrap();
                let b = off[c].as_f64().unwrap();
                assert!(a.is_finite());
                assert_relative_eq!(a, b, epsilon = 1e-6);
            }
        }
        for c in 0..3 {
            assert!(meta_on["channel_norm_std"][c].as_f64().unwrap() >= 1e-6);
        }
    }

    #[test]
    fn test_run_platform_training_android_and_warm_start_preserve_enable_augmentation() {
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let data_dir = temp_dir.path().join("data");
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Iphone, 0);
        create_synthetic_platform_dataset(&data_dir, PlatformTarget::Android, 100);

        let mut config_android = make_fast_test_config(&data_dir);
        config_android.training.enable_augmentation = true;
        config_android.training.epochs = 1;

        let output_android = temp_dir.path().join("android_enabled");
        let outcome_android = {
            let _guard = PIPELINE_SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            device.seed(402);
            run_platform_training(
                &config_android,
                PlatformTarget::Android,
                &output_android,
                &device,
                &TrainingOptions::default(),
            )
            .expect("Android training should succeed")
        };
        assert_eq!(outcome_android.platform, PlatformTarget::Android);
        assert!(outcome_android
            .test_evaluation
            .tap_level
            .macro_f1
            .is_finite());

        let output_warmstart = temp_dir.path().join("iphone_warmstart");
        let options_warmstart = TrainingOptions {
            warm_start_checkpoint: Some(outcome_android.artifact_path.clone()),
            ..TrainingOptions::default()
        };
        let mut config_warmstart = make_fast_test_config(&data_dir);
        config_warmstart.training.enable_augmentation = false;
        config_warmstart.training.epochs = 1;

        let outcome_warmstart = {
            let _guard = PIPELINE_SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            device.seed(403);
            run_platform_training(
                &config_warmstart,
                PlatformTarget::Iphone,
                &output_warmstart,
                &device,
                &options_warmstart,
            )
            .expect("Warm-start training should succeed")
        };

        assert_eq!(outcome_warmstart.init_mode, "cross_platform_warm_start");
        assert!(outcome_warmstart
            .val_evaluation
            .tap_level
            .macro_f1
            .is_finite());

        for (dir, expected_flag) in [(&output_android, true), (&output_warmstart, false)] {
            let snap = crate::config::Config::from_file(dir.join("config_snapshot.toml")).unwrap();
            assert_eq!(snap.training.enable_augmentation, expected_flag);
            let metrics: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(dir.join("metrics.json")).unwrap())
                    .unwrap();
            assert_eq!(
                metrics["hyperparameters"]["training"]["enable_augmentation"],
                expected_flag
            );
        }
    }

    #[test]
    fn test_run_platform_training_exclude_target_eval_preserves_enable_augmentation() {
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let overlap_data_dir = temp_dir.path().join("data_overlap");
        create_synthetic_platform_dataset(&overlap_data_dir, PlatformTarget::Iphone, 0);
        create_synthetic_platform_dataset(&overlap_data_dir, PlatformTarget::Android, 1);

        let output_exclude = temp_dir.path().join("android_exclude_iphone");
        let options_exclude = TrainingOptions {
            exclude_target_eval_platform: Some(PlatformTarget::Iphone),
            ..TrainingOptions::default()
        };

        let mut config_exclude = make_fast_test_config(&overlap_data_dir);
        config_exclude.training.enable_augmentation = true;
        config_exclude.training.epochs = 1;

        let outcome_exclude = {
            let _guard = PIPELINE_SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            device.seed(404);
            run_platform_training(
                &config_exclude,
                PlatformTarget::Android,
                &output_exclude,
                &device,
                &options_exclude,
            )
            .expect("Exclude-target-eval training should succeed")
        };

        assert!(outcome_exclude.epochs_run >= 1);
        let snap_exclude =
            crate::config::Config::from_file(output_exclude.join("config_snapshot.toml")).unwrap();
        assert!(snap_exclude.training.enable_augmentation);
        let metrics: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(output_exclude.join("metrics.json")).unwrap())
                .unwrap();
        assert_eq!(
            metrics["hyperparameters"]["training"]["enable_augmentation"],
            true
        );
        assert!(
            !outcome_exclude.excluded_fruit_ids.is_empty(),
            "Overlapping target Val/Test fruit IDs must actually be excluded from source Train"
        );
        for excluded_id in &outcome_exclude.excluded_fruit_ids {
            assert!(
                !outcome_exclude.train_fruit_ids.contains(excluded_id),
                "Excluded fruit {} must not remain in train_fruit_ids",
                excluded_id
            );
        }
        assert!(outcome_exclude
            .val_evaluation
            .tap_level
            .macro_f1
            .is_finite());
        assert!(outcome_exclude
            .test_evaluation
            .tap_level
            .macro_f1
            .is_finite());
    }
}
