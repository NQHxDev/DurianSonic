use super::batch::compute_channel_norm_stats;
use super::extraction::extract_dataset_tap_samples;
use super::reports::export_training_reports;
use super::trainer::train_model_on_splits;
use super::types::{DataSplits, TrainingOptions, TrainingOutcome};
use crate::dataset::{extract_physical_fruit_tag, PlatformTarget};
use crate::model::DurianMobileNetV4;
use anyhow::{Context, Result};
use burn::tensor::Device;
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
/// - `output_path`: Path stem for saving .mpk checkpoint (e.g., "artifacts/durian_iphone")
/// - `device`: Backend device for training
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
/// let output = Path::new("artifacts/durian_iphone");
/// let device = Device::flex();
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
    let (model, init_mode, pretrained_source) = if let Some(ref checkpoint_path) =
        options.warm_start_checkpoint
    {
        println!(
            "[2.6/3] Cross-platform warm-start: loading backbone from {:?}...",
            checkpoint_path
        );

        // Load source checkpoint metadata for anti-leakage verification
        let meta_path = checkpoint_path.with_extension("meta.json");
        let source_meta: crate::model::ModelBundleMetadata = if meta_path.exists() {
            let meta_json = std::fs::read_to_string(&meta_path).with_context(|| {
                format!(
                    "Failed to read source metadata from {}",
                    meta_path.display()
                )
            })?;
            serde_json::from_str(&meta_json).with_context(|| {
                format!(
                    "Failed to parse source metadata from {}",
                    meta_path.display()
                )
            })?
        } else {
            anyhow::bail!(
                "Warm-start checkpoint missing metadata file: {}. Cross-platform transfer requires .meta.json.",
                meta_path.display()
            );
        };

        // Verify zero leakage: source train_fruit_ids must be disjoint from target val+test
        verify_cross_platform_anti_leakage(&source_meta, &val_fruit_ids, &test_fruit_ids)
            .with_context(|| {
                format!(
                    "Cross-platform anti-leakage gate failed for checkpoint {}",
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
                    "Failed to load backbone from warm-start checkpoint {}",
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
            Some(checkpoint_path.display().to_string()),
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

    // Train the model
    let splits = DataSplits {
        train: &train_samples,
        val: &val_samples,
        test: &test_samples,
    };
    let mut outcome = train_model_on_splits(
        model,
        &splits,
        &norm_stats,
        &class_weights,
        config,
        output_path,
        device,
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

    // Export enriched training reports
    outcome.report_files = export_training_reports(
        &outcome,
        config,
        (train_samples.len(), val_samples.len(), test_samples.len()),
        output_path,
    )
    .unwrap_or_default();

    // Save ModelBundleMetadata as .meta.json for cross-platform transfer and Phase 4 handoff
    let meta_path = outcome.artifact_path.with_extension("meta.json");
    let metadata = crate::model::ModelBundleMetadata {
        schema_version: 2,
        architecture: "MobileNetV4-Conv-Small".to_string(),
        input_channels: 3,
        input_height: 128,
        input_width: 128,
        num_classes: 3,
        pooling_mode: config.model.pooling_mode.clone(),
        freq_bands: Some(config.model.freq_bands),
        head_proj_dim: config.model.head_proj_dim,
        physics_features_dim: 4,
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
        .with_context(|| "Failed to serialize ModelBundleMetadata")?;
    std::fs::write(&meta_path, meta_json)
        .with_context(|| format!("Failed to write metadata to {}", meta_path.display()))?;

    tracing::info!("Saved model bundle metadata: {}", meta_path.display());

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

            // Create a minimal synthetic audio file (silent 1-second WAV)
            // This is a placeholder - in real tests we'd use actual audio
            // For this test, we verify the pipeline structure, not audio processing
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
}
