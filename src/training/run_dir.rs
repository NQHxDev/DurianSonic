//! Layer 1: Run directory lifecycle, snapshot persistence, and warm-start resolution.
//!
//! This module encapsulates atomic timestamped directory creation, config/context snapshot
//! persistence, latest run reference tracking, and 3-mode warm-start checkpoint resolution
//! for the DurianSonic training pipeline.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, Context, Result};
use jiff::ZonedDateTime;

use super::types::{
    LatestRunReference, ResolvedRunDir, ResolvedWarmStart, RunInvocationContext, RunOutputMode,
};
use crate::config::Config;
use crate::dataset::PlatformTarget;

static TMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Returns the default platform artifact root directory.
///
/// # Examples
///
/// ```
/// use durian_sonic::dataset::PlatformTarget;
/// use durian_sonic::training::default_platform_artifact_root;
///
/// let android_root = default_platform_artifact_root(PlatformTarget::Android);
/// assert_eq!(android_root.to_str().unwrap(), "artifacts/durian_android");
///
/// let iphone_root = default_platform_artifact_root(PlatformTarget::Iphone);
/// assert_eq!(iphone_root.to_str().unwrap(), "artifacts/durian_iphone");
/// ```
pub fn default_platform_artifact_root(platform: PlatformTarget) -> PathBuf {
    PathBuf::from("artifacts").join(format!("durian_{}", platform_slug(platform)))
}

pub(super) fn platform_slug(platform: PlatformTarget) -> &'static str {
    match platform {
        PlatformTarget::Iphone => "iphone",
        PlatformTarget::Android => "android",
    }
}

pub(super) fn format_run_timestamp(dt: &ZonedDateTime) -> String {
    dt.strftime("%Y-%m-%d_%H-%M-%S").to_string()
}

pub(super) fn format_local_rfc3339(dt: &ZonedDateTime) -> String {
    dt.timestamp().display_with_offset(dt.offset()).to_string()
}

pub(super) fn normalize_path_slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn non_empty_parent(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

pub(super) fn write_file_atomic(target: &Path, content: &[u8]) -> Result<()> {
    let parent = non_empty_parent(target);

    fs::create_dir_all(parent).with_context(|| {
        format!(
            "Failed to create parent directory '{}' for '{}'. Check directory permissions and available disk space.",
            parent.display(),
            target.display()
        )
    })?;

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    let seq = TMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);

    let tmp_name = format!(
        ".{}.{}.{}.{}.tmp",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file"),
        pid,
        nanos,
        seq
    );
    let tmp_path = parent.join(&tmp_name);

    let write_result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path).with_context(|| {
            format!(
                "Failed to create temporary file '{}' for target '{}'. Check directory permissions and disk space.",
                tmp_path.display(),
                target.display()
            )
        })?;

        file.write_all(content).with_context(|| {
            format!(
                "Failed to write temporary file '{}' for target '{}'. Check available disk space.",
                tmp_path.display(),
                target.display()
            )
        })?;

        file.flush().with_context(|| {
            format!(
                "Failed to flush temporary file '{}' for target '{}'. Check disk health and available space.",
                tmp_path.display(),
                target.display()
            )
        })?;

        file.sync_all().with_context(|| {
            format!(
                "Failed to sync temporary file '{}' for target '{}'. Check filesystem durability and permissions.",
                tmp_path.display(),
                target.display()
            )
        })?;

        drop(file);

        fs::rename(&tmp_path, target).or_else(|rename_err| {
            if cfg!(windows) && target.exists() {
                fs::remove_file(target).with_context(|| {
                    format!(
                        "Failed to remove existing target '{}' before Windows atomic replace (rename error: {}). Close open handles and check permissions.",
                        target.display(),
                        rename_err
                    )
                })?;
                fs::rename(&tmp_path, target).with_context(|| {
                    format!(
                        "Failed to replace target '{}' from '{}' after removal (initial error: {}). Check file locks and permissions.",
                        target.display(),
                        tmp_path.display(),
                        rename_err
                    )
                })
            } else {
                Err(anyhow!(
                    "Failed to atomically replace '{}' from '{}': {}. Ensure the target path is not a directory and directory permissions allow rename.",
                    target.display(),
                    tmp_path.display(),
                    rename_err
                ))
            }
        })?;

        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_result
}

pub(super) fn create_timestamped_run_dir_at(
    artifact_root: &Path,
    base_timestamp: &ZonedDateTime,
) -> Result<(PathBuf, String)> {
    fs::create_dir_all(artifact_root).with_context(|| {
        format!(
            "Failed to create artifact root: {}. Check permissions and disk space.",
            artifact_root.display()
        )
    })?;

    let base_name = format_run_timestamp(base_timestamp);

    let candidate = artifact_root.join(&base_name);
    match fs::create_dir(&candidate) {
        Ok(()) => return Ok((candidate, base_name)),
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
            return Err(anyhow!(
                "Failed to create run directory: {}. Cause: {}. Check permissions.",
                candidate.display(),
                e
            ));
        }
        _ => {}
    }

    for suffix in 1..=99 {
        let suffixed_name = format!("{}_{:02}", base_name, suffix);
        let candidate = artifact_root.join(&suffixed_name);

        match fs::create_dir(&candidate) {
            Ok(()) => return Ok((candidate, suffixed_name)),
            Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
                return Err(anyhow!(
                    "Failed to create run directory: {}. Cause: {}. Check permissions.",
                    candidate.display(),
                    e
                ));
            }
            _ => {}
        }
    }

    Err(anyhow!(
        "All 100 same-second run directory slots exhausted for base timestamp {} in {}. \
         Please retry in the next second or use --output <custom_path>.",
        base_name,
        artifact_root.display()
    ))
}

/// Prepares the training run directory for the given platform and optional custom output path.
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::dataset::PlatformTarget;
/// use durian_sonic::training::prepare_training_run_dir;
///
/// let resolved = prepare_training_run_dir(PlatformTarget::Android, None).unwrap();
/// println!("Run directory: {}", resolved.run_dir.display());
/// ```
pub fn prepare_training_run_dir(
    platform: PlatformTarget,
    custom_output: Option<&Path>,
) -> Result<ResolvedRunDir> {
    let artifact_root = default_platform_artifact_root(platform);
    prepare_training_run_dir_under(&artifact_root, custom_output)
}

/// Prepares the training run directory under a specific artifact root.
///
/// Creates either a timestamped subdirectory (when `custom_output` is `None`) or uses
/// the provided custom path directly. This is the core directory resolution function
/// called by both CLI and programmatic training invocations.
///
/// # Arguments
///
/// - `artifact_root`: Platform artifact root (e.g., `artifacts/durian_android`)
/// - `custom_output`: Optional explicit output path (skips timestamp when provided)
///
/// # Behavior
///
/// - **Custom output mode** (`custom_output = Some(path)`):
///   - Creates `path` via `fs::create_dir_all`
///   - Returns `run_id = None`, `artifact_root = None`
///   - Never updates `latest_run.json`
///
/// - **Default timestamped mode** (`custom_output = None`):
///   - Creates `artifact_root/YYYY-MM-DD_HH-MM-SS[_NN]/`
///   - Handles same-second collisions with `_01`..`_99` suffixes
///   - Returns populated `run_id` and `artifact_root`
///   - Enables `latest_run.json` tracking on completion
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::prepare_training_run_dir_under;
/// use std::path::Path;
///
/// let artifact_root = Path::new("artifacts/durian_android");
/// let resolved = prepare_training_run_dir_under(artifact_root, None).unwrap();
/// assert!(resolved.run_id.is_some());
/// println!("Created run directory: {}", resolved.run_dir.display());
/// ```
pub fn prepare_training_run_dir_under(
    artifact_root: &Path,
    custom_output: Option<&Path>,
) -> Result<ResolvedRunDir> {
    let started_at_dt = ZonedDateTime::now();
    let started_at = format_local_rfc3339(&started_at_dt);

    if let Some(custom_path) = custom_output {
        fs::create_dir_all(custom_path).with_context(|| {
            format!(
                "Failed to create custom output directory: {}. Check permissions and disk space.",
                custom_path.display()
            )
        })?;

        return Ok(ResolvedRunDir {
            run_dir: custom_path.to_path_buf(),
            run_id: None,
            artifact_root: None,
            output_mode: RunOutputMode::CustomOutput,
            started_at,
        });
    }

    let (run_dir, run_id) = create_timestamped_run_dir_at(artifact_root, &started_at_dt)?;

    Ok(ResolvedRunDir {
        run_dir,
        run_id: Some(run_id),
        artifact_root: Some(artifact_root.to_path_buf()),
        output_mode: RunOutputMode::DefaultTimestamped,
        started_at,
    })
}

pub(super) fn write_run_initialization_artifacts(
    run_dir: &Path,
    config: &Config,
    context: &RunInvocationContext,
) -> Result<(PathBuf, PathBuf)> {
    let mut normalized_context = context.clone();
    normalized_context.run_dir = normalize_path_slashes(Path::new(&context.run_dir));
    if let Some(ref path) = context.source_config_path {
        normalized_context.source_config_path = Some(normalize_path_slashes(Path::new(path)));
    }
    if let Some(ref path) = context.warm_start_input {
        normalized_context.warm_start_input = Some(normalize_path_slashes(Path::new(path)));
    }
    if let Some(ref path) = context.resolved_warm_start_checkpoint {
        normalized_context.resolved_warm_start_checkpoint =
            Some(normalize_path_slashes(Path::new(path)));
    }
    if normalized_context.compute_device.trim().is_empty() {
        normalized_context.compute_device = "unspecified".to_string();
    }

    let config_snapshot_path = run_dir.join("config_snapshot.toml");
    let run_context_path = run_dir.join("run_context.json");

    let config_toml = toml::to_string_pretty(config).with_context(|| {
        format!(
            "Failed to serialize Config to TOML for '{}'. Verify configuration fields are valid.",
            config_snapshot_path.display()
        )
    })?;

    let context_json = serde_json::to_string_pretty(&normalized_context).with_context(|| {
        format!(
            "Failed to serialize RunInvocationContext to JSON for '{}'.",
            run_context_path.display()
        )
    })?;

    write_file_atomic(&config_snapshot_path, config_toml.as_bytes())?;
    write_file_atomic(&run_context_path, context_json.as_bytes())?;

    Ok((config_snapshot_path, run_context_path))
}

fn validate_latest_run_reference(reference: &LatestRunReference, source_label: &str) -> Result<()> {
    if reference.schema_version != 1 {
        return Err(anyhow!(
            "Unsupported schema_version {} in '{}': expected 1. Regenerate latest_run.json by completing a default timestamped run or pass a direct .mpk checkpoint.",
            reference.schema_version,
            source_label
        ));
    }

    if reference.epochs_run < 1 {
        return Err(anyhow!(
            "Invalid epochs_run ({}) in '{}': must be >= 1. Complete a valid default run or pass a direct .mpk checkpoint.",
            reference.epochs_run,
            source_label
        ));
    }

    if reference.best_epoch < 1 || reference.best_epoch > reference.epochs_run {
        return Err(anyhow!(
            "Invalid best_epoch ({}) in '{}': must be within 1..={} (epochs_run). Repair or regenerate latest_run.json by completing a default run.",
            reference.best_epoch,
            source_label,
            reference.epochs_run
        ));
    }

    if reference.run_id.trim().is_empty() {
        return Err(anyhow!(
            "Invalid run_id in '{}': field cannot be empty or whitespace. Complete a default run to regenerate latest_run.json.",
            source_label
        ));
    }

    if !matches!(reference.platform.as_str(), "android" | "iphone") {
        return Err(anyhow!(
            "Invalid platform '{}' in '{}': expected canonical lowercase 'android' or 'iphone'.",
            reference.platform,
            source_label
        ));
    }

    validate_relative_path(
        &reference.checkpoint_rel_path,
        "checkpoint_rel_path",
        source_label,
    )?;
    validate_relative_path(
        &reference.metadata_rel_path,
        "metadata_rel_path",
        source_label,
    )?;
    validate_relative_path(
        &reference.config_snapshot_rel_path,
        "config_snapshot_rel_path",
        source_label,
    )?;
    validate_relative_path(
        &reference.run_context_rel_path,
        "run_context_rel_path",
        source_label,
    )?;

    let metrics = &reference.metrics;
    let float_fields = [
        ("val_recording_macro_f1", metrics.val_recording_macro_f1),
        (
            "val_recording_balanced_accuracy",
            metrics.val_recording_balanced_accuracy,
        ),
        (
            "val_recording_overall_accuracy",
            metrics.val_recording_overall_accuracy,
        ),
        ("test_recording_macro_f1", metrics.test_recording_macro_f1),
        (
            "test_recording_balanced_accuracy",
            metrics.test_recording_balanced_accuracy,
        ),
        (
            "test_recording_overall_accuracy",
            metrics.test_recording_overall_accuracy,
        ),
        (
            "test_recording_critical_fp_ripe_rate",
            metrics.test_recording_critical_fp_ripe_rate,
        ),
        ("test_tap_macro_f1", metrics.test_tap_macro_f1),
    ];

    for (name, value) in &float_fields {
        if !value.is_finite() {
            return Err(anyhow!(
                "Non-finite metric value for '{}' ({}) in '{}'. All summary metrics must be finite numbers; fix numerical instability or regenerate latest_run.json.",
                name,
                value,
                source_label
            ));
        }
        if !(0.0..=1.0).contains(value) {
            return Err(anyhow!(
                "Out-of-range metric value for '{}' ({}) in '{}': expected value within [0.0, 1.0]. Regenerate latest_run.json from a valid training run.",
                name,
                value,
                source_label
            ));
        }
    }

    Ok(())
}

pub(super) fn write_latest_run_reference(
    artifact_root: &Path,
    reference: &LatestRunReference,
) -> Result<PathBuf> {
    let target = artifact_root.join("latest_run.json");
    let target_label = target.display().to_string();
    validate_latest_run_reference(reference, &target_label)?;

    let json = serde_json::to_string_pretty(reference).with_context(|| {
        format!(
            "Failed to serialize LatestRunReference to JSON for '{}'.",
            target.display()
        )
    })?;

    write_file_atomic(&target, json.as_bytes())?;

    Ok(target)
}

/// Reads and validates a latest_run.json file.
///
/// Loads and validates a `LatestRunReference` from disk, checking schema version,
/// epoch constraints, finite metrics, and portable relative paths.
///
/// # Validation
///
/// - `schema_version` must equal 1
/// - `best_epoch >= 1 && best_epoch <= epochs_run`
/// - `epochs_run >= 1`
/// - All 8 float metrics must be finite (rejects NaN/Infinity)
/// - All relative paths must avoid `..`, leading `/`, backslashes, and Windows drive prefixes
///
/// # Arguments
///
/// - `path`: Path to `latest_run.json` file (typically `artifact_root/latest_run.json`)
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::read_latest_run_reference;
/// use std::path::Path;
///
/// let reference = read_latest_run_reference(
///     Path::new("artifacts/durian_android/latest_run.json")
/// ).unwrap();
/// println!("Latest run: {} (epoch {})", reference.run_id, reference.best_epoch);
/// ```
pub fn read_latest_run_reference(path: &Path) -> Result<LatestRunReference> {
    let content = fs::read_to_string(path).with_context(|| {
        format!(
            "Failed to read latest run reference '{}'. Verify the file exists and is readable, or pass a direct .mpk checkpoint.",
            path.display()
        )
    })?;

    let reference: LatestRunReference = serde_json::from_str(&content).with_context(|| {
        format!(
            "Failed to parse latest run reference '{}': malformed JSON or missing required fields. Complete a default run to regenerate it or pass a direct .mpk checkpoint.",
            path.display()
        )
    })?;

    let path_label = path.display().to_string();
    validate_latest_run_reference(&reference, &path_label)?;

    Ok(reference)
}

fn validate_relative_path(path_str: &str, field_name: &str, source_label: &str) -> Result<()> {
    if path_str.trim().is_empty() || path_str == "." {
        return Err(anyhow!(
            "Invalid '{}' in '{}': empty, whitespace-only, or '.' path is not allowed. Expected a portable relative path such as '<run_id>/model_epoch_1.mpk'.",
            field_name,
            source_label
        ));
    }

    if path_str.contains('\\') {
        return Err(anyhow!(
            "Invalid '{}' in '{}': backslash not allowed in '{}' (use forward slashes '/').",
            field_name,
            source_label,
            path_str
        ));
    }

    let bytes = path_str.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(anyhow!(
            "Invalid '{}' in '{}': Windows drive prefix not allowed in '{}'. Use a relative path within the platform artifact root.",
            field_name,
            source_label,
            path_str
        ));
    }

    let path = Path::new(path_str);

    if path_str.starts_with('/') || path.is_absolute() {
        return Err(anyhow!(
            "Invalid '{}' in '{}': absolute path not allowed in '{}'. Use a relative path within the platform artifact root.",
            field_name,
            source_label,
            path_str
        ));
    }

    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                return Err(anyhow!(
                    "Invalid '{}' in '{}': '..' component not allowed in '{}'. Paths must remain inside the platform artifact root.",
                    field_name,
                    source_label,
                    path_str
                ));
            }
            std::path::Component::Prefix(_) => {
                return Err(anyhow!(
                    "Invalid '{}' in '{}': Windows drive prefix not allowed in '{}'. Use a relative path within the platform artifact root.",
                    field_name,
                    source_label,
                    path_str
                ));
            }
            std::path::Component::RootDir => {
                return Err(anyhow!(
                    "Invalid '{}' in '{}': absolute path not allowed in '{}'. Use a relative path within the platform artifact root.",
                    field_name,
                    source_label,
                    path_str
                ));
            }
            _ => {}
        }
    }

    Ok(())
}

fn validate_platform_match(metadata_path: &Path, expected_platform: &str) -> Result<()> {
    let metadata_content = fs::read_to_string(metadata_path).with_context(|| {
        format!(
            "Failed to read metadata file '{}'. Verify the checkpoint metadata exists and is readable.",
            metadata_path.display()
        )
    })?;

    let metadata: serde_json::Value = serde_json::from_str(&metadata_content).with_context(|| {
        format!(
            "Failed to parse metadata JSON '{}'. Re-run source platform training to regenerate valid metadata.",
            metadata_path.display()
        )
    })?;

    let trained_platform = metadata
        .get("trained_platform")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow!(
                "Missing or non-string 'trained_platform' field in metadata '{}'. Re-run source training or pass a checkpoint with valid metadata.",
                metadata_path.display()
            )
        })?;

    if !trained_platform.eq_ignore_ascii_case(expected_platform) {
        return Err(anyhow!(
            "Platform mismatch in '{}': metadata reports trained_platform '{}' but latest_run.json expects '{}'. Point --warm-start to the matching platform artifact root or a direct .mpk checkpoint.",
            metadata_path.display(),
            trained_platform,
            expected_platform
        ));
    }

    Ok(())
}

fn resolve_from_latest_reference(
    input: &Path,
    latest_json: &Path,
    base_dir: &Path,
) -> Result<ResolvedWarmStart> {
    let reference = read_latest_run_reference(latest_json)?;
    let checkpoint_path = base_dir.join(&reference.checkpoint_rel_path);
    let metadata_path = base_dir.join(&reference.metadata_rel_path);

    if !checkpoint_path.exists() {
        return Err(anyhow!(
            "Checkpoint not found at '{}' (referenced by '{}'). Complete a new default run or pass an existing .mpk checkpoint path.",
            checkpoint_path.display(),
            latest_json.display()
        ));
    }

    if !metadata_path.exists() {
        return Err(anyhow!(
            "Metadata not found at '{}' (referenced by '{}'). Cross-platform warm-start requires a valid .meta.json file; complete a new default run or pass a checkpoint with paired metadata.",
            metadata_path.display(),
            latest_json.display()
        ));
    }

    validate_platform_match(&metadata_path, &reference.platform)?;

    Ok(ResolvedWarmStart {
        input_path: input.to_path_buf(),
        checkpoint_path,
        metadata_path,
        resolved_from_latest_ref: Some(latest_json.to_path_buf()),
    })
}

/// Resolves a warm-start checkpoint from platform root, latest_run.json, or direct .mpk path.
///
/// Handles three input modes and returns a fully validated `ResolvedWarmStart` with both
/// `.mpk` and `.meta.json` paths verified to exist on disk.
///
/// # Input Modes
///
/// 1. **Platform root directory** (e.g., `artifacts/durian_android/`): reads `<input>/latest_run.json`
///    and rejects legacy roots missing `latest_run.json`.
/// 2. **Direct `latest_run.json` file**: resolves relative paths from its parent directory (or `.`
///    for bare relative names) and rejects `.meta.json` files.
/// 3. **Direct `.mpk` file or stem**: finds the `.mpk` (including dotted stems `<input>.mpk`)
///    and companion `.meta.json`.
///
/// # Examples
///
/// ```no_run
/// use durian_sonic::training::resolve_warm_start_checkpoint;
/// use std::path::Path;
///
/// let resolved = resolve_warm_start_checkpoint(
///     Path::new("artifacts/durian_android")
/// ).unwrap();
/// println!("Resolved checkpoint: {}", resolved.checkpoint_path.display());
/// ```
pub fn resolve_warm_start_checkpoint(input: &Path) -> Result<ResolvedWarmStart> {
    if input.is_dir() {
        let latest_json = input.join("latest_run.json");
        if !latest_json.exists() {
            return Err(anyhow!(
                "Missing latest run reference '{}': No latest_run.json found in platform root '{}'. \
                 Legacy root-level .mpk files are not auto-scanned; complete a default timestamped run first or pass a specific .mpk checkpoint path directly.",
                latest_json.display(),
                input.display()
            ));
        }
        return resolve_from_latest_reference(input, &latest_json, input);
    }

    if input.extension().and_then(|e| e.to_str()) == Some("json") {
        let is_meta_json = input
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".meta.json"));
        if is_meta_json {
            return Err(anyhow!(
                "Direct .meta.json input is not supported: '{}'. Pass the .mpk checkpoint file, platform artifact root directory, or latest_run.json instead.",
                input.display()
            ));
        }
        return resolve_from_latest_reference(input, input, non_empty_parent(input));
    }

    let checkpoint_path = if input.extension().and_then(|e| e.to_str()) == Some("mpk") {
        input.to_path_buf()
    } else {
        let mut appended = input.as_os_str().to_os_string();
        appended.push(".mpk");
        let appended_path = PathBuf::from(appended);

        if appended_path.exists() {
            appended_path
        } else if let Some(ext) = input.extension().and_then(|e| e.to_str()) {
            return Err(anyhow!(
                "Unrecognized warm-start input '{}' (extension '.{}', and '{}' does not exist). \
                 Provide a platform root directory, latest_run.json file, or .mpk checkpoint/stem.",
                input.display(),
                ext,
                appended_path.display()
            ));
        } else {
            return Err(anyhow!(
                "Warm-start checkpoint not found for '{}' (also checked '{}'). \
                 Provide an existing platform root directory, latest_run.json file, or .mpk checkpoint/stem.",
                input.display(),
                appended_path.display()
            ));
        }
    };

    if !checkpoint_path.exists() {
        return Err(anyhow!(
            "Warm-start checkpoint not found at '{}'. Verify the path or pass a platform artifact root with latest_run.json.",
            checkpoint_path.display()
        ));
    }

    let metadata_path = checkpoint_path.with_extension("meta.json");
    if !metadata_path.exists() {
        return Err(anyhow!(
            "Metadata not found at '{}' (expected alongside checkpoint '{}'). \
             Cross-platform warm-start requires paired .meta.json metadata for anti-leakage verification.",
            metadata_path.display(),
            checkpoint_path.display()
        ));
    }

    Ok(ResolvedWarmStart {
        input_path: input.to_path_buf(),
        checkpoint_path,
        metadata_path,
        resolved_from_latest_ref: None,
    })
}
#[cfg(test)]
mod tests {
    use super::super::types::LatestRunMetricsSummary;
    use super::*;
    use tempfile::tempdir;

    // Helper to create a valid test ModelBundleMetadata
    fn create_test_metadata(platform: &str) -> crate::model::ModelBundleMetadata {
        crate::model::ModelBundleMetadata {
            schema_version: 1,
            architecture: "MobileNetV4".to_string(),
            input_channels: 3,
            input_height: 224,
            input_width: 224,
            num_classes: 3,
            pooling_mode: "gem".to_string(),
            freq_bands: Some(32),
            head_proj_dim: 256,
            physics_features_dim: 128,
            num_parameters: 1_000_000,
            artifact_size_bytes: 11_500_000,
            channel_norm_mean: [0.485, 0.456, 0.406],
            channel_norm_std: [0.229, 0.224, 0.225],
            init_mode: "kaiming".to_string(),
            pretrained_source: None,
            trained_platform: platform.to_string(),
            split_seed: 42,
            train_fruit_ids: vec![1, 2, 3],
            val_fruit_ids: vec![4, 5],
            test_fruit_ids: vec![6, 7],
            excluded_fruit_ids: vec![],
        }
    }

    #[test]
    fn test_default_platform_artifact_root_android() {
        let root = default_platform_artifact_root(PlatformTarget::Android);
        assert_eq!(root.to_str().unwrap(), "artifacts/durian_android");
    }

    #[test]
    fn test_default_platform_artifact_root_iphone() {
        let root = default_platform_artifact_root(PlatformTarget::Iphone);
        assert_eq!(root.to_str().unwrap(), "artifacts/durian_iphone");
    }

    #[test]
    fn test_platform_slug() {
        assert_eq!(platform_slug(PlatformTarget::Android), "android");
        assert_eq!(platform_slug(PlatformTarget::Iphone), "iphone");
    }

    #[test]
    fn test_format_run_timestamp_strict_ascii_format() {
        let dt = jiff::civil::date(2026, 12, 26)
            .at(17, 13, 42, 0)
            .to_zoned_datetime(jiff::tz::TimeZone::system())
            .unwrap();
        let formatted = format_run_timestamp(&dt);

        assert_eq!(formatted, "2026-12-26_17-13-42");
        assert!(formatted
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '_'));
    }

    #[test]
    fn test_format_local_rfc3339_includes_offset() {
        let now = ZonedDateTime::now();
        let formatted = format_local_rfc3339(&now);

        assert!(formatted.contains('T'));
        assert!(formatted.contains('+') || formatted.contains('-'));
        assert!(!formatted.contains('['));
    }

    #[test]
    fn test_normalize_path_slashes_converts_backslashes() {
        let path = Path::new("artifacts\\durian_android\\2026-12-26_17-13-42");
        let normalized = normalize_path_slashes(path);

        assert_eq!(normalized, "artifacts/durian_android/2026-12-26_17-13-42");
        assert!(!normalized.contains('\\'));
    }

    #[test]
    fn test_normalize_path_slashes_preserves_forward_slashes() {
        let path = Path::new("artifacts/durian_android/2026-12-26_17-13-42");
        let normalized = normalize_path_slashes(path);

        assert_eq!(normalized, "artifacts/durian_android/2026-12-26_17-13-42");
    }

    #[test]
    fn test_write_file_atomic_creates_and_replaces() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("test_file.txt");

        let content1 = b"First content";
        write_file_atomic(&target, content1).unwrap();

        let read1 = fs::read(&target).unwrap();
        assert_eq!(read1, content1);

        let content2 = b"Second content replacing first";
        write_file_atomic(&target, content2).unwrap();

        let read2 = fs::read(&target).unwrap();
        assert_eq!(read2, content2);

        let tmp_files: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();

        assert_eq!(tmp_files.len(), 0, "No .tmp files should remain");
    }

    #[test]
    fn test_write_file_atomic_creates_parent_directories() {
        let dir = tempdir().unwrap();
        let nested_target = dir.path().join("nested").join("deep").join("file.txt");

        write_file_atomic(&nested_target, b"content").unwrap();

        assert!(nested_target.exists());
        assert_eq!(fs::read(&nested_target).unwrap(), b"content");
    }

    #[test]
    fn test_create_timestamped_run_dir_at_base_name() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let dt = jiff::civil::date(2026, 12, 26)
            .at(17, 13, 42, 0)
            .to_zoned_datetime(jiff::tz::TimeZone::system())
            .unwrap();

        let (run_dir, run_id) = create_timestamped_run_dir_at(artifact_root, &dt).unwrap();

        assert_eq!(run_id, "2026-12-26_17-13-42");
        assert!(run_dir.exists());
        assert!(run_dir.is_dir());
    }

    #[test]
    fn test_create_timestamped_run_dir_at_collision_suffix() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let dt = jiff::civil::date(2026, 12, 26)
            .at(17, 13, 42, 0)
            .to_zoned_datetime(jiff::tz::TimeZone::system())
            .unwrap();

        let (run_dir1, run_id1) = create_timestamped_run_dir_at(artifact_root, &dt).unwrap();
        assert_eq!(run_id1, "2026-12-26_17-13-42");

        let (run_dir2, run_id2) = create_timestamped_run_dir_at(artifact_root, &dt).unwrap();
        assert_eq!(run_id2, "2026-12-26_17-13-42_01");

        let (run_dir3, run_id3) = create_timestamped_run_dir_at(artifact_root, &dt).unwrap();
        assert_eq!(run_id3, "2026-12-26_17-13-42_02");

        assert!(run_dir1.exists());
        assert!(run_dir2.exists());
        assert!(run_dir3.exists());
        assert_ne!(run_dir1, run_dir2);
        assert_ne!(run_dir2, run_dir3);
    }

    #[test]
    fn test_prepare_training_run_dir_under_custom_output() {
        let dir = tempdir().unwrap();
        let custom_path = dir.path().join("custom_exp");

        let resolved = prepare_training_run_dir_under(dir.path(), Some(&custom_path)).unwrap();

        assert_eq!(resolved.run_dir, custom_path);
        assert!(resolved.run_id.is_none());
        assert!(resolved.artifact_root.is_none());
        assert_eq!(resolved.output_mode, RunOutputMode::CustomOutput);
        assert!(custom_path.exists());
    }

    #[test]
    fn test_prepare_training_run_dir_under_default_timestamped() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let resolved = prepare_training_run_dir_under(artifact_root, None).unwrap();

        assert!(resolved.run_dir.exists());
        assert!(resolved.run_id.is_some());
        assert_eq!(resolved.artifact_root, Some(artifact_root.to_path_buf()));
        assert_eq!(resolved.output_mode, RunOutputMode::DefaultTimestamped);

        let run_id = resolved.run_id.unwrap();
        assert!(run_id.starts_with("2026-"));
    }

    #[test]
    fn test_validate_relative_path_rejects_parent_dir() {
        let result = validate_relative_path("../etc/passwd", "test_field", "latest_run.json");
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("'..' component not allowed"));
    }

    #[test]
    fn test_validate_relative_path_rejects_absolute() {
        let result = validate_relative_path("/etc/passwd", "test_field", "latest_run.json");
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("absolute path not allowed"));
    }

    #[test]
    fn test_validate_relative_path_accepts_clean_relative() {
        let result = validate_relative_path(
            "2026-12-26_17-13-42/model_epoch_45.mpk",
            "test_field",
            "latest_run.json",
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_direct_mpk() {
        let dir = tempdir().unwrap();
        let checkpoint = dir.path().join("model_epoch_45.mpk");
        let metadata = dir.path().join("model_epoch_45.meta.json");

        fs::write(&checkpoint, b"checkpoint data").unwrap();
        fs::write(&metadata, b"{}").unwrap();

        let resolved = resolve_warm_start_checkpoint(&checkpoint).unwrap();

        assert_eq!(resolved.checkpoint_path, checkpoint);
        assert_eq!(resolved.metadata_path, metadata);
        assert!(resolved.resolved_from_latest_ref.is_none());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_missing_metadata() {
        let dir = tempdir().unwrap();
        let checkpoint = dir.path().join("model_epoch_45.mpk");

        fs::write(&checkpoint, b"checkpoint data").unwrap();

        let result = resolve_warm_start_checkpoint(&checkpoint);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Metadata not found"));
    }

    // T030: Tests for write_latest_run_reference and read_latest_run_reference
    #[test]
    fn test_write_read_latest_run_reference_round_trip() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        let written_path = write_latest_run_reference(artifact_root, &reference).unwrap();
        assert_eq!(written_path, artifact_root.join("latest_run.json"));

        let read_reference = read_latest_run_reference(&written_path).unwrap();
        assert_eq!(read_reference.schema_version, 1);
        assert_eq!(read_reference.platform, "android");
        assert_eq!(read_reference.run_id, "2026-12-26_17-13-42");
        assert_eq!(read_reference.best_epoch, 45);
        assert_eq!(read_reference.epochs_run, 50);
        assert_eq!(
            read_reference.checkpoint_rel_path,
            "2026-12-26_17-13-42/model_epoch_45.mpk"
        );
        assert_eq!(read_reference.metrics.val_recording_macro_f1, 0.85);

        // Verify no .tmp files remain
        let tmp_files: Vec<_> = fs::read_dir(artifact_root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert_eq!(tmp_files.len(), 0);
    }

    #[test]
    fn test_write_latest_run_reference_rejects_non_finite_metrics() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: f32::NAN,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        let result = write_latest_run_reference(artifact_root, &reference);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Non-finite metric"));
    }

    #[test]
    fn test_write_latest_run_reference_rejects_infinity_metrics() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: f32::INFINITY,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        let result = write_latest_run_reference(artifact_root, &reference);
        assert!(result.is_err());
    }

    #[test]
    fn test_write_latest_run_reference_validates_epoch_bounds() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        // Test: best_epoch < 1
        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 0,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics: metrics.clone(),
        };
        assert!(write_latest_run_reference(artifact_root, &reference).is_err());

        // Test: best_epoch > epochs_run
        let reference = LatestRunReference {
            best_epoch: 60,
            epochs_run: 50,
            ..reference
        };
        assert!(write_latest_run_reference(artifact_root, &reference).is_err());
    }

    #[test]
    fn test_read_latest_run_reference_rejects_unsupported_schema() {
        let dir = tempdir().unwrap();
        let latest_run_path = dir.path().join("latest_run.json");

        let invalid_json = r#"{
            "schema_version": 999,
            "platform": "android",
            "run_id": "2026-12-26_17-13-42",
            "started_at": "2026-12-26T17:13:42+07:00",
            "completed_at": "2026-12-26T17:45:30+07:00",
            "best_epoch": 45,
            "epochs_run": 50,
            "checkpoint_rel_path": "2026-12-26_17-13-42/model_epoch_45.mpk",
            "metadata_rel_path": "2026-12-26_17-13-42/model_epoch_45.meta.json",
            "config_snapshot_rel_path": "2026-12-26_17-13-42/config_snapshot.toml",
            "run_context_rel_path": "2026-12-26_17-13-42/run_context.json",
            "metrics": {
                "val_recording_macro_f1": 0.92,
                "val_recording_balanced_accuracy": 0.91,
                "val_recording_overall_accuracy": 0.93,
                "test_recording_macro_f1": 0.90,
                "test_recording_balanced_accuracy": 0.89,
                "test_recording_overall_accuracy": 0.91,
                "test_recording_critical_fp_ripe_rate": 0.05,
                "test_tap_macro_f1": 0.88,
                "artifact_size_bytes": 15728640
            }
        }"#;

        fs::write(&latest_run_path, invalid_json).unwrap();

        let err = read_latest_run_reference(&latest_run_path)
            .expect_err("Unsupported schema_version must be rejected");
        assert!(
            err.to_string().contains("Unsupported schema_version 999"),
            "Expected schema_version validation error, got: {}",
            err
        );
    }

    #[test]
    fn test_read_latest_run_reference_rejects_path_traversal() {
        let dir = tempdir().unwrap();
        let latest_run_path = dir.path().join("latest_run.json");

        let invalid_json = r#"{
            "schema_version": 1,
            "platform": "android",
            "run_id": "2026-12-26_17-13-42",
            "started_at": "2026-12-26T17:13:42+07:00",
            "completed_at": "2026-12-26T17:45:30+07:00",
            "best_epoch": 45,
            "epochs_run": 50,
            "checkpoint_rel_path": "../../../etc/passwd",
            "metadata_rel_path": "2026-12-26_17-13-42/model_epoch_45.meta.json",
            "config_snapshot_rel_path": "2026-12-26_17-13-42/config_snapshot.toml",
            "run_context_rel_path": "2026-12-26_17-13-42/run_context.json",
            "metrics": {
                "val_recording_macro_f1": 0.85,
                "val_recording_balanced_accuracy": 0.84,
                "val_recording_overall_accuracy": 0.86,
                "test_recording_macro_f1": 0.83,
                "test_recording_balanced_accuracy": 0.82,
                "test_recording_overall_accuracy": 0.84,
                "test_recording_critical_fp_ripe_rate": 0.05,
                "test_tap_macro_f1": 0.80,
                "artifact_size_bytes": 11500000
            }
        }"#;

        fs::write(&latest_run_path, invalid_json).unwrap();

        let result = read_latest_run_reference(&latest_run_path);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("'..' component not allowed"));
    }

    #[test]
    fn test_read_latest_run_reference_accepts_ntp_clock_step_back() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        // completed_at < started_at (NTP clock step-back)
        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:10:00+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        let written_path = write_latest_run_reference(artifact_root, &reference).unwrap();
        let read_reference = read_latest_run_reference(&written_path).unwrap();

        assert_eq!(read_reference.started_at, "2026-12-26T17:13:42+07:00");
        assert_eq!(read_reference.completed_at, "2026-12-26T17:10:00+07:00");
    }

    // T031: Tests for resolve_warm_start_checkpoint
    #[test]
    fn test_resolve_warm_start_checkpoint_from_platform_root_with_latest_run_json() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let run_dir = artifact_root.join("2026-12-26_17-13-42");
        fs::create_dir(&run_dir).unwrap();

        let checkpoint_path = run_dir.join("model_epoch_45.mpk");
        let metadata_path = run_dir.join("model_epoch_45.meta.json");

        fs::write(&checkpoint_path, b"checkpoint data").unwrap();

        let meta = create_test_metadata("Android");
        fs::write(&metadata_path, serde_json::to_string(&meta).unwrap()).unwrap();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        write_latest_run_reference(artifact_root, &reference).unwrap();

        let resolved = resolve_warm_start_checkpoint(artifact_root).unwrap();

        assert_eq!(resolved.checkpoint_path, checkpoint_path);
        assert_eq!(resolved.metadata_path, metadata_path);
        assert_eq!(
            resolved.resolved_from_latest_ref,
            Some(artifact_root.join("latest_run.json"))
        );
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_direct_latest_run_json_file() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let run_dir = artifact_root.join("2026-12-26_17-13-42");
        fs::create_dir(&run_dir).unwrap();

        let checkpoint_path = run_dir.join("model_epoch_45.mpk");
        let metadata_path = run_dir.join("model_epoch_45.meta.json");

        fs::write(&checkpoint_path, b"checkpoint data").unwrap();

        let meta = create_test_metadata("Android");
        fs::write(&metadata_path, serde_json::to_string(&meta).unwrap()).unwrap();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        let latest_run_path = artifact_root.join("latest_run.json");
        write_latest_run_reference(artifact_root, &reference).unwrap();

        let resolved = resolve_warm_start_checkpoint(&latest_run_path).unwrap();

        assert_eq!(resolved.checkpoint_path, checkpoint_path);
        assert_eq!(resolved.resolved_from_latest_ref, Some(latest_run_path));
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_mpk_stem_without_extension() {
        let dir = tempdir().unwrap();
        let checkpoint = dir.path().join("model_epoch_45.mpk");
        let metadata = dir.path().join("model_epoch_45.meta.json");
        let stem = dir.path().join("model_epoch_45");

        fs::write(&checkpoint, b"checkpoint data").unwrap();
        fs::write(&metadata, b"{}").unwrap();

        let resolved = resolve_warm_start_checkpoint(&stem).unwrap();

        assert_eq!(resolved.checkpoint_path, checkpoint);
        assert_eq!(resolved.metadata_path, metadata);
        assert!(resolved.resolved_from_latest_ref.is_none());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_legacy_root_without_latest_run_json() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        // Create legacy .mpk files but NO latest_run.json
        fs::write(artifact_root.join("model_epoch_30.mpk"), b"old checkpoint").unwrap();
        fs::write(artifact_root.join("model_epoch_45.mpk"), b"old checkpoint").unwrap();

        let result = resolve_warm_start_checkpoint(artifact_root);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("No latest_run.json found"));
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_meta_json_input() {
        let dir = tempdir().unwrap();
        let meta_json_path = dir.path().join("model_epoch_45.meta.json");
        fs::write(&meta_json_path, b"{}").unwrap();

        let result = resolve_warm_start_checkpoint(&meta_json_path);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains(".meta.json"));
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_unrecognized_extension() {
        let dir = tempdir().unwrap();
        let txt_file = dir.path().join("checkpoint.txt");
        fs::write(&txt_file, b"not a checkpoint").unwrap();

        let result = resolve_warm_start_checkpoint(&txt_file);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_validates_platform_match_case_insensitive() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let run_dir = artifact_root.join("2026-12-26_17-13-42");
        fs::create_dir(&run_dir).unwrap();

        let checkpoint_path = run_dir.join("model_epoch_45.mpk");
        let metadata_path = run_dir.join("model_epoch_45.meta.json");

        fs::write(&checkpoint_path, b"checkpoint data").unwrap();

        // metadata has "Android" (capital A)
        let meta = create_test_metadata("Android");
        fs::write(&metadata_path, serde_json::to_string(&meta).unwrap()).unwrap();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        // latest_run.json has "android" (lowercase)
        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        write_latest_run_reference(artifact_root, &reference).unwrap();

        // Should succeed with case-insensitive match
        let resolved = resolve_warm_start_checkpoint(artifact_root);
        assert!(resolved.is_ok());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_platform_mismatch() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let run_dir = artifact_root.join("2026-12-26_17-13-42");
        fs::create_dir(&run_dir).unwrap();

        let checkpoint_path = run_dir.join("model_epoch_45.mpk");
        let metadata_path = run_dir.join("model_epoch_45.meta.json");

        fs::write(&checkpoint_path, b"checkpoint data").unwrap();

        // metadata says "Iphone"
        let meta = create_test_metadata("Iphone");
        fs::write(&metadata_path, serde_json::to_string(&meta).unwrap()).unwrap();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        // latest_run.json says "android" - mismatch!
        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        write_latest_run_reference(artifact_root, &reference).unwrap();

        let result = resolve_warm_start_checkpoint(artifact_root);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("platform"));
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_malformed_json() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let latest_run_path = artifact_root.join("latest_run.json");
        fs::write(&latest_run_path, b"{ invalid json }").unwrap();

        let result = resolve_warm_start_checkpoint(artifact_root);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_rejects_missing_checkpoint_file() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let run_dir = artifact_root.join("2026-12-26_17-13-42");
        fs::create_dir(&run_dir).unwrap();

        // Create metadata but NOT checkpoint
        let metadata_path = run_dir.join("model_epoch_45.meta.json");
        fs::write(&metadata_path, b"{}").unwrap();

        let metrics = LatestRunMetricsSummary {
            val_recording_macro_f1: 0.85,
            val_recording_balanced_accuracy: 0.84,
            val_recording_overall_accuracy: 0.86,
            test_recording_macro_f1: 0.83,
            test_recording_balanced_accuracy: 0.82,
            test_recording_overall_accuracy: 0.84,
            test_recording_critical_fp_ripe_rate: 0.05,
            test_tap_macro_f1: 0.80,
            artifact_size_bytes: 11_500_000,
        };

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 45,
            epochs_run: 50,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_45.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_45.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics,
        };

        write_latest_run_reference(artifact_root, &reference).unwrap();

        let result = resolve_warm_start_checkpoint(artifact_root);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("not found") || err_msg.contains("does not exist"));
    }

    #[test]
    fn test_prepare_training_run_dir_under_custom_output_with_existing_files() {
        let dir = tempdir().unwrap();
        let custom_path = dir.path().join("custom_exp");
        fs::create_dir(&custom_path).unwrap();

        // Create pre-existing files
        fs::write(custom_path.join("old_file.txt"), b"old data").unwrap();
        fs::write(custom_path.join("config_snapshot.toml"), b"old config").unwrap();

        let resolved = prepare_training_run_dir_under(dir.path(), Some(&custom_path)).unwrap();

        assert_eq!(resolved.run_dir, custom_path);
        assert_eq!(resolved.output_mode, RunOutputMode::CustomOutput);
        assert!(custom_path.join("old_file.txt").exists());
    }

    #[test]
    fn test_prepare_training_run_dir_under_default_preserves_legacy_files() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        // Create legacy files
        fs::write(artifact_root.join("legacy_model.mpk"), b"legacy data").unwrap();
        fs::write(artifact_root.join("legacy_report.csv"), b"legacy report").unwrap();

        let _resolved = prepare_training_run_dir_under(artifact_root, None).unwrap();

        // Verify legacy files are untouched
        assert!(artifact_root.join("legacy_model.mpk").exists());
        assert!(artifact_root.join("legacy_report.csv").exists());
        assert_eq!(
            fs::read(artifact_root.join("legacy_model.mpk")).unwrap(),
            b"legacy data"
        );
    }

    #[test]
    fn test_write_run_initialization_artifacts_config_snapshot_round_trip() {
        use crate::config::Config;

        let dir = tempdir().unwrap();
        let run_dir = dir.path().join("test_run");
        fs::create_dir(&run_dir).unwrap();

        let mut config = Config::default();
        config.dataset.data_dir = "custom_data".to_string();

        let context = RunInvocationContext {
            schema_version: 1,
            run_id: Some("2026-12-26_17-13-42".to_string()),
            target_platform: "android".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            output_mode: RunOutputMode::DefaultTimestamped,
            run_dir: "artifacts/durian_android/2026-12-26_17-13-42".to_string(),
            source_config_path: Some("configs/default.toml".to_string()),
            compute_device: "gpu (auto)".to_string(),
            warm_start_input: None,
            resolved_warm_start_checkpoint: None,
            exclude_target_eval_platform: None,
        };

        let (config_path, context_path) =
            write_run_initialization_artifacts(&run_dir, &config, &context).unwrap();

        // Verify config round-trip
        let reloaded_config = Config::from_file(&config_path).unwrap();
        assert_eq!(reloaded_config.dataset.data_dir, "custom_data");

        // Verify context schema
        let context_json = fs::read_to_string(&context_path).unwrap();
        let parsed: RunInvocationContext = serde_json::from_str(&context_json).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.target_platform, "android");
        assert_eq!(parsed.compute_device, "gpu (auto)");
        assert!(parsed.run_dir.contains("/"));
        assert!(!parsed.run_dir.contains("\\"));
    }

    #[test]
    fn test_write_run_initialization_artifacts_unspecified_compute_device_fallback() {
        use crate::config::Config;

        let dir = tempdir().unwrap();
        let run_dir = dir.path().join("test_run");
        fs::create_dir(&run_dir).unwrap();

        let config = Config::default();
        let context = RunInvocationContext {
            schema_version: 1,
            run_id: None,
            target_platform: "iphone".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            output_mode: RunOutputMode::CustomOutput,
            run_dir: "custom_output".to_string(),
            source_config_path: None,
            compute_device: "".to_string(),
            warm_start_input: None,
            resolved_warm_start_checkpoint: None,
            exclude_target_eval_platform: None,
        };

        let (_config_path, context_path) =
            write_run_initialization_artifacts(&run_dir, &config, &context).unwrap();

        let context_json = fs::read_to_string(&context_path).unwrap();
        let parsed: RunInvocationContext = serde_json::from_str(&context_json).unwrap();
        assert_eq!(parsed.compute_device, "unspecified");
    }

    #[test]
    fn test_write_run_initialization_artifacts_overwrites_existing() {
        use crate::config::Config;

        let dir = tempdir().unwrap();
        let run_dir = dir.path().join("test_run");
        fs::create_dir(&run_dir).unwrap();

        let config = Config::default();
        let context = RunInvocationContext {
            schema_version: 1,
            run_id: None,
            target_platform: "android".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            output_mode: RunOutputMode::CustomOutput,
            run_dir: "custom_output".to_string(),
            source_config_path: None,
            compute_device: "cpu".to_string(),
            warm_start_input: None,
            resolved_warm_start_checkpoint: None,
            exclude_target_eval_platform: None,
        };

        // Write first time
        fs::write(run_dir.join("config_snapshot.toml"), b"old config").unwrap();
        fs::write(run_dir.join("run_context.json"), b"old context").unwrap();

        let (_config_path, context_path) =
            write_run_initialization_artifacts(&run_dir, &config, &context).unwrap();

        // Verify overwrite succeeded
        let context_json = fs::read_to_string(&context_path).unwrap();
        assert!(context_json.contains("cpu"));
        assert!(!context_json.contains("old"));
    }

    struct CleanupGuard(Vec<PathBuf>);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            for path in &self.0 {
                if path.is_dir() {
                    let _ = fs::remove_dir_all(path);
                } else {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }

    #[test]
    fn test_create_timestamped_run_dir_at_exhausts_100_slots_actionable_error() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();
        let dt = jiff::civil::date(2026, 12, 26)
            .at(17, 13, 42, 0)
            .to_zoned_datetime(jiff::tz::TimeZone::system())
            .unwrap();
        let base = format_run_timestamp(&dt);

        fs::create_dir(artifact_root.join(&base)).unwrap();
        for suffix in 1..=99 {
            fs::create_dir(artifact_root.join(format!("{}_{:02}", base, suffix))).unwrap();
        }

        let err = create_timestamped_run_dir_at(artifact_root, &dt)
            .expect_err("101st same-second slot must fail with exhaustion error");
        let msg = err.to_string();
        assert!(
            msg.contains(&base),
            "Error must name base timestamp: {}",
            msg
        );
        assert!(
            msg.contains(&artifact_root.display().to_string()),
            "Error must name artifact root: {}",
            msg
        );
        assert!(
            msg.contains("--output"),
            "Error must advise retry or --output: {}",
            msg
        );
    }

    #[test]
    fn test_prepare_training_run_dir_under_fails_fast_on_file_occupied_target() {
        let dir = tempdir().unwrap();
        let blocking_file = dir.path().join("occupied_path");
        fs::write(&blocking_file, b"regular file").unwrap();

        let err_default = prepare_training_run_dir_under(&blocking_file, None)
            .expect_err("File-occupied artifact root must fail fast");
        assert!(err_default
            .to_string()
            .contains(&blocking_file.display().to_string()));

        let err_custom = prepare_training_run_dir_under(dir.path(), Some(&blocking_file))
            .expect_err("File-occupied custom output must fail fast");
        assert!(err_custom
            .to_string()
            .contains(&blocking_file.display().to_string()));
    }

    #[test]
    fn test_write_run_initialization_artifacts_full_config_partial_eq_round_trip() {
        let dir = tempdir().unwrap();
        let run_dir = dir.path().join("full_eq_run");
        fs::create_dir(&run_dir).unwrap();

        let mut config = Config::default();
        config.dataset.data_dir = "custom/data/dir".to_string();
        config.training.epochs = 17;
        config.training.batch_size = 16;
        config.training.learning_rate = 0.000375;
        config.model.head_proj_dim = 128;

        let context = RunInvocationContext {
            schema_version: 1,
            run_id: Some("2026-12-26_17-13-42".to_string()),
            target_platform: "android".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            output_mode: RunOutputMode::DefaultTimestamped,
            run_dir: "artifacts\\durian_android\\2026-12-26_17-13-42".to_string(),
            source_config_path: Some("configs\\default.toml".to_string()),
            compute_device: "cpu (forced)".to_string(),
            warm_start_input: Some("artifacts\\durian_android".to_string()),
            resolved_warm_start_checkpoint: Some(
                "artifacts\\durian_android\\run1\\model_epoch_5.mpk".to_string(),
            ),
            exclude_target_eval_platform: Some("iphone".to_string()),
        };

        let (config_path, context_path) =
            write_run_initialization_artifacts(&run_dir, &config, &context).unwrap();

        let reloaded = Config::from_file(&config_path).unwrap();
        assert_eq!(
            reloaded, config,
            "Full Config PartialEq round-trip must match"
        );

        let parsed: RunInvocationContext =
            serde_json::from_str(&fs::read_to_string(&context_path).unwrap()).unwrap();
        assert_eq!(
            parsed.run_dir,
            "artifacts/durian_android/2026-12-26_17-13-42"
        );
        assert_eq!(
            parsed.source_config_path.as_deref(),
            Some("configs/default.toml")
        );
        assert_eq!(
            parsed.warm_start_input.as_deref(),
            Some("artifacts/durian_android")
        );
        assert_eq!(
            parsed.resolved_warm_start_checkpoint.as_deref(),
            Some("artifacts/durian_android/run1/model_epoch_5.mpk")
        );
    }

    #[test]
    fn test_validate_relative_path_rejects_windows_backslash_empty_whitespace_and_dot() {
        for bad in [
            "C:/run/model.mpk",
            "C:\\run\\model.mpk",
            "D:run/model.mpk",
            "2026-12-26\\model.mpk",
            "",
            "   ",
            ".",
        ] {
            let err = validate_relative_path(bad, "checkpoint_rel_path", "latest_run.json")
                .expect_err(&format!("Path '{}' must be rejected", bad));
            assert!(
                err.to_string().contains("checkpoint_rel_path"),
                "Error must name field for '{}': {}",
                bad,
                err
            );
        }
    }

    #[test]
    fn test_read_latest_run_reference_rejects_epoch_bounds_empty_fields_and_non_finite() {
        let dir = tempdir().unwrap();

        let cases = [
            (
                "best_epoch_zero",
                r#""best_epoch": 0, "epochs_run": 10, "run_id": "r1", "platform": "android", "test_tap_macro_f1": 0.8"#,
            ),
            (
                "best_epoch_gt_runs",
                r#""best_epoch": 11, "epochs_run": 10, "run_id": "r1", "platform": "android", "test_tap_macro_f1": 0.8"#,
            ),
            (
                "epochs_run_zero",
                r#""best_epoch": 1, "epochs_run": 0, "run_id": "r1", "platform": "android", "test_tap_macro_f1": 0.8"#,
            ),
            (
                "empty_run_id",
                r#""best_epoch": 1, "epochs_run": 10, "run_id": "   ", "platform": "android", "test_tap_macro_f1": 0.8"#,
            ),
            (
                "empty_platform",
                r#""best_epoch": 1, "epochs_run": 10, "run_id": "r1", "platform": "", "test_tap_macro_f1": 0.8"#,
            ),
            (
                "null_non_finite_metric",
                r#""best_epoch": 1, "epochs_run": 10, "run_id": "r1", "platform": "android", "test_tap_macro_f1": null"#,
            ),
        ];

        for (label, snippet) in cases {
            let path = dir.path().join(format!("{}.json", label));
            let json = format!(
                r#"{{
                    "schema_version": 1,
                    "started_at": "2026-12-26T17:13:42+07:00",
                    "completed_at": "2026-12-26T17:20:00+07:00",
                    "checkpoint_rel_path": "r1/model_epoch_1.mpk",
                    "metadata_rel_path": "r1/model_epoch_1.meta.json",
                    "config_snapshot_rel_path": "r1/config_snapshot.toml",
                    "run_context_rel_path": "r1/run_context.json",
                    "metrics": {{
                        "val_recording_macro_f1": 0.85,
                        "val_recording_balanced_accuracy": 0.84,
                        "val_recording_overall_accuracy": 0.86,
                        "test_recording_macro_f1": 0.83,
                        "test_recording_balanced_accuracy": 0.82,
                        "test_recording_overall_accuracy": 0.84,
                        "test_recording_critical_fp_ripe_rate": 0.05,
                        "artifact_size_bytes": 1000,
                        {}
                    }},
                    {}
                }}"#,
                snippet
                    .rsplit_once(',')
                    .map(|(_, metric)| metric)
                    .unwrap_or(""),
                snippet.rsplit_once(',').map(|(head, _)| head).unwrap_or("")
            );
            fs::write(&path, json).unwrap();
            assert!(
                read_latest_run_reference(&path).is_err(),
                "Case '{}' must be rejected by read_latest_run_reference",
                label
            );
        }
    }

    #[test]
    fn test_write_latest_run_reference_non_finite_leaves_existing_file_untouched() {
        let dir = tempdir().unwrap();
        let artifact_root = dir.path();

        let valid_ref = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:45:30+07:00".to_string(),
            best_epoch: 5,
            epochs_run: 10,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_5.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_5.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics: crate::training::LatestRunMetricsSummary {
                val_recording_macro_f1: 0.85,
                val_recording_balanced_accuracy: 0.84,
                val_recording_overall_accuracy: 0.86,
                test_recording_macro_f1: 0.83,
                test_recording_balanced_accuracy: 0.82,
                test_recording_overall_accuracy: 0.84,
                test_recording_critical_fp_ripe_rate: 0.05,
                test_tap_macro_f1: 0.80,
                artifact_size_bytes: 11_500_000,
            },
        };

        let latest_path = write_latest_run_reference(artifact_root, &valid_ref).unwrap();
        let original_bytes = fs::read(&latest_path).unwrap();

        let mut bad_ref = valid_ref;
        bad_ref.metrics.test_tap_macro_f1 = f32::NEG_INFINITY;
        assert!(write_latest_run_reference(artifact_root, &bad_ref).is_err());

        assert_eq!(
            fs::read(&latest_path).unwrap(),
            original_bytes,
            "Existing latest_run.json must remain byte-for-byte untouched on non-finite write error"
        );
    }

    #[test]
    fn test_write_file_atomic_cleans_up_tmp_on_failure_and_supports_bare_relative_target() {
        // Failure case: target is a directory so rename fails and .tmp must be cleaned up
        let dir = tempdir().unwrap();
        let blocking_dir = dir.path().join("blocked_target");
        fs::create_dir(&blocking_dir).unwrap();

        let err = write_file_atomic(&blocking_dir, b"should fail")
            .expect_err("Atomic write onto an existing directory must fail");
        assert!(err
            .to_string()
            .contains(&blocking_dir.display().to_string()));

        let leftover_tmps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "Temporary .tmp files must be cleaned up after failure"
        );

        // Bare relative target in CWD has target.parent() == Some("")
        let bare_name = format!(".durian_test_atomic_bare_{}.tmpcheck", std::process::id());
        let bare_path = PathBuf::from(&bare_name);
        let _guard = CleanupGuard(vec![bare_path.clone()]);

        write_file_atomic(&bare_path, b"bare target payload").unwrap();
        assert_eq!(fs::read(&bare_path).unwrap(), b"bare target payload");
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_bare_relative_latest_run_in_cwd() {
        let pid = std::process::id();
        let run_dir_name = format!(".durian_test_bare_run_{}", pid);
        let latest_file_name = format!(".durian_test_bare_latest_{}.json", pid);
        let run_dir_path = PathBuf::from(&run_dir_name);
        let latest_file_path = PathBuf::from(&latest_file_name);
        let _guard = CleanupGuard(vec![latest_file_path.clone(), run_dir_path.clone()]);

        fs::create_dir_all(&run_dir_path).unwrap();
        let ckpt_path = run_dir_path.join("model_epoch_3.mpk");
        let meta_path = run_dir_path.join("model_epoch_3.meta.json");
        fs::write(&ckpt_path, b"weights").unwrap();
        fs::write(
            &meta_path,
            serde_json::to_string(&create_test_metadata("Android")).unwrap(),
        )
        .unwrap();

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: run_dir_name.clone(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:20:00+07:00".to_string(),
            best_epoch: 3,
            epochs_run: 5,
            checkpoint_rel_path: format!("{}/model_epoch_3.mpk", run_dir_name),
            metadata_rel_path: format!("{}/model_epoch_3.meta.json", run_dir_name),
            config_snapshot_rel_path: format!("{}/config_snapshot.toml", run_dir_name),
            run_context_rel_path: format!("{}/run_context.json", run_dir_name),
            metrics: crate::training::LatestRunMetricsSummary {
                val_recording_macro_f1: 0.85,
                val_recording_balanced_accuracy: 0.84,
                val_recording_overall_accuracy: 0.86,
                test_recording_macro_f1: 0.83,
                test_recording_balanced_accuracy: 0.82,
                test_recording_overall_accuracy: 0.84,
                test_recording_critical_fp_ripe_rate: 0.05,
                test_tap_macro_f1: 0.80,
                artifact_size_bytes: 1000,
            },
        };
        fs::write(
            &latest_file_path,
            serde_json::to_string_pretty(&reference).unwrap(),
        )
        .unwrap();

        let resolved = resolve_warm_start_checkpoint(&latest_file_path).unwrap();
        assert_eq!(resolved.resolved_from_latest_ref, Some(latest_file_path));
        assert!(resolved.checkpoint_path.exists());
        assert!(resolved.metadata_path.exists());
    }

    #[test]
    fn test_resolve_warm_start_checkpoint_dotted_stem_and_missing_trained_platform() {
        let dir = tempdir().unwrap();

        // Dotted stem whose <input>.mpk exists must resolve cleanly
        let dotted_stem = dir.path().join("model.v1");
        let dotted_mpk = dir.path().join("model.v1.mpk");
        let dotted_meta = dir.path().join("model.v1.meta.json");
        fs::write(&dotted_mpk, b"weights").unwrap();
        fs::write(&dotted_meta, b"{}").unwrap();

        let resolved = resolve_warm_start_checkpoint(&dotted_stem).unwrap();
        assert_eq!(resolved.checkpoint_path, dotted_mpk);
        assert_eq!(resolved.metadata_path, dotted_meta);
        assert!(resolved.resolved_from_latest_ref.is_none());

        // Missing trained_platform in .meta.json must fail strictly with actionable error
        let root = dir.path().join("missing_platform_root");
        let run_dir = root.join("2026-12-26_17-13-42");
        fs::create_dir_all(&run_dir).unwrap();
        fs::write(run_dir.join("model_epoch_1.mpk"), b"weights").unwrap();
        fs::write(
            run_dir.join("model_epoch_1.meta.json"),
            r#"{"schema_version": 2}"#,
        )
        .unwrap();

        let reference = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:20:00+07:00".to_string(),
            best_epoch: 1,
            epochs_run: 2,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_1.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_1.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics: crate::training::LatestRunMetricsSummary {
                val_recording_macro_f1: 0.85,
                val_recording_balanced_accuracy: 0.84,
                val_recording_overall_accuracy: 0.86,
                test_recording_macro_f1: 0.83,
                test_recording_balanced_accuracy: 0.82,
                test_recording_overall_accuracy: 0.84,
                test_recording_critical_fp_ripe_rate: 0.05,
                test_tap_macro_f1: 0.80,
                artifact_size_bytes: 1000,
            },
        };
        write_latest_run_reference(&root, &reference).unwrap();

        let err = resolve_warm_start_checkpoint(&root)
            .expect_err("Missing trained_platform field must be rejected");
        assert!(err.to_string().contains("trained_platform"));
    }

    #[test]
    fn test_latest_run_reference_rejects_unknown_platform_and_out_of_range_metrics() {
        let dir = tempdir().unwrap();
        let valid_ref = LatestRunReference {
            schema_version: 1,
            platform: "android".to_string(),
            run_id: "2026-12-26_17-13-42".to_string(),
            started_at: "2026-12-26T17:13:42+07:00".to_string(),
            completed_at: "2026-12-26T17:20:00+07:00".to_string(),
            best_epoch: 1,
            epochs_run: 2,
            checkpoint_rel_path: "2026-12-26_17-13-42/model_epoch_1.mpk".to_string(),
            metadata_rel_path: "2026-12-26_17-13-42/model_epoch_1.meta.json".to_string(),
            config_snapshot_rel_path: "2026-12-26_17-13-42/config_snapshot.toml".to_string(),
            run_context_rel_path: "2026-12-26_17-13-42/run_context.json".to_string(),
            metrics: crate::training::LatestRunMetricsSummary {
                val_recording_macro_f1: 0.85,
                val_recording_balanced_accuracy: 0.84,
                val_recording_overall_accuracy: 0.86,
                test_recording_macro_f1: 0.83,
                test_recording_balanced_accuracy: 0.82,
                test_recording_overall_accuracy: 0.84,
                test_recording_critical_fp_ripe_rate: 0.05,
                test_tap_macro_f1: 0.80,
                artifact_size_bytes: 1000,
            },
        };

        let bad_platform = LatestRunReference {
            platform: "windows".to_string(),
            ..valid_ref.clone()
        };
        let err = write_latest_run_reference(dir.path(), &bad_platform)
            .expect_err("Non-canonical platform must be rejected");
        assert!(err.to_string().contains("Invalid platform"));

        let mut bad_metric = valid_ref;
        bad_metric.metrics.test_recording_macro_f1 = 1.25;
        let err = write_latest_run_reference(dir.path(), &bad_metric)
            .expect_err("Metric > 1.0 must be rejected");
        assert!(err.to_string().contains("Out-of-range metric value"));
    }
}
