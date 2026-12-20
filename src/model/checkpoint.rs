//! Consolidated internal checkpoint persistence helpers for `.mpk` and `.burnpack` files.

use anyhow::Context;
use burn::store::{BurnpackStore, ModuleSnapshot};
use std::fs;
use std::path::{Path, PathBuf};

/// Normalize a checkpoint path to ensure a `.mpk` file extension.
pub(super) fn normalize_mpk_path(path: &Path) -> PathBuf {
    if path.extension().and_then(|s| s.to_str()) == Some("mpk") {
        path.to_path_buf()
    } else {
        path.with_extension("mpk")
    }
}

/// Create parent directories for `path` when a non-empty parent directory is present.
pub(super) fn ensure_parent_dir_io(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Build a temporary sibling file path for atomic file replacement.
pub(super) fn atomic_temp_path(target: &Path, label: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp_name = format!(".{}.{}.{}.{}.tmp", file_name, label, pid, nanos);
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

/// Save a Burn module atomically via a temporary sibling file and rename.
pub(super) fn save_module_atomic_io<M: ModuleSnapshot>(
    module: &M,
    path: &Path,
    label: &str,
) -> Result<(), std::io::Error> {
    ensure_parent_dir_io(path)?;

    let tmp_path = atomic_temp_path(path, label);
    let mut store = BurnpackStore::from_file(&tmp_path)
        .auto_extension(false)
        .overwrite(true);

    if let Err(e) = module.save_into(&mut store) {
        let _ = fs::remove_file(&tmp_path);
        return Err(std::io::Error::other(format!("{:?}", e)));
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    Ok(())
}

/// Save a Burn module to a normalized `.mpk` checkpoint file.
pub(super) fn save_module_mpk<M: ModuleSnapshot>(
    module: &M,
    output_path: &Path,
) -> anyhow::Result<PathBuf> {
    let normalized_path = normalize_mpk_path(output_path);

    if let Some(parent) = normalized_path.parent() {
        ensure_parent_dir_io(&normalized_path)
            .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
    }

    if normalized_path.is_file() {
        fs::remove_file(&normalized_path).with_context(|| {
            format!(
                "Failed to remove existing model file: {}",
                normalized_path.display()
            )
        })?;
    }

    let mut store = BurnpackStore::from_file(&normalized_path);
    module
        .save_into(&mut store)
        .map_err(|e| anyhow::anyhow!("Failed to save model: {:?}", e))?;

    Ok(normalized_path)
}

/// Load a Burn module from a normalized `.mpk` checkpoint file.
pub(super) fn load_module_mpk<M: ModuleSnapshot>(
    module: &mut M,
    input_path: &Path,
) -> anyhow::Result<()> {
    let normalized_path = normalize_mpk_path(input_path);

    if !normalized_path.exists() {
        anyhow::bail!("Model file not found: {}", normalized_path.display());
    }

    let mut store = BurnpackStore::from_file(&normalized_path);
    module
        .load_from(&mut store)
        .with_context(|| format!("Failed to load model from {}", normalized_path.display()))?;

    Ok(())
}
