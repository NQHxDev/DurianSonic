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

fn cleanup_temp_file(path: &Path) {
    if let Err(e) = fs::remove_file(path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(
                "Failed to remove temporary checkpoint file '{}': {}",
                path.display(),
                e
            );
        }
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
        cleanup_temp_file(&tmp_path);
        return Err(std::io::Error::other(format!(
            "Failed to serialize module to temporary file '{}' for '{}': {:?}",
            tmp_path.display(),
            path.display(),
            e
        )));
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        cleanup_temp_file(&tmp_path);
        return Err(e);
    }

    Ok(())
}

/// Save a Burn module atomically to a normalized `.mpk` checkpoint file.
pub(super) fn save_module_mpk<M: ModuleSnapshot>(
    module: &M,
    output_path: &Path,
) -> anyhow::Result<PathBuf> {
    let normalized_path = normalize_mpk_path(output_path);
    save_module_atomic_io(module, &normalized_path, "mpk").with_context(|| {
        format!(
            "Failed to atomically save model checkpoint to '{}'",
            normalized_path.display()
        )
    })?;
    Ok(normalized_path)
}

/// Load a Burn module from a normalized `.mpk` checkpoint file with strict validation.
pub(super) fn load_module_mpk<M: ModuleSnapshot>(
    module: &mut M,
    input_path: &Path,
) -> anyhow::Result<()> {
    let normalized_path = normalize_mpk_path(input_path);

    if !normalized_path.exists() {
        anyhow::bail!("Model file not found: {}", normalized_path.display());
    }

    let mut store = BurnpackStore::from_file(&normalized_path)
        .auto_extension(false)
        .validate(true)
        .allow_partial(false);
    let apply_result = module
        .load_from(&mut store)
        .with_context(|| format!("Failed to load model from {}", normalized_path.display()))?;

    if !apply_result.errors.is_empty() {
        anyhow::bail!(
            "Checkpoint '{}' had {} tensor validation error(s): {:?}",
            normalized_path.display(),
            apply_result.errors.len(),
            apply_result.errors
        );
    }

    if !apply_result.missing.is_empty() {
        anyhow::bail!(
            "Checkpoint '{}' is incomplete ({} missing tensor(s)): {:?}",
            normalized_path.display(),
            apply_result.missing.len(),
            apply_result.missing
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DurianMobileNetV4, PoolingMode};
    use burn::tensor::{Device, Tensor};
    use tempfile::tempdir;

    #[test]
    fn test_save_and_load_module_mpk_atomic_roundtrip_and_overwrite() {
        let device = Device::flex();
        let dir = tempdir().unwrap();
        let stem = dir.path().join("model_epoch_1");

        let model_a = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let saved_path = save_module_mpk(&model_a, &stem).expect("atomic save must succeed");
        assert_eq!(saved_path, dir.path().join("model_epoch_1.mpk"));
        assert!(saved_path.is_file());

        // Overwrite atomically with a second model and verify no temp files remain.
        let model_b = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        save_module_mpk(&model_b, &saved_path).expect("atomic overwrite must succeed");
        let leftover_tmps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "No temp files should remain");

        let mut loaded = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        load_module_mpk(&mut loaded, &stem).expect("strict load must succeed");

        let mel = Tensor::<4>::ones([1, 3, 128, 128], &device);
        let phys = Tensor::<2>::ones([1, 4], &device);
        let expected: Vec<f32> = model_b
            .forward(mel.clone(), phys.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let actual: Vec<f32> = loaded.forward(mel, phys).into_data().try_to_vec().unwrap();
        assert_eq!(expected, actual);
    }

    #[test]
    fn test_load_module_mpk_rejects_missing_corrupt_and_mismatched_architecture() {
        let device = Device::flex();
        let dir = tempdir().unwrap();

        let mut target = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let missing_err = load_module_mpk(&mut target, &dir.path().join("nope.mpk"))
            .expect_err("Missing checkpoint must fail");
        assert!(missing_err.to_string().contains("Model file not found"));

        let corrupt_path = dir.path().join("corrupt.mpk");
        fs::write(&corrupt_path, b"not a valid burnpack").unwrap();
        assert!(load_module_mpk(&mut target, &corrupt_path).is_err());

        // Save with head_proj_dim = 64, attempt strict load into head_proj_dim = 32.
        let mismatched = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 64, 3, 0.0, &device);
        let mismatch_path = save_module_mpk(&mismatched, &dir.path().join("mismatch.mpk")).unwrap();
        let err = load_module_mpk(&mut target, &mismatch_path)
            .expect_err("Strict load must reject mismatched tensor shapes");
        assert!(
            err.to_string().contains("validation error")
                || err.to_string().contains("Failed to load model"),
            "Unexpected error message: {}",
            err
        );
    }
}
