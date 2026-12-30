//! Pretrained weight conversion and integrity-verified package loading for MobileNetV4Backbone.

use super::backbone::MobileNetV4Backbone;
use super::checkpoint::{atomic_temp_path, ensure_parent_dir_io};
use super::types::{PoolingMode, PretrainedManifest};
use anyhow::Context;
use burn::{
    prelude::*,
    store::{BurnpackStore, KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore},
    tensor::{Device, Tensor},
};
use std::fs;

/// Default Hugging Face source repository for pretrained MobileNetV4-Conv-Small weights.
pub const DEFAULT_PRETRAINED_SOURCE_REPO: &str = "timm/mobilenetv4_conv_small.e2400_r224_in1k";

/// Expected number of mapped tensors (46 Conv+BN pairs x 5 tensors each) in MobileNetV4Backbone.
pub const EXPECTED_BACKBONE_TENSORS: usize = 230;

/// Build regex key remapping rules aligning `timm/mobilenetv4_conv_small.e2400_r224_in1k`
/// SafeTensors keys to `MobileNetV4Backbone` module paths.
///
/// BatchNorm `weight`/`bias` -> `gamma`/`beta` conversion is handled automatically by
/// `PyTorchToBurnAdapter` based on container type (`Struct:BatchNorm`).
fn timm_to_burn_remapper() -> anyhow::Result<KeyRemapper> {
    KeyRemapper::from_patterns(vec![
        (r"^conv_stem\.weight$", "conv_stem.conv.weight"),
        (r"^bn1\.", "conv_stem.norm."),
        (
            r"^blocks\.([01])\.([01])\.conv\.",
            "stage${1}_block${2}.conv.",
        ),
        (
            r"^blocks\.([01])\.([01])\.bn1\.",
            "stage${1}_block${2}.norm.",
        ),
        (
            r"^blocks\.([23])\.([0-5])\.(dw_start|pw_exp|dw_mid|pw_proj)\.conv\.",
            "stage${1}_block${2}.${3}.",
        ),
        (
            r"^blocks\.([23])\.([0-5])\.(dw_start|pw_exp|dw_mid|pw_proj)\.bn\.",
            "stage${1}_block${2}.${3}_norm.",
        ),
        (r"^blocks\.4\.0\.conv\.", "stage4_conv.conv."),
        (r"^blocks\.4\.0\.bn1\.", "stage4_conv.norm."),
        (r"^conv_head\.weight$", "conv_head.conv.weight"),
        (r"^norm_head\.", "conv_head.norm."),
    ])
    .map_err(|e| anyhow::anyhow!("Failed to compile timm key remapping patterns: {}", e))
}

impl MobileNetV4Backbone {
    /// Load pretrained backbone from `.burnpack` + `.manifest.json` with strict integrity validation
    /// using the default `FreqPreserve { freq_bands: 4 }` pooling mode.
    ///
    /// # Validation
    /// - `.burnpack` and `.manifest.json` must both exist
    /// - `format_version` must equal `"1"`
    /// - `architecture` must equal `"mobilenetv4_conv_small"`
    /// - Recomputed SHA-256 of `.burnpack` must match `manifest.package_sha256` exactly
    /// - `BurnpackStore` must load 100% of backbone tensors (`allow_partial(false)`, `validate(true)`)
    ///
    /// Never silently falls back to random initialization on any error.
    pub fn load_pretrained_package<P: AsRef<std::path::Path>>(
        package_path: P,
        manifest_path: P,
        device: &Device,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_pretrained_package_with_pooling(
            package_path,
            manifest_path,
            PoolingMode::FreqPreserve { freq_bands: 4 },
            device,
        )
    }

    /// Load pretrained backbone from `.burnpack` + `.manifest.json` with strict integrity validation
    /// and a caller-specified [`PoolingMode`].
    pub fn load_pretrained_package_with_pooling<P: AsRef<std::path::Path>>(
        package_path: P,
        manifest_path: P,
        pooling_mode: PoolingMode,
        device: &Device,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let package_path = package_path.as_ref();
        let manifest_path = manifest_path.as_ref();

        if !package_path.exists() {
            return Err(format!("Package file not found: {}", package_path.display()).into());
        }

        if !manifest_path.exists() {
            return Err(format!("Manifest file not found: {}", manifest_path.display()).into());
        }

        let manifest_json = fs::read_to_string(manifest_path).map_err(|e| {
            format!(
                "Failed to read pretrained manifest '{}': {}",
                manifest_path.display(),
                e
            )
        })?;
        let manifest: PretrainedManifest = serde_json::from_str(&manifest_json).map_err(|e| {
            format!(
                "Failed to parse pretrained manifest '{}': {}",
                manifest_path.display(),
                e
            )
        })?;

        if manifest.format_version != "1" {
            return Err(format!(
                "Unsupported format_version: {} (expected '1')",
                manifest.format_version
            )
            .into());
        }

        if manifest.architecture != "mobilenetv4_conv_small" {
            return Err(format!(
                "Architecture mismatch: {} (expected 'mobilenetv4_conv_small')",
                manifest.architecture
            )
            .into());
        }

        let actual_sha256 = crate::dataset::compute_file_sha256(package_path)
            .map_err(|e| format!("Failed to compute SHA-256 for package: {}", e))?;
        if actual_sha256 != manifest.package_sha256 {
            return Err(format!(
                "SHA-256 checksum mismatch for {}: expected {}, actual {}",
                package_path.display(),
                manifest.package_sha256,
                actual_sha256
            )
            .into());
        }

        let mut store = BurnpackStore::from_file(package_path)
            .auto_extension(false)
            .validate(true)
            .allow_partial(false);

        let mut backbone = Self::new(pooling_mode, device);

        let apply_result = backbone
            .load_from(&mut store)
            .map_err(|e| format!("Failed to load weights from .burnpack: {:?}", e))?;

        if !apply_result.errors.is_empty() {
            return Err(format!(
                "Tensor validation errors loading {}: {:?}",
                package_path.display(),
                apply_result.errors
            )
            .into());
        }

        if !apply_result.missing.is_empty() {
            return Err(format!(
                "Incomplete pretrained package {}: {} missing tensors",
                package_path.display(),
                apply_result.missing.len()
            )
            .into());
        }

        if apply_result.applied.len() != EXPECTED_BACKBONE_TENSORS {
            return Err(format!(
                "Unexpected applied tensor count in {}: expected {}, got {}",
                package_path.display(),
                EXPECTED_BACKBONE_TENSORS,
                apply_result.applied.len()
            )
            .into());
        }

        tracing::info!(
            "Loaded pretrained MobileNetV4Backbone ({} params, {} tensors, sha256={}) from {}",
            backbone.num_params_count(),
            apply_result.applied.len(),
            actual_sha256,
            package_path.display()
        );

        Ok(backbone)
    }

    /// Convert a PyTorch/timm `.safetensors` checkpoint into an offline `.burnpack` package
    /// and `.manifest.json` with strict 100% key coverage, finiteness verification, SHA-256
    /// digests, and atomic file replacement.
    pub fn prepare_from_safetensors_with_source<P: AsRef<std::path::Path>>(
        safetensors_path: P,
        output_package: P,
        output_manifest: P,
        source_repo: &str,
        device: &Device,
    ) -> anyhow::Result<PretrainedManifest> {
        let safetensors_path = safetensors_path.as_ref();
        let output_package = output_package.as_ref();
        let output_manifest = output_manifest.as_ref();

        if !safetensors_path.is_file() {
            anyhow::bail!(
                "Input safetensors file not found: {}",
                safetensors_path.display()
            );
        }

        let source_sha256 =
            crate::dataset::compute_file_sha256(safetensors_path).with_context(|| {
                format!(
                    "Failed to compute SHA-256 of {}",
                    safetensors_path.display()
                )
            })?;

        let remapper = timm_to_burn_remapper()?;
        let mut store = SafetensorsStore::from_file(safetensors_path)
            .with_from_adapter(PyTorchToBurnAdapter)
            .remap(remapper)
            .validate(true)
            .allow_partial(false);

        let mut backbone = Self::new(PoolingMode::FreqPreserve { freq_bands: 4 }, device);
        let apply_result = backbone.load_from(&mut store).map_err(|e| {
            anyhow::anyhow!(
                "Failed to load timm safetensors from {}: {}",
                safetensors_path.display(),
                e
            )
        })?;

        if !apply_result.errors.is_empty() {
            anyhow::bail!(
                "Safetensors import produced validation errors: {:?}",
                apply_result.errors
            );
        }

        if !apply_result.missing.is_empty() {
            anyhow::bail!(
                "Safetensors import is missing {} backbone tensors: {:?}",
                apply_result.missing.len(),
                apply_result.missing
            );
        }

        if apply_result.applied.len() != EXPECTED_BACKBONE_TENSORS {
            anyhow::bail!(
                "Expected exactly {} backbone tensors to be applied, got {}",
                EXPECTED_BACKBONE_TENSORS,
                apply_result.applied.len()
            );
        }

        // Verify that any unconsumed source tensors are only the excluded ImageNet
        // 1000-class classifier head or PyTorch BatchNorm num_batches_tracked counters.
        let unexpected_unused: Vec<&String> = apply_result
            .unused
            .iter()
            .filter(|k| !k.starts_with("classifier.") && !k.ends_with(".num_batches_tracked"))
            .collect();
        if !unexpected_unused.is_empty() {
            anyhow::bail!(
                "Unexpected unmapped source tensors in {}: {:?}",
                safetensors_path.display(),
                unexpected_unused
            );
        }

        // Verify converted weights produce finite outputs on a standard 128x128 input.
        let eval_backbone = backbone.clone().freeze();
        let dummy_input = Tensor::<4>::zeros([1, 3, 128, 128], device);
        let dummy_output = eval_backbone.forward(dummy_input);
        if dummy_output.dims() != [1, 1280, 4, 1] {
            anyhow::bail!(
                "Unexpected dummy forward output shape: expected [1, 1280, 4, 1], got {:?}",
                dummy_output.dims()
            );
        }
        let output_data = dummy_output.to_data();
        for val in output_data.iter::<f32>() {
            if !val.is_finite() {
                anyhow::bail!(
                    "Converted backbone produced non-finite value ({}) on dummy forward",
                    val
                );
            }
        }

        // Ensure output directories exist before writing temporary sibling files.
        for target in [output_package, output_manifest] {
            if let Some(parent) = target.parent() {
                ensure_parent_dir_io(target).with_context(|| {
                    format!("Failed to create output directory: {}", parent.display())
                })?;
            }
        }

        let tmp_package = atomic_temp_path(output_package, "burnpack");
        let tmp_manifest = atomic_temp_path(output_manifest, "manifest");

        let cleanup_tmp = |path: &std::path::Path| {
            if let Err(rm_err) = fs::remove_file(path) {
                if rm_err.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(
                        "Failed to remove temporary pretrained artifact '{}': {}",
                        path.display(),
                        rm_err
                    );
                }
            }
        };

        // Write .burnpack to temp file first so failures never leave partial outputs.
        let mut out_store = BurnpackStore::from_file(&tmp_package)
            .auto_extension(false)
            .overwrite(true);
        if let Err(e) = backbone.save_into(&mut out_store) {
            cleanup_tmp(&tmp_package);
            anyhow::bail!("Failed to serialize .burnpack: {:?}", e);
        }

        let package_sha256 = match crate::dataset::compute_file_sha256(&tmp_package) {
            Ok(hash) => hash,
            Err(e) => {
                cleanup_tmp(&tmp_package);
                return Err(e.context("Failed to compute SHA-256 of generated .burnpack"));
            }
        };

        let mut applied_tensors = apply_result.applied;
        applied_tensors.sort();

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: source_repo.to_string(),
            source_filename: safetensors_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.safetensors")
                .to_string(),
            source_sha256,
            package_filename: output_package
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mobilenetv4_conv_small.burnpack")
                .to_string(),
            package_sha256,
            num_parameters: backbone.num_params_count(),
            applied_tensors,
        };

        let manifest_json = match serde_json::to_string_pretty(&manifest) {
            Ok(json) => json,
            Err(e) => {
                cleanup_tmp(&tmp_package);
                return Err(anyhow::Error::from(e).context("Failed to serialize manifest JSON"));
            }
        };

        if let Err(e) = fs::write(&tmp_manifest, manifest_json) {
            cleanup_tmp(&tmp_package);
            cleanup_tmp(&tmp_manifest);
            return Err(anyhow::Error::from(e).context("Failed to write temporary manifest"));
        }

        if let Err(e) = fs::rename(&tmp_package, output_package) {
            cleanup_tmp(&tmp_package);
            cleanup_tmp(&tmp_manifest);
            return Err(anyhow::Error::from(e).context(format!(
                "Failed to move .burnpack into place at {}",
                output_package.display()
            )));
        }

        if let Err(e) = fs::rename(&tmp_manifest, output_manifest) {
            cleanup_tmp(&tmp_manifest);
            tracing::error!(
                "Partial pretrained update: '{}' was written, but moving manifest '{}' failed: {}",
                output_package.display(),
                output_manifest.display(),
                e
            );
            return Err(anyhow::Error::from(e).context(format!(
                "Failed to move .manifest.json into place at '{}' (NOTE: '{}' was already updated; re-run prepare-backbone with --force to restore a consistent pair)",
                output_manifest.display(),
                output_package.display()
            )));
        }

        Ok(manifest)
    }

    /// Convenience wrapper converting `safetensors_path` to `.burnpack` + `.manifest.json`
    /// using `DEFAULT_PRETRAINED_SOURCE_REPO` on CPU (`Device::flex()`).
    pub fn prepare_from_safetensors<P: AsRef<std::path::Path>>(
        safetensors_path: P,
        output_package: P,
        output_manifest: P,
    ) -> anyhow::Result<PretrainedManifest> {
        let device = Device::flex();
        Self::prepare_from_safetensors_with_source(
            safetensors_path,
            output_package,
            output_manifest,
            DEFAULT_PRETRAINED_SOURCE_REPO,
            &device,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use tempfile::tempdir;

    #[test]
    fn test_pretrained_manifest_load_and_validate() {
        use serde_json;
        use std::fs;
        use tempfile::tempdir;

        let temp_dir = tempdir().expect("Failed to create temp dir");
        let manifest_path = temp_dir.path().join("test_manifest.json");

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: "timm/mobilenetv4_conv_small.e2400_r224_in1k".to_string(),
            source_filename: "model.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "mobilenetv4_conv_small.burnpack".to_string(),
            package_sha256: "b".repeat(64),
            num_parameters: 2_490_000,
            applied_tensors: vec!["conv_stem.conv.weight".to_string()],
        };

        let json = serde_json::to_string_pretty(&manifest).unwrap();
        fs::write(&manifest_path, json).unwrap();

        let loaded: PretrainedManifest =
            serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();

        assert_eq!(loaded.format_version, "1");
        assert_eq!(loaded.architecture, "mobilenetv4_conv_small");
        assert_eq!(loaded.source_sha256.len(), 64);
        assert_eq!(loaded.package_sha256.len(), 64);
        assert_eq!(loaded.num_parameters, 2_490_000);
    }

    #[test]
    fn test_load_pretrained_package_missing_file() {
        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let missing_path = temp_dir.path().join("nonexistent.burnpack");

        let result = MobileNetV4Backbone::load_pretrained_package(
            &missing_path,
            &missing_path.with_extension("manifest.json"),
            &device,
        );

        assert!(result.is_err(), "Must return error for missing file");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("not found") || err_msg.contains("does not exist"),
            "Error must mention missing file"
        );
    }

    #[test]
    fn test_load_pretrained_package_missing_manifest() {
        use std::fs;

        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("test.burnpack");
        let manifest_path = temp_dir.path().join("test.manifest.json");

        fs::write(&package_path, b"dummy").unwrap();

        let result =
            MobileNetV4Backbone::load_pretrained_package(&package_path, &manifest_path, &device);

        assert!(result.is_err(), "Must return error for missing manifest");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("manifest") || err_msg.contains("not found"),
            "Error must mention missing manifest"
        );
    }

    #[test]
    fn test_load_pretrained_package_wrong_architecture() {
        use serde_json;
        use std::fs;

        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("test.burnpack");
        let manifest_path = temp_dir.path().join("test.manifest.json");

        fs::write(&package_path, b"dummy").unwrap();

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "resnet50".to_string(),
            source_repo: "timm/resnet50".to_string(),
            source_filename: "model.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "resnet50.burnpack".to_string(),
            package_sha256: "b".repeat(64),
            num_parameters: 25_000_000,
            applied_tensors: vec![],
        };

        fs::write(&manifest_path, serde_json::to_string(&manifest).unwrap()).unwrap();

        let result =
            MobileNetV4Backbone::load_pretrained_package(&package_path, &manifest_path, &device);

        assert!(
            result.is_err(),
            "Must reject wrong architecture in manifest"
        );
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("architecture") || err_msg.contains("mobilenetv4_conv_small"),
            "Error must mention architecture mismatch"
        );
    }

    #[test]
    fn test_load_pretrained_package_wrong_format_version() {
        use serde_json;
        use std::fs;

        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("test.burnpack");
        let manifest_path = temp_dir.path().join("test.manifest.json");

        fs::write(&package_path, b"dummy").unwrap();

        let manifest = PretrainedManifest {
            format_version: "999".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: "timm/mobilenetv4_conv_small.e2400_r224_in1k".to_string(),
            source_filename: "model.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "mobilenetv4_conv_small.burnpack".to_string(),
            package_sha256: "b".repeat(64),
            num_parameters: 2_490_000,
            applied_tensors: vec![],
        };

        fs::write(&manifest_path, serde_json::to_string(&manifest).unwrap()).unwrap();

        let result =
            MobileNetV4Backbone::load_pretrained_package(&package_path, &manifest_path, &device);

        assert!(result.is_err(), "Must reject unsupported format_version");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("format_version") || err_msg.contains("version"),
            "Error must mention format version"
        );
    }

    #[test]
    fn test_save_and_load_synthetic_backbone_burnpack() {
        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("synthetic_backbone.burnpack");
        let manifest_path = temp_dir.path().join("synthetic_backbone.manifest.json");

        let backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);

        backbone
            .save_mpk(&package_path)
            .expect("Failed to save synthetic backbone");

        let package_sha256 = crate::dataset::compute_file_sha256(&package_path)
            .expect("Failed to hash synthetic burnpack");

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: "synthetic_test".to_string(),
            source_filename: "test.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "synthetic_backbone.burnpack".to_string(),
            package_sha256,
            num_parameters: backbone.num_params_count(),
            applied_tensors: vec!["conv_stem.conv.weight".to_string()],
        };

        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let loaded_backbone =
            MobileNetV4Backbone::load_pretrained_package(&package_path, &manifest_path, &device)
                .expect("Failed to load synthetic backbone");

        let input = Tensor::<4>::ones([1, 3, 128, 128], &device);
        let original_output = backbone.clone().freeze().forward(input.clone());
        let loaded_output = loaded_backbone.freeze().forward(input);

        let orig_data: Vec<f32> = original_output.to_data().iter::<f32>().collect();
        let loaded_data: Vec<f32> = loaded_output.to_data().iter::<f32>().collect();

        for (&orig, &loaded) in orig_data.iter().zip(loaded_data.iter()) {
            assert_relative_eq!(orig, loaded, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_load_pretrained_package_tampered_sha256_rejected() {
        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("tampered.burnpack");
        let manifest_path = temp_dir.path().join("tampered.manifest.json");

        let backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);
        backbone
            .save_mpk(&package_path)
            .expect("Failed to save burnpack");

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: "synthetic_test".to_string(),
            source_filename: "test.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "tampered.burnpack".to_string(),
            package_sha256: "0".repeat(64),
            num_parameters: backbone.num_params_count(),
            applied_tensors: vec![],
        };

        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let result =
            MobileNetV4Backbone::load_pretrained_package(&package_path, &manifest_path, &device);
        assert!(result.is_err(), "Must reject tampered SHA-256 checksum");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("SHA-256") || err_msg.contains("checksum"),
            "Error must report SHA-256 mismatch, got: {}",
            err_msg
        );
    }

    #[test]
    fn test_prepare_from_safetensors_timm_roundtrip() {
        use burn::store::BurnToPyTorchAdapter;

        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let safetensors_path = temp_dir.path().join("model.safetensors");
        let output_package = temp_dir.path().join("mobilenetv4_conv_small.burnpack");
        let output_manifest = temp_dir.path().join("mobilenetv4_conv_small.manifest.json");

        let original_backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);

        // Export synthetic timm-formatted .safetensors using BurnToPyTorchAdapter + reverse remapper
        let burn_to_timm = KeyRemapper::from_patterns(vec![
            (r"^conv_stem\.conv\.weight$", "conv_stem.weight"),
            (r"^conv_stem\.norm\.", "bn1."),
            (
                r"^stage([01])_block([01])\.conv\.",
                "blocks.${1}.${2}.conv.",
            ),
            (r"^stage([01])_block([01])\.norm\.", "blocks.${1}.${2}.bn1."),
            (
                r"^stage([23])_block([0-5])\.(dw_start|pw_exp|dw_mid|pw_proj)_norm\.",
                "blocks.${1}.${2}.${3}.bn.",
            ),
            (
                r"^stage([23])_block([0-5])\.(dw_start|pw_exp|dw_mid|pw_proj)\.",
                "blocks.${1}.${2}.${3}.conv.",
            ),
            (r"^stage4_conv\.conv\.", "blocks.4.0.conv."),
            (r"^stage4_conv\.norm\.", "blocks.4.0.bn1."),
            (r"^conv_head\.conv\.weight$", "conv_head.weight"),
            (r"^conv_head\.norm\.", "norm_head."),
        ])
        .expect("Valid reverse remapper");

        let mut export_store = SafetensorsStore::from_file(&safetensors_path)
            .with_to_adapter(BurnToPyTorchAdapter)
            .remap(burn_to_timm)
            .overwrite(true);
        original_backbone
            .save_into(&mut export_store)
            .expect("Failed to save synthetic timm safetensors");

        let manifest = MobileNetV4Backbone::prepare_from_safetensors_with_source(
            &safetensors_path,
            &output_package,
            &output_manifest,
            "timm/mobilenetv4_conv_small.e2400_r224_in1k@synthetic",
            &device,
        )
        .expect("prepare_from_safetensors_with_source should succeed");

        assert_eq!(manifest.format_version, "1");
        assert_eq!(manifest.architecture, "mobilenetv4_conv_small");
        assert_eq!(manifest.applied_tensors.len(), EXPECTED_BACKBONE_TENSORS);
        assert_eq!(
            manifest.source_sha256,
            crate::dataset::compute_file_sha256(&safetensors_path).unwrap()
        );
        assert_eq!(
            manifest.package_sha256,
            crate::dataset::compute_file_sha256(&output_package).unwrap()
        );
        assert!(output_package.is_file());
        assert!(output_manifest.is_file());

        let reloaded = MobileNetV4Backbone::load_pretrained_package(
            &output_package,
            &output_manifest,
            &device,
        )
        .expect("Reloading generated burnpack should succeed");

        let input = Tensor::<4>::ones([1, 3, 128, 128], &device);
        let orig_out: Vec<f32> = original_backbone
            .freeze()
            .forward(input.clone())
            .to_data()
            .iter::<f32>()
            .collect();
        let reloaded_out: Vec<f32> = reloaded
            .freeze()
            .forward(input)
            .to_data()
            .iter::<f32>()
            .collect();

        assert_eq!(orig_out.len(), reloaded_out.len());
        for (&a, &b) in orig_out.iter().zip(reloaded_out.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_prepare_from_safetensors_failure_leaves_no_partial_files() {
        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let corrupt_safetensors = temp_dir.path().join("corrupt.safetensors");
        let output_package = temp_dir.path().join("out.burnpack");
        let output_manifest = temp_dir.path().join("out.manifest.json");

        std::fs::write(&corrupt_safetensors, b"not a valid safetensors file").unwrap();

        let result = MobileNetV4Backbone::prepare_from_safetensors_with_source(
            &corrupt_safetensors,
            &output_package,
            &output_manifest,
            "synthetic",
            &device,
        );

        assert!(result.is_err(), "Corrupt safetensors must fail");
        assert!(
            !output_package.exists(),
            "Failed conversion must not leave partial .burnpack file"
        );
        assert!(
            !output_manifest.exists(),
            "Failed conversion must not leave partial .manifest.json file"
        );
    }
}
