//! Shared model enums and serialization metadata schemas.

use serde::{Deserialize, Serialize};

/// Pooling mode for MobileNetV4Backbone output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PoolingMode {
    /// Frequency-preserving pooling: AdaptiveAvgPool2d([freq_bands, 1])
    /// Preserves frequency structure while pooling time dimension.
    FreqPreserve { freq_bands: usize },
    /// Global average pooling: AdaptiveAvgPool2d([1, 1])
    /// Collapses both frequency and time dimensions.
    GlobalAvg,
}

/// Backbone initialization mode for MobileNetV4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BackboneInitMode {
    /// Initialize from ImageNet-1K pretrained weights.
    ImagenetPretrained,
    /// Cross-platform warm-start transfer (Android -> iPhone).
    CrossPlatformWarmStart,
    /// Random initialization (Kaiming uniform).
    RandomInit,
}

/// Pretrained weight package manifest for integrity verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PretrainedManifest {
    pub format_version: String,
    pub architecture: String,
    pub source_repo: String,
    pub source_filename: String,
    pub source_sha256: String,
    pub package_filename: String,
    pub package_sha256: String,
    pub num_parameters: usize,
    pub applied_tensors: Vec<String>,
}

/// Model bundle metadata (schema_version = 2) for Phase 4 handoff.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBundleMetadata {
    pub schema_version: u32,
    pub architecture: String,
    pub input_channels: usize,
    pub input_height: usize,
    pub input_width: usize,
    pub num_classes: usize,
    pub pooling_mode: String,
    pub freq_bands: Option<usize>,
    pub head_proj_dim: usize,
    pub physics_features_dim: usize,
    pub num_parameters: usize,
    pub artifact_size_bytes: u64,
    pub channel_norm_mean: [f32; 3],
    pub channel_norm_std: [f32; 3],
    pub init_mode: String,
    pub pretrained_source: Option<String>,
    pub trained_platform: String,
    pub split_seed: u64,
    pub train_fruit_ids: Vec<u32>,
    pub val_fruit_ids: Vec<u32>,
    pub test_fruit_ids: Vec<u32>,
    pub excluded_fruit_ids: Vec<u32>,
}
