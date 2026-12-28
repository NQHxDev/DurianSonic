//! Acoustic fusion head and composed primary DurianMobileNetV4 model.

use super::backbone::MobileNetV4Backbone;
use super::checkpoint::{load_module_mpk, save_module_mpk};
use super::types::{ModelBundleMetadata, PoolingMode};
use crate::config::ModelConfig;
use anyhow::Context;
use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear,
        LinearConfig, Relu,
    },
    prelude::*,
    tensor::{activation::softmax, Device, Tensor},
};
use std::fs;
use std::path::Path;

/// Acoustic Fusion Head for DurianMobileNetV4.
///
/// Combines MobileNetV4 backbone features with 4D physics features.
///
/// # Architecture
/// - Spectrogram branch: 1x1 channel_proj 1280 -> head_proj_dim + BN + ReLU
/// - Physics branch: Linear(4 -> 32) + LayerNorm(32) + ReLU
/// - Late fusion: Concat -> Dropout -> Linear -> ReLU -> Dropout -> Linear
#[derive(Module, Debug)]
pub struct AcousticFusionHead {
    pub channel_proj: Conv2d,
    pub channel_proj_norm: BatchNorm,
    pub channel_proj_act: Relu,
    pub phys_linear: Linear,
    pub phys_norm: LayerNorm,
    pub phys_act: Relu,
    pub dropout1: Dropout,
    pub fc1: Linear,
    pub fc1_act: Relu,
    pub dropout2: Dropout,
    pub fc_out: Linear,
    pub head_proj_dim: usize,
    pub freq_bands: usize,
}

impl AcousticFusionHead {
    pub fn new(
        head_proj_dim: usize,
        freq_bands: usize,
        num_classes: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        // 1x1 channel projection
        let channel_proj = Conv2dConfig::new([1280, head_proj_dim], [1, 1])
            .with_bias(false)
            .init(device);
        let channel_proj_norm = BatchNormConfig::new(head_proj_dim).init(device);
        let channel_proj_act = Relu::new();

        // Physics branch
        let phys_linear = LinearConfig::new(4, 32).init(device);
        let phys_norm = LayerNormConfig::new(32).init(device);
        let phys_act = Relu::new();

        // Fusion head
        let fused_dim = head_proj_dim * freq_bands + 32;
        let dropout1 = DropoutConfig::new(dropout).init();
        let fc1 = LinearConfig::new(fused_dim, 128).init(device);
        let fc1_act = Relu::new();
        let dropout2 = DropoutConfig::new(dropout * 0.5).init();
        let fc_out = LinearConfig::new(128, num_classes).init(device);

        Self {
            channel_proj,
            channel_proj_norm,
            channel_proj_act,
            phys_linear,
            phys_norm,
            phys_act,
            dropout1,
            fc1,
            fc1_act,
            dropout2,
            fc_out,
            head_proj_dim,
            freq_bands,
        }
    }

    #[inline]
    pub fn forward(&self, backbone_feats: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        // Spectrogram branch: [B, 1280, F, 1] -> [B, head_proj_dim, F, 1]
        let mut spec_feats = self.channel_proj.forward(backbone_feats);
        spec_feats = self.channel_proj_norm.forward(spec_feats);
        spec_feats = self.channel_proj_act.forward(spec_feats);

        // Flatten: [B, head_proj_dim, F, 1] -> [B, head_proj_dim * F]
        let [batch_size, _, _, _] = spec_feats.dims();
        let spec_emb = spec_feats.reshape([batch_size, self.head_proj_dim * self.freq_bands]);

        // Physics branch: [B, 4] -> [B, 32]
        let mut phys_emb = self.phys_linear.forward(phys_feats);
        phys_emb = self.phys_norm.forward(phys_emb);
        phys_emb = self.phys_act.forward(phys_emb);

        // Late fusion
        let fused = Tensor::cat(vec![spec_emb, phys_emb], 1);

        // Classification head
        let mut x = self.dropout1.forward(fused);
        x = self.fc1.forward(x);
        x = self.fc1_act.forward(x);
        x = self.dropout2.forward(x);
        self.fc_out.forward(x)
    }
}

/// DurianMobileNetV4: MobileNetV4-Conv-Small backbone + Acoustic Fusion Head.
///
/// Full model for durian ripeness classification with 3-channel spectrograms
/// and 4D physics features.
///
/// # Parameters
/// ~2.5M-3.2M total parameters
#[derive(Module, Debug)]
pub struct DurianMobileNetV4 {
    pub backbone: MobileNetV4Backbone,
    pub head: AcousticFusionHead,
}

fn parse_pooling_mode(config: &ModelConfig) -> anyhow::Result<PoolingMode> {
    match config.pooling_mode.as_str() {
        "freq_preserve" => Ok(PoolingMode::FreqPreserve {
            freq_bands: config.freq_bands,
        }),
        "global_avg" => Ok(PoolingMode::GlobalAvg),
        other => anyhow::bail!(
            "Unsupported pooling_mode '{}'. Expected 'freq_preserve' or 'global_avg'.",
            other
        ),
    }
}

impl DurianMobileNetV4 {
    pub fn new(
        pooling_mode: PoolingMode,
        head_proj_dim: usize,
        num_classes: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        let freq_bands = match &pooling_mode {
            PoolingMode::FreqPreserve { freq_bands } => *freq_bands,
            PoolingMode::GlobalAvg => 1,
        };

        let backbone = MobileNetV4Backbone::new(pooling_mode, device);
        let head = AcousticFusionHead::new(head_proj_dim, freq_bands, num_classes, dropout, device);

        Self { backbone, head }
    }

    /// Construct a fresh (randomly initialized) model matching `ModelConfig` dimensions
    /// without loading pretrained backbone weights (used e.g. before warm-start checkpoint loading).
    pub fn from_config_random(config: &ModelConfig, device: &Device) -> Self {
        let pooling_mode = parse_pooling_mode(config).unwrap_or_else(|e| {
            panic!(
                "Invalid ModelConfig pooling_mode in from_config_random: {}",
                e
            )
        });

        Self::new(
            pooling_mode,
            config.head_proj_dim,
            config.num_classes,
            config.dropout,
            device,
        )
    }

    /// Construct a `DurianMobileNetV4` from `ModelConfig`, strictly loading verified
    /// ImageNet-pretrained backbone weights when `config.use_pretrained` is `true`.
    ///
    /// Never silently falls back to random initialization if pretrained weights are
    /// requested but missing, corrupt, or fail SHA-256 verification.
    pub fn try_from_config(config: &ModelConfig, device: &Device) -> anyhow::Result<Self> {
        let pooling_mode = parse_pooling_mode(config)?;

        if !config.use_pretrained {
            return Ok(Self::new(
                pooling_mode,
                config.head_proj_dim,
                config.num_classes,
                config.dropout,
                device,
            ));
        }

        let package_path = Path::new(&config.pretrained_path);
        let manifest_path = package_path.with_extension("manifest.json");
        let freq_bands = match &pooling_mode {
            PoolingMode::FreqPreserve { freq_bands } => *freq_bands,
            PoolingMode::GlobalAvg => 1,
        };

        let backbone = MobileNetV4Backbone::load_pretrained_package_with_pooling(
            package_path,
            &manifest_path,
            pooling_mode,
            device,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to load pretrained MobileNetV4 backbone from '{}': {}",
                package_path.display(),
                e
            )
        })?;

        let head = AcousticFusionHead::new(
            config.head_proj_dim,
            freq_bands,
            config.num_classes,
            config.dropout,
            device,
        );

        Ok(Self { backbone, head })
    }

    /// Construct a `DurianMobileNetV4` from `ModelConfig`, panicking if pretrained weight
    /// loading fails when `config.use_pretrained` is `true`.
    pub fn from_config(config: &ModelConfig, device: &Device) -> Self {
        Self::try_from_config(config, device)
            .unwrap_or_else(|e| panic!("Failed to initialize DurianMobileNetV4 from config: {}", e))
    }

    #[inline]
    pub fn forward(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        let backbone_feats = self.backbone.forward(mel_spec);
        self.head.forward(backbone_feats, phys_feats)
    }

    #[inline]
    pub fn forward_proba(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        let logits = self.forward(mel_spec, phys_feats);
        softmax(logits, 1)
    }

    pub fn num_params_count(&self) -> usize {
        self.num_params()
    }

    pub fn save_mpk<P: AsRef<Path>>(&self, output_path: P) -> anyhow::Result<std::path::PathBuf> {
        save_module_mpk(self, output_path.as_ref())
    }

    pub fn load_mpk<P: AsRef<Path>>(
        mut self,
        input_path: P,
        _device: &Device,
    ) -> anyhow::Result<Self> {
        load_module_mpk(&mut self, input_path.as_ref())?;
        Ok(self)
    }

    pub fn save_bundle<P: AsRef<Path>>(&self, stem: P) -> anyhow::Result<()> {
        let stem_path = stem.as_ref();
        let mpk_path = stem_path.with_extension("mpk");
        let meta_path = stem_path.with_extension("meta.json");

        // Save .mpk
        self.save_mpk(&mpk_path)?;

        // Create metadata
        let mpk_size = fs::metadata(&mpk_path)
            .with_context(|| "Failed to read .mpk file size")?
            .len();

        let metadata = ModelBundleMetadata {
            schema_version: 2,
            architecture: "mobilenetv4_conv_small".to_string(),
            input_channels: 3,
            input_height: 128,
            input_width: 128,
            num_classes: 3,
            pooling_mode: match &self.backbone.pooling_mode {
                PoolingMode::FreqPreserve { .. } => "freq_preserve".to_string(),
                PoolingMode::GlobalAvg => "global_avg".to_string(),
            },
            freq_bands: match &self.backbone.pooling_mode {
                PoolingMode::FreqPreserve { freq_bands } => Some(*freq_bands),
                PoolingMode::GlobalAvg => None,
            },
            head_proj_dim: self.head.head_proj_dim,
            physics_features_dim: 4,
            num_parameters: self.num_params_count(),
            artifact_size_bytes: mpk_size,
            channel_norm_mean: [0.0, 0.0, 0.0],
            channel_norm_std: [1.0, 1.0, 1.0],
            init_mode: "random_init".to_string(),
            pretrained_source: None,
            trained_platform: "unknown".to_string(),
            split_seed: 42,
            train_fruit_ids: vec![],
            val_fruit_ids: vec![],
            test_fruit_ids: vec![],
            excluded_fruit_ids: vec![],
        };

        // Save metadata
        let meta_json = serde_json::to_string_pretty(&metadata)
            .with_context(|| "Failed to serialize metadata")?;
        fs::write(&meta_path, meta_json)
            .with_context(|| format!("Failed to write metadata to {}", meta_path.display()))?;

        Ok(())
    }

    /// Freeze backbone for Stage 1 training (head-only fine-tuning).
    ///
    /// Disables gradient tracking on all backbone parameters and disables
    /// module-owned training flags so `BatchNorm` layers use frozen running
    /// statistics without drift.
    pub fn freeze_backbone(mut self) -> Self {
        self.backbone = self.backbone.freeze();
        self
    }

    /// Unfreeze backbone for Stage 2 training (full model fine-tuning with differential LR).
    ///
    /// Re-enables gradient tracking and module-owned training flags on all
    /// backbone parameters so the backbone participates in Stage 2 updates
    /// at `head_lr * backbone_lr_multiplier`.
    pub fn unfreeze_backbone(mut self) -> Self {
        self.backbone = self.backbone.unfreeze();
        self
    }

    /// Load backbone weights from a saved checkpoint for cross-platform transfer.
    ///
    /// This function loads only the backbone weights from a source platform checkpoint
    /// while keeping the head freshly initialized for the target platform.
    ///
    /// # Use Case: Android -> iPhone Transfer
    /// 1. Train on Android: `--platform android` -> saves `durian_android.mpk`
    /// 2. Transfer to iPhone: `--platform iphone --warm-start durian_android.mpk`
    ///    - Loads backbone weights from Android checkpoint
    ///    - Keeps head freshly initialized for iPhone-specific classification
    ///    - Recomputes ChannelNormStats on iPhone Train split
    ///
    /// # Arguments
    /// - `checkpoint_path`: Path to source `.mpk` checkpoint file
    /// - `device`: Target device for loaded weights
    ///
    /// # Returns
    /// - `Ok(Self)`: Model with transferred backbone weights and fresh head
    /// - `Err`: If checkpoint file is missing, corrupt, or incompatible
    ///
    /// # Examples
    /// ```no_run
    /// use durian_sonic::model::{DurianMobileNetV4, PoolingMode};
    /// use burn::tensor::Device;
    ///
    /// let device = Device::flex();
    /// let target_model = DurianMobileNetV4::new(
    ///     PoolingMode::FreqPreserve { freq_bands: 4 },
    ///     128,
    ///     3,
    ///     0.3,
    ///     &device,
    /// );
    ///
    /// let transferred = target_model
    ///     .load_backbone_from_checkpoint("artifacts/durian_android.mpk", &device)
    ///     .expect("Failed to load backbone");
    /// ```
    pub fn load_backbone_from_checkpoint<P: AsRef<Path>>(
        self,
        checkpoint_path: P,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let normalized_path = super::checkpoint::normalize_mpk_path(checkpoint_path.as_ref());

        if !normalized_path.exists() {
            anyhow::bail!(
                "Checkpoint file does not exist: {}",
                normalized_path.display()
            );
        }

        // Preserve freshly initialized head while loading full checkpoint into `self`
        // (avoids cloning the ~2.49M-parameter backbone unnecessarily).
        let fresh_head = self.head.clone();
        let full_checkpoint = self.load_mpk(&normalized_path, device).with_context(|| {
            format!(
                "Failed to load checkpoint from {}",
                normalized_path.display()
            )
        })?;

        Ok(Self {
            backbone: full_checkpoint.backbone,
            head: fresh_head,
        })
    }

    /// Count total model parameters (alias for `num_params_count`; includes frozen backbone
    /// parameters during Stage 1 fine-tuning).
    pub fn count_trainable_params(&self) -> usize {
        self.num_params_count()
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::PretrainedManifest;
    use super::*;
    use approx::assert_relative_eq;
    use tempfile::tempdir;

    #[test]
    fn test_durian_mobilenetv4_new_and_from_config() {
        let device = Device::flex();

        // Test new() constructor
        let model1 = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        // Test from_config() constructor (random init so CI does not depend on gitignored pretrained weights;
        // verified pretrained loading is covered by test_durian_mobilenetv4_try_from_config_loads_pretrained_weights)
        let config = ModelConfig {
            use_pretrained: false,
            ..ModelConfig::default()
        };
        let model2 = DurianMobileNetV4::from_config(&config, &device);

        // Both should construct successfully
        let input = Tensor::<4>::ones([1, 3, 128, 128], &device);
        let phys = Tensor::<2>::ones([1, 4], &device);

        let logits1 = model1.forward(input.clone(), phys.clone());
        let logits2 = model2.forward(input, phys);

        assert_eq!(logits1.dims(), [1, 3]);
        assert_eq!(logits2.dims(), [1, 3]);
    }

    #[test]
    fn test_durian_mobilenetv4_forward_proba_simplex() {
        let device = Device::flex();

        let model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        // Test with batch sizes B = 1, 4, 7
        for batch_size in [1, 4, 7] {
            let mel = Tensor::<4>::ones([batch_size, 3, 128, 128], &device);
            let phys = Tensor::<2>::ones([batch_size, 4], &device);

            let probs = model.forward_proba(mel, phys);
            assert_eq!(probs.dims(), [batch_size, 3]);

            let probs_data = probs.to_data();
            let probs_vec: Vec<f32> = probs_data.iter::<f32>().collect();

            // Verify each row is in [0.0, 1.0] and sums to 1.0
            for b in 0..batch_size {
                let row_start = b * 3;
                let row = &probs_vec[row_start..row_start + 3];

                for &p in row {
                    assert!(
                        (0.0..=1.0).contains(&p),
                        "Probability must be in [0.0, 1.0]"
                    );
                }

                let row_sum: f32 = row.iter().sum();
                assert_relative_eq!(row_sum, 1.0, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_durian_mobilenetv4_numerical_stability() {
        let device = Device::flex();

        let model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        // Test with all-zero input (silent)
        let mel_zeros = Tensor::<4>::zeros([1, 3, 128, 128], &device);
        let phys_zeros = Tensor::<2>::zeros([1, 4], &device);

        let logits = model.forward(mel_zeros, phys_zeros);
        let data = logits.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "Must handle zero inputs without NaN/Inf");
        }

        // Test with extreme-amplitude input
        let mel_extreme = Tensor::<4>::ones([1, 3, 128, 128], &device) * 100.0;
        let phys_extreme = Tensor::<2>::ones([1, 4], &device) * 100.0;

        let logits = model.forward(mel_extreme, phys_extreme);
        let data = logits.to_data();
        for val in data.iter::<f32>() {
            assert!(
                val.is_finite(),
                "Must handle extreme inputs without NaN/Inf"
            );
        }
    }

    #[test]
    fn test_durian_mobilenetv4_deterministic_inference() {
        let device = Device::flex();

        let model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.0, // No dropout for deterministic test
            &device,
        );

        let mel = Tensor::<4>::ones([2, 3, 128, 128], &device);
        let phys = Tensor::<2>::ones([2, 4], &device);

        // Run inference twice
        let logits1 = model.forward(mel.clone(), phys.clone());
        let logits2 = model.forward(mel, phys);

        let data1: Vec<f32> = logits1.to_data().iter::<f32>().collect();
        let data2: Vec<f32> = logits2.to_data().iter::<f32>().collect();

        // Should be deterministic (< 1e-6 difference)
        for (i, (&v1, &v2)) in data1.iter().zip(data2.iter()).enumerate() {
            assert_relative_eq!(v1, v2, epsilon = 1e-6);
            if (v1 - v2).abs() > 1e-6 {
                panic!("Logit {} must be deterministic: {} vs {}", i, v1, v2);
            }
        }
    }

    #[test]
    fn test_durian_mobilenetv4_param_count() {
        let device = Device::flex();

        let model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        let param_count = model.num_params_count();

        // MobileNetV4 model should have ~2.5M-3.2M parameters
        assert!(
            (2_500_000..=3_200_000).contains(&param_count),
            "Model param count {} should be in 2.5M-3.2M range",
            param_count
        );
    }

    #[test]
    fn test_durian_mobilenetv4_save_load_bundle() {
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex();
        let model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        );

        let mel = Tensor::<4>::ones([2, 3, 128, 128], &device);
        let phys = Tensor::<2>::ones([2, 4], &device);

        // Get original logits
        let original_logits = model.forward(mel.clone(), phys.clone());
        let original_data: Vec<f32> = original_logits.to_data().iter::<f32>().collect();

        // Save bundle
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let bundle_stem = temp_dir.path().join("test_model");

        model
            .save_bundle(&bundle_stem)
            .expect("Failed to save bundle");

        // Verify .mpk and .meta.json exist
        let mpk_path = bundle_stem.with_extension("mpk");
        let meta_path = temp_dir.path().join("test_model.meta.json");

        assert!(mpk_path.exists(), ".mpk file should exist");
        assert!(meta_path.exists(), ".meta.json file should exist");

        // Verify .mpk size <= 20 MB
        let mpk_size = fs::metadata(&mpk_path).unwrap().len();
        assert!(
            mpk_size <= 20_000_000,
            "Model size {} bytes must be <= 20,000,000 bytes",
            mpk_size
        );

        // Verify .meta.json has schema_version = 2
        let meta_content = fs::read_to_string(&meta_path).unwrap();
        assert!(
            meta_content.contains("\"schema_version\": 2"),
            "Metadata must have schema_version = 2"
        );

        // Load model and verify logit parity
        let loaded_model = DurianMobileNetV4::new(
            PoolingMode::FreqPreserve { freq_bands: 4 },
            128,
            3,
            0.3,
            &device,
        )
        .load_mpk(&mpk_path, &device)
        .expect("Failed to load model");

        let loaded_logits = loaded_model.forward(mel, phys);
        let loaded_data: Vec<f32> = loaded_logits.to_data().iter::<f32>().collect();

        // Verify logit parity < 1e-6
        for (i, (&orig, &loaded)) in original_data.iter().zip(loaded_data.iter()).enumerate() {
            assert_relative_eq!(orig, loaded, epsilon = 1e-6);
            if (orig - loaded).abs() > 1e-6 {
                panic!("Logit {} mismatch after reload: {} vs {}", i, orig, loaded);
            }
        }
    }

    #[test]
    fn test_load_backbone_from_checkpoint_success() {
        let device = Device::flex();

        // Create source model with known backbone weights
        let source_config = ModelConfig {
            hidden_layers: vec![],
            activation: "relu".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            input_channels: 3,
            input_height: 128,
            input_width: 128,
            pooling_mode: "freq_preserve".to_string(),
            freq_bands: 4,
            head_proj_dim: 128,
            physics_features_dim: 4,
            num_classes: 3,
            dropout: 0.3,
            use_pretrained: false,
            pretrained_path: "".to_string(),
            max_model_size_bytes: 20_000_000,
        };

        let source_model = DurianMobileNetV4::from_config(&source_config, &device);

        // Save source checkpoint
        let temp_dir = tempfile::tempdir().unwrap();
        let checkpoint_path = temp_dir.path().join("source.mpk");
        source_model.save_mpk(&checkpoint_path).unwrap();

        // Create target model with fresh head
        let target_model = DurianMobileNetV4::from_config(&source_config, &device);

        // Load only backbone from checkpoint
        let loaded_model = target_model
            .load_backbone_from_checkpoint(&checkpoint_path, &device)
            .expect("Should load backbone successfully");

        // Verify backbone weights match source
        let source_input = Tensor::<4>::random(
            [1, 3, 128, 128],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let phys_input = Tensor::<2>::random(
            [1, 4],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );

        let source_backbone_out = source_model.backbone.forward(source_input.clone());
        let loaded_backbone_out = loaded_model.backbone.forward(source_input.clone());

        // Backbone outputs should be identical
        let diff: f32 = (source_backbone_out.clone() - loaded_backbone_out.clone())
            .abs()
            .mean()
            .into_scalar();
        assert!(
            diff < 1e-6,
            "Backbone weights should match source (diff={:.2e})",
            diff
        );

        // Head outputs should differ (fresh initialization)
        let source_out = source_model.forward(source_input.clone(), phys_input.clone());
        let loaded_out = loaded_model.forward(source_input.clone(), phys_input.clone());

        let head_diff: f32 = (source_out.clone() - loaded_out.clone())
            .abs()
            .mean()
            .into_scalar();
        assert!(
            head_diff > 1e-3,
            "Head weights should differ from source (fresh init)"
        );
    }

    #[test]
    fn test_load_backbone_from_checkpoint_missing_file() {
        let device = Device::flex();
        let config = ModelConfig {
            hidden_layers: vec![],
            activation: "relu".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            input_channels: 3,
            input_height: 128,
            input_width: 128,
            pooling_mode: "freq_preserve".to_string(),
            freq_bands: 4,
            head_proj_dim: 128,
            physics_features_dim: 4,
            num_classes: 3,
            dropout: 0.3,
            use_pretrained: false,
            pretrained_path: "".to_string(),
            max_model_size_bytes: 20_000_000,
        };

        let model = DurianMobileNetV4::from_config(&config, &device);

        let nonexistent_path = "/tmp/nonexistent_checkpoint_xyz_123.mpk";
        let result = model.load_backbone_from_checkpoint(nonexistent_path, &device);

        assert!(
            result.is_err(),
            "Should return Err when checkpoint file is missing"
        );
        let err_msg = format!("{:?}", result.unwrap_err());
        assert!(
            err_msg.contains("not found") || err_msg.contains("does not exist"),
            "Error should mention missing file"
        );
    }

    #[test]
    fn test_load_backbone_from_checkpoint_corrupt_file() {
        let device = Device::flex();
        let config = ModelConfig {
            hidden_layers: vec![],
            activation: "relu".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            input_channels: 3,
            input_height: 128,
            input_width: 128,
            pooling_mode: "freq_preserve".to_string(),
            freq_bands: 4,
            head_proj_dim: 128,
            physics_features_dim: 4,
            num_classes: 3,
            dropout: 0.3,
            use_pretrained: false,
            pretrained_path: "".to_string(),
            max_model_size_bytes: 20_000_000,
        };

        let model = DurianMobileNetV4::from_config(&config, &device);

        // Create corrupt checkpoint file
        let temp_dir = tempfile::tempdir().unwrap();
        let corrupt_path = temp_dir.path().join("corrupt.mpk");
        std::fs::write(&corrupt_path, b"not a valid burnpack file").unwrap();

        let result = model.load_backbone_from_checkpoint(&corrupt_path, &device);

        assert!(
            result.is_err(),
            "Should return Err when checkpoint file is corrupt"
        );
    }

    #[test]
    fn test_durian_mobilenetv4_try_from_config_loads_pretrained_weights() {
        let device = Device::flex().autodiff();
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let package_path = temp_dir.path().join("pretrained_backbone.burnpack");
        let manifest_path = temp_dir.path().join("pretrained_backbone.manifest.json");

        let source_backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);
        source_backbone
            .save_mpk(&package_path)
            .expect("Failed to save synthetic burnpack");

        let package_sha256 =
            crate::dataset::compute_file_sha256(&package_path).expect("Failed to compute SHA-256");

        let manifest = PretrainedManifest {
            format_version: "1".to_string(),
            architecture: "mobilenetv4_conv_small".to_string(),
            source_repo: "synthetic_test".to_string(),
            source_filename: "model.safetensors".to_string(),
            source_sha256: "a".repeat(64),
            package_filename: "pretrained_backbone.burnpack".to_string(),
            package_sha256,
            num_parameters: source_backbone.num_params_count(),
            applied_tensors: vec!["conv_stem.conv.weight".to_string()],
        };
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let config = ModelConfig {
            use_pretrained: true,
            pretrained_path: package_path.to_string_lossy().to_string(),
            ..Default::default()
        };

        let loaded_model = DurianMobileNetV4::try_from_config(&config, &device)
            .expect("try_from_config must load verified pretrained backbone");

        let input = Tensor::<4>::ones([1, 3, 128, 128], &device);
        let expected: Vec<f32> = source_backbone
            .freeze()
            .forward(input.clone())
            .to_data()
            .iter::<f32>()
            .collect();
        let actual: Vec<f32> = loaded_model
            .backbone
            .freeze()
            .forward(input)
            .to_data()
            .iter::<f32>()
            .collect();

        assert_eq!(expected.len(), actual.len());
        for (&e, &a) in expected.iter().zip(actual.iter()) {
            assert_relative_eq!(e, a, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_durian_mobilenetv4_try_from_config_rejects_missing_pretrained() {
        let device = Device::flex();
        let temp_dir = tempdir().expect("Failed to create temp dir");

        let config = ModelConfig {
            use_pretrained: true,
            pretrained_path: temp_dir
                .path()
                .join("missing.burnpack")
                .to_string_lossy()
                .to_string(),
            ..Default::default()
        };

        let result = DurianMobileNetV4::try_from_config(&config, &device);
        assert!(
            result.is_err(),
            "try_from_config must fail instead of silently falling back to random init"
        );
    }

    #[test]
    fn test_durian_mobilenetv4_try_from_config_rejects_invalid_pooling_mode() {
        let device = Device::flex();
        let config = ModelConfig {
            use_pretrained: false,
            pooling_mode: "freq-preserve".to_string(),
            ..Default::default()
        };

        let err = DurianMobileNetV4::try_from_config(&config, &device)
            .expect_err("Unrecognized pooling_mode must return error instead of falling back");
        assert!(err.to_string().contains("Unsupported pooling_mode"));
    }

    #[test]
    fn test_load_backbone_from_checkpoint_accepts_stem_without_extension() {
        let device = Device::flex();
        let dir = tempdir().unwrap();
        let stem = dir.path().join("source_model");

        let source = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        source.save_mpk(&stem).unwrap();

        let target = DurianMobileNetV4::new(PoolingMode::GlobalAvg, 32, 3, 0.0, &device);
        let transferred = target
            .load_backbone_from_checkpoint(&stem, &device)
            .expect("Stem without .mpk extension must normalize and load");
        assert_eq!(transferred.num_params_count(), source.num_params_count());
    }
}
