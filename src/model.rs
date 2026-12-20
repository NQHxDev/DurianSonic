//! Neural network architecture module for DurianSonic Phase 3.
//!
//! This module implements the hybrid 2D Log-Mel Spectrogram CNN combined with
//! a 4-dimensional acoustic physics embedding branch, producing a compact
//! (~408K parameters, < 2.0 MB FP32) model suitable for mobile deployment.
//!
//! # MobileNetV4-Conv-Small Architecture
//!
//! MobileNetV4-Conv-Small backbone (Qin et al., 2024, arXiv:2404.10518) with
//! acoustic fusion head for durian ripeness classification (~2.5M-3.2M parameters).

use crate::config::ModelConfig;
use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear,
        LinearConfig, PaddingConfig2d, Relu,
    },
    prelude::*,
    store::{BurnpackStore, KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore},
    tensor::{activation::softmax, Device, Tensor},
};
use serde::{Deserialize, Serialize};
use std::path::Path;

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

/// Convolutional block: Conv2d -> BatchNorm -> ReLU.
///
/// # Arguments
/// - `in_ch`: Input channels
/// - `out_ch`: Output channels
/// - `kernel_size`: Convolution kernel size
/// - `stride`: Convolution stride
/// - `padding`: Padding size
#[derive(Module, Debug)]
pub struct ConvBnAct {
    pub conv: Conv2d,
    pub norm: BatchNorm,
    pub activation: Relu,
}

impl ConvBnAct {
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        device: &Device,
    ) -> Self {
        let conv = Conv2dConfig::new([in_ch, out_ch], [kernel_size, kernel_size])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(
                padding, padding, padding, padding,
            ))
            .with_bias(false)
            .init(device);
        let norm = BatchNormConfig::new(out_ch).init(device);
        let activation = Relu::new();

        Self {
            conv,
            norm,
            activation,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.conv.forward(x);
        let x = self.norm.forward(x);
        self.activation.forward(x)
    }
}

/// Fused Inverted Bottleneck (FusedIB) block from MobileNetV4.
///
/// Structure: standard 3x3 Conv (stride, groups=1) -> BN -> ReLU -> 1x1 PW -> BN
/// Residual skip when stride=1 and in_ch == out_ch.
#[derive(Module, Debug)]
pub struct FusedInvertedBottleneck {
    pub dw_conv: Conv2d,
    pub dw_norm: BatchNorm,
    pub dw_act: Relu,
    pub pw_conv: Conv2d,
    pub pw_norm: BatchNorm,
    pub use_residual: bool,
}

impl FusedInvertedBottleneck {
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        expand_ratio: usize,
        stride: usize,
        device: &Device,
    ) -> Self {
        let expanded_ch = in_ch * expand_ratio;

        // Fused 3x3 expansion convolution (standard groups=1 per MobileNetV4 FusedIB)
        let dw_conv = Conv2dConfig::new([in_ch, expanded_ch], [3, 3])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_bias(false)
            .init(device);
        let dw_norm = BatchNormConfig::new(expanded_ch).init(device);
        let dw_act = Relu::new();

        // 1x1 pointwise projection (linear)
        let pw_conv = Conv2dConfig::new([expanded_ch, out_ch], [1, 1])
            .with_bias(false)
            .init(device);
        let pw_norm = BatchNormConfig::new(out_ch).init(device);

        let use_residual = stride == 1 && in_ch == out_ch;

        Self {
            dw_conv,
            dw_norm,
            dw_act,
            pw_conv,
            pw_norm,
            use_residual,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let identity = x.clone();

        // Fused 3x3 expansion
        let mut out = self.dw_conv.forward(x);
        out = self.dw_norm.forward(out);
        out = self.dw_act.forward(out);

        // Pointwise (linear, no activation)
        out = self.pw_conv.forward(out);
        out = self.pw_norm.forward(out);

        if self.use_residual {
            out = out + identity;
        }

        out
    }
}

/// Universal Inverted Bottleneck (UIB) block from MobileNetV4.
///
/// Used in Stage 2 and Stage 3 of MNv4-Conv-S.
///
/// Structure (ExtraDW / IB / ConvNeXt variants):
/// - Optional k_start x k_start DW start (linear)
/// - 1x1 PW expand -> BN -> ReLU
/// - Optional k_mid x k_mid DW mid (with stride) -> BN -> ReLU
/// - 1x1 PW project -> BN (linear)
/// - Residual skip when stride=1 and in_ch == out_ch
#[derive(Module, Debug)]
pub struct UniversalInvertedBottleneck {
    pub dw_start: Option<Conv2d>,
    pub dw_start_norm: Option<BatchNorm>,
    pub pw_exp: Conv2d,
    pub pw_exp_norm: BatchNorm,
    pub pw_exp_act: Relu,
    pub dw_mid: Option<Conv2d>,
    pub dw_mid_norm: Option<BatchNorm>,
    pub dw_mid_act: Relu,
    pub pw_proj: Conv2d,
    pub pw_proj_norm: BatchNorm,
    pub use_residual: bool,
}

impl UniversalInvertedBottleneck {
    /// Construct a UIB block with explicit depthwise kernel sizes (`0` disables that DW layer).
    pub fn with_kernels(
        in_ch: usize,
        out_ch: usize,
        expand_ratio: usize,
        stride: usize,
        start_dw_kernel: usize,
        mid_dw_kernel: usize,
        device: &Device,
    ) -> Self {
        let expanded_ch = in_ch * expand_ratio;

        // Optional DW start (linear, no activation)
        let (dw_start, dw_start_norm) = if start_dw_kernel > 0 {
            let pad = start_dw_kernel / 2;
            let conv = Conv2dConfig::new([in_ch, in_ch], [start_dw_kernel, start_dw_kernel])
                .with_stride([1, 1])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_groups(in_ch)
                .with_bias(false)
                .init(device);
            let norm = BatchNormConfig::new(in_ch).init(device);
            (Some(conv), Some(norm))
        } else {
            (None, None)
        };

        // 1x1 PW expand with ReLU
        let pw_exp = Conv2dConfig::new([in_ch, expanded_ch], [1, 1])
            .with_bias(false)
            .init(device);
        let pw_exp_norm = BatchNormConfig::new(expanded_ch).init(device);
        let pw_exp_act = Relu::new();

        // Optional DW mid with stride and ReLU
        let (dw_mid, dw_mid_norm) = if mid_dw_kernel > 0 {
            let pad = mid_dw_kernel / 2;
            let conv =
                Conv2dConfig::new([expanded_ch, expanded_ch], [mid_dw_kernel, mid_dw_kernel])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                    .with_groups(expanded_ch)
                    .with_bias(false)
                    .init(device);
            let norm = BatchNormConfig::new(expanded_ch).init(device);
            (Some(conv), Some(norm))
        } else {
            (None, None)
        };
        let dw_mid_act = Relu::new();

        // 1x1 PW project (linear, no activation)
        let pw_proj = Conv2dConfig::new([expanded_ch, out_ch], [1, 1])
            .with_bias(false)
            .init(device);
        let pw_proj_norm = BatchNormConfig::new(out_ch).init(device);

        let use_residual = stride == 1 && in_ch == out_ch;

        Self {
            dw_start,
            dw_start_norm,
            pw_exp,
            pw_exp_norm,
            pw_exp_act,
            dw_mid,
            dw_mid_norm,
            dw_mid_act,
            pw_proj,
            pw_proj_norm,
            use_residual,
        }
    }

    /// Construct a UIB block using 3x3 depthwise kernels when enabled.
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        expand_ratio: usize,
        stride: usize,
        use_extra_dw: bool,
        use_mid_dw: bool,
        device: &Device,
    ) -> Self {
        Self::with_kernels(
            in_ch,
            out_ch,
            expand_ratio,
            stride,
            if use_extra_dw { 3 } else { 0 },
            if use_mid_dw { 3 } else { 0 },
            device,
        )
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let identity = x.clone();
        let mut out = x;

        // Optional DW start (linear)
        if let (Some(conv), Some(norm)) = (&self.dw_start, &self.dw_start_norm) {
            out = conv.forward(out);
            out = norm.forward(out);
        }

        // PW expand + ReLU
        out = self.pw_exp.forward(out);
        out = self.pw_exp_norm.forward(out);
        out = self.pw_exp_act.forward(out);

        // Optional DW mid + ReLU
        if let (Some(conv), Some(norm)) = (&self.dw_mid, &self.dw_mid_norm) {
            out = conv.forward(out);
            out = norm.forward(out);
            out = self.dw_mid_act.forward(out);
        }

        // PW project (linear)
        out = self.pw_proj.forward(out);
        out = self.pw_proj_norm.forward(out);

        if self.use_residual {
            out = out + identity;
        }

        out
    }
}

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

/// Build a temporary sibling file path for atomic file replacement.
fn atomic_temp_path(target: &Path, label: &str) -> std::path::PathBuf {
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
        _ => std::path::PathBuf::from(tmp_name),
    }
}

/// MobileNetV4-Conv-Small backbone (Qin et al., 2024, arXiv:2404.10518).
///
/// Exact match to `timm/mobilenetv4_conv_small.e2400_r224_in1k` (Table 10) excluding
/// the 1000-class ImageNet linear classifier.
///
/// # Architecture (MNv4-Conv-S, Table 10)
///
/// - conv_stem: 3->32 s=2 (3x3 ConvBnAct)
/// - stage0: 3x3 s=2 (32->32) + 1x1 s=1 (32->32) ConvBnAct pair
/// - stage1: 3x3 s=2 (32->96) + 1x1 s=1 (96->64) ConvBnAct pair
/// - stage2: 6 UIB blocks (64->96, s=2 on block0, ExtraDW / 4x IB / ConvNeXt)
/// - stage3: 6 UIB blocks (96->128, s=2 on block0, 2x ExtraDW / 4x IB)
/// - stage4: 1x1 ConvBnAct (128->960)
/// - pooling: AdaptiveAvgPool2d([freq_bands, 1]) or [1, 1]
/// - conv_head: 1x1 ConvBnAct (960->1280)
///
/// # Parameters
/// 2,493,024 trainable parameters (230 tensors including BatchNorm running statistics)
#[derive(Module, Debug)]
pub struct MobileNetV4Backbone {
    pub conv_stem: ConvBnAct,
    // Stage 0: FusedIB pair (timm blocks.0.0 + blocks.0.1)
    pub stage0_block0: ConvBnAct,
    pub stage0_block1: ConvBnAct,
    // Stage 1: FusedIB pair (timm blocks.1.0 + blocks.1.1)
    pub stage1_block0: ConvBnAct,
    pub stage1_block1: ConvBnAct,
    // Stage 2: UIB blocks (6 blocks, timm blocks.2.0..5)
    pub stage2_block0: UniversalInvertedBottleneck,
    pub stage2_block1: UniversalInvertedBottleneck,
    pub stage2_block2: UniversalInvertedBottleneck,
    pub stage2_block3: UniversalInvertedBottleneck,
    pub stage2_block4: UniversalInvertedBottleneck,
    pub stage2_block5: UniversalInvertedBottleneck,
    // Stage 3: UIB blocks (6 blocks, timm blocks.3.0..5)
    pub stage3_block0: UniversalInvertedBottleneck,
    pub stage3_block1: UniversalInvertedBottleneck,
    pub stage3_block2: UniversalInvertedBottleneck,
    pub stage3_block3: UniversalInvertedBottleneck,
    pub stage3_block4: UniversalInvertedBottleneck,
    pub stage3_block5: UniversalInvertedBottleneck,
    // Stage 4: 1x1 conv (timm blocks.4.0)
    pub stage4_conv: ConvBnAct,
    pub pooling: AdaptiveAvgPool2d,
    pub conv_head: ConvBnAct,
    #[module(skip)]
    pub pooling_mode: PoolingMode,
}

impl MobileNetV4Backbone {
    /// Create MobileNetV4-Conv-Small backbone matching `timm/mobilenetv4_conv_small.e2400_r224_in1k`.
    ///
    /// Reference: Qin et al., 2024, "MobileNetV4: Universal Models for the Mobile Ecosystem",
    /// arXiv:2404.10518, Table 10.
    pub fn new(pooling_mode: PoolingMode, device: &Device) -> Self {
        // Stem: 3->32, k=3, s=2
        let conv_stem = ConvBnAct::new(3, 32, 3, 2, 1, device);

        // Stage 0: 32->32 k=3 s=2 followed by 32->32 k=1 s=1
        let stage0_block0 = ConvBnAct::new(32, 32, 3, 2, 1, device);
        let stage0_block1 = ConvBnAct::new(32, 32, 1, 1, 0, device);

        // Stage 1: 32->96 k=3 s=2 followed by 96->64 k=1 s=1
        let stage1_block0 = ConvBnAct::new(32, 96, 3, 2, 1, device);
        let stage1_block1 = ConvBnAct::new(96, 64, 1, 1, 0, device);

        // Stage 2: 6 UIB blocks (64 -> 96, stride=2 at block0)
        let stage2_block0 = UniversalInvertedBottleneck::with_kernels(64, 96, 3, 2, 5, 5, device);
        let stage2_block1 = UniversalInvertedBottleneck::with_kernels(96, 96, 2, 1, 0, 3, device);
        let stage2_block2 = UniversalInvertedBottleneck::with_kernels(96, 96, 2, 1, 0, 3, device);
        let stage2_block3 = UniversalInvertedBottleneck::with_kernels(96, 96, 2, 1, 0, 3, device);
        let stage2_block4 = UniversalInvertedBottleneck::with_kernels(96, 96, 2, 1, 0, 3, device);
        let stage2_block5 = UniversalInvertedBottleneck::with_kernels(96, 96, 4, 1, 3, 0, device);

        // Stage 3: 6 UIB blocks (96 -> 128, stride=2 at block0)
        let stage3_block0 = UniversalInvertedBottleneck::with_kernels(96, 128, 6, 2, 3, 3, device);
        let stage3_block1 = UniversalInvertedBottleneck::with_kernels(128, 128, 4, 1, 5, 5, device);
        let stage3_block2 = UniversalInvertedBottleneck::with_kernels(128, 128, 4, 1, 0, 5, device);
        let stage3_block3 = UniversalInvertedBottleneck::with_kernels(128, 128, 3, 1, 0, 5, device);
        let stage3_block4 = UniversalInvertedBottleneck::with_kernels(128, 128, 4, 1, 0, 3, device);
        let stage3_block5 = UniversalInvertedBottleneck::with_kernels(128, 128, 4, 1, 0, 3, device);

        // Stage 4: 1x1 128->960
        let stage4_conv = ConvBnAct::new(128, 960, 1, 1, 0, device);

        // Configurable spatial pooling
        let pooling = match &pooling_mode {
            PoolingMode::FreqPreserve { freq_bands } => {
                AdaptiveAvgPool2dConfig::new([*freq_bands, 1]).init()
            }
            PoolingMode::GlobalAvg => AdaptiveAvgPool2dConfig::new([1, 1]).init(),
        };

        // Pretrained tail projection: 1x1 960->1280 + BN + ReLU
        let conv_head = ConvBnAct::new(960, 1280, 1, 1, 0, device);

        Self {
            conv_stem,
            stage0_block0,
            stage0_block1,
            stage1_block0,
            stage1_block1,
            stage2_block0,
            stage2_block1,
            stage2_block2,
            stage2_block3,
            stage2_block4,
            stage2_block5,
            stage3_block0,
            stage3_block1,
            stage3_block2,
            stage3_block3,
            stage3_block4,
            stage3_block5,
            stage4_conv,
            pooling,
            conv_head,
            pooling_mode,
        }
    }

    /// Forward pass: [B, 3, H, W] -> [B, 1280, freq_bands, 1] or [B, 1280, 1, 1]
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut x = self.conv_stem.forward(x);

        // Stage 0
        x = self.stage0_block0.forward(x);
        x = self.stage0_block1.forward(x);

        // Stage 1
        x = self.stage1_block0.forward(x);
        x = self.stage1_block1.forward(x);

        // Stage 2
        x = self.stage2_block0.forward(x);
        x = self.stage2_block1.forward(x);
        x = self.stage2_block2.forward(x);
        x = self.stage2_block3.forward(x);
        x = self.stage2_block4.forward(x);
        x = self.stage2_block5.forward(x);

        // Stage 3
        x = self.stage3_block0.forward(x);
        x = self.stage3_block1.forward(x);
        x = self.stage3_block2.forward(x);
        x = self.stage3_block3.forward(x);
        x = self.stage3_block4.forward(x);
        x = self.stage3_block5.forward(x);

        // Stage 4
        x = self.stage4_conv.forward(x);

        // Pooling
        x = self.pooling.forward(x);

        // Head projection
        self.conv_head.forward(x)
    }

    /// Count exact parameters in backbone via Burn's `Module::num_params`.
    pub fn num_params_count(&self) -> usize {
        self.num_params()
    }

    /// Save backbone weights to `.burnpack` file using Burn's `BurnpackStore`.
    ///
    /// Uses atomic temporary-file write followed by rename so a failed write never
    /// leaves a truncated file at `path`.
    pub fn save_mpk<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), std::io::Error> {
        use std::fs;

        let path = path.as_ref();

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let tmp_path = atomic_temp_path(path, "burnpack");
        let mut store = BurnpackStore::from_file(&tmp_path)
            .auto_extension(false)
            .overwrite(true);

        if let Err(e) = self.save_into(&mut store) {
            let _ = fs::remove_file(&tmp_path);
            return Err(std::io::Error::other(format!("{:?}", e)));
        }

        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        Ok(())
    }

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
        use std::fs;

        let package_path = package_path.as_ref();
        let manifest_path = manifest_path.as_ref();

        if !package_path.exists() {
            return Err(format!("Package file not found: {}", package_path.display()).into());
        }

        if !manifest_path.exists() {
            return Err(format!("Manifest file not found: {}", manifest_path.display()).into());
        }

        let manifest_json = fs::read_to_string(manifest_path)?;
        let manifest: PretrainedManifest = serde_json::from_str(&manifest_json)?;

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
        use anyhow::Context;
        use std::fs;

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
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).with_context(|| {
                        format!("Failed to create output directory: {}", parent.display())
                    })?;
                }
            }
        }

        let tmp_package = atomic_temp_path(output_package, "burnpack");
        let tmp_manifest = atomic_temp_path(output_manifest, "manifest");

        // Write .burnpack to temp file first so failures never leave partial outputs.
        let mut out_store = BurnpackStore::from_file(&tmp_package)
            .auto_extension(false)
            .overwrite(true);
        if let Err(e) = backbone.save_into(&mut out_store) {
            let _ = fs::remove_file(&tmp_package);
            anyhow::bail!("Failed to serialize .burnpack: {:?}", e);
        }

        let package_sha256 = match crate::dataset::compute_file_sha256(&tmp_package) {
            Ok(hash) => hash,
            Err(e) => {
                let _ = fs::remove_file(&tmp_package);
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
                let _ = fs::remove_file(&tmp_package);
                return Err(anyhow::Error::from(e).context("Failed to serialize manifest JSON"));
            }
        };

        if let Err(e) = fs::write(&tmp_manifest, manifest_json) {
            let _ = fs::remove_file(&tmp_package);
            let _ = fs::remove_file(&tmp_manifest);
            return Err(anyhow::Error::from(e).context("Failed to write temporary manifest"));
        }

        if let Err(e) = fs::rename(&tmp_package, output_package) {
            let _ = fs::remove_file(&tmp_package);
            let _ = fs::remove_file(&tmp_manifest);
            return Err(anyhow::Error::from(e).context(format!(
                "Failed to move .burnpack into place at {}",
                output_package.display()
            )));
        }

        if let Err(e) = fs::rename(&tmp_manifest, output_manifest) {
            let _ = fs::remove_file(&tmp_manifest);
            return Err(anyhow::Error::from(e).context(format!(
                "Failed to move .manifest.json into place at {}",
                output_manifest.display()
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
        let pooling_mode = if config.pooling_mode == "freq_preserve" {
            PoolingMode::FreqPreserve {
                freq_bands: config.freq_bands,
            }
        } else {
            PoolingMode::GlobalAvg
        };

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
        let pooling_mode = if config.pooling_mode == "freq_preserve" {
            PoolingMode::FreqPreserve {
                freq_bands: config.freq_bands,
            }
        } else {
            PoolingMode::GlobalAvg
        };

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

    pub fn forward(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        let backbone_feats = self.backbone.forward(mel_spec);
        self.head.forward(backbone_feats, phys_feats)
    }

    pub fn forward_proba(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        let logits = self.forward(mel_spec, phys_feats);
        softmax(logits, 1)
    }

    pub fn num_params_count(&self) -> usize {
        self.num_params()
    }

    pub fn save_mpk<P: AsRef<Path>>(&self, output_path: P) -> anyhow::Result<std::path::PathBuf> {
        use anyhow::Context;
        use std::fs;

        let path = output_path.as_ref();
        let normalized_path = if path.extension().and_then(|s| s.to_str()) == Some("mpk") {
            path.to_path_buf()
        } else {
            path.with_extension("mpk")
        };

        if let Some(parent) = normalized_path.parent() {
            fs::create_dir_all(parent)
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
        self.save_into(&mut store)
            .map_err(|e| anyhow::anyhow!("Failed to save model: {:?}", e))?;

        Ok(normalized_path)
    }

    pub fn load_mpk<P: AsRef<Path>>(
        mut self,
        input_path: P,
        _device: &Device,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;

        let path = input_path.as_ref();
        let normalized_path = if path.extension().and_then(|s| s.to_str()) == Some("mpk") {
            path.to_path_buf()
        } else {
            path.with_extension("mpk")
        };

        if !normalized_path.exists() {
            anyhow::bail!("Model file not found: {}", normalized_path.display());
        }

        let mut store = BurnpackStore::from_file(&normalized_path);
        self.load_from(&mut store)
            .with_context(|| format!("Failed to load model from {}", normalized_path.display()))?;

        Ok(self)
    }

    pub fn save_bundle<P: AsRef<Path>>(&self, stem: P) -> anyhow::Result<()> {
        use anyhow::Context;
        use std::fs;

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
        use anyhow::Context;

        let checkpoint_path = checkpoint_path.as_ref();

        // Verify checkpoint file exists
        if !checkpoint_path.exists() {
            anyhow::bail!(
                "Checkpoint file does not exist: {}",
                checkpoint_path.display()
            );
        }

        // Create a temporary model with same architecture to load full checkpoint
        let temp_model = Self {
            backbone: self.backbone.clone(),
            head: self.head.clone(),
        };

        // Load full checkpoint
        let full_checkpoint = temp_model
            .load_mpk(checkpoint_path, device)
            .with_context(|| {
                format!(
                    "Failed to load checkpoint from {}",
                    checkpoint_path.display()
                )
            })?;

        // Transfer only backbone weights, keep fresh head
        Ok(Self {
            backbone: full_checkpoint.backbone,
            head: self.head,
        })
    }

    /// Count total trainable parameters.
    pub fn count_trainable_params(&self) -> usize {
        self.num_params_count()
    }
}

/// 2D Convolutional block: Conv2d(3x3, stride=2, pad=Same) -> BatchNorm -> ReLU.
///
/// Halves spatial dimensions at each application: [B, in_ch, H, W] -> [B, out_ch, H/2, W/2].
///
/// # Examples
///
/// ```
/// use durian_sonic::model::ConvBlock;
/// use burn::prelude::*;
///
/// let device = Device::flex();
/// let block = ConvBlock::new(1, 32, &device);
///
/// let input = Tensor::<4>::zeros([2, 1, 128, 128], &device);
/// let output = block.forward(input);
/// assert_eq!(output.dims(), [2, 32, 64, 64]);
/// ```
#[derive(Module, Debug)]
pub struct ConvBlock {
    pub conv: Conv2d,
    pub norm: BatchNorm,
    pub activation: Relu,
}

impl ConvBlock {
    /// Initializes a 3x3 stride-2 Same-padded ConvBlock halving spatial resolution.
    pub fn new(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        let conv = Conv2dConfig::new([in_ch, out_ch], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let norm = BatchNormConfig::new(out_ch).init(device);
        let activation = Relu::new();

        Self {
            conv,
            norm,
            activation,
        }
    }

    /// Maps [B, in_ch, H, W] -> [B, out_ch, H / 2, W / 2].
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.conv.forward(x);
        let x = self.norm.forward(x);
        self.activation.forward(x)
    }
}

/// Hybrid 2D Log-Mel Spectrogram CNN + 4-D Acoustic Physics baseline neural network.
///
/// Combines a 4-stage Spectrogram Branch (`1 -> 32 -> 64 -> 128 -> 256` channels) with
/// a Physics Embedding Branch (`4 -> 32` features), late-fused into a 3-class classifier.
/// For production training and inference, prefer [`DurianMobileNetV4`].
///
/// # Architecture
///
/// - **Spectrogram Branch**: 4 sequential `ConvBlock`s + `AdaptiveAvgPool2d([4, 1])`
///   - Input: `[B, 1, 128, 128]` Log-Mel spectrogram
///   - Output: `[B, 1024]` frequency-band pooled features
/// - **Physics Branch**: `Linear(4 -> 32)` + ReLU
///   - Input: `[B, 4]` acoustic physics features
///   - Output: `[B, 32]`
/// - **Late-Fusion Head**: Concatenation `[B, 1056]` -> `Dropout(0.3)` -> `Linear(1056 -> 64)` + ReLU -> `Linear(64 -> 3)`
///   - Output: `[B, 3]` class logits for `[Unripe, Ripe, Overripe]`
///
/// # Examples
///
/// ```
/// use durian_sonic::model::DurianAudioCnn;
/// use burn::prelude::*;
///
/// let device = Device::flex();
/// let model = DurianAudioCnn::new(3, 0.3, &device);
///
/// let mel = Tensor::<4>::zeros([1, 1, 128, 128], &device);
/// let phys = Tensor::<2>::zeros([1, 4], &device);
/// let logits = model.forward(mel, phys);
/// assert_eq!(logits.dims(), [1, 3]);
/// ```
#[derive(Module, Debug)]
pub struct DurianAudioCnn {
    pub block1: ConvBlock,
    pub block2: ConvBlock,
    pub block3: ConvBlock,
    pub block4: ConvBlock,
    pub global_pool: AdaptiveAvgPool2d,
    pub phys_proj: Linear,
    pub dropout: Dropout,
    pub fc1: Linear,
    pub fc_out: Linear,
    pub activation: Relu,
}

impl DurianAudioCnn {
    /// Initializes DurianAudioCnn with `num_classes` (default 3) and `dropout_rate` (default 0.3).
    pub fn new(num_classes: usize, dropout_rate: f64, device: &Device) -> Self {
        Self {
            block1: ConvBlock::new(1, 32, device),
            block2: ConvBlock::new(32, 64, device),
            block3: ConvBlock::new(64, 128, device),
            block4: ConvBlock::new(128, 256, device),
            // Preserve 4 distinct Mel-frequency sub-bands (Low, Low-Mid, High-Mid, High)
            // while pooling along the time axis so resonance pitch position is not lost.
            global_pool: AdaptiveAvgPool2dConfig::new([4, 1]).init(),
            phys_proj: LinearConfig::new(4, 32).init(device),
            dropout: DropoutConfig::new(dropout_rate).init(),
            fc1: LinearConfig::new(256 * 4 + 32, 64).init(device),
            fc_out: LinearConfig::new(64, num_classes).init(device),
            activation: Relu::new(),
        }
    }

    /// Convenience constructor initializing from `ModelConfig`.
    pub fn from_config(config: &ModelConfig, device: &Device) -> Self {
        Self::new(config.num_classes, config.dropout, device)
    }

    /// Raw logit forward pass.
    ///
    /// # Inputs
    /// - `mel_spec`: [B, 1, 128, 128] in [0.0, 1.0]
    /// - `phys_feats`: [B, 4] in [0.0, 1.0]
    ///
    /// # Output
    /// - Raw unnormalized logits [B, 3] for [Unripe, Ripe, Overripe]
    pub fn forward(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        // Spectrogram branch: [B, 1, 128, 128] -> [B, 256, 4, 1] -> [B, 1024]
        let x = self.block1.forward(mel_spec);
        let x = self.block2.forward(x);
        let x = self.block3.forward(x);
        let x = self.block4.forward(x);
        let x = self.global_pool.forward(x); // [B, 256, 4, 1]

        // Dynamic batch size extraction for reshape
        let [batch_size, channels, freq_bins, time_bins] = x.dims();
        let spec_emb = x.reshape([batch_size, channels * freq_bins * time_bins]);

        // Physics branch: [B, 4] -> [B, 32]
        let phys_emb = self.phys_proj.forward(phys_feats);
        let phys_emb = self.activation.forward(phys_emb);

        // Late fusion: [B, 1024] + [B, 32] -> [B, 1056]
        let fused = Tensor::cat(vec![spec_emb, phys_emb], 1);

        // Classification head: [B, 1056] -> [B, 3]
        let x = self.dropout.forward(fused);
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        self.fc_out.forward(x)
    }

    /// Normalized probability forward pass applying softmax(logits, 1) along class dimension.
    ///
    /// # Output
    /// - [B, 3] probabilities in [0.0, 1.0] where each row sums to 1.0
    pub fn forward_proba(&self, mel_spec: Tensor<4>, phys_feats: Tensor<2>) -> Tensor<2> {
        let logits = self.forward(mel_spec, phys_feats);
        softmax(logits, 1)
    }

    /// Saves model weights to .mpk file (MessagePack format) with full precision.
    ///
    /// Creates parent directories if needed and normalizes .mpk suffix.
    /// Uses Burn's BurnpackStore internally for FP32 serialization.
    ///
    /// # Returns
    /// PathBuf to the saved .mpk file (should be < 2.0 MB)
    pub fn save_mpk<P: AsRef<Path>>(&self, output_path: P) -> anyhow::Result<std::path::PathBuf> {
        use anyhow::Context;
        use std::fs;

        let path = output_path.as_ref();

        // Normalize path: ensure .mpk extension
        let normalized_path = if path.extension().and_then(|s| s.to_str()) == Some("mpk") {
            path.to_path_buf()
        } else {
            path.with_extension("mpk")
        };

        // Create parent directories if needed
        if let Some(parent) = normalized_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
        }

        // Remove existing file if present so BurnpackStore does not fail with AlreadyExists
        if normalized_path.is_file() {
            fs::remove_file(&normalized_path).with_context(|| {
                format!(
                    "Failed to remove existing model file: {}",
                    normalized_path.display()
                )
            })?;
        }

        // Save model using BurnpackStore (FP32 full precision)
        let mut store = BurnpackStore::from_file(&normalized_path);
        self.save_into(&mut store)
            .map_err(|e| anyhow::anyhow!("Failed to save model: {:?}", e))?;

        Ok(normalized_path)
    }

    /// Loads model weights from .mpk file (MessagePack format).
    ///
    /// # Arguments
    /// - `input_path`: Path to .mpk file (with or without .mpk extension)
    /// - `device`: Device for model computation
    ///
    /// # Returns
    /// Loaded DurianAudioCnn model
    pub fn load_mpk<P: AsRef<Path>>(
        mut self,
        input_path: P,
        _device: &Device,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;

        let path = input_path.as_ref();

        // Normalize path: ensure .mpk extension
        let normalized_path = if path.extension().and_then(|s| s.to_str()) == Some("mpk") {
            path.to_path_buf()
        } else {
            path.with_extension("mpk")
        };

        // Verify file exists
        if !normalized_path.exists() {
            anyhow::bail!("Model file not found: {}", normalized_path.display());
        }

        // Load model using BurnpackStore (FP32 full precision)
        let mut store = BurnpackStore::from_file(&normalized_path);
        self.load_from(&mut store)
            .with_context(|| format!("Failed to load model from {}", normalized_path.display()))?;

        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use tempfile::tempdir;

    #[test]
    fn test_conv_bn_act_forward_shape() {
        let device = Device::flex();

        // Test ConvBnAct: [B, in_ch, H, W] -> [B, out_ch, H', W']
        let block = ConvBnAct::new(3, 32, 3, 1, 1, &device);
        let input = Tensor::<4>::zeros([2, 3, 128, 128], &device);
        let output = block.forward(input);

        assert_eq!(output.dims(), [2, 32, 128, 128]);

        // Verify finite outputs
        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "ConvBnAct output must be finite");
        }
    }

    #[test]
    fn test_fused_inverted_bottleneck_stride1_residual() {
        let device = Device::flex();

        // FusedIB with stride=1 and in_ch == out_ch should have residual skip
        let block = FusedInvertedBottleneck::new(32, 32, 4, 1, &device);
        let input = Tensor::<4>::ones([1, 32, 64, 64], &device);
        let output = block.forward(input);

        assert_eq!(output.dims(), [1, 32, 64, 64]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "FusedIB output must be finite");
        }
    }

    #[test]
    fn test_fused_inverted_bottleneck_stride2_no_residual() {
        let device = Device::flex();

        // FusedIB with stride=2 should NOT have residual skip
        let block = FusedInvertedBottleneck::new(32, 64, 4, 2, &device);
        let input = Tensor::<4>::ones([1, 32, 64, 64], &device);
        let output = block.forward(input);

        // Spatial dims should halve
        assert_eq!(output.dims(), [1, 64, 32, 32]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "FusedIB stride-2 output must be finite");
        }
    }

    #[test]
    fn test_universal_inverted_bottleneck_extra_dw_variant() {
        let device = Device::flex();

        // UIB ExtraDW variant with stride=1
        let block = UniversalInvertedBottleneck::new(64, 96, 4, 1, true, false, &device);
        let input = Tensor::<4>::ones([1, 64, 32, 32], &device);
        let output = block.forward(input);

        assert_eq!(output.dims(), [1, 96, 32, 32]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "UIB ExtraDW output must be finite");
        }
    }

    #[test]
    fn test_universal_inverted_bottleneck_stride2_downsampling() {
        let device = Device::flex();

        // UIB with stride=2 should downsample spatially (needs dw_mid for stride)
        let block = UniversalInvertedBottleneck::new(
            96, 128, 4, 2, false, true, &device, // use_mid_dw=true for stride=2
        );
        let input = Tensor::<4>::ones([1, 96, 32, 32], &device);
        let output = block.forward(input);

        // Should halve spatial dimensions
        assert_eq!(output.dims(), [1, 128, 16, 16]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "UIB stride-2 output must be finite");
        }
    }

    // ============================================================================
    // Phase 3 User Story 1 Tests: MobileNetV4Backbone (T009)
    // ============================================================================

    #[test]
    fn test_mobilenetv4_backbone_freq_preserve_128x128() {
        let device = Device::flex();

        // Test with 128x128 input and FreqPreserve pooling (4 bands)
        let backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);

        let input = Tensor::<4>::ones([2, 3, 128, 128], &device);
        let output = backbone.forward(input);

        // Expected: [B, 1280, 4, 1]
        assert_eq!(output.dims(), [2, 1280, 4, 1]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(
                val.is_finite(),
                "Backbone FreqPreserve output must be finite"
            );
        }
    }

    #[test]
    fn test_mobilenetv4_backbone_freq_preserve_224x224() {
        let device = Device::flex();

        // Test with 224x224 input and FreqPreserve pooling (4 bands)
        let backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);

        let input = Tensor::<4>::ones([1, 3, 224, 224], &device);
        let output = backbone.forward(input);

        // Expected: [B, 1280, 4, 1]
        assert_eq!(output.dims(), [1, 1280, 4, 1]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "Backbone 224x224 output must be finite");
        }
    }

    #[test]
    fn test_mobilenetv4_backbone_global_avg_pooling() {
        let device = Device::flex();

        // Test with GlobalAvg pooling mode
        let backbone = MobileNetV4Backbone::new(PoolingMode::GlobalAvg, &device);

        let input = Tensor::<4>::ones([4, 3, 128, 128], &device);
        let output = backbone.forward(input);

        // Expected: [B, 1280, 1, 1]
        assert_eq!(output.dims(), [4, 1280, 1, 1]);

        let data = output.to_data();
        for val in data.iter::<f32>() {
            assert!(val.is_finite(), "Backbone GlobalAvg output must be finite");
        }
    }

    #[test]
    fn test_mobilenetv4_backbone_param_count() {
        let device = Device::flex();

        let backbone =
            MobileNetV4Backbone::new(PoolingMode::FreqPreserve { freq_bands: 4 }, &device);

        let param_count = backbone.num_params_count();

        // MobileNetV4-Conv-Small backbone should have ~2.49M parameters
        assert!(
            (2_400_000..=2_600_000).contains(&param_count),
            "Backbone param count {} should be ~2.49M (2.4M-2.6M range)",
            param_count
        );
    }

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
    fn test_conv_block_spatial_downsampling() {
        let device = Device::flex();

        // ConvBlock should map [B, in_ch, H, W] -> [B, out_ch, H/2, W/2]
        // Test with [2, 1, 128, 128] -> [2, 32, 64, 64]
        let batch_size = 2;
        let input_data = vec![0.5f32; batch_size * 128 * 128];
        let input = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(input_data, [batch_size, 1, 128, 128]),
            &device,
        );

        let block = ConvBlock::new(1, 32, &device);
        let output = block.forward(input);

        // Verify output shape: [2, 32, 64, 64]
        assert_eq!(output.dims(), [2, 32, 64, 64]);

        // Verify all values are finite
        let output_data = output.to_data();
        for val in output_data.iter::<f32>() {
            assert!(val.is_finite(), "Output must be finite");
        }
    }

    #[test]
    fn test_durian_audio_cnn_forward_shape_and_proba_simplex() {
        let device = Device::flex();

        // Test with dynamic batch sizes: B = 1, 4, 7
        for batch_size in [1, 4, 7] {
            // Create input tensors
            let mel_data = vec![0.5f32; batch_size * 128 * 128];
            let mel_spec = Tensor::<4>::from_data(
                burn::tensor::TensorData::new(mel_data, [batch_size, 1, 128, 128]),
                &device,
            );

            let phys_data = vec![0.5f32; batch_size * 4];
            let phys_feats = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(phys_data, [batch_size, 4]),
                &device,
            );

            // Test both constructors
            let model1 = DurianAudioCnn::new(3, 0.3, &device);
            let model2 = DurianAudioCnn::from_config(&ModelConfig::default(), &device);

            for model in [model1, model2] {
                // Test forward (raw logits)
                let logits = model.forward(mel_spec.clone(), phys_feats.clone());
                assert_eq!(
                    logits.dims(),
                    [batch_size, 3],
                    "Logits shape must be [B, 3]"
                );

                // Verify all logits are finite
                let logits_data = logits.to_data();
                for val in logits_data.iter::<f32>() {
                    assert!(val.is_finite(), "Logits must be finite");
                }

                // Test forward_proba (softmax probabilities)
                let probs = model.forward_proba(mel_spec.clone(), phys_feats.clone());
                assert_eq!(probs.dims(), [batch_size, 3], "Probs shape must be [B, 3]");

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
    }

    #[test]
    fn test_durian_audio_cnn_boundary_inputs_stability() {
        let device = Device::flex();
        let model = DurianAudioCnn::new(3, 0.3, &device);

        // Test with all-zero input (noise floor)
        let mel_zeros = Tensor::<4>::zeros([1, 1, 128, 128], &device);
        let phys_zeros = Tensor::<2>::zeros([1, 4], &device);

        let logits = model.forward(mel_zeros, phys_zeros);
        let logits_data = logits.to_data();
        for val in logits_data.iter::<f32>() {
            assert!(val.is_finite(), "Must handle zero inputs without NaN/Inf");
        }

        // Test with all-one input (peak values)
        let mel_ones = Tensor::<4>::ones([1, 1, 128, 128], &device);
        let phys_ones = Tensor::<2>::ones([1, 4], &device);

        let logits = model.forward(mel_ones, phys_ones);
        let logits_data = logits.to_data();
        for val in logits_data.iter::<f32>() {
            assert!(val.is_finite(), "Must handle max inputs without NaN/Inf");
        }

        let probs = model.forward_proba(
            Tensor::<4>::ones([1, 1, 128, 128], &device),
            Tensor::<2>::ones([1, 4], &device),
        );
        let probs_data = probs.to_data();
        for val in probs_data.iter::<f32>() {
            assert!(
                val.is_finite(),
                "Softmax must handle extreme inputs without NaN/Inf"
            );
        }
    }

    #[test]
    fn test_durian_audio_cnn_mpk_save_load_and_size_budget() {
        use std::fs;
        use tempfile::tempdir;

        let device = Device::flex();
        let model = DurianAudioCnn::new(3, 0.3, &device);

        // Create test inputs
        let mel_spec = Tensor::<4>::ones([2, 1, 128, 128], &device);
        let phys_feats = Tensor::<2>::ones([2, 4], &device);

        // Get original logits
        let original_logits = model.forward(mel_spec.clone(), phys_feats.clone());
        let original_data: Vec<f32> = original_logits.to_data().iter::<f32>().collect();

        // Save model to temporary file
        let temp_dir = tempdir().expect("Failed to create temp dir");
        let model_path = temp_dir.path().join("test_model.mpk");

        model.save_mpk(&model_path).expect("Failed to save model");
        // Verify overwriting an existing .mpk file succeeds without AlreadyExists error
        model
            .save_mpk(&model_path)
            .expect("Failed to overwrite existing model file");

        // Verify file exists and check size budget (< 2.0 MB)
        assert!(model_path.exists(), "Model file should exist after save");
        let file_size = fs::metadata(&model_path)
            .expect("Failed to read model file metadata")
            .len();
        assert!(
            file_size < 2_000_000,
            "Model size {} bytes must be < 2,000,000 bytes (< 2.0 MB)",
            file_size
        );

        // Load model from file
        let loaded_model = DurianAudioCnn::new(3, 0.3, &device)
            .load_mpk(&model_path, &device)
            .expect("Failed to load model");

        // Get loaded model logits
        let loaded_logits = loaded_model.forward(mel_spec, phys_feats);
        let loaded_data: Vec<f32> = loaded_logits.to_data().iter::<f32>().collect();

        // Verify exact logit match after reload
        assert_eq!(
            original_data.len(),
            loaded_data.len(),
            "Loaded model must produce same output shape"
        );
        for (i, (&orig, &loaded)) in original_data.iter().zip(loaded_data.iter()).enumerate() {
            assert_relative_eq!(orig, loaded, epsilon = 1e-6);
            if (orig - loaded).abs() > 1e-6 {
                panic!("Logit {} mismatch: original={}, loaded={}", i, orig, loaded);
            }
        }
    }

    // T018: TDD Red - Tests for pretrained weight loader with strict validation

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
}
