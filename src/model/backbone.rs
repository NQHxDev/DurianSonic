//! MobileNetV4-Conv-Small primary backbone architecture.

use super::blocks::{ConvBnAct, UniversalInvertedBottleneck};
use super::checkpoint::save_module_atomic_io;
use super::types::PoolingMode;
use burn::{
    nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
    prelude::*,
    tensor::{Device, Tensor},
};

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
    #[inline]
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
        save_module_atomic_io(self, path.as_ref(), "burnpack")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Phase 3 User Story 1 Tests: MobileNetV4Backbone (T009)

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
}
