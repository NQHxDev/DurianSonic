//! Reusable neural network building blocks for MobileNetV4 architectures.

use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        BatchNorm, BatchNormConfig, PaddingConfig2d, Relu,
    },
    prelude::*,
    tensor::{Device, Tensor},
};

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

    #[inline]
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

    #[inline]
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

    #[inline]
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
