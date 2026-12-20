# Phase 1 Data Model: MobileNetV4-Conv-Small Backbone & Transfer Learning Pipeline

**Feature**: `004-mobilenetv4-small-backbone`
**Date**: 2026-12-01
**Prerequisite**: [research.md](./research.md)

---

## 1. Entity Overview & Relationships

```mermaid
erDiagram
    Config ||--|| DspConfig : contains
    Config ||--|| DatasetConfig : contains
    Config ||--|| TrainingConfig : contains
    Config ||--|| ModelConfig : contains

    PretrainedManifest ||--|| PretrainedBackbonePackage : verifies_sha256
    PretrainedBackbonePackage ||--o{ DurianMobileNetV4 : initializes_backbone

    AudioMetadataRecord ||--|{ TapSample : extracts_windows
    TapSample }o--|| ChannelNormStats : computes_train_only
    TapSample }o--|| DurianBatch : collates_3ch_zscore

    DurianMobileNetV4 ||--|| MobileNetV4Backbone : owns
    DurianMobileNetV4 ||--|| AcousticFusionHead : owns
    DurianMobileNetV4 ||--|| ModelBundleMetadata : persists_with_mpk

    ModelBundleMetadata ||--|| ChannelNormStats : embeds
    ModelBundleMetadata ||--o{ DurianMobileNetV4 : warm_start_audit

    TrainingOutcome ||--|| DualLevelEvaluation : val_and_test
    TrainingOutcome ||--|| ModelBundleMetadata : summarizes
```

---

## 2. Neural Network Entities (`src/model.rs`)

### 2.1 `PoolingMode`

Configurable spatial pooling strategy applied between Stage 4 (`[B, 960, H/32, W/32]`) and `conv_head` (`960 -> 1280`):

| Variant                              | Config String                                 | Output Grid      | Description                                                                                         |
| :----------------------------------- | :-------------------------------------------- | :--------------- | :-------------------------------------------------------------------------------------------------- |
| `FreqPreserve { freq_bands: usize }` | `"freq_preserve"` (default, `freq_bands = 4`) | `[B, 960, 4, 1]` | Pools time axis to `1` while preserving `4` Mel frequency sub-bands (Low, Low-Mid, High-Mid, High). |
| `GlobalAvg`                          | `"global_avg"`                                | `[B, 960, 1, 1]` | Standard MobileNetV4 global average pooling for ablation experiments.                               |

**Validation Rules**:

- `freq_bands` MUST be `>= 1` and `<= input_height / 32` (for `128x128` input, `input_height / 32 = 4`; for `224x224`, `<= 7`).

---

### 2.2 `MobileNetV4Backbone` (Exact Layer Specification)

Matches `MobileNetV4-Conv-Small` (`MNv4-Conv-S`, arXiv:2404.10518 Table 10; `timm/mobilenetv4_conv_small.e2400_r224_in1k`) excluding ImageNet's `1280 -> 1000` classifier. All convolutions use `bias = false`, `BatchNorm` immediately follows each convolution, and `ReLU` is the activation function.

| Stage     | Module Field               | Block Type                 | Input Ch | Mid Ch | Output Ch | `dw_start` | `dw_mid`  | Stride | Residual | Spatial (`128x128`)  | Spatial (`224x224`)  |
| :-------- | :------------------------- | :------------------------- | :------: | :----: | :-------: | :--------: | :-------: | :----: | :------: | :------------------: | :------------------: |
| Stem      | `conv_stem` + `bn1`        | `ConvBnAct`                |    3     |   —    |    32     |     —      | `3x3` std |   2    |    No    |      `64 x 64`       |     `112 x 112`      |
| Stage 0   | `stage0` (`blocks.0.0`)    | `FusedIB` (`EdgeResidual`) |    32    |   32   |    32     |     —      | `3x3` std |   2    |    No    |      `32 x 32`       |      `56 x 56`       |
| Stage 1   | `stage1` (`blocks.1.0`)    | `FusedIB` (`EdgeResidual`) |    32    |   96   |    64     |     —      | `3x3` std |   2    |    No    |      `16 x 16`       |      `28 x 28`       |
| Stage 2.0 | `stage2[0]` (`blocks.2.0`) | `UIB (ExtraDW)`            |    64    |  192   |    96     |   `5x5`    |   `5x5`   |   2    |    No    |       `8 x 8`        |      `14 x 14`       |
| Stage 2.1 | `stage2[1]` (`blocks.2.1`) | `UIB (IB)`                 |    96    |  192   |    96     |     —      |   `3x3`   |   1    |   Yes    |       `8 x 8`        |      `14 x 14`       |
| Stage 2.2 | `stage2[2]` (`blocks.2.2`) | `UIB (IB)`                 |    96    |  192   |    96     |     —      |   `3x3`   |   1    |   Yes    |       `8 x 8`        |      `14 x 14`       |
| Stage 2.3 | `stage2[3]` (`blocks.2.3`) | `UIB (IB)`                 |    96    |  192   |    96     |     —      |   `3x3`   |   1    |   Yes    |       `8 x 8`        |      `14 x 14`       |
| Stage 2.4 | `stage2[4]` (`blocks.2.4`) | `UIB (IB)`                 |    96    |  192   |    96     |     —      |   `3x3`   |   1    |   Yes    |       `8 x 8`        |      `14 x 14`       |
| Stage 2.5 | `stage2[5]` (`blocks.2.5`) | `UIB (ConvNeXt)`           |    96    |  384   |    96     |   `3x3`    |     —     |   1    |   Yes    |       `8 x 8`        |      `14 x 14`       |
| Stage 3.0 | `stage3[0]` (`blocks.3.0`) | `UIB (ExtraDW)`            |    96    |  576   |    128    |   `3x3`    |   `3x3`   |   2    |    No    |       `4 x 4`        |       `7 x 7`        |
| Stage 3.1 | `stage3[1]` (`blocks.3.1`) | `UIB (ExtraDW)`            |   128    |  512   |    128    |   `5x5`    |   `5x5`   |   1    |   Yes    |       `4 x 4`        |       `7 x 7`        |
| Stage 3.2 | `stage3[2]` (`blocks.3.2`) | `UIB (IB)`                 |   128    |  512   |    128    |     —      |   `5x5`   |   1    |   Yes    |       `4 x 4`        |       `7 x 7`        |
| Stage 3.3 | `stage3[3]` (`blocks.3.3`) | `UIB (IB)`                 |   128    |  384   |    128    |     —      |   `5x5`   |   1    |   Yes    |       `4 x 4`        |       `7 x 7`        |
| Stage 3.4 | `stage3[4]` (`blocks.3.4`) | `UIB (IB)`                 |   128    |  512   |    128    |     —      |   `3x3`   |   1    |   Yes    |       `4 x 4`        |       `7 x 7`        |
| Stage 3.5 | `stage3[5]` (`blocks.3.5`) | `UIB (IB)`                 |   128    |  512   |    128    |     —      |   `3x3`   |   1    |   Yes    |       `4 x 4`        |       `7 x 7`        |
| Stage 4   | `stage4` (`blocks.4.0`)    | `ConvBnAct` (`1x1`)        |   128    |   —    |    960    |     —      |     —     |   1    |    No    |       `4 x 4`        |       `7 x 7`        |
| Pooling   | `pool`                     | `AdaptiveAvgPool2d`        |   960    |   —    |    960    |     —      |     —     |   —    |    No    | `4 x 1` (or `1 x 1`) | `4 x 1` (or `1 x 1`) |
| Tail Proj | `conv_head` + `norm_head`  | `ConvBnAct` (`1x1`)        |   960    |   —    |   1280    |     —      |     —     |   1    |    No    | `4 x 1` (or `1 x 1`) | `4 x 1` (or `1 x 1`) |

**UIB Internal Forward Sequence (`UniversalInvertedBottleneck`)**:

1. Optional `dw_start`: `Conv2d(in_ch, in_ch, k_start, groups=in_ch, stride=1, pad=k_start/2, bias=false)` + `BN(in_ch)` (no ReLU — matches MobileNetV4 linear start DW before expansion).
2. `pw_exp`: `Conv2d(in_ch, mid_ch, 1x1, bias=false)` + `BN(mid_ch)` + `ReLU`.
3. Optional `dw_mid`: `Conv2d(mid_ch, mid_ch, k_mid, groups=mid_ch, stride=s, pad=k_mid/2, bias=false)` + `BN(mid_ch)` + `ReLU`.
4. `pw_proj`: `Conv2d(mid_ch, out_ch, 1x1, bias=false)` + `BN(out_ch)` (linear projection, no ReLU).
5. Residual skip: `if use_residual { x + out } else { out }` (`use_residual = (stride == 1 && in_ch == out_ch)`).

> Note: Exact `timm` key names and minor activation conventions in `blocks.0` / `blocks.1` are verified programmatically during `prepare-backbone` against `timm/mobilenetv4_conv_small.e2400_r224_in1k/model.safetensors` with strict `allow_partial(false)` checking.

---

### 2.3 `AcousticFusionHead` & `DurianMobileNetV4`

| Component                               | Input Shape                | Output Shape                     | Details                                                                      |
| :-------------------------------------- | :------------------------- | :------------------------------- | :--------------------------------------------------------------------------- |
| `backbone` (`MobileNetV4Backbone`)      | `[B, 3, H, W]`             | `[B, 1280, F_bands, 1]`          | `~2.49M` params; supports `.freeze()` / `.unfreeze()`                        |
| `head.channel_proj`                     | `[B, 1280, F_bands, 1]`    | `[B, head_proj_dim, F_bands, 1]` | `Conv2d(1280 -> 128, 1x1, bias=false)` + `BN(128)` + `ReLU` (`~164K` params) |
| Flatten                                 | `[B, 128, F_bands, 1]`     | `[B, 128 * F_bands]`             | `[B, 512]` for `FreqPreserve(4)`; `[B, 128]` for `GlobalAvg`                 |
| `head.phys_proj` + `phys_norm` + `ReLU` | `[B, 4]`                   | `[B, 32]`                        | `Linear(4 -> 32)` + `LayerNorm(32)` + `ReLU`                                 |
| Late Fusion (`Tensor::cat(dim=1)`)      | `[B, spec_dim]`, `[B, 32]` | `[B, spec_dim + 32]`             | `[B, 544]` default; `[B, 160]` global-avg                                    |
| `head.dropout1` -> `fc1` -> `ReLU`      | `[B, fused_dim]`           | `[B, 128]`                       | `Dropout(dropout)` + `Linear(fused_dim -> 128)` + `ReLU`                     |
| `head.dropout2` -> `fc_out`             | `[B, 128]`                 | `[B, num_classes]`               | `Dropout(dropout * 0.5)` + `Linear(128 -> 3)`                                |
| `forward_proba`                         | `[B, 3]`                   | `[B, 3]`                         | `softmax(logits, 1)`, rows in `[0.0, 1.0]`, sum = `1.0 ± 1e-5`               |

**Total Parameters**: `~2.72M` (~`10.9 MB` FP32 `.mpk`, budget `<= 20.0 MB`).

---

## 3. Acoustic Representation & Normalization Entities (`src/dsp.rs`, `src/training.rs`)

### 3.1 `ChannelNormStats`

Persisted Z-score normalization parameters computed strictly on the `Train` split (`FR-003`):

| Field  | Type       | Constraints                | Description                                                                  |
| :----- | :--------- | :------------------------- | :--------------------------------------------------------------------------- |
| `mean` | `[f32; 3]` | All finite                 | Per-channel arithmetic mean for `[Log-Mel, Delta, Delta-Delta]` over `Train` |
| `std`  | `[f32; 3]` | All finite, each `>= 1e-6` | Per-channel standard deviation floored at `1e-6` to prevent division by zero |

### 3.2 `TapSample` & `DurianBatch`

- **`TapSample`**: Retains compact 1-channel `mel_data: Vec<f32>` (`128 * 128 = 16,384` floats in `[0.0, 1.0]`), `physics_feats: [f32; 4]` in `[0.0, 1.0]`, `fruit_id: u32`, `sample_num: u32`, `tap_index: usize`, `label: RipenessLabel`.
- **`DurianBatch`**:
    - `mel_specs: Tensor<4>` of shape `[B, 3, H, W]` (default `[B, 3, 128, 128]`), Z-score normalized using `ChannelNormStats`, all finite.
    - `phys_feats: Tensor<2>` of shape `[B, 4]` in `[0.0, 1.0]`, all finite.
    - `targets: Tensor<1, Int>` of shape `[B]` with values in `{0, 1, 2}`.

---

## 4. Pretrained Weight Package & Artifact Provenance Entities

### 4.1 `PretrainedManifest` (`pretrained/mobilenetv4_conv_small.manifest.json`)

| Field              | Type     | Validation Rule                                                  |
| :----------------- | :------- | :--------------------------------------------------------------- |
| `format_version`   | `u32`    | Must equal `1`                                                   |
| `architecture`     | `String` | Must equal `"mobilenetv4_conv_small"`                            |
| `source_repo`      | `String` | e.g., `"timm/mobilenetv4_conv_small.e2400_r224_in1k"`            |
| `source_filename`  | `String` | `"model.safetensors"`                                            |
| `source_sha256`    | `String` | 64 lowercase hex characters                                      |
| `package_filename` | `String` | `"mobilenetv4_conv_small.burnpack"`                              |
| `package_sha256`   | `String` | 64 lowercase hex characters; verified against file on every load |
| `num_parameters`   | `usize`  | Exact parameter count of `MobileNetV4Backbone`                   |
| `applied_tensors`  | `usize`  | Exact count of mapped tensors (parameters + BN running stats)    |

### 4.2 `BackboneInitMode`

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackboneInitMode {
    ImagenetPretrained,
    CrossPlatformWarmStart,
    RandomInit,
}
```

### 4.3 `ModelBundleMetadata` (`<output_stem>.meta.json`)

Written atomically alongside every saved `<output_stem>.mpk` checkpoint for Phase 4 inference parity and cross-platform transfer anti-leakage audits:

| Field                  | Type               | Description                                                                           |
| :--------------------- | :----------------- | :------------------------------------------------------------------------------------ |
| `schema_version`       | `u32`              | `2` (MobileNetV4-Conv-Small 3-channel bundle format)                                  |
| `architecture`         | `String`           | `"mobilenetv4_conv_small"`                                                            |
| `pooling_mode`         | `String`           | `"freq_preserve"` or `"global_avg"`                                                   |
| `freq_bands`           | `usize`            | `4` (default) or `1`                                                                  |
| `head_proj_dim`        | `usize`            | `128` (default)                                                                       |
| `input_channels`       | `usize`            | `3`                                                                                   |
| `input_height`         | `usize`            | `128` (configurable, e.g., `224`)                                                     |
| `input_width`          | `usize`            | `128` (configurable, e.g., `224`)                                                     |
| `physics_features_dim` | `usize`            | `4`                                                                                   |
| `num_classes`          | `usize`            | `3`                                                                                   |
| `num_parameters`       | `usize`            | Exact total trainable parameters of `DurianMobileNetV4`                               |
| `artifact_size_bytes`  | `u64`              | Exact byte size of `.mpk` file (`<= 20_000_000`)                                      |
| `platform`             | `String`           | `"iphone"` or `"android"`                                                             |
| `init_mode`            | `BackboneInitMode` | `"imagenet_pretrained"`, `"cross_platform_warm_start"`, or `"random_init"`            |
| `pretrained_source`    | `Option<String>`   | Path or manifest reference of source weights                                          |
| `channel_norm_stats`   | `ChannelNormStats` | 6 fixed Z-score stats (`mean[3]`, `std[3]`) computed on target `Train`                |
| `split_seed`           | `u64`              | Deterministic split seed (default `42`)                                               |
| `train_fruit_ids`      | `Vec<u32>`         | Sorted unique `fruit_id`s seen in `Train` (used to verify zero leakage on warm-start) |
| `val_fruit_ids`        | `Vec<u32>`         | Sorted unique `fruit_id`s in `Validation`                                             |
| `test_fruit_ids`       | `Vec<u32>`         | Sorted unique `fruit_id`s in `Test`                                                   |
| `excluded_fruit_ids`   | `Vec<u32>`         | Sorted `fruit_id`s explicitly excluded for target-platform transfer safety            |

---

## 5. Configuration Schema Extensions (`src/config.rs`, `configs/default.toml`)

All new fields carry `#[serde(default = "...")]` so legacy 2-section TOML configs remain parseable in unit tests, while `Config::default()` and `configs/default.toml` directly target MobileNetV4-Conv-Small (`FR-001`, `FR-010`, `US-5`):

### 5.1 `ModelConfig` Updates

| Field                  | Type     | Default                                        | Validation Rule                               |
| :--------------------- | :------- | :--------------------------------------------- | :-------------------------------------------- |
| `architecture`         | `String` | `"mobilenetv4_conv_small"`                     | Must be `"mobilenetv4_conv_small"`            |
| `input_channels`       | `usize`  | `3`                                            | Must equal `3`                                |
| `input_height`         | `usize`  | `128`                                          | Must be `>= 32` and divisible by `32`         |
| `input_width`          | `usize`  | `128`                                          | Must be `>= 32` and divisible by `32`         |
| `pooling_mode`         | `String` | `"freq_preserve"`                              | Must be `"freq_preserve"` or `"global_avg"`   |
| `freq_bands`           | `usize`  | `4`                                            | Must be `>= 1` and `<= input_height / 32`     |
| `head_proj_dim`        | `usize`  | `128`                                          | Must be `> 0`                                 |
| `physics_features_dim` | `usize`  | `4`                                            | Must be `> 0`                                 |
| `num_classes`          | `usize`  | `3`                                            | Must be `>= 2`                                |
| `dropout`              | `f64`    | `0.3`                                          | Finite, `0.0 <= dropout < 1.0`                |
| `use_pretrained`       | `bool`   | `true`                                         | Explicit opt-in/opt-out (`FR-005`)            |
| `pretrained_path`      | `String` | `"pretrained/mobilenetv4_conv_small.burnpack"` | Non-empty when `use_pretrained == true`       |
| `max_model_size_bytes` | `u64`    | `20_000_000`                                   | Must be `> 0` (`FR-010`, replaces `< 2.0 MB`) |

### 5.2 `TrainingConfig` Updates

| Field                     | Type    | Default  | Validation Rule                                       |
| :------------------------ | :------ | :------- | :---------------------------------------------------- |
| `epochs`                  | `usize` | `80`     | `> 0`                                                 |
| `batch_size`              | `usize` | `32`     | `>= 2` (ensures BatchNorm validity during training)   |
| `learning_rate`           | `f64`   | `0.001`  | Finite, `0.0 < lr < 1.0` (head learning rate)         |
| `weight_decay`            | `f64`   | `0.0001` | Finite, `>= 0.0`                                      |
| `label_smoothing`         | `f32`   | `0.05`   | Finite, `0.0 <= ls < 1.0`                             |
| `early_stopping_patience` | `usize` | `15`     | `> 0`                                                 |
| `stage1_epochs`           | `usize` | `5`      | `<= epochs` (0 disables frozen warm-up)               |
| `stage1_learning_rate`    | `f64`   | `0.001`  | Finite, `0.0 < lr < 1.0`                              |
| `backbone_lr_multiplier`  | `f64`   | `0.1`    | Finite, `0.0 < mult <= 1.0`                           |
| `stage2_min_epochs`       | `usize` | `5`      | Minimum Stage 2 epochs before early stopping may halt |

---

## 6. State Transitions

### 6.1 Two-Stage Fine-Tuning & Early Stopping Lifecycle

```mermaid
stateDiagram-v2
    [*] --> InitBackbone
    InitBackbone --> LoadPretrained : use_pretrained=true
    InitBackbone --> LoadWarmStart : warm_start=Some(path)
    InitBackbone --> RandomInit : use_pretrained=false

    LoadPretrained --> FailFast : Missing / SHA-256 / Key / Shape Mismatch
    LoadWarmStart --> FailFast : Missing Meta / fruit_id Overlap with Target Val+Test

    LoadPretrained --> Stage1Warmup : stage1_epochs > 0
    LoadWarmStart --> Stage1Warmup : stage1_epochs > 0
    LoadPretrained --> Stage2FineTune : stage1_epochs == 0
    LoadWarmStart --> Stage2FineTune : stage1_epochs == 0
    RandomInit --> Stage2FineTune : Backbone unfrozen from Epoch 1

    Stage1Warmup --> Stage1Warmup : epoch <= stage1_epochs (backbone frozen, BN frozen, head_optim only, no early-stop halt)
    Stage1Warmup --> Stage2FineTune : epoch == stage1_epochs + 1 (backbone.unfreeze(), reset patience=0)

    Stage2FineTune --> Stage2FineTune : backbone_optim(lr*mult) + head_optim(lr), skip B==1 tail batch
    Stage2FineTune --> RestoreBest : EarlyStopping::Stop (after stage2_min_epochs) OR epoch == max_epochs

    RestoreBest --> EvaluateTest : Load best .mpk + freeze() (100% test samples)
    EvaluateTest --> ExportArtifacts : Save .mpk + .meta.json + reports
    ExportArtifacts --> [*]
    FailFast --> [*]
```
