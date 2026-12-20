# Phase 0 Research: MobileNetV4-Conv-Small Backbone Migration & Transfer Learning Pipeline

**Feature**: `004-mobilenetv4-small-backbone`
**Date**: 2026-12-01
**Status**: Complete (All technical unknowns and Burn 0.22.1 integration decisions resolved)

---

## 1. Exact MobileNetV4-Conv-Small Backbone Architecture in `burn 0.22.1` (`src/model.rs`)

- **Decision**: Implement the standard **MobileNetV4-Conv-Small** (`MNv4-Conv-S`, Qin et al., 2024, arXiv:2404.10518, Table 10; matching `timm/mobilenetv4_conv_small.e2400_r224_in1k`) directly in pure Rust using `burn 0.22.1` (`Conv2d`, `BatchNorm`, `Relu`, `AdaptiveAvgPool2d`, `Linear`, `Dropout`, `LayerNorm`), replacing the legacy 4-layer `ConvBlock` / `DurianAudioCnn` in the primary execution path (`FR-001`, `FR-002`).
    - **Module Decomposition (`DurianMobileNetV4`)**: Split the model cleanly into two `#[derive(Module, Debug)]` sub-modules:
        1. **`MobileNetV4Backbone`**: Contains 100% of the ImageNet-1K pretrained convolutional extractor and projection tail (excluding the 1000-class ImageNet linear classifier):
            - **Stem (`conv_stem` + `bn1` + `ReLU`)**: `Conv2d(3 -> 32, k=3, s=2, pad=Explicit(1, 1), bias=false)` + `BatchNorm(32)` + `ReLU` (`128x128 -> 64x64`).
            - **Stage 0 (`blocks_0`, FusedIB / `EdgeResidual`, `s=2`)**: `Conv2d(32 -> 32, k=3, s=2, pad=Explicit(1, 1), bias=false)` + `BN(32)` + `ReLU` -> `Conv2d(32 -> 32, k=1, s=1, pad=Explicit(0, 0), bias=false)` + `BN(32)` (no skip; `64x64 -> 32x32`).
            - **Stage 1 (`blocks_1`, FusedIB / `EdgeResidual`, `s=2`)**: `Conv2d(32 -> 96, k=3, s=2, pad=Explicit(1, 1), bias=false)` + `BN(96)` + `ReLU` -> `Conv2d(96 -> 64, k=1, s=1, pad=Explicit(0, 0), bias=false)` + `BN(64)` (no skip; `32x32 -> 16x16`).
            - **Stage 2 (`blocks_2`, 6 Universal Inverted Bottleneck blocks, `64 -> 96`, `s=2` on block 0 -> `8x8`)**:
                - Block 0 (ExtraDW): `in=64, out=96, start_dw=5, mid_dw=5, s=2, exp=3 (mid=192)`, no skip.
                - Blocks 1..4 (4x IB): `in=96, out=96, start_dw=0, mid_dw=3, s=1, exp=2 (mid=192)`, residual skip.
                - Block 5 (ConvNeXt): `in=96, out=96, start_dw=3, mid_dw=0, s=1, exp=4 (mid=384)`, residual skip.
            - **Stage 3 (`blocks_3`, 6 Universal Inverted Bottleneck blocks, `96 -> 128`, `s=2` on block 0 -> `4x4`)**:
                - Block 0 (ExtraDW): `in=96, out=128, start_dw=3, mid_dw=3, s=2, exp=6 (mid=576)`, no skip.
                - Block 1 (ExtraDW): `in=128, out=128, start_dw=5, mid_dw=5, s=1, exp=4 (mid=512)`, residual skip.
                - Block 2 (IB): `in=128, out=128, start_dw=0, mid_dw=5, s=1, exp=4 (mid=512)`, residual skip.
                - Block 3 (IB): `in=128, out=128, start_dw=0, mid_dw=5, s=1, exp=3 (mid=384)`, residual skip.
                - Block 4 (IB): `in=128, out=128, start_dw=0, mid_dw=3, s=1, exp=4 (mid=512)`, residual skip.
                - Block 5 (IB): `in=128, out=128, start_dw=0, mid_dw=3, s=1, exp=4 (mid=512)`, residual skip.
            - **Stage 4 (`blocks_4`, Tail Pointwise Expansion)**: `Conv2d(128 -> 960, k=1, s=1, bias=false)` + `BN(960)` + `ReLU` (`[B, 960, 4, 4]` for `128x128` input, `[B, 960, 7, 7]` for `224x224` input).
            - **Configurable Spatial Pooling**:
                - Default `PoolingMode::FreqPreserve { freq_bands: 4 }`: `AdaptiveAvgPool2d([4, 1])` producing `[B, 960, 4, 1]` (preserves 4 distinct Mel-frequency sub-bands: Low, Low-Mid, High-Mid, High while pooling across time).
                - Ablation `PoolingMode::GlobalAvg`: `AdaptiveAvgPool2d([1, 1])` producing `[B, 960, 1, 1]`.
            - **Pretrained Head Projection (`conv_head` + `norm_head` + `ReLU`)**: `Conv2d(960 -> 1280, k=1, s=1, bias=false)` + `BatchNorm(1280)` + `ReLU` producing `[B, 1280, F_bands, 1]`. Because `conv_head` is a pointwise `1x1` convolution, it operates identically on `[B, 960, 4, 1]` and `[B, 960, 1, 1]` and loads 100% of the pretrained `conv_head` + `norm_head` weights from `timm`.
        2. **`AcousticFusionHead`**: Task-specific acoustic classification head trained from random initialization:
            - **Compact Channel Compression (`channel_proj`)**: `Conv2d(1280 -> head_proj_dim, k=1, s=1, bias=false)` + `BatchNorm(head_proj_dim)` + `ReLU` (default `head_proj_dim = 128`, only `~164K` params), mapping `[B, 1280, F_bands, 1] -> [B, 128, F_bands, 1]`, flattened dynamically to `[B, 128 * F_bands]` (`[B, 512]` for `FreqPreserve(4)`, `[B, 128]` for `GlobalAvg`).
            - **Physics Embedding Branch (`phys_proj` + `phys_norm` + `ReLU`)**: `Linear(4 -> 32)` + `LayerNorm(32)` + `ReLU` producing `[B, 32]`. Using `LayerNorm` instead of `BatchNorm` on the 4D physics branch ensures stable normalization even for single-sample inference and small batches.
            - **Late-Fusion Classifier**: `Tensor::cat([spec_emb, phys_emb], 1)` (`[B, 544]` default, `[B, 160]` global-avg) -> `Dropout(dropout_rate)` (default `0.3`) -> `Linear(fused_dim -> 128)` + `ReLU` -> `Dropout(dropout_rate * 0.5)` -> `Linear(128 -> 3)` returning raw logits `[B, 3]`.
    - **Depthwise Convolution in Burn 0.22.1**: Use `Conv2dConfig::new([ch, ch], [k, k]).with_groups(ch).with_stride([s, s]).with_padding(PaddingConfig2d::Explicit(k / 2, k / 2)).with_bias(false)` for all UIB `dw_start` and `dw_mid` layers.
    - **Parameter & Size Budget**:
        - `MobileNetV4Backbone` (excluding ImageNet `1280 -> 1000` classifier): `~2.49M` parameters (`~9.96 MB` FP32).
        - `AcousticFusionHead` (`head_proj_dim = 128`, `freq_bands = 4`): `~0.23M` parameters (`~0.94 MB` FP32).
        - Total `DurianMobileNetV4`: `~2.72M` parameters (`~10.9 MB` FP32 `.mpk`), comfortably below the `<= 20 MB` FP32 budget (`FR-010`, `SC-006`) and targeting `<= 6 MB` after INT8/FP16 quantization in Phase 4.

- **Rationale**:
    - Keeping `conv_head` + `norm_head` inside `MobileNetV4Backbone` leverages 100% of the pretrained ImageNet-1K feature extractor weights while allowing `AdaptiveAvgPool2d([4, 1])` to sit right before `conv_head` (exactly matching `timm`'s `global_pool -> conv_head -> norm_head` order, just pooling time to `1` and preserving `4` frequency bands).
    - Adding the compact `1x1` `channel_proj(1280 -> 128)` prevents the `5,120`-dim flatten explosion (`4 * 1280`) from adding `> 650K` overfitting-prone dense parameters in `fc1`, directly satisfying Clarification #1 and `FR-002`.
    - Splitting `backbone` and `head` into distinct `Module` fields makes strict pretrained weight loading, Stage 1 freezing, and Stage 2 differential learning rates first-class in Burn 0.22.1.

- **Alternatives Considered**:
    - _Flattening `[B, 1280, 4, 1]` directly into `Linear(5120 -> 128)`_: Rejected because a `5120 -> 128` dense layer alone adds `655K` randomly initialized parameters prone to overfitting on the `281`-recording iPhone dataset.
    - _MobileNetV4-Hybrid-Medium / Large (with Multi-Query Attention)_: Rejected per spec Assumptions; pure convolutional `MNv4-Conv-S` avoids attention overhead, maintains `< 30 ms/tap` CPU latency, and maps directly to mobile accelerators in Phase 4.
    - _Keeping legacy `DurianAudioCnn` alongside `DurianMobileNetV4` behind a runtime enum switch_: Rejected per User Story 5 and `FR-001` ("chuyển đổi thẳng" / direct cutover to eliminate dead-code technical debt while retaining historical baseline reports in `artifacts/`).

---

## 2. Pretrained ImageNet-1K Weight Preparation & Offline Integrity Loading (`FR-004`, `FR-005`)

- **Decision**: Use Burn 0.22.1's already-locked `burn::store` (`burn-store 0.22.1` with `safetensors 0.8.0` and `BurnpackStore` already present in `Cargo.lock` — **zero new crates required in `Cargo.toml`**) together with `sha2 = "0.11.2"` to implement a two-part reproducible workflow:
    1. **One-Time Preparation (`scripts/prepare_mobilenetv4_weights.sh` + `durian-sonic prepare-backbone`)**:
        - The shell script fetches `model.safetensors` from the public Apache-2.0 Hugging Face repository `timm/mobilenetv4_conv_small.e2400_r224_in1k` via `curl -fSL` into a local staging path (`pretrained/raw/mobilenetv4_conv_small.safetensors`) and invokes `durian-sonic prepare-backbone --input pretrained/raw/mobilenetv4_conv_small.safetensors --output pretrained/mobilenetv4_conv_small.burnpack`.
        - `prepare-backbone` loads the PyTorch SafeTensors file into a freshly initialized `MobileNetV4Backbone` using `SafetensorsStore::from_file(&input).with_from_adapter(PyTorchToBurnAdapter)` with explicit `KeyRemapper` rules aligning `timm` keys (`conv_stem`, `bn1`, `blocks.0..4`, `conv_head`, `norm_head`) to `MobileNetV4Backbone` fields while filtering out `classifier.*` (ImageNet 1000-class head).
        - Enforces **100% backbone key coverage**: inspects `ApplyResult` and fails if `missing` is non-empty, `errors` is non-empty, or applied tensor count does not equal the exact expected parameter + buffer count of `MobileNetV4Backbone`. Runs a dummy forward pass on `[1, 3, 128, 128]` to verify finite outputs.
        - Serializes the verified `MobileNetV4Backbone` to `pretrained/mobilenetv4_conv_small.burnpack` via `BurnpackStore`, computes its SHA-256 digest using existing `crate::dataset::compute_file_sha256`, and writes a sibling manifest `pretrained/mobilenetv4_conv_small.manifest.json` (`architecture`, `source_repo`, `source_sha256`, `package_sha256`, `num_parameters`, `applied_tensors`, `format_version`).
        - `.gitignore` excludes `pretrained/` so large binary weights are never committed to Git (`FR-004`).
    2. **100% Offline Training Loader (`MobileNetV4Backbone::load_pretrained`)**:
        - Reads `pretrained/mobilenetv4_conv_small.manifest.json`, verifies `architecture == "mobilenetv4_conv_small"`, recomputes SHA-256 of the `.burnpack` file, and compares against `manifest.package_sha256`.
        - Loads weights via `BurnpackStore::from_file(&path).allow_partial(false)` into `model.backbone`.
        - Any error (missing file, missing/invalid manifest, SHA-256 mismatch, missing key, or tensor shape mismatch) returns an explicit `anyhow::Error` BEFORE the training loop starts — **never silently falls back to random initialization** (`Edge Case #1`, `FR-004`).
        - Explicit opt-out (`use_pretrained = false` in config or `--no-pretrained` CLI flag) initializes randomly and records `init_mode = "random_init"` in all reports (`FR-005`).

- **Rationale**:
    - Avoids adding `reqwest`/`ureq` + TLS dependency trees to `Cargo.toml` (keeping `deny.toml` license compliance clean and Rust builds 100% offline).
    - Converting once from PyTorch `.safetensors` to Burn-native `.burnpack` makes training startup instantaneous (zero-copy mmap via `BurnpackStore`), decouples training from Hugging Face availability, and enables fast unit testing with temporary synthetic `.burnpack` + `.manifest.json` packages.
    - Note on `timm` key verification: during `prepare-backbone` implementation, the exact keys in `timm/mobilenetv4_conv_small.e2400_r224_in1k/model.safetensors` (specifically whether Stage 0/1 use `EdgeResidual` `conv_exp`/`conv_pwl` or sequential `ConvBnAct` `conv`/`bn1`, and exact `bn_eps`) will be verified directly against the downloaded SafeTensors header and enforced by strict `allow_partial(false)` checking so 100% of tensors map with zero silent drops.

- **Alternatives Considered**:
    - _Downloading weights directly inside the Rust binary via `reqwest`_: Rejected because it introduces heavy TLS/HTTP dependencies, breaks offline training guarantees, and requires `deny.toml` license audits.
    - _Importing ONNX via `burn-import`_: Rejected because `burn-import` compiles static inference graphs rather than cleanly exposing trainable/freezable `Module` hierarchies needed for Two-Stage Fine-Tuning and `BatchNorm` state control.
    - _Committing `.burnpack` weights to Git / Git LFS_: Rejected explicitly by `FR-004` ("không lưu tệp trọng số nhị phân lớn vào lịch sử quản lý mã nguồn").

---

## 3. 3-Channel Dynamic Acoustic Spectrogram & Train-Only Z-Score Normalization (`src/dsp.rs`, `src/training.rs`)

- **Decision**: Extend the Phase 2 DSP pipeline with deterministic 3-channel dynamic spectrogram construction (`[Log-Mel, Delta, Delta-Delta]`) and Train-only per-channel Z-score normalization (`FR-003`, Clarification #2):
    1. **Delta & Delta-Delta Operator (`src/dsp.rs`)**:
        - `pub fn compute_delta(spec: &Array2<f32>, width: usize) -> Array2<f32>` (default `width = 2`, matching librosa/HTK `2N+1 = 5` frame symmetric regression window with edge-replicated boundary clamping along the time axis `t ∈ [0, T-1]`):
          $$\Delta[m, t] = \frac{\sum_{n=1}^{N} n \cdot \big(S[m, \text{clamp}(t + n, 0, T - 1)] - S[m, \text{clamp}(t - n, 0, T - 1)]\big)}{2 \sum_{n=1}^{N} n^2}$$
          For `N = 2`, the denominator is $2(1^2 + 2^2) = 10.0$.
        - `pub fn build_3ch_spectrogram(log_mel: &Array2<f32>) -> [Array2<f32>; 3]`:
            - Channel `0`: `log_mel.clone()` (static Log-Mel in `[0.0, 1.0]`).
            - Channel `1`: `delta = compute_delta(log_mel, 2)`.
            - Channel `2`: `delta_delta = compute_delta(&delta, 2)`.
        - For silent/flat spectrograms (`log_mel` constant everywhere), `delta` and `delta_delta` are identically `0.0` (strictly finite, zero `NaN`/`Inf`).
    2. **Augmentation Consistency (`US-2 Scenario 2`)**:
        - `TapSample` retains the canonical/augmented 1-channel `mel_data: Vec<f32>` (`16,384` floats) in memory during extraction (saving ~3 GB RAM on the `1,295`-recording Android dataset vs storing pre-expanded 3-channel tensors!).
        - During training batch collation, optional symmetric on-the-fly `SpecAugment` mutates the 2D `log_mel` matrix FIRST, and then `build_3ch_spectrogram` computes Channels `0, 1, 2` consistently on that augmented spectrogram before applying Z-score normalization!
        - Waveform augmentations (`apply_onset_jitter`, `add_background_noise`) continue to run before `extract_tap_features`, and `apply_spectral_tilt` mutates `mel_spec` before 3-channel expansion. Zero Pitch Shift or Time Stretch.
    3. **Train-Only Channel Z-Score Normalization (`ChannelNormStats`)**:
        - Define `#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)] pub struct ChannelNormStats { pub mean: [f32; 3], pub std: [f32; 3] }`.
        - `compute_channel_norm_stats(train_samples: &[TapSample]) -> ChannelNormStats` computes per-channel mean and standard deviation in `f64` precision across all `H * W` pixels of all `Train` samples (`[Log-Mel, Delta, Delta-Delta]`), clamping `std[c] = std[c].max(1e-6)` to guarantee division-by-zero immunity even on all-zero inputs (`Edge Case #5`).
        - During `collate_tap_batch(samples, &norm_stats, device)`, each channel pixel is normalized as `(val - norm_stats.mean[c]) / norm_stats.std[c].max(1e-6)` into `[B, 3, H, W]`.
        - The exact 6 floats (`mean[0..3]`, `std[0..3]`) are persisted in the sibling model bundle metadata file (`<model_stem>.meta.json`) and in `metrics.json`, and reused verbatim for `Validation`, `Test`, and Phase 4 mobile inference (`FR-003`).

- **Rationale**:
    - ImageNet RGB statistics (`mean = [0.485, 0.456, 0.406]`) do not match Log-Mel + Delta + Delta-Delta distributions (where Channels 1 and 2 are zero-centered with much smaller variance ~`0.02–0.08` than Channel 0 ~`0.15–0.25`). Per-channel Z-score normalization puts all three acoustic channels on unit-variance scale so pretrained stem `3x3` filters receive balanced signal magnitude across all 3 channels.
    - Computing 3 channels on-the-fly from `128x128` `mel_data` during collation takes `< 0.1 ms` per sample, cuts Android RAM footprint by `3x` (~`1.5 GB` instead of `4.5 GB`), and structurally prevents any inconsistency between on-the-fly `SpecAugment` and `Delta`/`Delta-Delta`.

- **Alternatives Considered**:
    - _Replicating 1-channel Log-Mel `[M, M, M]` across 3 channels_: Rejected per User Story 2; wastes 2/3 of stem filter capacity and omits explicit attack/decay velocity cues needed to separate `Ripe` from `Overripe`.
    - _Per-sample min-max normalization_: Rejected because it destroys cross-recording dynamic contrast and amplifies noise floor variance in silent taps.
    - _Storing pre-expanded `49,152` floats in `TapSample`_: Rejected because on-the-fly `SpecAugment` would require recomputing `Delta`/`Delta-Delta` anyway, and 3x memory overhead hurts developer workstation ergonomics on Android (`~23,000` train taps).

---

## 4. Two-Stage Fine-Tuning, Differential Learning Rates & BatchNorm Safety in Burn 0.22.1 (`FR-006`, `FR-007`)

- **Decision**: Implement Two-Stage Fine-Tuning using Burn 0.22.1's native `Module::freeze()`, `Module::unfreeze()`, `ModuleVisitor`, and dual `AdamW` optimizer states:
    1. **Stage 1 — Head Warm-up (`epochs 1..=stage1_epochs`, default `stage1_epochs = 5`)**:
        - Before Epoch 1 (when `stage1_epochs > 0` and pretrained/warm-start weights are active): call `model.backbone = model.backbone.freeze();`.
        - In Burn 0.22.1, `Module::freeze()` both disables `requires_grad` on all backbone parameters AND flips module-owned training flags so every `BatchNorm` inside `MobileNetV4Backbone` uses frozen running statistics (`running_mean`, `running_var`) without drift (`FR-007`).
        - Compute loss, run `let grads = loss.backward();`, extract `let head_grads = GradientsParams::from_grads(grads, &model.head);`, and step ONLY `head_optim.step(stage1_lr, model.head, head_grads)`.
        - Validation runs every epoch and updates `best_checkpoint` if improved, **but Early Stopping cannot trigger `Stop` during Stage 1** (`Edge Case #6`).
    2. **Stage 2 — End-to-End Fine-Tuning with Differential Learning Rates (`epochs (stage1_epochs + 1)..=epochs`)**:
        - At transition (`epoch == stage1_epochs + 1`): call `model.backbone = model.backbone.unfreeze();`, reset `early_stopping.patience_counter = 0;`, and enforce at least `stage2_min_epochs` (default `5`) before early stopping can trigger (`Edge Case #6`).
        - Maintain two `AdamW` optimizers (`backbone_optim` and `head_optim`, both initialized with configured `weight_decay`).
        - Per batch: run `let grads = loss.backward();`, extract `let all_grads = GradientsParams::from_grads(grads, &model);`, and partition `all_grads` into `(backbone_grads, head_grads)` by visiting `model.backbone` parameter IDs with a small `ModuleVisitor` helper (`split_gradients_by_backbone(&model.backbone, all_grads)` using `GradientsParams::remove` / `register`).
        - Apply cosine annealing LR schedule over Stage 2 (`head_lr` decays smoothly from `learning_rate` to `0.05 * learning_rate`, with `backbone_lr = head_lr * backbone_lr_multiplier`, default `0.1x`):
            - `model.backbone = backbone_optim.step(backbone_lr, model.backbone, backbone_grads);`
            - `model.head = head_optim.step(head_lr, model.head, head_grads);`
    3. **BatchNorm Single-Sample Last-Batch Protection (`FR-007`, `Edge Case #3`)**:
        - During the training epoch loop over shuffled `train_indices.chunks(batch_size)`: if `batch_indices.len() == 1 && splits.train.len() > 1`, skip that trailing 1-sample chunk (the next epoch's fresh seeded shuffle re-includes it). This guarantees `BatchNorm` never computes zero batch variance during training.
        - During `Validation` and `Test` evaluation: `let eval_model = model.clone().freeze();` ensures `BatchNorm` uses running stats and `Dropout` is disabled, so **100% of eval samples** (including trailing `B = 1` batches) are evaluated with zero drops.
    4. **Random-Init Ablation Compatibility (`FR-005`)**:
        - When `use_pretrained == false` and no `--warm-start` is provided, automatically set effective `stage1_epochs = 0` (unless explicitly overridden) so a randomly initialized backbone trains end-to-end from Epoch 1 with `backbone_lr_multiplier = 1.0`.

- **Rationale**:
    - Burn 0.22.1's `GradientsParams::from_grads` consumes `Gradients` by value, so partitioning `GradientsParams` by `ParamId` via `ModuleVisitor` is the clean, zero-clone, type-safe way to run two independent `AdamW` optimizers with exact differential learning rates and decoupled momentum/variance buffers.
    - Using `model.backbone.freeze()` / `.unfreeze()` relies directly on Burn 0.22.1's built-in module state semantics — zero custom BN wrappers or hacky flags.

- **Alternatives Considered**:
    - _Manually scaling backbone gradient tensors by `0.1` and using a single `AdamW`_: Rejected because AdamW normalizes gradients by $\sqrt{\hat{v}_t}$, which cancels constant gradient scaling (so scaling gradients by `0.1` does NOT reduce the effective step size in AdamW!). Two separate `AdamW` optimizers with `backbone_lr = 0.1 * head_lr` is mathematically exact.
    - _Dropping last batch whenever `len < batch_size` (`drop_last = true`)_: Rejected because on small datasets (iPhone `~2,500` train taps), dropping up to `31` samples wastes data; skipping ONLY `len == 1` preserves `> 99.9%` of batches while completely eliminating the `B = 1` BatchNorm variance singularity.

---

## 5. Imbalance-Safe Dual-Platform & Cross-Platform Transfer (`Android -> iPhone`) Anti-Leakage Architecture (`FR-008`, `FR-009`)

- **Decision**: Preserve independent `seed = 42` `fruit_id` stratified group splits for both platforms (`Android`: `1,295` files / `1,283` unique fruits; `iPhone`: `281` files / `175` unique fruits) AND add a leak-proof, auditable cross-platform transfer workflow (`Clarification #3`, `FR-009`):
    1. **Model Artifact Provenance Metadata (`ModelBundleMetadata`, saved to `<output_stem>.meta.json`)**:
        - Every saved checkpoint `<stem>.mpk` writes a companion `<stem>.meta.json` containing:
            - `schema_version`, `architecture`, `pooling_mode`, `freq_bands`, `head_proj_dim`, `num_parameters`, `artifact_size_bytes`
            - `platform` (`"iphone"` | `"android"`), `init_mode` (`"imagenet_pretrained"` | `"cross_platform_warm_start"` | `"random_init"`), `pretrained_source`
            - `channel_norm_stats: ChannelNormStats` (`mean: [f32; 3]`, `std: [f32; 3]` computed on target `Train`)
            - `split_seed: u64`, `train_fruit_ids: Vec<u32>`, `val_fruit_ids: Vec<u32>`, `test_fruit_ids: Vec<u32>`, `excluded_fruit_ids: Vec<u32>` (sorted deduplicated lists for auditable anti-leakage verification!)
    2. **Filtered Android Source Training for Transfer (`--exclude-target-eval iphone`)**:
        - Loads iPhone metadata and runs `stratified_group_split_by_fruit` with the exact same `train_ratio`, `val_ratio`, `split_seed` (`42`) to obtain `forbidden_ids = iphone_splits.val.fruit_ids ∪ iphone_splits.test.fruit_ids`.
        - Filters `android_splits.train` to remove any Android record whose `fruit_id ∈ forbidden_ids` (while keeping Android's own `Val`/`Test` disjoint from `Train`).
        - Records `excluded_fruit_ids` and exact `train_fruit_ids` in `<android_transfer_stem>.meta.json`.
        - Leaves the standalone commercial Android model (`artifacts/durian_android.mpk`) completely untouched on the full `seed = 42` split for fair baseline comparison.
    3. **Strict Anti-Leakage Gate on `--warm-start <source_checkpoint.mpk>`**:
        - Loads `<source_checkpoint>.meta.json` (fails fast if missing or invalid).
        - Computes `overlap = source_meta.train_fruit_ids ∩ (target_val_fruit_ids ∪ target_test_fruit_ids)`.
        - If `!overlap.is_empty()`, **rejects immediately** with an explicit `anyhow::Error` reporting the exact overlapping count and guiding the user to train a filtered source model via `--exclude-target-eval iphone`.
        - If disjoint: loads `source_checkpoint`'s `backbone` weights into `model.backbone` (ignoring source `head`), initializes a clean `AcousticFusionHead` for the target platform, computes fresh `ChannelNormStats` on the target platform's `Train` split, and executes Two-Stage Fine-Tuning (`Stage 1` adapts head to iPhone acoustics, `Stage 2` gently adapts backbone with `0.1x` LR).
    4. **Post-Oversampling Loss Weights (`FR-008`)**:
        - Retain the verified post-oversampling effective class weight computation in `train_model_on_splits` (`base_w = compute_class_weights(&train_tap_counts)` after 1x/2x/3x train-only oversampling) with label smoothing `0.05`, preventing double-penalization of minority classes.

- **Rationale**:
    - Recording `train_fruit_ids` in `<stem>.meta.json` turns cross-platform anti-leakage from a manual convention into a **machine-enforced invariant** that rejects accidental loading of the unfiltered commercial Android checkpoint (`Edge Case #4`).
    - Transferring only `backbone` weights (not `head`) lets the acoustic feature extractor warm-start from `~1,200+` Android durians while letting the channel projection + physics fusion head cleanly recalibrate to iPhone's M4A/microphone frequency response and `ChannelNormStats`.

- **Alternatives Considered**:
    - _Joint multi-platform pooling (training one model on Android + iPhone combined)_: Rejected because iPhone (M4A AAC-LC) and Android (WAV PCM 48kHz) have distinct microphone frequency responses, and Phase 4 deploys platform-dedicated models (`durian_iphone.mpk` vs `durian_android.mpk`).
    - _Restricting commercial Android training to exclude iPhone Val/Test_: Rejected per Clarification #3; the commercial Android model must use the full `seed = 42` split to compare fairly against the legacy baseline.

---

## 6. End-to-End CPU Latency Budget & Criterion Benchmarks (`SC-006`, `Constitution §IV`)

- **Decision**: Update `benches/training_benchmarks.rs` to verify the new MobileNetV4-Conv-Small performance budget (`< 150 ms` for 5 taps / `< 30 ms` per tap end-to-end on developer CPU in FP32, `Clarification #5`, `SC-006`):
    - **Benchmark 1 (`model_training/mobilenetv4_forward_single_tap`)**: Benchmarks frozen `DurianMobileNetV4::forward` on `[1, 3, 128, 128]` + `[1, 4]` on `Device::flex()`.
    - **Benchmark 2 (`model_training/e2e_5_tap_inference_fp32`)**: Benchmarks the complete 5-tap inference pipeline on `Device::flex()` — 5x `extract_tap_features` (`~2 ms * 5 = 10 ms`) + 5x `build_3ch_spectrogram` + Z-score normalization (`< 1 ms`) + batched `[5, 3, 128, 128]` `DurianMobileNetV4::forward_proba` + `aggregate_recording_probabilities` — verifying total wall-clock latency `< 150 ms` (`< 30 ms/tap`).
    - Note: Batched `[5, 3, 128, 128]` inference (or sequential 5x `[1, 3, 128, 128]`) will both be benchmarked so single-tap and 5-tap session latency are transparently tracked in Criterion.
    - Pre-allocate reusable FFT/Mel buffers where appropriate and keep `DurianMobileNetV4` frozen (`freeze()`) during inference benchmarks so `Dropout` is bypassed and `BatchNorm` uses running stats.

- **Rationale**:
    - `MobileNetV4-Conv-Small` requires only `~200M` MACs at `224x224` and **`~65M` MACs at `128x128`** (`(128/224)^2 = 0.326x` FLOPs!). On modern Apple Silicon / x86_64 CPU in release mode with `burn::backend::Flex`, `~65M` MACs executes in `~5–15 ms` per tap, leaving generous headroom under the `30 ms/tap` (`150 ms` per 5-tap check) FP32 CPU gate.

- **Alternatives Considered**:
    - _Only benchmarking `forward()` without DSP + 3-channel Delta extraction_: Rejected by Clarification #5 (`SC-006` explicitly requires measuring full end-to-end latency including 3-channel spectrogram + 4 physics features + FP32 inference for 5 taps).
