# Implementation Plan: MobileNetV4-Conv-Small Backbone Migration & Transfer Learning Pipeline

**Branch**: `004-mobilenetv4-small-backbone` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/004-mobilenetv4-small-backbone/spec.md`

## Summary

Directly migrate DurianSonic's primary acoustic classification architecture from the custom 4-layer CNN (`DurianAudioCnn`, ~408K params, `< 2.0 MB`) to the standard **MobileNetV4-Conv-Small** (`MNv4-Conv-S`, `~2.72M` total params including head, `~10.9 MB` FP32 within the new `<= 20 MB` budget) combined with the 4-dimensional acoustic physics branch, 3-channel dynamic spectrogram representation, ImageNet-1K pretrained weight loading, Two-Stage differential-LR fine-tuning, and leak-free cross-platform transfer (`Android -> iPhone`) in pure Rust using the locked `burn = "0.22.1"` crate:

1. **3-Channel Dynamic Acoustic Spectrogram & Train-Only Z-Score Normalization (`src/dsp.rs`, `src/training.rs`)**: Add symmetric temporal derivative operators (`compute_delta` with half-width `N = 2`, `build_3ch_spectrogram` yielding `[Log-Mel, Delta, Delta-Delta]` of shape `(3, 128, 128)`), compute per-channel Z-score statistics (`ChannelNormStats { mean: [f32; 3], std: [f32; 3] }`, std floored at `1e-6`) exclusively on `Train`, persist all 6 stats inside model bundle metadata (`<stem>.meta.json`) for exact `Val`/`Test`/Phase 4 mobile parity, and apply on-the-fly `SpecAugment` before 3-channel expansion so `Delta`/`Delta-Delta` remain physically consistent.
2. **Standard MobileNetV4-Conv-Small + Physics Late-Fusion Architecture (`src/model.rs`)**: Replace `ConvBlock` and `DurianAudioCnn` in the main path with `MobileNetV4Backbone` (Stem `3 -> 32`, FusedIB Stages 0–1, 12 UIB blocks across Stages 2–3 covering ExtraDW/IB/ConvNeXt, Stage 4 `128 -> 960`, configurable pooling `FreqPreserve(4)` default or `GlobalAvg` ablation, and pretrained `conv_head` `960 -> 1280` + `norm_head`) paired with `AcousticFusionHead` (compact `1x1` `channel_proj 1280 -> 128` + BN + ReLU, 4D physics branch `Linear(4 -> 32)` + `LayerNorm(32)` + ReLU, late-fusion classifier `Dropout -> Linear -> ReLU -> Dropout -> Linear(3)`).
3. **One-Time Pretrained Weight Preparation & Offline SHA-256 Verified Loader (`src/model.rs`, `src/main.rs`, `scripts/prepare_mobilenetv4_weights.sh`)**: Leverage already-locked `burn::store::{SafetensorsStore, PyTorchToBurnAdapter, BurnpackStore}` and `sha2 = "0.11.2"` (zero new Cargo dependencies) to convert public `timm/mobilenetv4_conv_small.e2400_r224_in1k` `model.safetensors` once into a local `pretrained/mobilenetv4_conv_small.burnpack` + `.manifest.json` (git-ignored). Enforce strict offline SHA-256 + 100% key/shape validation on every pretrained training run (never silently falling back to random init) while supporting explicit `--no-pretrained` ablation.
4. **Two-Stage Fine-Tuning, Differential LR & BatchNorm Safety (`src/training.rs`)**: Implement Stage 1 Head Warm-up (`backbone.freeze()` disabling gradients and BN running-stat drift; updating only `head` via `head_optim`; early stopping cannot halt during Stage 1) and Stage 2 End-to-End Fine-Tuning (`backbone.unfreeze()`, resetting early-stopping patience, partitioning `GradientsParams` by `ParamId` via `ModuleVisitor` into `backbone_optim` at `0.1x` LR and `head_optim` at `1.0x` LR with cosine decay). Skip trailing `B == 1` batches during training while evaluating `100%` of `Val`/`Test` samples under `model.clone().freeze()`.
5. **Dual-Platform & Leak-Free Cross-Platform Transfer (`Android -> iPhone`) + Direct Cutover (`src/config.rs`, `src/training.rs`, `src/main.rs`, `benches/training_benchmarks.rs`)**: Preserve independent `seed = 42` splits for standalone Android (`1,295` files) and iPhone (`281` files), add `--exclude-target-eval iphone` to produce a clean Android transfer source model, and enforce a machine-verified anti-leakage gate on `--warm-start` rejecting any checkpoint whose `train_fruit_ids` intersect target `Val/Test`. Update `configs/default.toml`, reports (`metrics.json`, `evaluation_report.md`, `confusion_matrix.*`), size budget (`<= 20 MB` FP32), and Criterion benchmarks (`< 150 ms` end-to-end for 5 taps on CPU).

## Technical Context

**Language/Version**: Rust (Edition 2021) + POSIX shell helper (`scripts/prepare_mobilenetv4_weights.sh` using `curl`)

**Primary Dependencies**: Locked workspace crates in `Cargo.toml` — `burn 0.22.1` (`std`, `optim`, `wgpu`, `flex`, `autodiff`, `store` including `safetensors 0.8.0` and `burn-pack`), `ndarray 0.17.2`, `sha2 0.11.2`, `rand 0.10.4`, `rand_chacha 0.10.0`, `clap 4.6.10`, `serde 1.0.229`, `serde_json 1.0.154`, `toml 1.2.3`, `csv 1.4.0`, `symphonia 0.6.1`, `rubato 5.1.0`, `realfft 3.5.1`, `anyhow 1.0.105`, `thiserror 2.0.21`, `tracing 0.1.44` (**zero new crates added**)

**Storage**: Local filesystem datasets (`data/metadata_android.csv` + `data/sound_android/*.wav`, `data/metadata_iphone.csv` + `data/sound_iphone/*.m4a`), git-ignored local pretrained weight package (`pretrained/mobilenetv4_conv_small.burnpack` + `.manifest.json`), configuration (`configs/default.toml`), and FP32 model bundles (`artifacts/<stem>/*.mpk` + `.meta.json` + evaluation reports)

**Testing**: `cargo test` (deterministic CPU unit and integration tests on `Device::flex()` / `Device::flex().autodiff()`, `approx 0.5.1`, `tempfile 3.27.0`) and `cargo bench --bench training_benchmarks` (`criterion 0.8.2`)

**Target Platform**: Cross-platform developer workstation & CI (macOS Apple Silicon/Intel, Linux, Windows) using `burn` `Flex` CPU and `Wgpu` GPU backends (`--device auto|gpu|cpu`), producing portable FP32 `.mpk` + `.meta.json` model bundles ready for Phase 4 iOS/Android quantization & mobile inference

**Project Type**: Rust Library + CLI + Criterion Benchmark Suite (`src/lib.rs`, `src/dsp.rs`, `src/config.rs`, `src/model.rs`, `src/training.rs`, `src/main.rs`, `benches/training_benchmarks.rs`)

**Performance Goals**:

- **Android Accuracy (`SC-004`)**: Recording-Level Macro F1-Score `>= 0.85` and Balanced Accuracy `>= 0.85` on the held-out `Test` split (`1,295` recordings, `seed = 42`).
- **iPhone Accuracy (`SC-005`)**: Recording-Level Macro F1-Score `>= 0.80` standalone (target `>= 0.85` with `Android -> iPhone` transfer) and `Critical FP Ripe Rate < 10%` pre-calibration (up from legacy baseline `0.5587` Macro F1).
- **Model Footprint (`FR-010`, `SC-006`)**: FP32 `.mpk` checkpoint `<= 20.0 MB` (~`2.72M` params, `~10.9 MB` FP32; Phase 4 quantized target `<= 6.0 MB`).
- **End-to-End CPU Latency (`SC-006`, `Clarification #5`)**: Complete 5-tap FP32 pipeline (5x `extract_tap_features` + 3-channel `Delta`/`Delta-Delta` + Z-score + `DurianMobileNetV4::forward_proba` + Entropy aggregation) `< 150 ms` total (`< 30 ms` per tap) on developer CPU (`Device::flex()`).

**Constraints**:

- **Zero Data Leakage (`FR-008`, `FR-009`, `SC-003`)**: Disjoint `fruit_id` partitions across `Train`/`Val`/`Test` for single-platform runs, AND machine-enforced zero overlap between source `train_fruit_ids` and target `val_fruit_ids ∪ test_fruit_ids` on cross-platform `--warm-start`.
- **Offline Training & Strict Pretrained Integrity (`FR-004`)**: No runtime network calls during training or tests; SHA-256 verification and strict 100% key/shape matching with explicit failure on missing/corrupt weights (no silent fallback to random init); no large binaries in Git.
- **Physical Acoustic Integrity (`FR-008`, `Constitution §III`)**: Physically valid augmentations only (onset jitter, Gaussian SNR noise, spectral tilt, symmetric SpecAugment computed prior to Delta/Delta-Delta); zero Pitch Shifting or Time Stretching.
- **Constitutional Compliance**: Strict TDD Red-Green-Refactor (`§II`), 100% emoji-free code/comments/CLI output (`§I`), no decorative separators (`§V`), explicit `Result` error handling without unguarded `unwrap()`/`expect()` in library code (`§I`), Criterion benchmarks (`§IV`), and clean `cargo clippy --all-targets -- -D warnings` + `cargo fmt --check`.

**Scale/Scope**: Direct replacement of the primary model across `src/model.rs`, `src/dsp.rs`, `src/config.rs`, `src/training.rs`, `src/main.rs`, `configs/default.toml`, `benches/training_benchmarks.rs`, `.gitignore`, and `scripts/prepare_mobilenetv4_weights.sh`, training across `1,295` Android WAV recordings (`1,283` unique fruits) and `281` iPhone M4A recordings (`175` unique fruits) over up to `80` epochs (`batch_size = 32`, `stage1_epochs = 5`, `early_stopping_patience = 15`).

## Constitution Check

_GATE: Must pass before Phase 0 research. Re-check after Phase 1 design._

| Constitutional Principle               | Pre-Research Status | Post-Design Status | Compliance Evidence                                                                                                                                                                                                                                                                                                                                                      |
| :------------------------------------- | :------------------ | :----------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I. Clean Code Excellence**           | PASS                | PASS               | Direct cutover removes legacy 4-layer CNN path instead of piling bypass flags; 100% emoji-free code, comments, and CLI output; explicit `anyhow::Result` / `ConfigError` propagation for pretrained SHA-256 checks, SafeTensors mapping, and cross-platform anti-leakage audits; zero unguarded `unwrap()`/`expect()` in library modules.                                |
| **II. Test-First Development**         | PASS                | PASS               | Failing TDD unit and integration tests specified before implementation for 3-channel Delta/Delta-Delta + Z-score, `MobileNetV4Backbone` + `DurianMobileNetV4` (`FreqPreserve(4)` & `GlobalAvg`, `128x128` & `224x224`), strict pretrained loader + failure cases, Two-Stage freeze/unfreeze + differential LR + `B==1` guard, and cross-platform anti-leakage rejection. |
| **III. Audio Quality Standards**       | PASS                | PASS               | `compute_delta` uses standard symmetric weighted time regression (`N=2`, edge-replicated, zero NaN on silence); Z-score uses `STD_FLOOR = 1e-6`; on-the-fly `SpecAugment` runs before 3-channel Delta expansion; Pitch Shift and Time Stretch remain strictly prohibited.                                                                                                |
| **IV. Performance Requirements**       | PASS                | PASS               | `MobileNetV4-Conv-Small` requires only `~65M` MACs at `128x128` (~`2.72M` params, `~10.9 MB` FP32 `<= 20 MB`); on-the-fly 3-channel collation avoids 3x RAM expansion (`~1.5 GB` vs `4.5 GB` on Android); Criterion benchmarks measure both single-tap forward and end-to-end 5-tap FP32 latency (`< 150 ms`).                                                           |
| **V. Documentation & Maintainability** | PASS                | PASS               | Rustdoc with runnable examples on all new/updated public structs and functions; concise `//` rationale comments without decorative separators (`===`, `---`); explicit paper citation (Qin et al., 2024, arXiv:2404.10518) on `MobileNetV4Backbone`; `docs/` updated during cutover.                                                                                     |

## Project Structure

### Documentation (this feature)

```text
specs/004-mobilenetv4-small-backbone/
├── plan.md                                  # This file (/speckit-plan command output)
├── research.md                              # Phase 0 architecture, Burn 0.22.1 & transfer learning research
├── data-model.md                            # Phase 1 entities, MobileNetV4 layer table, metadata & state machines
├── quickstart.md                            # Phase 1 runnable setup, validation, benchmark & training guide
├── contracts/
│   └── mobilenetv4-training-and-cli.md      # Phase 1 public Rust API, artifact & CLI contracts
├── checklists/
│   └── requirements.md                      # Specification quality checklist (all passing)
└── tasks.md                                 # Phase 2 task breakdown (/speckit-tasks command - NOT created here)
```

### Source Code (repository root)

```text
Cargo.toml                                   # Unchanged locked dependencies (burn 0.22.1 w/ store+safetensors, sha2, ndarray, clap)
.gitignore                                   # Updated: ignore pretrained/ binary weights
Makefile                                     # Updated: add prepare-backbone & transfer-iphone helper targets
configs/
└── default.toml                             # Updated: MobileNetV4-Conv-Small defaults, 3ch input, two-stage schedule, <= 20 MB budget
scripts/
└── prepare_mobilenetv4_weights.sh           # NEW: reproducible one-time HuggingFace SafeTensors download + prepare-backbone wrapper
pretrained/                                  # Git-ignored local directory created by prepare-backbone
├── mobilenetv4_conv_small.burnpack          # Burn-native FP32 pretrained backbone weights (~10 MB)
└── mobilenetv4_conv_small.manifest.json     # SHA-256 + tensor-count integrity manifest
artifacts/                                   # Git-ignored training outputs (legacy baseline reports retained for comparison)
├── durian_android/                          # Commercial Android model (.mpk + .meta.json + reports)
├── durian_iphone/                           # Standalone iPhone model (.mpk + .meta.json + reports)
├── durian_android_for_iphone_transfer/      # Filtered Android transfer source (.mpk + .meta.json)
└── durian_iphone_transfer/                  # Warm-started iPhone model (.mpk + .meta.json + reports)
src/
├── lib.rs                                   # Existing module exports (augment, config, dataset, dsp, model, training)
├── config.rs                                # Updated: ModelConfig & TrainingConfig MobileNetV4 + Two-Stage + <= 20 MB fields
├── dataset.rs                               # Preserved Phase 1 anti-leakage splitter + SHA-256 utility (reused for manifests)
├── dsp.rs                                   # Extended: compute_delta, build_3ch_spectrogram, ChannelNormStats, normalize_3ch_spectrogram
├── augment.rs                               # Preserved physically valid augmentations (applied before 3-channel expansion)
├── model.rs                                 # Replaced: MobileNetV4Backbone, AcousticFusionHead, DurianMobileNetV4, PoolingMode, pretrained loader & bundle metadata
├── training.rs                              # Updated: ChannelNormStats train-only fit, 3ch collation, Two-Stage differential-LR loop, B==1 guard, cross-platform transfer anti-leakage, enriched reports
└── main.rs                                  # Updated: prepare-backbone subcommand, extended train flags, <= 20 MB budget reporting
benches/
└── training_benchmarks.rs                   # Updated: DurianMobileNetV4 single-tap forward + end-to-end 5-tap FP32 CPU latency benchmarks
docs/
├── TECHNICAL_DESIGN.md                      # Updated during cutover to document MobileNetV4-Conv-Small architecture
└── phases/
    └── PHASE_3_MODEL_AND_TRAINING.md        # Updated during cutover to reflect MobileNetV4-Conv-Small & Two-Stage Transfer Learning
```

**Structure Decision**: Retain the clean single-crate Rust library + CLI + Criterion benchmark layout in `src/` and `benches/`, adding only `scripts/prepare_mobilenetv4_weights.sh` for the one-time online fetch step so the Rust crate itself requires zero network crates and remains 100% offline-runnable during training and testing.

## Implementation Architecture & Phases

### Phase A: 3-Channel Dynamic Spectrogram & Train-Only Z-Score Normalization (`src/dsp.rs`, `src/config.rs`)

Covers `FR-003`, `FR-010`, `FR-012`, `US-2`, `US-5`.

1. **TDD Red Phase**:
    - Write unit tests in `src/dsp.rs` verifying `compute_delta` exact numerical output against hand-computed `N = 2` regression (`denom = 10.0`), zero output on constant/silent spectrograms, `build_3ch_spectrogram` shape `(3, 128, 128)` with channel `0 == log_mel`, and `normalize_3ch_spectrogram` with `ChannelNormStats::STD_FLOOR = 1e-6` producing zero `NaN`/`Inf` even on degenerate zero-variance inputs.
    - Write unit tests in `src/config.rs` validating new MobileNetV4 defaults (`architecture = "mobilenetv4_conv_small"`, `input_channels = 3`, `pooling_mode = "freq_preserve"`, `freq_bands = 4`, `head_proj_dim = 128`, `max_model_size_bytes = 20_000_000`, `stage1_epochs = 5`, `backbone_lr_multiplier = 0.1`), invalid value rejections (e.g., `input_height` not divisible by 32, `batch_size < 2`, `backbone_lr_multiplier <= 0.0`), and backward compatibility with legacy 2-section TOML configs via `#[serde(default)]`.
2. **TDD Green & Refactor Phase**:
    - Implement `compute_delta`, `build_3ch_spectrogram`, `ChannelNormStats`, and `normalize_3ch_spectrogram` in `src/dsp.rs`.
    - Update `ModelConfig`, `TrainingConfig`, validation logic in `src/config.rs`, and `configs/default.toml`.

### Phase B: MobileNetV4-Conv-Small Backbone, Physics Late Fusion & Pretrained Weight Package (`src/model.rs`, `scripts/prepare_mobilenetv4_weights.sh`)

Covers `FR-001`, `FR-002`, `FR-004`, `FR-005`, `FR-010`, `US-1`, `US-3`, `SC-001`, `SC-002`.

1. **TDD Red Phase**:
    - Write unit tests in `src/model.rs` covering:
        - `ConvBnAct`, `FusedInvertedBottleneck`, and `UniversalInvertedBottleneck` (ExtraDW, IB, ConvNeXt variants; stride-2 downsampling and stride-1 residual skip shapes).
        - `MobileNetV4Backbone` forward shapes on both `[B, 3, 128, 128]` and `[B, 3, 224, 224]` for `PoolingMode::FreqPreserve { freq_bands: 4 }` (`[B, 1280, 4, 1]`) and `PoolingMode::GlobalAvg` (`[B, 1280, 1, 1]`).
        - `DurianMobileNetV4` forward & `forward_proba` simplex (`B = 1, 4, 7`), silent (`0.0`) and extreme input numerical stability, deterministic inference after `.freeze()`, parameter count sanity (`~2.5M–3.2M`), and `.mpk` + `.meta.json` bundle round-trip (`< 1e-6` logit parity, file size `<= 20_000_000` bytes).
        - Pretrained weight loader verification: saving a synthetic `MobileNetV4Backbone` `.burnpack` + `.manifest.json` and confirming 100% weight match on load; explicit error (no silent fallback) when file is missing, manifest is missing, SHA-256 is tampered, or tensors are incomplete/mismatched.
2. **TDD Green & Refactor Phase**:
    - Replace legacy `ConvBlock`/`DurianAudioCnn` in `src/model.rs` with `PoolingMode`, `BackboneInitMode`, `PretrainedManifest`, `ModelBundleMetadata`, `ConvBnAct`, `FusedInvertedBottleneck`, `UniversalInvertedBottleneck`, `MobileNetV4Backbone`, `AcousticFusionHead`, and `DurianMobileNetV4`.
    - Implement `MobileNetV4Backbone::prepare_from_safetensors` (with `SafetensorsStore` + `PyTorchToBurnAdapter` + `KeyRemapper` + strict `allow_partial(false)` check + SHA-256 manifest emission) and `load_pretrained_package`.
    - Add `scripts/prepare_mobilenetv4_weights.sh` and ignore `pretrained/` in `.gitignore`.

### Phase C: Two-Stage Differential-LR Fine-Tuning, BatchNorm Safety & Cross-Platform Transfer (`src/training.rs`)

Covers `FR-003`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `FR-011`, `FR-012`, `US-3`, `US-4`, `SC-002`, `SC-003`.

1. **TDD Red Phase**:
    - Write unit tests in `src/training.rs` covering:
        - `compute_channel_norm_stats` accuracy and zero-variance `STD_FLOOR` safety on `Train` samples only.
        - `collate_tap_batch` producing `[B, 3, 128, 128]` Z-score normalized tensors and verifying on-the-fly `SpecAugment` updates `Delta` & `Delta-Delta` consistently.
        - Two-Stage training verification: Stage 1 keeps `model.backbone` weights and `BatchNorm` running stats strictly invariant while `model.head` weights update; Stage 2 unfreezes `model.backbone`, updates both `backbone` (`0.1x` LR) and `head` (`1.0x` LR) via dual `AdamW`, reduces loss without gradient divergence, and resets early stopping patience at Stage 2 entry.
        - Single-sample trailing batch guard: training with `N = 5`, `batch_size = 4` (trailing `B = 1` chunk) succeeds without NaN/BatchNorm failure, while validation/test evaluates `100%` of samples including `B = 1` tail batches.
        - Cross-platform anti-leakage: `verify_cross_platform_anti_leakage` passes when `source.train_fruit_ids ∩ (target_val ∪ target_test) == ∅` and returns explicit `Err` when even `1` `fruit_id` overlaps; `--exclude-target-eval` filtering removes all target `Val`/`Test` fruits from source `Train`.
        - Updated report exports verifying `metrics.json`, `evaluation_report.md`, and `confusion_matrix.csv` include `architecture`, `pooling_mode`, `init_mode`, `num_parameters`, `artifact_size_bytes`, and `channel_norm_stats`.
2. **TDD Green & Refactor Phase**:
    - Implement `TrainingOptions`, `compute_channel_norm_stats`, 3-channel `collate_tap_batch`, `split_gradients_by_backbone` (`ModuleVisitor`), `verify_cross_platform_anti_leakage`, Two-Stage `train_model_on_splits`, `run_platform_training`, and enriched report/bundle serialization in `src/training.rs`.

### Phase D: CLI Cutover, Criterion Benchmarks & Documentation Governance (`src/main.rs`, `benches/training_benchmarks.rs`, `Makefile`, `docs/`)

Covers `FR-001`, `FR-004`, `FR-005`, `FR-009`, `FR-010`, `FR-011`, `US-5`, `SC-006`, `SC-007`.

1. **TDD Red & Implementation Phase**:
    - Add `Commands::PrepareBackbone` and extend `Commands::Train` (`--pretrained-path`, `--no-pretrained`, `--warm-start`, `--exclude-target-eval`, `--pooling`) in `src/main.rs` with CLI parser unit tests and conflict checks (`--no-pretrained` + `--warm-start`, self-exclusion).
    - Replace `< 2.0 MB` console pass/fail assertion in `src/main.rs` with `<= config.model.max_model_size_bytes` (`<= 20.00 MB FP32`).
    - Update `benches/training_benchmarks.rs` with `mobilenetv4_forward_single_tap` and `e2e_5_tap_inference_fp32` benchmarks verifying `< 150 ms` total (`< 30 ms/tap`) on CPU.
    - Update `Makefile` with `prepare-backbone`, `train-android-transfer-source`, and `train-iphone-transfer` targets, and update `docs/TECHNICAL_DESIGN.md` & `docs/phases/PHASE_3_MODEL_AND_TRAINING.md` to reflect MobileNetV4-Conv-Small as the active standard.
    - Run full constitutional verification gates: `cargo test`, `cargo bench --bench training_benchmarks -- --test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all -- --check`.

## Complexity Tracking

No constitutional violations exist. All components build directly on the locked `burn = "0.22.1"` crate (`burn-store` with `safetensors 0.8.0` and `BurnpackStore` already in `Cargo.lock`) and existing workspace dependencies (`sha2`, `ndarray`, `clap`, `serde`) without adding new external Rust crates.
