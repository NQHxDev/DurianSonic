# Phase 1 Quickstart: MobileNetV4-Conv-Small Validation & Training Guide

**Feature**: `004-mobilenetv4-small-backbone`
**Date**: 2026-12-01
**References**: [plan.md](./plan.md) | [data-model.md](./data-model.md) | [contracts/mobilenetv4-training-and-cli.md](./contracts/mobilenetv4-training-and-cli.md)

---

## 1. Prerequisites

- Rust toolchain (Edition 2021) with `cargo`, `rustfmt`, and `clippy`.
- Verified DurianSonic datasets in `data/`:
    - `data/metadata_android.csv` + `data/sound_android/` (`1,295` `.wav` files, `1,283` unique `fruit_id`s)
    - `data/metadata_iphone.csv` + `data/sound_iphone/` (`281` `.m4a` files, `175` unique `fruit_id`s)
- Network access **only once** for Step 2 (preparing the local MobileNetV4-Conv-Small ImageNet-1K weight package). All subsequent training, evaluation, and tests run 100% offline.

---

## 2. One-Time Pretrained Backbone Preparation

Download `timm/mobilenetv4_conv_small.e2400_r224_in1k/model.safetensors`, verify 100% key and shape coverage, convert to Burn-native `.burnpack`, and generate the SHA-256 manifest:

```bash
./scripts/prepare_mobilenetv4_weights.sh
```

Or run the Rust conversion step directly against a pre-downloaded `.safetensors` file:

```bash
cargo run --release -- prepare-backbone \
  --input pretrained/raw/mobilenetv4_conv_small.safetensors \
  --output pretrained/mobilenetv4_conv_small.burnpack \
  --source-repo timm/mobilenetv4_conv_small.e2400_r224_in1k
```

**Expected Outcome**:

- Exit code `0`.
- Outputs `pretrained/mobilenetv4_conv_small.burnpack` (~`10 MB`) and `pretrained/mobilenetv4_conv_small.manifest.json` containing `package_sha256` and `applied_tensors` with `0` missing keys.
- `git status` shows `pretrained/` is ignored (no large binaries tracked in Git).

---

## 3. Dataset Integrity & Automated Test Suite Validation

Verify dataset integrity, unit tests, integration tests, formatting, and lints (all 100% offline):

```bash
# 1. Dataset integrity and zero fruit_id overlap verification
cargo run -- verify-dataset --config configs/default.toml --data-dir data

# 2. Full unit and integration test suite
cargo test

# 3. Constitutional code quality gates
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

**Expected Outcome**:

- `verify-dataset` prints `ALL CHECKS PASSED` with `0` fruit overlap for both iPhone and Android.
- `cargo test` passes 100%, covering:
    - `compute_delta`, `build_3ch_spectrogram`, and `ChannelNormStats` Z-score normalization (including silent input safety).
    - `DurianMobileNetV4` forward/probability simplex (`B = 1, 4, 7`), `128x128` and `224x224` input resolution compatibility, `FreqPreserve(4)` and `GlobalAvg` pooling modes, `.mpk` round-trip (`<= 20 MB`), and deterministic eval mode.
    - Strict pretrained package loader (exact SHA-256 verification and explicit failure on missing/corrupt/mismatched packages without silent fallback).
    - Two-Stage Fine-Tuning (frozen backbone + frozen BN stats in Stage 1; unfrozen differential LR `0.1x` in Stage 2; `B == 1` trailing training batch skipped; early stopping patience reset at Stage 2 entry).
    - Cross-platform anti-leakage gate rejecting any source checkpoint whose `train_fruit_ids` intersect target `Val/Test`.
- Zero clippy warnings and clean formatting.

---

## 4. End-to-End CPU Latency Benchmark (`SC-006`)

Verify the end-to-end 5-tap FP32 CPU pipeline latency (`< 150 ms` total / `< 30 ms` per tap):

```bash
# Quick compile & smoke verification
cargo bench --bench training_benchmarks -- --test

# Full Criterion timing run
cargo bench --bench training_benchmarks -- model_training
```

**Expected Outcome**:

- `model_training/mobilenetv4_forward_single_tap` reports single-tap FP32 inference latency well below `30 ms`.
- `model_training/e2e_5_tap_inference_fp32` (5x DSP `extract_tap_features` + 3-channel Delta/Delta-Delta + Z-score + FP32 `DurianMobileNetV4::forward_proba` + Entropy aggregation) reports mean latency **`< 150 ms`** (`< 30 ms` per tap).

---

## 5. End-to-End Platform Training Workflows

### Scenario A: Commercial Android Model (Full `seed = 42` Split)

```bash
cargo run --release -- train --platform android --device auto
```

**Expected Outcome**:

- Uses `mobilenetv4_conv_small` with ImageNet-1K pretrained backbone (`Stage 1` warm-up -> `Stage 2` differential LR fine-tuning).
- Saves `artifacts/durian_android/model_epoch_*.mpk` (`<= 20 MB`, `~10.9 MB`), companion `.meta.json` (embedding the 6 `Train` Z-score stats and `train_fruit_ids`), and full reports (`metrics.json`, `evaluation_report.md`, `confusion_matrix.csv/svg/png`, `training_history.csv`, `test_predictions.csv`).
- Target (`SC-004`): Recording-Level Macro F1 `>= 0.85` and Balanced Accuracy `>= 0.85`.

### Scenario B: Standalone iPhone Model (ImageNet-1K Pretrained)

```bash
cargo run --release -- train --platform iphone --device auto
```

**Expected Outcome**:

- Same `seed = 42` iPhone split as legacy baseline (`0.5587` Macro F1).
- Target (`SC-005`): Recording-Level Macro F1 `>= 0.80` and `Critical FP Ripe Rate < 10%`.

### Scenario C: Leak-Free Cross-Platform Transfer (`Android -> iPhone`)

```bash
# Step 1: Train filtered Android source model excluding iPhone Val/Test fruit_ids
cargo run --release -- train \
  --platform android \
  --exclude-target-eval iphone \
  --output artifacts/durian_android_for_iphone_transfer \
  --device auto

# Step 2: Warm-start iPhone model from the filtered Android checkpoint
cargo run --release -- train \
  --platform iphone \
  --warm-start artifacts/durian_android_for_iphone_transfer/model_best.mpk \
  --output artifacts/durian_iphone_transfer \
  --device auto
```

**Anti-Leakage Negative Verification**:
Passing the unfiltered commercial `artifacts/durian_android/model_best.mpk` to `--warm-start` for `--platform iphone` MUST fail immediately before Epoch 1 with an explicit anti-leakage error citing overlapping `fruit_id`s.

### Scenario D: Ablation Study (Random Init or Global Average Pooling)

```bash
# Global average pooling ablation
cargo run --release -- train --platform iphone --pooling global_avg --output artifacts/ablation_gap --device auto

# Random initialization ablation (no pretrained weights)
cargo run --release -- train --platform iphone --no-pretrained --output artifacts/ablation_random --device auto
```

**Expected Outcome**:

- `metrics.json` and `evaluation_report.md` explicitly record `pooling_mode` and `init_mode` (`"random_init"` vs `"imagenet_pretrained"` vs `"cross_platform_warm_start"`).
