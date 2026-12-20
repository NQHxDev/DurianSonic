---
description: 'Actionable, dependency-ordered task list for MobileNetV4-Conv-Small Backbone Migration & Transfer Learning Pipeline'
---

# Tasks: MobileNetV4-Conv-Small Backbone Migration & Transfer Learning Pipeline

**Input**: Design documents from `/specs/004-mobilenetv4-small-backbone/`

**Prerequisites**: `plan.md` (required), `spec.md` (required for user stories), `research.md`, `data-model.md`, `contracts/mobilenetv4-training-and-cli.md`, `quickstart.md`

**Tests**: Required by DurianSonic Constitution (`§II. Test-First Development`, NON-NEGOTIABLE) and `plan.md`. Every feature phase follows strict Red-Green-Refactor (write failing tests first, verify they fail, implement minimal passing code, refactor).

**Organization**: Tasks are grouped by user story (`US1`–`US5`) to enable independent implementation, verification, and incremental delivery.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`, `[US4]`, `[US5]`)
- Exact file paths are included in every task description

## Path Conventions

Single-crate Rust library + CLI + Criterion benchmark repository at root:

- Library & CLI: `src/` (`src/lib.rs`, `src/config.rs`, `src/dsp.rs`, `src/model.rs`, `src/training.rs`, `src/main.rs`)
- Configuration & Scripts: `configs/default.toml`, `scripts/prepare_mobilenetv4_weights.sh`, `Makefile`, `.gitignore`
- Benchmarks, Examples & Docs: `benches/training_benchmarks.rs`, `examples/config_demo.rs`, `docs/TECHNICAL_DESIGN.md`, `docs/phases/PHASE_3_MODEL_AND_TRAINING.md`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Prepare repository hygiene and verify locked workspace dependencies before modifying code.

- [x] T001 Add `pretrained/` to `.gitignore` so large binary weight packages (`mobilenetv4_conv_small.burnpack`, raw `.safetensors`, and manifests) are never tracked in Git
- [x] T002 [P] Verify locked dependencies (`burn 0.22.1` with `store` / `safetensors`, `sha2 0.11.2`, `ndarray 0.17.2`, `clap 4.6.10`) in `Cargo.toml` and confirm clean baseline compilation with `cargo check --all-targets`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Establish shared configuration schema (`ModelConfig`, `TrainingConfig`, `configs/default.toml`) and shared 3-channel normalization value type (`ChannelNormStats`) required by all user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T003 Write failing TDD unit tests in `src/config.rs` verifying `ModelConfig` defaults (`architecture = "mobilenetv4_conv_small"`, `input_channels = 3`, `input_height = 128`, `input_width = 128`, `pooling_mode = "freq_preserve"`, `freq_bands = 4`, `head_proj_dim = 128`, `physics_features_dim = 4`, `num_classes = 3`, `dropout = 0.3`, `use_pretrained = true`, `pretrained_path = "pretrained/mobilenetv4_conv_small.burnpack"`, `max_model_size_bytes = 20_000_000`), `TrainingConfig` defaults (`epochs = 80`, `batch_size = 32`, `learning_rate = 0.001`, `weight_decay = 0.0001`, `label_smoothing = 0.05`, `early_stopping_patience = 15`, `stage1_epochs = 5`, `stage1_learning_rate = 0.001`, `backbone_lr_multiplier = 0.1`, `stage2_min_epochs = 5`), rejection of invalid field constraints, and backward-compatible parsing of legacy 2-section TOML configs via `#[serde(default)]`
- [x] T004 [P] Write failing TDD unit tests in `src/dsp.rs` for `ChannelNormStats` verifying `ChannelNormStats::STD_FLOOR == 1e-6`, `ChannelNormStats::identity()` (`mean = [0.0; 3]`, `std = [1.0; 3]`), `validate()` accepting finite `mean` and finite `std` with each element `>= 1e-6`, and `validate()` rejecting `NaN`/`Infinity` or any `std[c] < 1e-6`
- [x] T005 Update `ModelConfig`, `TrainingConfig`, `Config::default()`, and `Config::validate()` in `src/config.rs` (quoting exact constraints: `architecture == "mobilenetv4_conv_small"`, `input_channels == 3`, `input_height >= 32` divisible by `32`, `input_width >= 32` divisible by `32`, `pooling_mode` in `{"freq_preserve", "global_avg"}`, `1 <= freq_bands <= input_height / 32`, `head_proj_dim > 0`, `physics_features_dim > 0`, `num_classes >= 2`, finite `0.0 <= dropout < 1.0`, non-empty `pretrained_path` when `use_pretrained == true`, `max_model_size_bytes > 0`, `epochs > 0`, `batch_size >= 2`, finite `0.0 < learning_rate < 1.0`, finite `weight_decay >= 0.0`, finite `0.0 <= label_smoothing < 1.0`, `early_stopping_patience > 0`, `stage1_epochs <= epochs`, finite `0.0 < stage1_learning_rate < 1.0`, finite `0.0 < backbone_lr_multiplier <= 1.0`, `stage2_min_epochs`), retaining `#[serde(default)]` for backward compatibility and adding rustdoc examples
- [x] T006 [P] Implement `ChannelNormStats` (`pub mean: [f32; 3]`, `pub std: [f32; 3]`, `STD_FLOOR = 1e-6`, `identity()`, `validate()`) with `Serialize`/`Deserialize` and rustdoc examples in `src/dsp.rs`
- [x] T007 Update `configs/default.toml` to MobileNetV4-Conv-Small defaults (`architecture = "mobilenetv4_conv_small"`, `input_channels = 3`, `input_height = 128`, `input_width = 128`, `pooling_mode = "freq_preserve"`, `freq_bands = 4`, `head_proj_dim = 128`, `use_pretrained = true`, `pretrained_path = "pretrained/mobilenetv4_conv_small.burnpack"`, `max_model_size_bytes = 20_000_000`, `epochs = 80`, `batch_size = 32`, `learning_rate = 0.001`, `stage1_epochs = 5`, `stage1_learning_rate = 0.001`, `backbone_lr_multiplier = 0.1`, `stage2_min_epochs = 5`, `early_stopping_patience = 15`) so `Config::load_default()` passes validation

**Checkpoint**: Foundation ready — `cargo test --lib config` and `cargo test --lib dsp` pass; user story implementation can begin in parallel.

---

## Phase 3: User Story 1 - Standard MobileNetV4-Conv-Small Acoustic Classification Model with Physics Fusion (Priority: P1) 🎯 MVP

**Goal**: Implement the complete standard `MobileNetV4-Conv-Small` (`MNv4-Conv-S`) convolutional backbone paired with `AcousticFusionHead` (`DurianMobileNetV4`), supporting `FreqPreserve(4)` (default) and `GlobalAvg` (ablation), `128x128` and `224x224` spatial resolutions, 4D physics late fusion, deterministic frozen evaluation, and `.mpk` + `.meta.json` bundle persistence within `<= 20 MB` FP32.

**Independent Test**: Instantiate `DurianMobileNetV4` (`FreqPreserve(4)` and `GlobalAvg`), run `forward` and `forward_proba` across batch sizes `B = 1, 4, 7` on `[B, 3, 128, 128]` (and `[B, 3, 224, 224]`) plus `[B, 4]` physics vectors including silent (`0.0`) and extreme-amplitude inputs; verify `[B, 3]` probability simplex sums to `1.0` within `< 1e-5`, zero `NaN`/`Infinity`, deterministic repeated frozen eval (`< 1e-6`), parameter count `~2.5M–3.2M`, and `.mpk` + `.meta.json` round-trip (`< 1e-6` logit parity, file size `<= 20_000_000` bytes).

### Tests for User Story 1 (TDD Red) ⚠️

> **NOTE: Write these tests FIRST and verify they FAIL before implementing production code.**

- [x] T008 [US1] Write unit tests in `src/model.rs` verifying building-block shapes and finite outputs for `ConvBnAct`, `FusedInvertedBottleneck` (`EdgeResidual`), and `UniversalInvertedBottleneck` (`ExtraDW`, `IB`, `ConvNeXt` variants; stride-2 spatial downsampling without skip vs stride-1 residual skip when `in_ch == out_ch`)
- [x] T009 [US1] Write unit tests in `src/model.rs` verifying `MobileNetV4Backbone` forward output shapes on `[B, 3, 128, 128]` and `[B, 3, 224, 224]` for both `PoolingMode::FreqPreserve { freq_bands: 4 }` (`[B, 1280, 4, 1]`) and `PoolingMode::GlobalAvg` (`[B, 1280, 1, 1]`), plus backbone parameter count check (`~2.49M`)
- [x] T010 [US1] Write unit tests in `src/model.rs` verifying `DurianMobileNetV4::new`, `from_config`, `forward`, `forward_proba` (batch sizes `B = 1, 4, 7`, rows in `[0.0, 1.0]` summing to `1.0 ± 1e-5`), numerical stability on all-zero silent and extreme-amplitude inputs (zero `NaN`/`Infinity`), deterministic inference under `.freeze()` (`< 1e-6`), total parameter count (`~2.5M–3.2M`), and `save_mpk` / `load_mpk` / `save_bundle` round-trip (`< 1e-6` logit parity, `.mpk` size `<= 20_000_000` bytes without `< 2.0 MB` rejection, `.meta.json` schema_version `2` fields verified)

### Implementation for User Story 1 (TDD Green)

- [x] T011 [US1] Implement `PoolingMode` (`FreqPreserve { freq_bands: usize }`, `GlobalAvg`), `BackboneInitMode` (`ImagenetPretrained`, `CrossPlatformWarmStart`, `RandomInit`), `PretrainedManifest` (`format_version`, `architecture`, `source_repo`, `source_filename`, `source_sha256`, `package_filename`, `package_sha256`, `num_parameters`, `applied_tensors`), `ModelBundleMetadata` (`schema_version = 2` and all fields from `data-model.md §4.3`), `ConvBnAct`, `FusedInvertedBottleneck`, and `UniversalInvertedBottleneck` (all convs `bias = false`; optional linear `dw_start` + `pw_exp` + ReLU + optional `dw_mid` + ReLU + linear `pw_proj` + conditional residual skip) with rustdoc examples in `src/model.rs`
- [x] T012 [US1] Implement `MobileNetV4Backbone` in `src/model.rs` following the exact `MNv4-Conv-S` Table 10 stage specification (`conv_stem` `3->32 s=2`, `stage0` FusedIB `32->32->32 s=2`, `stage1` FusedIB `32->96->64 s=2`, `stage2` 6 UIB blocks `64->96`, `stage3` 6 UIB blocks `96->128`, `stage4` `128->960 1x1`, configurable `AdaptiveAvgPool2d([freq_bands, 1])` / `[1, 1]`, and `conv_head` `960->1280 1x1` + `norm_head` + ReLU), including `num_params_count()` and academic citation (`Qin et al., 2024, arXiv:2404.10518`) in rustdoc
- [x] T013 [US1] Implement `AcousticFusionHead` (`1x1` `channel_proj 1280 -> head_proj_dim` + `BatchNorm` + `ReLU`, flatten `[B, head_proj_dim * F_bands]`, physics branch `Linear(4 -> 32)` + `LayerNorm(32)` + `ReLU`, late-fusion `Tensor::cat(dim=1)` -> `Dropout(dropout)` -> `Linear(fused_dim -> 128)` + `ReLU` -> `Dropout(dropout * 0.5)` -> `Linear(128 -> num_classes)`) and `DurianMobileNetV4` (`new`, `from_config`, `forward`, `forward_proba`, `num_params_count`, `freeze_backbone`, `unfreeze_backbone`, `save_mpk`, `load_mpk`, atomic `save_bundle` writing `<stem>.mpk` + `<stem>.meta.json`) with rustdoc examples in `src/model.rs`

**Checkpoint**: User Story 1 (MVP) is complete and independently verifiable via `cargo test --lib model`.

---

## Phase 4: User Story 2 - 3-Channel Dynamic Acoustic Spectrogram Representation (`Log-Mel + Delta + Delta-Delta`) (Priority: P1)

**Goal**: Extend the DSP and training batch collation pipeline to compute symmetric `Delta` and `Delta-Delta` temporal derivatives on-the-fly per batch (keeping `TapSample` 1-channel in memory), handle edge replication and degenerate/silent spectrograms safely, apply `SpecAugment` prior to 3-channel expansion, and fit/apply Train-only per-channel Z-score normalization (`ChannelNormStats`).

**Independent Test**: Run `compute_delta`, `build_3ch_spectrogram`, and `normalize_3ch_spectrogram` on `128 x 128` Log-Mel spectrograms plus degenerate (`T <= 1`, `width == 0`) and constant/silent inputs; verify exact numerical match to `N = 2` (`denom = 10.0`) edge-replicated regression, shape `(3, 128, 128)`, channel `0 == log_mel`, all-`0.0` finite outputs for degenerate/silent cases, Train-only `compute_channel_norm_stats` accuracy with `STD_FLOOR = 1e-6`, and on-the-fly `SpecAugment` consistency in `collate_tap_batch`.

### Tests for User Story 2 (TDD Red) ⚠️

> **NOTE: Write these tests FIRST and verify they FAIL before implementing production code.**

- [x] T014 [P] [US2] Write unit tests in `src/dsp.rs` verifying `compute_delta` exact numerical output against hand-computed `N = 2` (`denom = 10.0`) edge-replicated symmetric regression along axis `1`, returning all-`0.0` finite `Array2<f32>` of shape `(F, T)` when `T <= 1`, `width == 0`, or input is constant/silent; verifying `build_3ch_spectrogram` returns `[ch0, ch1, ch2]` each of shape `(128, 128)` with `ch0 == log_mel`, `ch1 == compute_delta(log_mel, 2)`, `ch2 == compute_delta(&ch1, 2)`; and verifying `normalize_3ch_spectrogram` outputs contiguous channel-first `[C, F, T]` `Vec<f32>` of length `3 * F * T` with `std[c].max(ChannelNormStats::STD_FLOOR)` yielding zero `NaN`/`Infinity` on zero-variance inputs
- [x] T015 [P] [US2] Write unit tests in `src/training.rs` verifying `compute_channel_norm_stats` computes `f64`-accumulated per-channel `mean` and `std` (floored at `1e-6`) strictly on `Train` `TapSample`s without touching `Val`/`Test`, and verifying `collate_tap_batch` preserves compact 1-channel `TapSample::mel_data` (`16,384` floats) while generating `[B, 3, 128, 128]` Z-score normalized `DurianBatch::mel_specs` on-the-fly and ensuring train-only symmetric `SpecAugment` mutates 2D `log_mel` BEFORE `build_3ch_spectrogram` so `Delta` and `Delta-Delta` match the augmented spectrogram

### Implementation for User Story 2 (TDD Green)

- [x] T016 [US2] Implement `compute_delta`, `build_3ch_spectrogram`, and `normalize_3ch_spectrogram` with documented signal characteristics and runnable rustdoc examples in `src/dsp.rs`
- [x] T017 [US2] Implement `compute_channel_norm_stats` and update `collate_tap_batch` (plus `DurianBatch` `[B, 3, H, W]` collation) in `src/training.rs` to perform on-the-fly 3-channel expansion and Z-score normalization after optional train-only `SpecAugment` (preserving 1-channel `TapSample` RAM footprint and ensuring zero Pitch Shift or Time Stretch)

**Checkpoint**: User Story 2 is complete and independently verifiable via `cargo test --lib dsp` and `cargo test --lib training`.

---

## Phase 5: User Story 3 - Pretrained Weight Initialization & Two-Stage Transfer Learning Workflow (Priority: P1)

**Goal**: Provide a reproducible one-time ImageNet-1K weight preparation pipeline (pinned immutable revision + source SHA-256 verification + temp-file cleanup + atomic write + idempotent re-run / `--force`), strict offline SHA-256 + 100% key/shape pretrained loader (zero silent fallback), explicit `--no-pretrained` random-init ablation, and Two-Stage Fine-Tuning with frozen backbone/BN in Stage 1, differential-LR (`0.1x`) dual-AdamW with cosine annealing in Stage 2, early-stopping patience reset, and `B == 1` batch protection.

**Independent Test**: Save a synthetic `MobileNetV4Backbone` `.burnpack` + `.manifest.json`, verify `load_pretrained_package` restores 100% of weights identically and returns explicit `Err` on missing file, missing manifest, wrong `architecture`/`format_version`, tampered SHA-256, or incomplete tensors; run a synthetic Two-Stage training loop verifying Stage 1 keeps backbone weights & BN running stats invariant while updating head and blocking early-stop halts, Stage 2 unfreezes backbone with `0.1x` LR and resets early-stopping patience with `stage2_min_epochs`, trailing `B == 1` training batches are skipped while `100%` of eval samples are scored, and `RandomInit` runs end-to-end from Epoch 1.

### Tests for User Story 3 (TDD Red) ⚠️

> **NOTE: Write these tests FIRST and verify they FAIL before implementing production code.**

- [x] T018 [P] [US3] Write unit tests in `src/model.rs` for `MobileNetV4Backbone::load_pretrained_package` and `prepare_from_safetensors` verifying: synthetic `.burnpack` + `.manifest.json` loads 100% of backbone parameters identically; explicit `Err` (never silently falling back to random init) on missing `.burnpack`, missing/corrupt `.manifest.json`, `format_version != 1`, `architecture != "mobilenetv4_conv_small"`, tampered SHA-256 checksum, or missing/mismatched tensor keys; and atomic write leaving no partial files on failure
- [x] T019 [P] [US3] Write unit tests in `src/training.rs` for Two-Stage Fine-Tuning in `train_model_on_splits` verifying: Stage 1 (`1..=stage1_epochs`) freezes `model.backbone` weights and `BatchNorm` running statistics while updating `model.head` via `head_optim` and never triggers early-stopping halt; Stage 2 (`(stage1_epochs + 1)..=epochs`) calls `unfreeze_backbone()`, resets `early_stopping.patience_counter = 0`, respects `stage2_min_epochs`, partitions `GradientsParams` via `ModuleVisitor` into `backbone_optim` (`head_lr * backbone_lr_multiplier`) and `head_optim` (`head_lr`) with cosine decay, reduces loss without NaN/divergence; skips trailing `B == 1` training chunks (e.g., `N = 5`, `batch_size = 4`) while evaluating `100%` of `Val`/`Test` samples under `model.clone().freeze()`; and sets effective `stage1_epochs = 0` and `backbone_lr_multiplier = 1.0` for `BackboneInitMode::RandomInit`

### Implementation for User Story 3 (TDD Green)

- [x] T020 [US3] Implement `MobileNetV4Backbone::prepare_from_safetensors` / `prepare_from_safetensors_with_source` (using `burn::store::SafetensorsStore`, `PyTorchToBurnAdapter`, `KeyRemapper` aligned to `timm/mobilenetv4_conv_small.e2400_r224_in1k`, 230/230 tensor coverage, dummy forward finiteness check, atomic write, and SHA-256 manifest generation) and strict SHA-256 + 100% tensor verification in `MobileNetV4Backbone::load_pretrained_package` in `src/model.rs`
- [x] T021 [US3] Implement `Commands::PrepareBackbone` (`--input`, `--output`, `--source-repo`, `--force`) in `src/main.rs` with idempotent skip when existing `.burnpack` + `.manifest.json` pass SHA-256 verification (overwriting atomically only when `--force` is set) and add unit tests for `prepare-backbone` CLI parsing in `src/main.rs`
- [x] T022 [P] [US3] Create `scripts/prepare_mobilenetv4_weights.sh` pinning an immutable Hugging Face revision/commit hash and reference SHA-256 for `timm/mobilenetv4_conv_small.e2400_r224_in1k/model.safetensors`, downloading via a temporary file with trap-based cleanup on network error or SHA-256 mismatch, performing idempotent skip when the local `.burnpack` + `.manifest.json` are valid (supporting `--force` overwrite), and invoking `cargo run --release -- prepare-backbone`
- [x] T023 [US3] Implement full Two-Stage Fine-Tuning in `src/model.rs` and `src/training.rs`: real `freeze_backbone()` / `unfreeze_backbone()` via Burn 0.22.1 `Module::freeze()` / `Module::unfreeze()` (freezing both gradients and `BatchNorm` running statistics in Stage 1), Stage 1 head-only training with `stage1_learning_rate`, Stage 2 dual-`AdamW` differential LR (`backbone_lr = head_lr * backbone_lr_multiplier`, `head_lr` cosine annealing) via `GradientsParams::from_module(&mut grads, &model.backbone)` / `&model.head`, `RandomInit` single-stage bypass (`stage1_epochs = 0`, `backbone_lr_multiplier = 1.0`), trailing `B == 1` batch skipping, patience reset on stage transition, and stage-aware early stopping (blocked in Stage 1, respects `stage2_min_epochs`)

**Checkpoint**: User Story 3 is complete — ImageNet-1K weight preparation, strict offline SHA-256 loader, and full Two-Stage Fine-Tuning with dual-`AdamW` differential learning rates are implemented and verified by automated tests.

---

## Phase 6: User Story 4 - Imbalance-Safe Dual-Platform & Cross-Platform Transfer Training (Priority: P2)

**Goal**: Support standalone `seed = 42` dual-platform training (`Android` `1,295` files & `iPhone` `281` files) and machine-verified leak-free cross-platform transfer (`Android -> iPhone`) via `--exclude-target-eval` and `--warm-start`, preserving post-oversampling class weight balancing and enriching all dual-level evaluation reports and artifact bundles.

**Independent Test**: Verify `DurianMobileNetV4::load_backbone_from_checkpoint` loads only source `backbone` weights while preserving fresh `AcousticFusionHead` weights; verify `verify_cross_platform_anti_leakage` passes when `source.train_fruit_ids ∩ (target_val ∪ target_test) == ∅` and fails explicitly on any overlap; verify `--exclude-target-eval` removes all target `Val`/`Test` `fruit_id`s from source `Train` and records `excluded_fruit_ids` in `<stem>.meta.json`; verify post-oversampling class weights remain un-compounded and `metrics.json`, `evaluation_report.md`, and `confusion_matrix.csv` include full architecture, init mode, parameter count, artifact size, and `ChannelNormStats`.

### Tests for User Story 4 (TDD Red) ⚠️

> **NOTE: Write these tests FIRST and verify they FAIL before implementing production code.**

- [x] T024 [P] [US4] Write unit tests in `src/model.rs` verifying `DurianMobileNetV4::load_backbone_from_checkpoint` loads `backbone` weights from a saved `.mpk` checkpoint while keeping `AcousticFusionHead` weights newly initialized, and returns explicit `Err` when the checkpoint file is missing or corrupt
- [x] T025 [P] [US4] Write unit tests in `src/training.rs` verifying: `verify_cross_platform_anti_leakage` returns `Ok(())` when `source_meta.train_fruit_ids` is disjoint from `target_val_fruit_ids ∪ target_test_fruit_ids` and returns explicit `Err` reporting overlap count when `>= 1` `fruit_id` overlaps; source `Train` split filtering for `exclude_target_eval_platform = Some(...)` removes all target `Val`/`Test` `fruit_id`s and records sorted deduplicated `train_fruit_ids`, `val_fruit_ids`, `test_fruit_ids`, and `excluded_fruit_ids` in `ModelBundleMetadata`; post-oversampling class weights (`1x/2x/3x` train-only oversampling) prevent double penalization; and exported `metrics.json`, `evaluation_report.md`, and `confusion_matrix.csv` include `architecture`, `pooling_mode`, `init_mode`, `pretrained_source`, `num_parameters`, `artifact_size_bytes`, `max_model_size_bytes`, and `channel_norm_stats`

### Implementation for User Story 4 (TDD Green)

- [x] T026 [US4] Implement `DurianMobileNetV4::load_backbone_from_checkpoint` in `src/model.rs` loading only `backbone` tensors from a verified `.mpk` checkpoint while leaving `head` cleanly initialized for the target platform
- [x] T027 [US4] Implement `verify_cross_platform_anti_leakage`, `--exclude-target-eval` target Val/Test `fruit_id` exclusion in `run_platform_training`, `--warm-start` source `.meta.json` audit + backbone transfer + target `Train` `ChannelNormStats` fitting, atomic `<stem>.mpk` + `<stem>.meta.json` bundle persistence, post-oversampling class weight preservation, and enriched dual-level (`Tap-Level` + `Recording-Level` Entropy-weighted + `Critical FP Ripe Rate`) report generation (`TrainingOutcome`, `metrics.json`, `evaluation_report.md`, `confusion_matrix.csv`) in `src/training.rs`

**Checkpoint**: User Story 4 is complete — both independent dual-platform training and leak-free `Android -> iPhone` warm-start transfer are verified by automated tests.

---

## Phase 7: User Story 5 - Complete Direct Cutover & Baseline Governance (Priority: P2)

**Goal**: Complete the direct cutover to `MobileNetV4-Conv-Small` as the sole primary architecture across CLI, model code, examples, Makefile, Criterion performance regression benchmarks (`p95 < 150 ms` for 5 taps / `< 30 ms` per tap in release mode), and all 4 mandatory documentation deliverables.

**Independent Test**: Confirm zero references to legacy `DurianAudioCnn` / `ConvBlock` remain in active execution paths, run CLI parser tests (confirming conflict errors and `<= 20.00 MB` FP32 budget output), run `cargo bench --bench training_benchmarks` (verifying `< 150 ms` 5-tap FP32 CPU latency), and verify `docs/TECHNICAL_DESIGN.md`, `docs/phases/PHASE_3_MODEL_AND_TRAINING.md`, paper citations (`Qin et al., 2024, arXiv:2404.10518`), and rustdoc examples are complete.

### Tests for User Story 5 (TDD Red) ⚠️

> **NOTE: Write these tests FIRST and verify they FAIL before implementing production code.**

- [ ] T028 [P] [US5] Write unit tests in `src/main.rs` verifying `Commands::Train` flag parsing (`--pretrained-path`, `--no-pretrained`, `--warm-start`, `--exclude-target-eval`, `--pooling`), immediate conflict errors (`--no-pretrained` + `--warm-start`, `--exclude-target-eval == --platform`, invalid `--pooling` value), and emoji-free validation/summary messages

### Implementation for User Story 5 (TDD Green)

- [ ] T029 [US5] Extend `Commands::Train` and `train_command` in `src/main.rs` with `--pretrained-path`, `--no-pretrained`, `--warm-start`, `--exclude-target-eval`, and `--pooling` flags, enforce conflict rules (exit code `1`), construct `TrainingOptions`, call `run_platform_training`, and replace the legacy `< 2.0 MB` console pass/fail check with `<= config.model.max_model_size_bytes` (`PASS (<= 20.00 MB FP32 budget)`) with zero emojis
- [ ] T030 [US5] Remove legacy `ConvBlock` and `DurianAudioCnn` structs and obsolete `< 2.0 MB` / 1-channel CNN tests from `src/model.rs` (completing direct cutover to `DurianMobileNetV4` with zero dead-code legacy paths)
- [ ] T031 [P] [US5] Update `examples/config_demo.rs` to demonstrate MobileNetV4-Conv-Small `ModelConfig` and Two-Stage `TrainingConfig` fields and remove legacy `hidden_layers`/`activation` mutations and Unicode/emoji markers
- [ ] T032 [P] [US5] Update `benches/training_benchmarks.rs` to benchmark frozen `DurianMobileNetV4` on `Device::flex()` with `model_training/mobilenetv4_forward_single_tap` (`[1, 3, 128, 128]` + `[1, 4]`) and `model_training/e2e_5_tap_inference_fp32` (in-memory 5-tap PCM -> 5x `extract_tap_features` -> 5x `build_3ch_spectrogram` -> `normalize_3ch_spectrogram` -> FP32 `forward_proba` -> `aggregate_recording_probabilities`), plus a release-mode latency verification gate (`>= 5` warmups, `>= 30` measured iterations, default CPU threads, reporting `median` and checking `p95 < 150 ms`)
- [ ] T033 [P] [US5] Update `Makefile` to add `prepare-backbone`, `train-android-transfer-source`, and `train-iphone-transfer` targets and remove emoji/non-ASCII markers (`✓`) per `Constitution §I`
- [ ] T034 [P] [US5] Update `docs/TECHNICAL_DESIGN.md` with the `MobileNetV4-Conv-Small` architecture (`Qin et al., 2024, arXiv:2404.10518`), 3-channel `[Log-Mel, Delta, Delta-Delta]` pipeline with Train-only Z-score metadata, `FreqPreserve(4)` + `1x1` `channel_proj` + 4D physics late fusion, Two-Stage differential-LR fine-tuning, leak-free `Android -> iPhone` transfer, and updated `<= 20 MB` FP32 / `<= 6 MB` Phase 4 quantized budgets
- [ ] T035 [P] [US5] Update `docs/phases/PHASE_3_MODEL_AND_TRAINING.md` to document the MobileNetV4-Conv-Small cutover, one-time ImageNet-1K weight preparation workflow, Two-Stage Fine-Tuning hyperparameters, cross-platform transfer commands, updated `<= 20 MB` FP32 / `p95 < 150 ms` 5-tap CPU latency criteria, and paper citation (`Qin et al., 2024, arXiv:2404.10518`)

**Checkpoint**: User Story 5 is complete — direct cutover, CLI, benchmarks, and all 4 mandatory documentation deliverables are synchronized.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Final constitutional quality-gate verification, performance regression gate execution, and `quickstart.md` end-to-end validation.

- [ ] T036 Audit all modified files (`src/config.rs`, `src/dsp.rs`, `src/model.rs`, `src/training.rs`, `src/main.rs`, `benches/training_benchmarks.rs`, `examples/config_demo.rs`) for Clean Code & Documentation compliance (`Constitution §I, §V`): zero emojis, zero decorative separators (`===`, `---`), zero unguarded `unwrap()`/`expect()` in library code, concise why-focused comments, paper citation `Qin et al., 2024, arXiv:2404.10518`, and passing `cargo test --doc` + `cargo doc --no-deps`
- [ ] T037 Run full offline quality gates in repository root: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `cargo run -- verify-dataset --config configs/default.toml --data-dir data`
- [ ] T038 Run Criterion benchmark regression gate in release mode (`cargo bench --bench training_benchmarks -- --test` and `cargo bench --bench training_benchmarks -- model_training`) in `benches/training_benchmarks.rs`, confirming `model_training/mobilenetv4_forward_single_tap` `< 30 ms` and `model_training/e2e_5_tap_inference_fp32` `p95 < 150 ms` (with `median` reported over `>= 30` iterations after `>= 5` warmups on default CPU threads)
- [ ] T039 Validate `specs/004-mobilenetv4-small-backbone/quickstart.md` end-to-end: run `./scripts/prepare_mobilenetv4_weights.sh` against real `timm/mobilenetv4_conv_small.e2400_r224_in1k` SafeTensors to confirm `0` missing keys, SHA-256 manifest verification, idempotent re-run skip, and `git status` ignoring `pretrained/`, then verify standalone Android, standalone iPhone, filtered Android -> iPhone warm-start transfer, and negative anti-leakage rejection on unfiltered Android checkpoint

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately (`T001`, `T002`)
- **Foundational (Phase 2)**: Depends on Setup completion (`T003`–`T007`) — **BLOCKS all user stories**
- **User Story 1 (Phase 3, P1 — MVP)**: Depends on Foundational (`T005`, `T006`, `T007`)
- **User Story 2 (Phase 4, P1)**: Depends on Foundational (`T005`, `T006`); can run in parallel with User Story 1 (`src/dsp.rs` is independent of `src/model.rs`)
- **User Story 3 (Phase 5, P1)**: Depends on User Story 1 (`T011`–`T013`) and User Story 2 (`T016`–`T017`)
- **User Story 4 (Phase 6, P2)**: Depends on User Story 3 (`T020`, `T023`)
- **User Story 5 (Phase 7, P2)**: Depends on User Story 4 (`T026`, `T027`) for CLI cutover and legacy removal (`T029`, `T030`); documentation and example updates (`T031`, `T033`, `T034`, `T035`) can start once contracts are stable
- **Polish (Phase 8)**: Depends on all User Stories (`T001`–`T035`) being complete

### User Story Dependency Graph

```mermaid
flowchart LR
    P1["Phase 1: Setup (T001-T002)"] --> P2["Phase 2: Foundational (T003-T007)"]
    P2 --> US1["Phase 3: US1 MobileNetV4 Model (T008-T013)"]
    P2 --> US2["Phase 4: US2 3-Channel DSP (T014-T017)"]
    US1 --> US3["Phase 5: US3 Pretrained & Two-Stage (T018-T023)"]
    US2 --> US3
    US3 --> US4["Phase 6: US4 Dual-Platform & Transfer (T024-T027)"]
    US4 --> US5["Phase 7: US5 Cutover, Benches & Docs (T028-T035)"]
    US5 --> P8["Phase 8: Polish & Gates (T036-T039)"]
```

### Within Each User Story

- TDD Red tests MUST be written and verified failing before Green implementation begins
- Building blocks / data types before composite models and services
- Library modules (`src/dsp.rs`, `src/model.rs`, `src/training.rs`) before CLI wiring (`src/main.rs`) and benchmarks (`benches/training_benchmarks.rs`)
- Each story checkpoint must leave `cargo test` green before advancing

### Parallel Opportunities

- **Phase 1**: `T001` (`.gitignore`) and `T002` (`Cargo.toml` check) can run in parallel
- **Phase 2**: `T003` (`src/config.rs` tests) + `T004` (`src/dsp.rs` `ChannelNormStats` tests) in parallel; `T005` (`src/config.rs`) + `T006` (`src/dsp.rs`) in parallel
- **Phases 3 & 4 (Cross-Story Parallelism)**: `US1` (`src/model.rs`, `T008`–`T013`) and `US2` (`src/dsp.rs` + 3-channel collation, `T014`–`T017`) touch separate modules and can execute in parallel
- **Phase 5**: `T018` (`src/model.rs` loader tests) + `T019` (`src/training.rs` Two-Stage tests) in parallel; `T022` (`scripts/prepare_mobilenetv4_weights.sh`) in parallel with `T020`–`T023`
- **Phase 6**: `T024` (`src/model.rs` warm-start tests) + `T025` (`src/training.rs` anti-leakage tests) in parallel
- **Phase 7**: `T031` (`examples/config_demo.rs`), `T032` (`benches/training_benchmarks.rs`), `T033` (`Makefile`), `T034` (`docs/TECHNICAL_DESIGN.md`), and `T035` (`docs/phases/PHASE_3_MODEL_AND_TRAINING.md`) all touch distinct files and can run in parallel once `T029`–`T030` settle

---

## Parallel Examples

### Parallel Example: Foundational (Phase 2)

```bash
# Write failing TDD tests in parallel across distinct modules:
Task T003: "Write unit tests for MobileNetV4 ModelConfig & TrainingConfig in src/config.rs"
Task T004: "Write unit tests for ChannelNormStats in src/dsp.rs"

# Implement passing code in parallel across distinct modules:
Task T005: "Update ModelConfig, TrainingConfig & validation in src/config.rs"
Task T006: "Implement ChannelNormStats in src/dsp.rs"
```

### Parallel Example: User Story 1 & User Story 2 (Phases 3 & 4)

```bash
# Developer A implements MobileNetV4-Conv-Small model (src/model.rs):
Task T008-T010: "Write failing TDD tests for MobileNetV4Backbone & DurianMobileNetV4 in src/model.rs"
Task T011-T013: "Implement MobileNetV4Backbone, AcousticFusionHead & DurianMobileNetV4 in src/model.rs"

# Developer B simultaneously implements 3-channel Delta/Delta-Delta DSP (src/dsp.rs):
Task T014: "Write failing TDD tests for compute_delta, build_3ch_spectrogram, normalize_3ch_spectrogram in src/dsp.rs"
Task T016: "Implement compute_delta, build_3ch_spectrogram, normalize_3ch_spectrogram in src/dsp.rs"
```

### Parallel Example: User Story 5 Cutover Assets (Phase 7)

```bash
# Run independent cutover file updates in parallel:
Task T031: "Update examples/config_demo.rs"
Task T032: "Update Criterion benchmarks in benches/training_benchmarks.rs"
Task T033: "Update targets and remove emojis in Makefile"
Task T034: "Update architecture documentation in docs/TECHNICAL_DESIGN.md"
Task T035: "Update Phase 3 training documentation in docs/phases/PHASE_3_MODEL_AND_TRAINING.md"
```

---

## Implementation Strategy

### MVP First (User Stories 1 + 2 + 3 Core Pipeline)

1. Complete **Phase 1: Setup** (`T001`–`T002`)
2. Complete **Phase 2: Foundational** (`T003`–`T007`) — config & `ChannelNormStats` ready
3. Complete **Phase 3: US1** (`T008`–`T013`) — **STOP and VALIDATE**: `DurianMobileNetV4` forward, simplex, and `.mpk` + `.meta.json` round-trip pass independently
4. Complete **Phase 4: US2** (`T014`–`T017`) — **STOP and VALIDATE**: 3-channel `Delta`/`Delta-Delta` + Train-only Z-score collation passes independently
5. Complete **Phase 5: US3** (`T018`–`T023`) — **STOP and VALIDATE**: ImageNet-1K weight preparation + strict offline SHA-256 loader + Two-Stage Fine-Tuning passes independently

### Incremental Delivery

1. **Increment 1 (Core Architecture MVP)**: Phases 1–3 deliver a working, testable `DurianMobileNetV4` model in `src/model.rs`
2. **Increment 2 (3-Channel Acoustic Input + Transfer Learning)**: Phases 4–5 enable end-to-end pretrained Two-Stage training on 3-channel dynamic spectrograms
3. **Increment 3 (Dual-Platform & Cross-Platform Transfer)**: Phase 6 adds leak-free `Android -> iPhone` warm-start transfer and enriched dual-level reports
4. **Increment 4 (Direct Cutover, Benchmarks & Governance)**: Phases 7–8 remove legacy `DurianAudioCnn`, enforce `<= 20 MB` FP32 & `p95 < 150 ms` 5-tap CPU latency gates, update all 4 documentation deliverables, and validate `quickstart.md`

---

## Notes

- `[P]` tasks operate on different files with no incomplete dependencies and can be executed concurrently
- `[US#]` labels trace every task back to its user story in `specs/004-mobilenetv4-small-backbone/spec.md`
- Strict TDD (`Constitution §II`): verify every Red test fails before writing the Green implementation
- Keep every commit 100% emoji-free, warning-free (`cargo clippy --all-targets -- -D warnings`), and formatted (`cargo fmt --all -- --check`)
- Never commit `pretrained/` binaries or `artifacts/` checkpoints into Git; preserve historical baseline reports in `artifacts/` for comparison
