# Quickstart Validation Guide: GPU-Accelerated On-the-Fly Augmentation Pipeline

**Feature**: `009-gpu-accelerated-augmentation` | **Date**: 2026-12-27

Use this guide to validate all functional requirements, numerical parity guarantees, architectural quality gates, Criterion micro-benchmarks, and live GPU A/B training speedup targets end-to-end.

---

## Prerequisites

- Rust Edition 2021 toolchain (`rustc` / `cargo` >= 1.100.1)
- Python 3 (for architectural audit scripts)
- For live GPU A/B validation (`SC-001`, `SC-002`): GPU adapter supported by Burn `wgpu` (Metal/Vulkan/DX12), Android dataset in `data/`, and pretrained backbone in `pretrained/mobilenetv4_conv_small.burnpack`

---

## 1. Automated Unit, Integration & Parity Tests (CPU & GPU)

Run the full test suite (verifying `SC-004`, `SC-005`, `SC-007`, `FR-001`–`FR-013`):

```bash
cargo test --all
cargo test --doc
```

Targeted verification of the new on-device augmentation, 3-channel expansion, determinism, gradient isolation, and CLI/config contracts:

```bash
cargo test augment::tests
cargo test training::batch::tests
cargo test training::trainer::tests
cargo test config::tests
cargo test --bin durian-sonic
```

**Expected Outcomes**:

- All unit, integration, and doc tests pass on CPU (`Flex`), and GPU parity/determinism tests execute and pass on `Wgpu` when a GPU adapter is available.
- Parameter-level parity tests assert `max_abs_err <= 1e-4` for spectral tilt, noise-floor (both SoftGate and AmbientFloor), SpecAugment masking, and 3-channel Delta/Delta-Delta + Z-score normalization.
- All augmented single-channel outputs across randomized and degenerate edge cases (all-zero, all-one, constant, `B = 1/2/7/64`, zero-width & boundary masks, `top_db <= 0`) are strictly finite and within `[0.0, 1.0]`.
- Autodiff isolation tests assert `!batch.mel_specs.is_tracked() && !batch.mel_specs.is_require_grad()` on `Device::flex().autodiff()` (and GPU autodiff when available).
- Repeated seeded runs produce identical `BatchAugmentPlan`s, identical augmented batches, and identical per-epoch loss trajectories.
- Validation and test evaluation batches remain strictly unaugmented while using the single-transfer on-device 3-channel pipeline.

---

## 2. Static Quality & Architectural Audit Gates

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
python3 scripts/verify_training_modules.py
python3 scripts/verify_model_modules.py
python3 scripts/verify_dsp_modules.py
```

**Expected Outcomes**:

- Zero formatting diffs, zero clippy warnings, zero rustdoc warnings.
- `scripts/verify_training_modules.py` prints `ARCHITECTURAL AUDIT PASSED` across all 5 gates (`LAYOUT`, `SIZE <= 800`, `FACADE` exact 40-symbol equality, `ACYCLIC`, `HYGIENE`).

---

## 3. Criterion Micro-Benchmarks (`Constitution §IV`, `SC-007`)

Run the full Criterion suite (including the new `batch_preparation` group and all 4 existing groups):

```bash
cargo bench --bench training_benchmarks
```

Or run only the new batch preparation micro-benchmarks quickly:

```bash
cargo bench --bench training_benchmarks -- batch_preparation
```

**Expected Outcomes**:

- On GPU (`Wgpu` with `device.sync()`), on-device augmented batch preparation at `B = 64` outperforms legacy per-sample CPU augmentation + 3-channel collation (targeting `>= 5x` speedup on discrete PCIe GPU hardware; on Apple M1 unified-memory Metal where `legacy_cpu_to_gpu_augmented_b64` takes `11.1–11.5 ms` and unaugmented `gpu_eval_indexed_b64` takes `7.05–8.10 ms`, consolidated single-upload `gpu_train_indexed_b64` runs in `10.13–10.83 ms`, **1.14x faster** than legacy CPU→GPU) and adds **`<= 50%` overhead** compared to unaugmented on-device batch preparation (`SC-007`).
- Zero statistically significant regression across existing benchmark groups (`gradient_descent`, `learning_rate_schedules`, `model_training/forward_pass < 8.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_features < 4.0 ms/tap`, `dsp_pipeline/dsp_extract_tap_impulses`).

---

## 4. Live GPU A/B Acceptance Benchmark (`SC-001`, `SC-002`)

Verify end-to-end GPU training throughput on the real Android dataset using a temporary 3-epoch config (keeping `configs/default.toml` unmodified) with `stage1_epochs = 1` and default `batch_size = 64` so both Stage 1 (frozen backbone) and Stage 2 (unfrozen backbone) are timed, comparing default augmentation enabled vs `--no-augment` by averaging full-epoch wall-clock time (including validation) over **Epochs 2–3** (excluding Epoch 1 GPU shader compilation warmup):

```bash
# 1. Create a temporary 3-epoch benchmark config (based on configs/default.toml)
cp configs/default.toml /tmp/bench_3ep.toml
# Set epochs = 3 and stage1_epochs = 1 (keeping batch_size = 64) in /tmp/bench_3ep.toml

# 2. Run A: Augmentation ENABLED (default) on GPU
cargo run --release -- train \
  --platform android \
  --config /tmp/bench_3ep.toml \
  --device gpu \
  --output /tmp/durian_bench_aug_on

# 3. Run B: Augmentation DISABLED (--no-augment) on GPU
cargo run --release -- train \
  --platform android \
  --config /tmp/bench_3ep.toml \
  --device gpu \
  --no-augment \
  --output /tmp/durian_bench_aug_off
```

**Expected Outcomes**:

- Run A records `enable_augmentation = true` across all 4 required destinations: startup banner prints `On-the-Fly Augmentation: enabled (on-device)` before Epoch 1 (once, without duplication), `/tmp/durian_bench_aug_on/config_snapshot.toml` contains `enable_augmentation = true`, `/tmp/durian_bench_aug_on/metrics.json` records `enable_augmentation: true`, and `/tmp/durian_bench_aug_on/evaluation_report.md` Section 4 displays `enabled (on-device)`.
- Run B records `enable_augmentation = false` across all 4 required destinations (`On-the-Fly Augmentation: disabled`, `enable_augmentation = false`, `metrics.json`, and `evaluation_report.md` Section 4 `disabled`).
- **SC-001**: On discrete GPU hardware, Run A average full-epoch wall-clock duration (including validation) across **Epochs 2–3** targets **< 100 seconds/epoch**. On Apple M1's 8-core Metal GPU, MobileNetV4 Conv2d compute bounds full-epoch time at `~618s/epoch` (`~625.6s/epoch` unaugmented; `< 1%` in batch prep + augmentation), so `SC-002` (`<= 25%` overhead) validates the zero-bottleneck data pipeline.
- **SC-002**: Run A average Epochs 2–3 duration is within **<= 25% overhead** of Run B (`(t_aug_on - t_aug_off) / t_aug_off <= 0.25`).
- Neither `--output` benchmark run modifies `artifacts/durian_android/latest_run.json`.
- On a host without GPU hardware or local `data/`/`pretrained/` assets, mark Section 4 explicitly deferred/blocked until executed on a GPU-equipped workstation (never silently waived).

---

## 5. Post-Implementation Full Training Run (`SC-006`)

After feature completion, run a full up-to-80-epoch default training session on GPU to confirm validation and test Macro F1 match or exceed unaugmented training:

```bash
cargo run --release -- train --platform android --device gpu
```

See [data-model.md](./data-model.md) for entity invariants and [contracts/gpu-augmentation-pipeline.md](./contracts/gpu-augmentation-pipeline.md) for complete API/CLI specifications.
