# Quickstart Validation Guide: Timestamped Training Run Isolation

**Feature**: `008-timestamped-training-runs`
**References**: [spec.md](./spec.md) | [data-model.md](./data-model.md) | [contracts/training-run-artifacts.md](./contracts/training-run-artifacts.md)

## Prerequisites

- Rust toolchain (`rustc` / `cargo` Edition 2021)
- Python 3 (for architectural audit script `scripts/verify_training_modules.py`)
- Project repository root (`/Users/anhjkr/Developer/DurianSonic`)
- For CLI end-to-end training runs on real data: verified dataset under `data/` and pretrained weights (or a fast custom config with `epochs = 2`, `use_pretrained = false`)

---

## 1. Automated Unit, Integration & Architectural Quality Gates

Run the full test and quality verification suite:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
cargo test --doc
python3 scripts/verify_training_modules.py
python3 scripts/verify_model_modules.py
python3 scripts/verify_dsp_modules.py
cargo bench --bench training_benchmarks
```

**Expected Outcomes**:

- All existing unit, integration, CLI, and doc tests pass unmodified (`SC-003`).
- New unit tests in `src/training/run_dir.rs`, `src/training/trainer.rs`, `src/training/pipeline.rs`, `src/training/reports.rs`, and `src/main.rs` pass, verifying:
    - `YYYY-MM-DD_HH-MM-SS` local formatting and `_01`/`_02` same-second collision handling (`FR-001`..`FR-003`, `SC-005`).
    - Immediate fail-fast error on unwritable/invalid target paths (`FR-004`).
    - `config_snapshot.toml` round-trip via `Config::from_file` and complete `run_context.json` fields (`FR-008`).
    - Single-best-checkpoint pruning without deleting pre-existing checkpoints from other runs (`FR-012`).
    - Atomic `latest_run.json` creation only on completed default runs; unchanged on failure/interruption and custom `--output` runs (`FR-006`, `FR-009`, `FR-010`, `SC-004`).
    - Warm-start resolution for platform root, `latest_run.json`, and direct `.mpk` paths, plus actionable failures on missing/malformed/traversal references (`FR-013`).
    - Strict propagation of report/SVG/PNG/metadata export errors (`FR-010`).
- `scripts/verify_training_modules.py` exits with `0` (all 5 gates PASS, max production lines `<= 800`, 38 exact public symbols, 0 cycles).
- `cargo bench --bench training_benchmarks` completes with zero statistically significant regression across `gradient_descent`, `learning_rate_schedules`, `model_training/forward_pass` (`< 8.0 ms/tap`), `dsp_pipeline/dsp_extract_tap_features` (`< 4.0 ms/tap`), and `dsp_pipeline/dsp_extract_tap_impulses` (`Constitution §IV`).

---

## 2. End-to-End CLI Validation Scenarios

### Scenario A: Consecutive Default Timestamped Runs & Legacy Preservation (US-1, US-2, US-3)

1. Record existing legacy files in `artifacts/durian_android/`:

    ```bash
    ls -la artifacts/durian_android/
    ```

2. Run a default Android training session (using a fast config if validating quickly):

    ```bash
    cargo run --release -- train --platform android --device cpu --config configs/default.toml
    ```

3. Run a second default Android training session immediately after:

    ```bash
    cargo run --release -- train --platform android --device cpu --config configs/default.toml
    ```

**Expected Outcomes**:

- Before training starts, stdout prints `Run Directory: artifacts/durian_android/<YYYY-MM-DD_HH-MM-SS>` (and `<...>_01` if started in the same second).
- Two distinct chronologically sortable folders exist under `artifacts/durian_android/`.
- Every pre-existing root-level legacy file in `artifacts/durian_android/` remains untouched (`FR-007`).
- Each timestamped folder contains:
    - `config_snapshot.toml` (directly usable with `--config <run_dir>/config_snapshot.toml`)
    - `run_context.json` matching [contracts/training-run-artifacts.md](./contracts/training-run-artifacts.md) Section 3.2
    - Exactly ONE `model_epoch_<best>.mpk` file (`FR-012`) and matching `model_epoch_<best>.meta.json`
    - All 7 report artifacts (`confusion_matrix.csv`, `confusion_matrix.png`, `confusion_matrix.svg`, `evaluation_report.md`, `metrics.json`, `test_predictions.csv`, `training_history.csv`) with accurate Android platform identity (`FR-011`).
- `artifacts/durian_android/latest_run.json` points to the second completed run's folder, best checkpoint, metadata, and metrics (`FR-009`).

### Scenario B: Explicit Custom `--output` Path Isolation (US-2)

```bash
cargo run --release -- train --platform android --device cpu --output /tmp/durian_custom_exp
```

**Expected Outcomes**:

- Artifacts are written directly into `/tmp/durian_custom_exp/` with NO automatic timestamp subfolder (`FR-006`).
- `artifacts/durian_android/latest_run.json` is NOT created or modified (even if `--output artifacts/durian_android/manual_exp` is used).
- `evaluation_report.md`, `metrics.json`, `model_epoch_<best>.meta.json`, and `run_context.json` accurately record Android despite the custom directory name not containing `"android"` (`FR-011`).

### Scenario C: Interrupted Run Does Not Overwrite `latest_run.json` (US-4)

1. Capture `artifacts/durian_android/latest_run.json` content after a completed default run.
2. Start a new default run (`cargo run --release -- train --platform android --device cpu`) and interrupt it with `Ctrl+C` after Epoch 1 saves a checkpoint.

**Expected Outcomes**:

- The interrupted run's timestamped folder contains `config_snapshot.toml`, `run_context.json`, and the saved best checkpoint prior to cancellation (with no final reports or `.meta.json`).
- Previously completed run folders and `artifacts/durian_android/latest_run.json` are completely unchanged (`FR-010`, `SC-004`).

### Scenario D: Cross-Platform Warm-Start Auto-Resolution (US-4, FR-013)

1. Train an Android leak-free source run:

    ```bash
    cargo run --release -- train --platform android --exclude-target-eval iphone --device cpu
    ```

2. Launch iPhone warm-start pointing to the Android artifact root (or `artifacts/durian_android/latest_run.json`):

    ```bash
    cargo run --release -- train --platform iphone --warm-start artifacts/durian_android --device cpu
    ```

3. Verify failure path against an empty directory with no completed run:

    ```bash
    mkdir -p /tmp/durian_empty_root
    cargo run --release -- train --platform iphone --warm-start /tmp/durian_empty_root --device cpu
    ```

**Expected Outcomes**:

- Step 2 prints the exact resolved checkpoint path inside the latest completed Android timestamped folder, passes cross-platform anti-leakage verification against its `.meta.json`, records both `warm_start_input` and `resolved_warm_start_checkpoint` in the new iPhone run's `run_context.json`, and completes training.
- Step 3 fails immediately before dataset loading or training with a clear, actionable error explaining that `latest_run.json` is missing and suggesting completing a default run or passing a direct `.mpk` path.

### Scenario E: Reproducibility from Frozen `config_snapshot.toml` (US-3)

```bash
cargo run --release -- train --platform android --config artifacts/durian_android/<run_id>/config_snapshot.toml --device cpu
```

**Expected Outcomes**:

- `Config::from_file` loads and validates `config_snapshot.toml` without error and launches a new isolated timestamped run with identical hyperparameters.
