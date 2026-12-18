# Quickstart Validation Guide: Training Module Refactoring

**Feature**: `005-training-module-refactoring`
**Date**: 2026-12-17
**References**: [data-model.md](./data-model.md) | [contracts/training-public-api.md](./contracts/training-public-api.md)

This guide defines the runnable end-to-end validation steps to capture the pre-refactoring baseline and prove all acceptance criteria (`SC-001` through `SC-008`) after refactoring `src/training.rs` into `src/training/`.

---

## Prerequisites & Measurement Environment (`CHK019`)

- Stable Rust toolchain (`rustc` + `cargo` 1.70+, verified on `rustc 1.100.1`)
- Python 3 (cross-platform: macOS, Linux, Windows — used for `scripts/verify_training_modules.py`, wall-clock build timing, SHA-256 hashing, and JSON structural diff so zero POSIX-only utilities like `/usr/bin/time`, `shasum`, or bash process substitution are required)
- On branch `005-training-module-refactoring` with clean working tree
- **Hardware & Environment Rule (`SC-001`)**: Capture baseline and post-refactoring incremental build timings on the **same host machine**, same OS/toolchain version, same power state (AC power), and idle background load after warming the Cargo build cache.
- Local dataset present under `data/` (for optional CLI 1-epoch smoke test)

---

## Step 1: Capture Pre-Refactoring Baseline (Before Touching `src/training.rs`)

### 1.1 Record Baseline Test Count & Pass Status (`SC-002`)

```bash
cargo test --all
```

Expected outcome:

- `0` failures across unit tests (`src/training.rs` contributes 35 tests), integration tests (`tests/integration_test.rs`), binary tests (`src/main.rs`), and rustdoc doctests.
- Record the exact total passing test count as `BASELINE_TEST_COUNT`.

### 1.2 Record Baseline Benchmark Execution (`SC-008`, `Constitution §IV`)

```bash
cargo bench --bench training_benchmarks -- --save-baseline durian005_pre
```

Expected outcome: Compiles and executes cleanly with exit code `0`, saving Criterion baseline `durian005_pre`.

### 1.3 Record Incremental Build-Time Baseline (`SC-001`, Cross-Platform)

Warm the build cache first, then time 3 consecutive runs after applying a **minimal functional edit** inside `weighted_cross_entropy_loss` (toggling a local constant expression that forces real incremental HIR/MIR recompilation, reverted via `git checkout -- src/training.rs` after each run):

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, time
from pathlib import Path

target = Path("src/training.rs")
needle = "let smooth_off_target = label_smoothing / 3.0;"
def bench(cmd):
    times = []
    orig = target.read_text()
    for i in range(1, 4):
        assert needle in orig, f"Expected needle not found in {target}: {needle}"
        target.write_text(orig.replace(needle, f"let smooth_off_target = label_smoothing / 3.0 + ({i}e-12_f32);", 1))
        try:
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            times.append(time.perf_counter() - t0)
        finally:
            target.write_text(orig)
    med = statistics.median(times)
    print(cmd, "runs:", [round(x, 3) for x in times], "median:", round(med, 3))
    return med

baseline = {
    "check_median_sec": bench(["cargo", "check", "--all-targets"]),
    "release_median_sec": bench(["cargo", "build", "--release"]),
}
Path("/tmp/durian_005_baseline_build.json").write_text(json.dumps(baseline, indent=2))
print("Saved baseline medians to /tmp/durian_005_baseline_build.json")
'
```

Expected outcome: Record the median wall-clock seconds for both `cargo check --all-targets` (`BASELINE_CHECK_SEC`) and `cargo build --release` (`BASELINE_RELEASE_SEC`) in `/tmp/durian_005_baseline_build.json`. (Clean-build timing is explicitly excluded from `FR-004`.)

### 1.4 Capture Deterministic 1-Epoch CPU Training Baseline (`SC-003`)

As specified in [contracts/training-public-api.md](./contracts/training-public-api.md) §4, create the temporary standalone Cargo example `examples/durian_005_parity_driver.rs` (auto-discovered by Cargo with zero edits to `Cargo.toml`, `Cargo.lock`, or `tests/`) targeting `train_model_on_splits` (which internally calls `export_training_reports(..., checkpoint_dir)`) on CPU (`Device::flex().autodiff()`, `seed = 42`, `epochs = 1`, `dropout = 0.0`, deterministic in-memory `DataSplits` regenerated from fixed `ChaCha8Rng::seed_from_u64(42)` without modifying `TapSample` derives, and persisted `init_model.mpk`). Both baseline and refactored runs target the **same canonical `--out-dir` (`/tmp/durian_005_run`)** so `outcome.artifact_path` embedded in `evaluation_report.md` is identical across both runs:

```bash
rm -rf /tmp/durian_005_run
cargo run --release --example durian_005_parity_driver -- \
  --fixture-dir /tmp/durian_005_fixture \
  --out-dir /tmp/durian_005_run

python3 -c '
import hashlib, json, shutil
from pathlib import Path

out = Path("/tmp/durian_005_run")
files = [
    "best_model.mpk",
    "confusion_matrix.csv",
    "training_history.csv",
    "test_predictions.csv",
    "evaluation_report.md",
    "confusion_matrix.svg",
    "confusion_matrix.png",
]
hashes = {}
for name in files:
    p = out / name
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {p}"
    hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
Path("/tmp/durian_005_baseline_hashes.json").write_text(json.dumps(hashes, indent=2))
shutil.copy2(out / "metrics.json", "/tmp/durian_005_baseline_metrics.json")
shutil.rmtree(out)
print("Baseline hashes and metrics.json snapshot recorded:", len(hashes))
'
```

Expected outcome: `/tmp/durian_005_baseline_hashes.json` (7 SHA-256 digests: `best_model.mpk` + all 6 non-JSON report files) and `/tmp/durian_005_baseline_metrics.json` are recorded, and `/tmp/durian_005_run` is cleared for the post-refactoring run.

### 1.5 Verify Architectural Audit Fails on Monolith (TDD Red Gate)

```bash
python3 scripts/verify_training_modules.py
```

Expected outcome: Exits with code `1`, reporting that `src/training.rs` exceeds the 800-line production limit and `src/training/mod.rs` does not yet exist.

---

## Step 2: Post-Refactoring Verification (After Completing `src/training/`)

### 2.1 Static Architectural Audit (`SC-004`, `SC-006`, `SC-007`)

```bash
python3 scripts/verify_training_modules.py
```

Expected outcome (exit code `0`):

- `src/training.rs` removed; 16 files present under `src/training/`
- Maximum physical production lines per file (including blank lines and comments outside `#[cfg(test)]`) `<= 800` (expected max: `pipeline.rs` ~585 lines)
- `0` `pub mod` declarations in `src/training/mod.rs` and `0` `pub(crate)` internal helper leaks
- Exact `27 / 27` public symbol set equality via explicit `pub use` (zero missing AND zero unintended extra exports, matching [contracts/training-public-api.md](./contracts/training-public-api.md))
- All 4 mandatory overview documentation sections present in `src/training/mod.rs` (`FR-010`)
- `0` intra-module dependency cycles, `0` upward or same-layer production violations across the 7-layer DAG (`Layers 0..=6`), and `0` `visualization/` import boundary violations
- `0` wildcard sibling imports, `0` emojis, `0` decorative separators
- Script wired into the repository CI / pre-merge workflow for ongoing governance (`FR-005`, `SC-007`)

_(Optional cross-check if `cargo-modules` is installed: `cargo modules dependencies --lib --no-externs --no-sysroot` shows no cycles within `durian_sonic::training`.)_

### 2.2 Full Test Suite & Isolated Submodule Test Execution (`SC-002`, `US-3`)

```bash
# Verify 100% test suite parity (exact == BASELINE_TEST_COUNT)
cargo test --all

# Verify fast isolated in-harness test execution (< 100 ms in cargo test's "finished in 0.XXs" line)
# Scoped to pure-logic submodules: types, optim, loss, aggregation, metrics, batch
cargo test --lib training::types::tests::
cargo test --lib training::optim::tests::
cargo test --lib training::loss::tests::
cargo test --lib training::aggregation::tests::
cargo test --lib training::metrics::tests::
cargo test --lib training::batch::tests::
```

Expected outcome:

- `cargo test --all` passes with `0` failures and exact total passing test count `== BASELINE_TEST_COUNT` (all 35 relocated unit tests verbatim + external tests + doctests; zero tests added or removed).
- Each pure-logic submodule command reports in-harness execution duration (`finished in 0.XXs`, excluding compilation/process startup) `< 0.10s` without loading datasets or initializing neural models.

### 2.3 Benchmark Execution & External Consumer Non-Modification Check (`SC-004`, `SC-008`, `Constitution §IV`)

```bash
cargo bench --bench training_benchmarks -- --baseline durian005_pre
git diff --name-only -- src/lib.rs src/main.rs benches/ tests/ Cargo.toml Cargo.lock
```

Expected outcome:

- Benchmarks compile and execute cleanly with exit code `0`, with zero benchmarks flagged by Criterion as `Performance has regressed` beyond the statistical noise threshold (or confirmed median delta `<= +5%` on idle-host re-run) against `durian005_pre`.
- `git diff` returns empty output (zero modifications to external consumers, external tests, benchmarks, or dependencies).

### 2.4 Quality Gates (`Constitution Pre-Merge Gates`, `FR-002`)

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
```

Expected outcome: All three commands exit with code `0` and zero warnings (confirming zero broken intra-doc links after relocation).

### 2.5 Bit-Identical 1-Epoch CPU Training & Report Artifacts Parity (`SC-003`, `FR-011`, Cross-Platform)

Re-run the identical fixed-seed 1-epoch CPU deterministic driver after refactoring against the same `/tmp/durian_005_fixture` and the **same canonical `--out-dir /tmp/durian_005_run`**, compare SHA-256 hashes of `best_model.mpk` + all 6 non-JSON report files AND structural equality of non-volatile `metrics.json` (printing exact JSON key paths and before/after values on failure per `FR-011`), then remove the temporary driver and temporary parity files:

```bash
rm -rf /tmp/durian_005_run
cargo run --release --example durian_005_parity_driver -- \
  --fixture-dir /tmp/durian_005_fixture \
  --out-dir /tmp/durian_005_run

python3 -c '
import hashlib, json, sys
from pathlib import Path

def diff_json(a, b, path="root"):
    diffs = []
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                diffs.append((f"{path}.{k}", "<missing>", b[k]))
            elif k not in b:
                diffs.append((f"{path}.{k}", a[k], "<missing>"))
            else:
                diffs.extend(diff_json(a[k], b[k], f"{path}.{k}"))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append((f"{path}.len", len(a), len(b)))
        for idx, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(diff_json(va, vb, f"{path}[{idx}]"))
    elif a != b:
        diffs.append((path, a, b))
    return diffs

failures = []
base_hashes = json.loads(Path("/tmp/durian_005_baseline_hashes.json").read_text())
ref_dir = Path("/tmp/durian_005_run")
for name, expected_sha in base_hashes.items():
    p = ref_dir / name
    if not p.exists() or p.stat().st_size == 0:
        failures.append(f"[GATE-PARITY] Missing or empty artifact: {p}")
        continue
    actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        failures.append(f"[GATE-PARITY] SHA-256 mismatch for {name}: baseline={expected_sha} refactored={actual_sha}")

b = json.loads(Path("/tmp/durian_005_baseline_metrics.json").read_text())
r = json.loads((ref_dir / "metrics.json").read_text())
for d in (b, r):
    d.pop("artifact_path", None)
for key_path, bv, rv in diff_json(b, r):
    failures.append(f"[GATE-PARITY] metrics.json mismatch at {key_path}: baseline={bv!r} refactored={rv!r}")

if failures:
    for msg in failures:
        print(msg, file=sys.stderr)
    print("Remediation: diff refactored submodule logic against pre-refactoring src/training.rs and re-run.", file=sys.stderr)
    sys.exit(1)
print("PASS: best_model.mpk, all 6 non-JSON reports, and non-volatile metrics.json match bit-for-bit")
'

# Mandatory cleanup of temporary validation driver and parity artifacts (retain /tmp/durian_005_baseline_build.json until Step 2.6)
rm -f examples/durian_005_parity_driver.rs
rm -rf /tmp/durian_005_fixture /tmp/durian_005_run /tmp/durian_005_baseline_hashes.json /tmp/durian_005_baseline_metrics.json
git status --short -- examples/ Cargo.toml Cargo.lock tests/
```

Expected outcome:

- Python prints `PASS: best_model.mpk, all 6 non-JSON reports, and non-volatile metrics.json match bit-for-bit`.
- `git status --short -- examples/ Cargo.toml Cargo.lock tests/` outputs nothing.

### 2.6 Incremental Build-Time Non-Regression Check (`SC-001`, `FR-011`, Cross-Platform)

Apply the identical minimal functional edit inside `src/training/loss.rs` (`weighted_cross_entropy_loss`) across 3 warm runs for `cargo check --all-targets` and `cargo build --release` on the same host machine, asserting fail-closed `<= 1.05 * baseline` against `/tmp/durian_005_baseline_build.json`:

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, sys, time
from pathlib import Path

baseline = json.loads(Path("/tmp/durian_005_baseline_build.json").read_text())
target = Path("src/training/loss.rs")
needle = "let smooth_off_target = label_smoothing / 3.0;"
def bench(cmd):
    times = []
    orig = target.read_text()
    for i in range(1, 4):
        assert needle in orig, f"Expected needle not found in {target}: {needle}"
        target.write_text(orig.replace(needle, f"let smooth_off_target = label_smoothing / 3.0 + ({i}e-12_f32);", 1))
        try:
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            times.append(time.perf_counter() - t0)
        finally:
            target.write_text(orig)
    med = statistics.median(times)
    print(cmd, "runs:", [round(x, 3) for x in times], "median:", round(med, 3))
    return med

results = {
    "check_median_sec": bench(["cargo", "check", "--all-targets"]),
    "release_median_sec": bench(["cargo", "build", "--release"]),
}
failures = []
for key, ref_med in results.items():
    base_med = baseline[key]
    delta_pct = ((ref_med - base_med) / base_med) * 100.0
    print(f"{key}: baseline={base_med:.3f}s refactored={ref_med:.3f}s delta={delta_pct:+.2f}% (limit <= +5.00%)")
    if ref_med > base_med * 1.05:
        failures.append(f"[GATE-BUILD-TIME] {key} regressed by {delta_pct:+.2f}% ({base_med:.3f}s -> {ref_med:.3f}s, limit <= +5.00%)")
if failures:
    for msg in failures:
        print(msg, file=sys.stderr)
    print("Remediation: re-run on an idle host; if regression persists, inspect cross-module coupling before merge.", file=sys.stderr)
    sys.exit(1)
print("PASS: incremental check and release build medians within <= +5.00% of baseline")
'
rm -f /tmp/durian_005_baseline_build.json
```

Expected outcome:

- `REFACTORED_CHECK_SEC <= 1.05 * BASELINE_CHECK_SEC`
- `REFACTORED_RELEASE_SEC <= 1.05 * BASELINE_RELEASE_SEC`

### 2.7 Optional End-to-End CLI Smoke Run (`--device cpu`)

Create a temporary 1-epoch config copy in `/tmp/durian_1epoch.toml` (`epochs = 1`, `stage1_epochs = 1`) and run:

```bash
cargo run --release -- train --platform iphone --device cpu --config /tmp/durian_1epoch.toml --output /tmp/durian_005_cli_smoke
```

Expected outcome: Exits with code `0`, writes `.mpk`, `.meta.json`, and all 7 report files into `/tmp/durian_005_cli_smoke/`.

---

## Step 3: Gate Failure Diagnostics & Remediation (`FR-011`)

If any gate in Step 2 fails, do NOT merge or bypass the check:

- **`verify_training_modules.py` failure**: Read the reported rule ID (`GATE-LAYOUT`, `GATE-SIZE`, `GATE-FACADE`, `GATE-ACYCLIC`, `GATE-HYGIENE`), file path, and offending edge/symbol; fix module boundary, visibility, or `mod.rs` docs and re-run.
- **Checkpoint / Report SHA-256 or `metrics.json` divergence**: Inspect the exact mismatched filename or JSON key path, diff the owning submodule against `git show HEAD:src/training.rs` for any altered floating-point operation order, RNG call, or glyph/SVG formatting, fix root cause, and re-run Step 2.5.
- **Incremental build time `> +5%` or Criterion benchmark regression**: Confirm idle-machine measurement first; if regression persists, audit cross-module generic coupling or visibility changes and resolve before merge.
- **`clippy` / `rustdoc` newly surfaced warnings**: Fix `pub(super)` visibility, unused imports, or intra-doc links without altering runtime logic until `0` warnings remain.
