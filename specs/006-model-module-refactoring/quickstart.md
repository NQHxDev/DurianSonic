# Quickstart Validation Guide: Model Module Refactoring

**Feature**: `006-model-module-refactoring`
**Date**: 2026-12-20
**References**: [data-model.md](./data-model.md) | [contracts/model-public-api.md](./contracts/model-public-api.md)

This guide defines the runnable end-to-end validation steps to capture the pre-refactoring baseline and verify all acceptance criteria (`SC-001` through `SC-008`) after decomposing `src/model.rs` into `src/model/`.

---

## Prerequisites & Measurement Environment

- Stable Rust toolchain (`rustc` + `cargo` 1.70+, verified on `rustc 1.100.1`), `rustfmt`, and `clippy`.
- Python 3 (cross-platform: macOS, Linux, Windows — used for `scripts/verify_model_modules.py`, build timing, and JSON/metadata equality checks).
- Clean working tree on branch `006-model-module-refactoring`.
- **Host Consistency Rule (`SC-001`, `SC-008`)**: Capture pre-refactoring and post-refactoring incremental build times and Criterion benchmarks on the **same host machine**, same power state (AC power), and idle background load after warming the Cargo build cache.

---

## Step 1: Capture Pre-Refactoring Baseline (Before Editing `src/model.rs`)

### 1.1 Record Baseline Git Commit & Passing Test Count (`SC-002`)

```bash
BASELINE_COMMIT=$(git rev-parse HEAD)
echo "$BASELINE_COMMIT" > /tmp/durian_006_baseline_commit.txt
python3 -c '
import json, re, subprocess
from pathlib import Path

proc = subprocess.run(["cargo", "test", "--all"], capture_output=True, text=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr)
assert proc.returncode == 0, "Baseline cargo test --all failed"
suites = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", proc.stdout)
assert suites, "No cargo test summary lines found"
total_passed = sum(int(p) for p, _, _ in suites)
total_failed = sum(int(f) for _, f, _ in suites)
total_ignored = sum(int(i) for _, _, i in suites)
assert total_failed == 0, f"Unexpected failures: {total_failed}"
summary = {"passed": total_passed, "failed": total_failed, "ignored": total_ignored, "suites": len(suites)}
Path("/tmp/durian_006_baseline_tests.json").write_text(json.dumps(summary, indent=2))
print("BASELINE_TEST_COUNT =", summary)
'
```

Expected outcome:

- `0` failures across all `cargo test --all` suites: library unit tests (`src/model.rs` contributes 33 `#[test]` functions), CLI binary tests (`src/main.rs`), integration tests (`tests/integration_test.rs`), and rustdoc doctests (`src/model.rs` contributes 3 doctest blocks: 2 runnable + 1 `no_run`, which Cargo reports under `passed` after compilation).
- `BASELINE_TEST_COUNT` is defined as the exact sum of `passed` counts across every `test result: ok.` suite line (with `0` failed and `total_ignored` recorded in `/tmp/durian_006_baseline_tests.json` to assert zero ignored-count drift post-refactoring). Note: CI's existing `test` job runs `cargo test --all-targets` (which skips doctests), so the new permanent CI `doc` job enforces `cargo test --doc` + `cargo doc -D warnings`.

### 1.2 Capture Criterion Benchmark Baseline (`SC-008`, `Constitution §IV`)

```bash
cargo bench --bench training_benchmarks -- --save-baseline durian006_pre
```

Expected outcome: All benchmarks (including `model_training/forward_pass`) compile and execute with exit code `0`, saving baseline `durian006_pre`.

### 1.3 Capture Warm Incremental Build-Time Baseline (`SC-001`)

Warm the Cargo build cache first, then measure the median of 3 consecutive warm runs after a **minimal functional edit** inside leaf Layer 3 `AcousticFusionHead::new` (chosen to represent the primary day-to-day model edit without cascading recompilation of unrelated lower layers; reverted cleanly after each iteration). If single-run spread `(max - min) / median` exceeds `10%` due to host jitter, allow at most **1 clean idle-host re-run**:

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, time
from pathlib import Path

target = Path("src/model.rs")
needle = "let dropout2 = DropoutConfig::new(dropout * 0.5).init();"
def bench(cmd):
    orig = target.read_text(encoding="utf-8")
    assert needle in orig, f"Needle not found in {target}"
    for attempt in range(2):
        times = []
        for i in range(1, 4):
            patched = orig.replace(
                needle,
                f"let dropout2 = DropoutConfig::new(dropout * (0.5 + {i}e-9_f64)).init();",
                1,
            )
            target.write_text(patched, encoding="utf-8")
            try:
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                times.append(time.perf_counter() - t0)
            finally:
                target.write_text(orig, encoding="utf-8")
        med = statistics.median(times)
        spread = (max(times) - min(times)) / med if med > 0 else 0.0
        print(
            cmd,
            f"attempt={attempt + 1}",
            "runs:",
            [round(x, 3) for x in times],
            "median:",
            round(med, 3),
            f"spread: {spread:.1%}",
        )
        if spread <= 0.10 or attempt == 1:
            return med
        print(f"Jitter detected ({spread:.1%} > 10%), running 1 clean idle-host retry for {cmd}...")

baseline = {
    "check_median_sec": bench(["cargo", "check", "--all-targets"]),
    "release_median_sec": bench(["cargo", "build", "--release"]),
}
Path("/tmp/durian_006_baseline_build.json").write_text(json.dumps(baseline, indent=2))
print("Saved baseline medians to /tmp/durian_006_baseline_build.json")
'
```

Expected outcome: Baseline medians saved to `/tmp/durian_006_baseline_build.json` and `src/model.rs` left completely clean.

### 1.4 Capture Pre-Refactoring Deterministic Artifacts (`FR-005`, `SC-003`)

Create the temporary standalone Cargo example `examples/durian_006_model_parity_driver.rs` implementing the 3 modes specified in [contracts/model-public-api.md](./contracts/model-public-api.md) §4 (`export`, `verify-and-export`, `verify-reverse`) — never added to `Cargo.toml` or `tests/` — and export baseline artifacts on deterministic CPU (`Device::flex()`, `dropout = 0.0`, `.freeze()`):

```bash
rm -rf /tmp/durian_006_pre /tmp/durian_006_post
cargo run --release --example durian_006_model_parity_driver -- \
  --mode export \
  --out-dir /tmp/durian_006_pre
```

Expected outcome: `/tmp/durian_006_pre/` contains:

- `mnv4_bundle.mpk`, `mnv4_bundle.meta.json`, `mobilenetv4_logits.json`, `mobilenetv4_proba.json`
- `legacy_cnn.mpk`, `legacy_cnn_logits.json`, `legacy_cnn_proba.json`
- `synthetic_timm.safetensors`, `pretrained.burnpack`, `pretrained.manifest.json`, `pretrained_logits.json` (with `applied_tensors.len() == 230` and `0` `NaN`/`Inf` values)

---

## Step 2: Verify Architectural Audit Fails Red Before Refactoring (`Constitution §II`)

After creating `scripts/verify_model_modules.py` (per [contracts/model-public-api.md](./contracts/model-public-api.md) §3), run it against the monolith:

```bash
python3 scripts/verify_model_modules.py
```

Expected outcome: Exits with code **`1`** (Red), reporting `GATE-LAYOUT` failure (`src/model/` does not exist, `src/model.rs` still exists).

---

## Step 3: Post-Refactoring Verification (After Splitting `src/model.rs` → `src/model/`)

### 3.1 Run Permanent 5-Gate Architectural Audit (`FR-007`, `FR-011`, `SC-005`, `SC-006`)

```bash
python3 scripts/verify_model_modules.py
python3 scripts/verify_training_modules.py
make arch-audit
```

Expected outcome: Exits with code **`0`** (Green) — `0` layout violations, every file under `src/model/` has `<= 500` physical production lines, `0` `pub mod` / `pub(crate)` / glob leaks, exact 14-symbol public interface parity, all 4 mandatory doc sections present in `src/model/mod.rs`, `0` cycles (production & test), `0` upward/same-layer edges, complete `legacy_cnn.rs` isolation, and `0` hygiene violations.

### 3.2 Run Full Test Suite, Isolated Submodule Tests, Formatting, Lint & Rustdoc (`SC-002`, `SC-004`)

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
cargo test --doc
python3 -c '
import json, re, subprocess
from pathlib import Path

baseline = json.loads(Path("/tmp/durian_006_baseline_tests.json").read_text(encoding="utf-8"))
proc = subprocess.run(["cargo", "test", "--all"], capture_output=True, text=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr)
assert proc.returncode == 0, "FAIL [GATE-TESTS] cargo test --all | delta=nonzero exit | remediation=Fix failing tests."
suites = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", proc.stdout)
post = {
    "passed": sum(int(p) for p, _, _ in suites),
    "failed": sum(int(f) for _, f, _ in suites),
    "ignored": sum(int(i) for _, _, i in suites),
}
post_failed = post["failed"]
post_passed = post["passed"]
base_passed = baseline["passed"]
post_ignored = post["ignored"]
base_ignored = baseline["ignored"]
assert post_failed == 0, f"FAIL [GATE-TESTS] cargo test --all | delta={post_failed} failed | remediation=Fix failing tests."
assert post_passed == base_passed, (
    f"FAIL [GATE-TESTS] cargo test --all | delta={post_passed - base_passed:+d} passed "
    f"({post_passed} vs {base_passed}) | remediation=Keep exact baseline test count (0 added/removed)."
)
assert post_ignored == base_ignored, (
    f"FAIL [GATE-TESTS] cargo test --all | delta={post_ignored - base_ignored:+d} ignored | "
    f"remediation=Do not alter ignored test count."
)
print("PASS: Exact BASELINE_TEST_COUNT match:", post)
'
rm -f /tmp/durian_006_baseline_tests.json
```

Verify isolated per-submodule test execution (`US-4`) and indirect-coverage traceability (`data-model.md` §4.1):

```bash
cargo test --lib model::blocks::tests
cargo test --lib model::backbone::tests
cargo test --lib model::pretrained::tests
cargo test --lib model::mobilenetv4::tests
cargo test --lib model::legacy_cnn::tests
```

Expected outcome:

- All checks pass with exit code `0` and zero warnings (matching both `model-arch-audit` and the new permanent CI `doc` job).
- `cargo test --all` passes 100% of tests with exact summed `passed == BASELINE_TEST_COUNT`, `0` failed, and unchanged `ignored` count (33/33 model unit tests relocated across the 5 submodules: 5 + 4 + 9 + 11 + 4 = 33).

### 3.3 Run Bidirectional Deterministic Parity & 230-Tensor Conversion Gate (`FR-005`, `SC-003`)

1. **Forward (`pre -> post`) verification & post-refactoring artifact export**:

```bash
cargo run --release --example durian_006_model_parity_driver -- \
  --mode verify-and-export \
  --baseline-dir /tmp/durian_006_pre \
  --out-dir /tmp/durian_006_post
```

1. **True Reverse (`post -> pre`) verification against the pre-refactoring baseline checkout**:

```bash
BASELINE_COMMIT=$(cat /tmp/durian_006_baseline_commit.txt)
git worktree add --detach /tmp/durian_006_baseline_wt "$BASELINE_COMMIT"
cp examples/durian_006_model_parity_driver.rs /tmp/durian_006_baseline_wt/examples/

(
  cd /tmp/durian_006_baseline_wt
  cargo run --release --example durian_006_model_parity_driver -- \
    --mode verify-reverse \
    --baseline-dir /tmp/durian_006_pre \
    --post-dir /tmp/durian_006_post
)
```

1. **Clean up temporary driver, worktree, and temp artifacts**:

```bash
git worktree remove --force /tmp/durian_006_baseline_wt
rm -f examples/durian_006_model_parity_driver.rs
rm -rf /tmp/durian_006_pre /tmp/durian_006_post /tmp/durian_006_baseline_commit.txt
```

Expected outcome: Both `verify-and-export` (`pre -> post`, writing `/tmp/durian_006_post/{mnv4_bundle.mpk, mnv4_bundle.meta.json, legacy_cnn.mpk, pretrained.burnpack, pretrained.manifest.json}`) and `verify-reverse` (`post -> pre`, loading post-refactoring artifacts on the baseline checkout, deserializing `/tmp/durian_006_post/mnv4_bundle.meta.json` to compare all 22 fields against `/tmp/durian_006_pre/mnv4_bundle.meta.json`, and confirming pre-refactoring `save_bundle` produces identical 22-field metadata) exit `0` — confirming `0` non-finite (`NaN`/`Inf`) values, max absolute delta `<= 1e-6` on **both** raw logits and `forward_proba` outputs for `DurianMobileNetV4` and `DurianAudioCnn` (plus `MobileNetV4Backbone` feature outputs), exact un-normalized field-for-field equality across all 22 `ModelBundleMetadata` fields (including `artifact_size_bytes`) and `PretrainedManifest` fields (including `package_filename = "pretrained.burnpack"` and `applied_tensors.len() == 230`), and zero partial files on corrupt safetensors failure. Any violation fails closed with exit code `1` and `FAIL [GATE-PARITY] <subject> | delta=<metric_delta> | remediation=<fix>`.

### 3.4 Verify Warm Incremental Build-Time Non-Regression (`FR-006`, `SC-001`)

Warm the build cache on the refactored tree, then repeat the exact minimal functional edit inside leaf Layer 3 `src/model/mobilenetv4.rs` and assert `<= +5%` vs `/tmp/durian_006_baseline_build.json` (if single-run spread `(max - min) / median` exceeds `10%`, run at most 1 clean idle-host retry):

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, sys, time
from pathlib import Path

baseline = json.loads(Path("/tmp/durian_006_baseline_build.json").read_text(encoding="utf-8"))
target = Path("src/model/mobilenetv4.rs")
needle = "let dropout2 = DropoutConfig::new(dropout * 0.5).init();"
def bench(cmd):
    orig = target.read_text(encoding="utf-8")
    assert needle in orig, f"Needle not found in {target}"
    for attempt in range(2):
        times = []
        for i in range(1, 4):
            patched = orig.replace(
                needle,
                f"let dropout2 = DropoutConfig::new(dropout * (0.5 + {i}e-9_f64)).init();",
                1,
            )
            target.write_text(patched, encoding="utf-8")
            try:
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                times.append(time.perf_counter() - t0)
            finally:
                target.write_text(orig, encoding="utf-8")
        med = statistics.median(times)
        spread = (max(times) - min(times)) / med if med > 0 else 0.0
        if spread <= 0.10 or attempt == 1:
            return med
        print(f"Jitter detected ({spread:.1%} > 10%), running 1 clean idle-host retry for {cmd}...")

post_check = bench(["cargo", "check", "--all-targets"])
post_rel = bench(["cargo", "build", "--release"])
base_check = baseline["check_median_sec"]
base_rel = baseline["release_median_sec"]
check_delta = (post_check - base_check) / base_check * 100.0
rel_delta = (post_rel - base_rel) / base_rel * 100.0
print(f"check:   baseline={base_check:.3f}s post={post_check:.3f}s delta={check_delta:+.2f}%")
print(f"release: baseline={base_rel:.3f}s post={post_rel:.3f}s delta={rel_delta:+.2f}%")
failed = False
if check_delta > 5.0:
    print(f"FAIL [GATE-BUILD-TIME] cargo check --all-targets | delta={check_delta:+.2f}% (max <= +5.0%) | remediation=Inspect module graph / re-export fan-out for unnecessary recompilation.")
    failed = True
if rel_delta > 5.0:
    print(f"FAIL [GATE-BUILD-TIME] cargo build --release | delta={rel_delta:+.2f}% (max <= +5.0%) | remediation=Inspect module codegen units / inline boundaries for release build regression.")
    failed = True
if failed:
    sys.exit(1)
print("PASS: Incremental build times within <= +5% threshold")
'
rm -f /tmp/durian_006_baseline_build.json
```

### 3.5 Verify Benchmark Non-Regression (`FR-009`, `FR-011`, `SC-008`)

Criterion exits `0` even when a benchmark regresses, so execute `training_benchmarks` through the fail-closed `GATE-BENCH` Python wrapper below (compatible with Python 3.8+; enforces exit code `1` and `FAIL [GATE-BENCH]` diagnostics per `FR-011`):

```bash
python3 -c '
import json, subprocess, sys, time
from pathlib import Path

cmd = ["cargo", "bench", "--bench", "training_benchmarks", "--", "--baseline", "durian006_pre"]
criterion_root = Path("target/criterion")

def run_once(label):
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        print(
            f"FAIL [GATE-BENCH] training_benchmarks | delta=exit {proc.returncode} | "
            f"remediation=Fix benchmark build or runtime failure before merging.",
            file=sys.stderr,
        )
        sys.exit(1)
    results = []
    for est_file in sorted(criterion_root.glob("**/change/estimates.json")):
        if est_file.stat().st_mtime < started - 1.0:
            continue
        bench_name = str(est_file.relative_to(criterion_root).parent.parent)
        data = json.loads(est_file.read_text(encoding="utf-8"))
        med = data["median"]
        delta_pct = med["point_estimate"] * 100.0
        ci_low_pct = med["confidence_interval"]["lower_bound"] * 100.0
        sig_regressed = ci_low_pct > 0.0 and delta_pct > 0.0
        results.append((bench_name, delta_pct, sig_regressed))
        print(f"[{label}] {bench_name}: median_delta={delta_pct:+.2f}% (ci_low={ci_low_pct:+.2f}%)")
    if not results:
        print(
            "FAIL [GATE-BENCH] training_benchmarks | delta=0 change estimates found | "
            "remediation=Ensure baseline durian006_pre was saved before running comparison.",
            file=sys.stderr,
        )
        sys.exit(1)
    return results

initial = run_once("initial")
hard_fail = [(n, d) for n, d, _ in initial if d > 5.0]
sub5_flagged = [(n, d) for n, d, sig in initial if sig and d <= 5.0]

if hard_fail:
    for name, delta in hard_fail:
        print(
            f"FAIL [GATE-BENCH] {name} | delta={delta:+.2f}% (max <= +5.0%) | "
            f"remediation=Profile hot path and check inline/module boundaries.",
            file=sys.stderr,
        )
    sys.exit(1)

if sub5_flagged:
    print("Sub-5% statistically flagged shift detected; running 1 clean idle-host confirmation run...")
    confirmed = run_once("confirm")
    confirm_fail = [(n, d) for n, d, _ in confirmed if d > 5.0]
    if confirm_fail:
        for name, delta in confirm_fail:
            print(
                f"FAIL [GATE-BENCH] {name} | delta={delta:+.2f}% (max <= +5.0%) | "
                f"remediation=Profile hot path and check inline/module boundaries.",
                file=sys.stderr,
            )
        sys.exit(1)
    print("PASS: Idle-host confirmation median deltas all <= +5.0% (overrides sub-5% noise flags).")
else:
    print("PASS: Zero benchmarks regressed beyond noise.")
'
```

Expected outcome & precedence rule:

- **Primary Pass**: Exits `0` with zero benchmarks flagged as regressed (`p < 0.05` / positive change confidence interval) and all median deltas `<= +5.0%`.
- **Idle-Host Confirmation Precedence**: If the initial run flags a sub-5% shift as statistically significant (`ci_low > 0` with median delta `<= +5.0%`), the wrapper executes **1 clean idle-host confirmation run** on AC power. A confirmed median delta `<= +5.0%` **overrides** the sub-5% statistical-significance noise flag and exits `0` (**PASS**). Any confirmed median regression `> +5.0%` (or non-zero benchmark exit / missing baseline) fails closed with exit code `1` and `FAIL [GATE-BENCH] <benchmark_name> | delta=<+X.XX%> (max <= +5.0%) | remediation=Profile hot path and check inline/module boundaries.`.

### 3.6 Verify Zero Unintended Diffs on External Callers & Manifests (`SC-004`)

```bash
git status --short
git diff --stat -- Cargo.toml Cargo.lock src/lib.rs src/main.rs src/config.rs src/dataset.rs src/dsp.rs src/augment.rs src/training/ tests/ benches/ examples/
```

Expected outcome: Empty diff across `Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`, `src/config.rs`, `src/dataset.rs`, `src/dsp.rs`, `src/augment.rs`, `src/training/`, `tests/`, `benches/`, and `examples/`. Only `src/model/` (replacing `src/model.rs`), `scripts/verify_model_modules.py`, `.github/workflows/ci.yml`, and `Makefile` (plus `specs/006-model-module-refactoring/` docs) are modified.
