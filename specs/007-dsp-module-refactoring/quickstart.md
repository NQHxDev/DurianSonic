# Quickstart Validation Guide: DSP Module Refactoring

**Feature**: `007-dsp-module-refactoring`
**Date**: 2026-12-21
**References**: [data-model.md](./data-model.md) | [contracts/dsp-public-api.md](./contracts/dsp-public-api.md)

This guide defines the runnable, cross-platform (macOS, Linux, Windows) end-to-end validation steps to capture the pre-refactoring baseline and verify all acceptance criteria (`SC-001` through `SC-008`) after decomposing `src/dsp.rs` into `src/dsp/`. All scripts use Python 3 standard library APIs (`tempfile.gettempdir()`, `pathlib.Path.as_posix()`, explicit UTF-8 encoding, and `time.perf_counter()`), emit consistent 4-field diagnostics (`FAIL [<gate_id>] <subject> | delta=<metric_delta> | remediation=<actionable_fix>`, with `delta=n/a` for non-numeric violations), and guard temporary edits and detached worktrees with `try ... finally` cleanup.

---

## Mandatory Comparability Preconditions & Environment (`FR-005`, `FR-006`, `FR-009`)

- **Identical Toolchain & Profile Flags**: Pre-refactoring and post-refactoring build timings and Criterion benchmarks MUST use the exact same `rustc --version`, `cargo --version`, and Cargo profile flags (`--all-targets`, `--release`, default bench profile), enforced automatically against saved `baseline_meta.json`.
- **Host & Workload Discipline**: Capture baseline and post-refactoring incremental build timings and benchmarks on the **same idle, AC-powered host** with zero unrelated code or `Cargo.toml`/`Cargo.lock` changes between runs, after warming the Cargo build cache independently for each build profile.
- **Clean Working Tree Pre-Check**: Baseline capture MUST start from a clean working tree (`git status --porcelain` empty) so `BASELINE_COMMIT` matches the exact pre-refactoring monolith.
- **Cross-Platform Temp Directory**: All transient baseline and parity artifacts live under `Path(tempfile.gettempdir()) / "durian_007_validation"` (OS-provided temporary directory; never hardcoded `/tmp/...`, never committed to git).
- **Optional Local Audio Files (`FR-005`, `SC-003`)**: `data/sound_iphone/durian_001_unripe_iphone.m4a` and `data/sound_android/durian_001_unripe_android.wav` are evaluated **independently per file**. Relocated unit tests skip missing files via early return (reported by Cargo as `passed`, keeping `ignored` unchanged), while the parity driver skips only files absent in BOTH baseline and post-refactoring runs and fails closed on any presence or SHA-256 content drift between baseline and post-refactoring runs.

---

## Step 1: Capture Pre-Refactoring Baseline (Before Editing `src/dsp.rs`)

### 1.1 Verify Clean Tree, Record Toolchain + Commit & Capture Exact Passing Test Count (`FR-005`, `FR-008`, `SC-002`)

Run **before** creating any temporary parity driver so `BASELINE_TEST_COUNT` reflects the unmodified repository:

```bash
python3 -c '
import json, re, subprocess, sys, tempfile
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
temp_root.mkdir(parents=True, exist_ok=True)

status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
if status.stdout.strip():
    print(
        "FAIL [GATE-PARITY] git working tree | delta=n/a | "
        "remediation=Commit or stash uncommitted changes before capturing BASELINE_COMMIT.",
        file=sys.stderr,
    )
    sys.exit(1)

meta = {
    "baseline_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "rustc_version": subprocess.check_output(["rustc", "--version"], text=True).strip(),
    "cargo_version": subprocess.check_output(["cargo", "--version"], text=True).strip(),
    "clean_tree_verified": True,
}
(temp_root / "baseline_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

proc = subprocess.run(["cargo", "test", "--all"], capture_output=True, text=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr, file=sys.stderr)
if proc.returncode != 0:
    print(
        f"FAIL [GATE-TESTS] cargo test --all | delta=exit {proc.returncode} | "
        "remediation=Resolve failing baseline tests before refactoring.",
        file=sys.stderr,
    )
    sys.exit(1)

suites = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", proc.stdout)
if not suites:
    print(
        "FAIL [GATE-TESTS] cargo test --all | delta=0 suites parsed | "
        "remediation=Ensure cargo test output includes standard summary lines.",
        file=sys.stderr,
    )
    sys.exit(1)

summary = {
    "passed": sum(int(p) for p, _, _ in suites),
    "failed": sum(int(f) for _, f, _ in suites),
    "ignored": sum(int(i) for _, _, i in suites),
    "suites": len(suites),
}
(temp_root / "baseline_tests.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Saved baseline metadata & tests under:", temp_root.as_posix(), meta, summary)
'
```

Expected outcome:

- Clean working tree confirmed; `baseline_meta.json` and `baseline_tests.json` written to the OS temp directory (`0` failures across library, CLI, integration, and rustdoc suites — `src/dsp.rs` contributes 68 unit tests and 22 doctests [21 runnable + 1 `no_run`]).

### 1.2 Capture Criterion Benchmark Baseline (`FR-009`, `SC-008`)

```bash
cargo bench --bench training_benchmarks -- --save-baseline durian007_pre
```

Expected outcome: All 4 workspace benchmark suites (including `dsp_pipeline/dsp_extract_tap_features` and `dsp_pipeline/dsp_extract_tap_impulses`) build and execute cleanly with exit code `0`, saving baseline `durian007_pre`.

### 1.3 Capture Warm Incremental Build-Time Baseline (`FR-006`, `SC-001`)

Warm both build profiles independently, then measure the median of 3 warm runs following a minimal functional edit inside `extract_physics_features_from_power_spec` (which moves into terminal Layer 1 leaf `src/dsp/physics.rs` with zero internal DSP dependents). Reversion is guaranteed inside `try ... finally` even on `KeyboardInterrupt`. Allow at most 1 clean idle-host retry if single-run spread `(max - min) / median > 10%`, and **fail closed** if retry spread still exceeds `10%`:

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, sys, tempfile, time
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
meta = json.loads((temp_root / "baseline_meta.json").read_text(encoding="utf-8"))
target = Path("src/dsp.rs")
needle = "let threshold = 0.85 * total_power_impact;"

def bench(cmd):
    orig = target.read_text(encoding="utf-8")
    if needle not in orig:
        print(
            f"FAIL [GATE-BUILD-TIME] {target.as_posix()} | delta=n/a | "
            "remediation=Ensure baseline edit anchor exists in extract_physics_features_from_power_spec.",
            file=sys.stderr,
        )
        sys.exit(1)
    for attempt in range(2):
        times = []
        for i in range(1, 4):
            patched = orig.replace(
                needle,
                f"let threshold = (0.85 + {i}e-9_f32) * total_power_impact;",
                1,
            )
            try:
                target.write_text(patched, encoding="utf-8")
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                times.append(time.perf_counter() - t0)
            finally:
                target.write_text(orig, encoding="utf-8")
        med = statistics.median(times)
        spread = (max(times) - min(times)) / med if med > 0 else 0.0
        print(" ".join(cmd), f"attempt={attempt + 1}", "runs:", [round(x, 3) for x in times], "median:", round(med, 3), f"spread: {spread:.1%}")
        if spread <= 0.10:
            return med
        if attempt == 0:
            print(f"Jitter detected ({spread:.1%} > 10.0%), running 1 clean idle-host retry...")
        else:
            cmd_str = " ".join(cmd)
            print(
                f"FAIL [GATE-BUILD-TIME] {cmd_str} | delta=spread {spread:.1%} (> 10.0% on retry) | "
                "remediation=Close background workloads on idle AC-powered host and re-capture baseline.",
                file=sys.stderr,
            )
            sys.exit(1)

baseline = {
    "rustc_version": meta["rustc_version"],
    "cargo_version": meta["cargo_version"],
    "check_median_sec": bench(["cargo", "check", "--all-targets"]),
    "release_median_sec": bench(["cargo", "build", "--release"]),
}
(temp_root / "baseline_build.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
print("Saved baseline build medians:", baseline)
'
```

Expected outcome: Baseline medians saved to `baseline_build.json` with spread `<= 10.0%` and `src/dsp.rs` completely unchanged.

### 1.4 Capture Pre-Refactoring Deterministic Numerical & 3-Class Serialization Artifacts (`FR-005`, `SC-003`)

Create the temporary standalone Cargo example `examples/durian_007_dsp_parity_driver.rs` implementing all 3 modes in [contracts/dsp-public-api.md](./contracts/dsp-public-api.md) §4.1 (`export`, `verify-and-export`, `verify-reverse`) — containing **zero `#[test]` functions** and **zero runnable rustdoc examples**, never added to `Cargo.toml` or `tests/`, and deleted strictly before final test/lint/doc runs — then export the pre-refactoring baseline into the OS temp directory:

```bash
python3 -c '
import shutil, subprocess, tempfile
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
pre_dir = temp_root / "pre"
post_dir = temp_root / "post"
for d in (pre_dir, post_dir):
    if d.exists():
        shutil.rmtree(d)

subprocess.run(
    [
        "cargo", "run", "--release", "--example", "durian_007_dsp_parity_driver", "--",
        "--mode", "export",
        "--out-dir", str(pre_dir),
    ],
    check=True,
)
'
```

Expected outcome: `pre/` contains `dsp_parity_reference.json` (all 16 public operations, both `From<&DspConfig>` conversions, happy-path + edge-case synthetic inputs including synthetic WAV decode and non-positive `top_db <= 0.0` baseline-equivalence checks), `channel_norm_stats_classes.json` (3 state classes: `identity`, `trained_near_floor`, and `invalid_validation_equivalence` separating JSON-round-tripped `std < STD_FLOOR` + malformed JSON missing `std` from in-memory Rust `NaN`/`Inf` `validate()` error-message references), and `real_audio_manifest.json` (independent per-file presence + SHA-256 digests and outputs for any locally available `.m4a`/`.wav` recordings).

---

## Step 2: Verify Architectural Audit Fails Red Before Refactoring (`Constitution §II`, `FR-011`)

After creating `scripts/verify_dsp_modules.py` (per [contracts/dsp-public-api.md](./contracts/dsp-public-api.md) §3), verify both Red failure on the monolith and fail-closed tooling guards:

```bash
python3 scripts/verify_dsp_modules.py
python3 scripts/verify_dsp_modules.py --max-lines 0 --json
```

Expected outcome:

- First command exits **`1`** (Red), reporting `FAIL [GATE-LAYOUT]` (`src/dsp/` missing, `src/dsp.rs` monolith still present).
- Second command exits **`1`**, emitting valid JSON with `"gate_id": "GATE-TOOLING"` rejecting non-positive `--max-lines`.

---

## Step 3: Post-Refactoring Verification (After Splitting `src/dsp.rs` -> `src/dsp/`)

### 3.1 Run Permanent 5-Gate Architectural Audit (`FR-007`, `FR-011`, `SC-005`, `SC-006`)

```bash
python3 scripts/verify_dsp_modules.py
python3 scripts/verify_dsp_modules.py --json
make arch-audit
```

Expected outcome: Exits **`0`** (Green) — `0` layout violations (zero nested subdirs, zero non-`.rs` files, zero unmapped `.rs` files), every file `<= 500` physical production lines (excluding simple/compound test-gated blocks/items), `0` visibility leaks (`pub mod`, `pub(self)`, `pub(crate)`, `pub(in ...)`, non-baseline bare `pub`, `pub` members on private structs), exact 20-symbol set equality, exact case- and level-sensitive 4 overview headings & 5 catalog entries, `0` prod or test cycles, strict `ALLOWED_PROD_EDGES` isolation (catching `super::<sym>`, `crate::dsp::<sym>`, and `durian_sonic::dsp::<sym>` bypasses), and `0` hygiene violations (all intra-DSP prod wildcard imports, non-doc line & block comment separators, and Unicode emojis).

### 3.2 Run Deterministic Numerical & 3-Class Bidirectional Parity Gate — Then Remove Driver from Repo (`FR-005`, `FR-008`, `SC-003`)

Execute forward (`pre -> post`) and true reverse (`post -> pre` inside a temporary detached `git worktree` at `BASELINE_COMMIT`) verification inside a `try ... finally` wrapper that guarantees forced worktree removal/pruning and relocates `examples/durian_007_dsp_parity_driver.rs` out of the repository into `<temp_root>/durian_007_dsp_parity_driver.rs` (keeping the repo clean **strictly BEFORE** Step 3.3 while preserving a recoverable backup under `<temp_root>` if a retry is needed before Step 3.6 cleans `<temp_root>`):

```bash
python3 -c '
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
meta = json.loads((temp_root / "baseline_meta.json").read_text(encoding="utf-8"))
pre_dir = temp_root / "pre"
post_dir = temp_root / "post"
wt_dir = temp_root / "baseline_wt"
driver = Path("examples/durian_007_dsp_parity_driver.rs")
driver_backup = temp_root / driver.name

try:
    subprocess.run(
        [
            "cargo", "run", "--release", "--example", "durian_007_dsp_parity_driver", "--",
            "--mode", "verify-and-export",
            "--baseline-dir", str(pre_dir),
            "--out-dir", str(post_dir),
        ],
        check=True,
    )

    if wt_dir.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], check=False)
        subprocess.run(["git", "worktree", "prune"], check=False)

    subprocess.run(["git", "worktree", "add", "--detach", str(wt_dir), meta["baseline_commit"]], check=True)
    shutil.copy2(driver, wt_dir / "examples" / driver.name)

    subprocess.run(
        [
            "cargo", "run", "--release", "--example", "durian_007_dsp_parity_driver", "--",
            "--mode", "verify-reverse",
            "--baseline-dir", str(pre_dir),
            "--post-dir", str(post_dir),
        ],
        cwd=str(wt_dir),
        check=True,
    )
    print("PASS [GATE-PARITY]: Numerical parity (<= 1e-6, exact shapes/onsets) & 3-class bidirectional ChannelNormStats parity verified.")
finally:
    if wt_dir.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], check=False)
    subprocess.run(["git", "worktree", "prune"], check=False)
    if driver.exists():
        shutil.move(str(driver), str(driver_backup))
'
```

Expected outcome: Exits **`0`** with exact shapes, non-vacuous empty-output assertions, `0` `NaN`/`Inf` for positive `top_db > 0.0` (and verbatim baseline equivalence for `top_db <= 0.0`), `max_abs_diff <= 1e-6`, exact onset indices, zero optional real-audio presence/SHA-256 drift, and 3-class bidirectional `ChannelNormStats` field + LF-normalized JSON byte equality (with 4-stage isolation on any reverse-load failure); `examples/durian_007_dsp_parity_driver.rs` is moved out of the repo into `<temp_root>/durian_007_dsp_parity_driver.rs` and the detached worktree is cleanly removed even if an error or interrupt occurs.

### 3.3 Run Final Test Suite, Normalized Test-Body Equivalence, Isolated Submodule Tests, Formatting, Lint & Rustdoc (`FR-002`, `FR-008`, `SC-002`, `SC-004`)

Runs strictly **AFTER** deleting the temporary parity driver in Step 3.2:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
cargo test --doc

python3 -c '
import json, re, subprocess, sys, tempfile
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
baseline = json.loads((temp_root / "baseline_tests.json").read_text(encoding="utf-8"))
meta = json.loads((temp_root / "baseline_meta.json").read_text(encoding="utf-8"))

proc = subprocess.run(["cargo", "test", "--all"], capture_output=True, text=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr, file=sys.stderr)
if proc.returncode != 0:
    print(
        f"FAIL [GATE-TESTS] cargo test --all | delta=exit {proc.returncode} | "
        "remediation=Fix failing tests before proceeding.",
        file=sys.stderr,
    )
    sys.exit(1)

suites = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", proc.stdout)
post = {
    "passed": sum(int(p) for p, _, _ in suites),
    "failed": sum(int(f) for _, f, _ in suites),
    "ignored": sum(int(i) for _, _, i in suites),
}
if post["failed"] != 0:
    failed_count = post["failed"]
    print(
        f"FAIL [GATE-TESTS] cargo test --all | delta={failed_count} failed | "
        "remediation=Fix failing tests.",
        file=sys.stderr,
    )
    sys.exit(1)
if post["passed"] != baseline["passed"]:
    passed_delta = post["passed"] - baseline["passed"]
    print(
        f"FAIL [GATE-TESTS] cargo test --all | delta={passed_delta:+d} passed | "
        "remediation=Preserve exact baseline test count (0 tests or doctests added/removed).",
        file=sys.stderr,
    )
    sys.exit(1)
if post["ignored"] != baseline["ignored"]:
    ignored_delta = post["ignored"] - baseline["ignored"]
    print(
        f"FAIL [GATE-TESTS] cargo test --all | delta={ignored_delta:+d} ignored | "
        "remediation=Keep ignored-test count unchanged (real-audio skips use early return).",
        file=sys.stderr,
    )
    sys.exit(1)
print("PASS [GATE-TESTS]: Exact BASELINE_TEST_COUNT match:", post)

# Normalized test-body equivalence inspection across all 68 relocated #[test] functions
def mask_non_code(src: str) -> str:
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            depth = 1
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out[i] = out[i + 1] = " "
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out[i] = out[i + 1] = " "
                    i += 2
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
        elif c == "\"":
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out[i] = out[i + 1] = " "
                    i += 2
                elif src[i] == "\"":
                    out[i] = " "
                    i += 1
                    break
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
        elif c == "\x27" and i + 2 < n and (src[i + 2] == "\x27" or (src[i + 1] == "\\" and i + 3 < n)):
            out[i] = " "
            i += 1
            if src[i] == "\\":
                out[i] = " "
                i += 1
            if i < n:
                out[i] = " "
                i += 1
            if i < n and src[i] == "\x27":
                out[i] = " "
                i += 1
        else:
            i += 1
    return "".join(out)

def extract_tests(src: str):
    masked = mask_non_code(src)
    tests = {}
    pattern = re.compile(r"#\[test\]\s*(?:#\[[^\]]+\]\s*)*fn\s+([a-zA-Z0-9_]+)\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{")
    for m in pattern.finditer(masked):
        name = m.group(1)
        start = m.end() - 1
        depth = 0
        i = start
        while i < len(masked):
            if masked[i] == "{":
                depth += 1
            elif masked[i] == "}":
                depth -= 1
                if depth == 0:
                    body = src[start : i + 1]
                    # Permit ONLY removal of decorative separator comments and internal sibling path prefixes
                    body = re.sub(r"//\s*[=-]{3,}[^\n]*", "", body)
                    body = re.sub(r"\b(?:(?:super::)+(?:[a-z_]+::)?|crate::dsp::)", "", body)
                    body = re.sub(r"\s+", " ", body).strip()
                    tests[name] = body
                    break
            i += 1
    return tests

base_commit = meta["baseline_commit"]
base_src = subprocess.check_output(["git", "show", f"{base_commit}:src/dsp.rs"], text=True)
base_tests = extract_tests(base_src)
post_tests = {}
for sub in ("audio_io.rs", "onset.rs", "spectrogram.rs", "physics.rs", "dynamic.rs"):
    post_tests.update(extract_tests((Path("src/dsp") / sub).read_text(encoding="utf-8")))

missing = sorted(set(base_tests) - set(post_tests))
extra = sorted(set(post_tests) - set(base_tests))
changed = sorted(k for k in set(base_tests) & set(post_tests) if base_tests[k] != post_tests[k])
if missing or extra or changed:
    if missing:
        print(f"FAIL [GATE-TEST-EQUIV] missing tests: {missing} | delta=-{len(missing)} tests | remediation=Relocate all baseline tests verbatim.", file=sys.stderr)
    if extra:
        print(f"FAIL [GATE-TEST-EQUIV] extra tests: {extra} | delta=+{len(extra)} tests | remediation=Remove newly added tests during structural refactoring.", file=sys.stderr)
    for name in changed:
        print(f"FAIL [GATE-TEST-EQUIV] {name} | delta=n/a | remediation=Restore verbatim test logic, inputs, and assertions.", file=sys.stderr)
    sys.exit(1)
print(f"PASS [GATE-TEST-EQUIV]: All {len(post_tests)} relocated unit tests match normalized baseline bodies verbatim.")
'
```

Verify isolated per-submodule test execution across all 5 domain submodules (`US-4`, [data-model.md](./data-model.md) §4):

```bash
cargo test --lib dsp::audio_io::tests
cargo test --lib dsp::onset::tests
cargo test --lib dsp::spectrogram::tests
cargo test --lib dsp::physics::tests
cargo test --lib dsp::dynamic::tests
```

Expected outcome:

- Formatting, clippy (`-D warnings`), rustdoc (`-D warnings`), and doctests (all 22 DSP doctests intact) pass with exit code `0`.
- `GATE-TESTS` matches `BASELINE_TEST_COUNT` exactly (`0` failures, `0` ignored drift).
- `GATE-TEST-EQUIV` confirms `68 / 68` relocated tests have 100% identical normalized bodies (`13 + 17 + 13 + 10 + 15 = 68`).

### 3.4 Verify Warm Incremental Build-Time Non-Regression (`FR-006`, `SC-001`)

Run on the same idle AC-powered host after independent cache warmup for both profiles, verifying identical `rustc`/`cargo` versions, guaranteed `try ... finally` reversion of the minimal functional edit inside Layer 1 leaf `src/dsp/physics.rs`, and **failing closed** if retry spread still exceeds `10.0%` or median delta exceeds `+5.0%`:

```bash
cargo check --all-targets
cargo build --release

python3 -c '
import json, statistics, subprocess, sys, tempfile, time
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
baseline = json.loads((temp_root / "baseline_build.json").read_text(encoding="utf-8"))
cur_rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
cur_cargo = subprocess.check_output(["cargo", "--version"], text=True).strip()
if cur_rustc != baseline["rustc_version"] or cur_cargo != baseline["cargo_version"]:
    exp_rustc, exp_cargo = baseline["rustc_version"], baseline["cargo_version"]
    print(
        f"FAIL [GATE-BUILD-TIME] toolchain comparability | delta=n/a | "
        f"remediation=Use identical toolchain ({exp_rustc}, {exp_cargo}) for baseline and post measurements.",
        file=sys.stderr,
    )
    sys.exit(1)

target = Path("src/dsp/physics.rs")
needle = "let threshold = 0.85 * total_power_impact;"

def bench(cmd):
    orig = target.read_text(encoding="utf-8")
    if needle not in orig:
        print(
            f"FAIL [GATE-BUILD-TIME] {target.as_posix()} | delta=n/a | "
            "remediation=Ensure edit anchor exists in src/dsp/physics.rs.",
            file=sys.stderr,
        )
        sys.exit(1)
    for attempt in range(2):
        times = []
        for i in range(1, 4):
            patched = orig.replace(
                needle,
                f"let threshold = (0.85 + {i}e-9_f32) * total_power_impact;",
                1,
            )
            try:
                target.write_text(patched, encoding="utf-8")
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                times.append(time.perf_counter() - t0)
            finally:
                target.write_text(orig, encoding="utf-8")
        med = statistics.median(times)
        spread = (max(times) - min(times)) / med if med > 0 else 0.0
        print(" ".join(cmd), f"attempt={attempt + 1}", "runs:", [round(x, 3) for x in times], "median:", round(med, 3), f"spread: {spread:.1%}")
        if spread <= 0.10:
            return med
        if attempt == 0:
            print(f"Jitter detected ({spread:.1%} > 10.0%), running 1 clean idle-host retry...")
        else:
            cmd_str = " ".join(cmd)
            print(
                f"FAIL [GATE-BUILD-TIME] {cmd_str} | delta=spread {spread:.1%} (> 10.0% on retry) | "
                "remediation=Close background workloads on idle AC-powered host and re-run build-time gate.",
                file=sys.stderr,
            )
            sys.exit(1)

post_check = bench(["cargo", "check", "--all-targets"])
post_rel = bench(["cargo", "build", "--release"])
failed = False
for label, base, post in [
    ("cargo check --all-targets", baseline["check_median_sec"], post_check),
    ("cargo build --release", baseline["release_median_sec"], post_rel),
]:
    delta = (post - base) / base
    print(f"{label}: baseline={base:.3f}s post={post:.3f}s delta={delta:+.2%}")
    if delta > 0.05:
        print(
            f"FAIL [GATE-BUILD-TIME] {label} | delta={delta:+.2%} ({post:.3f}s vs <= {base*1.05:.3f}s) | "
            "remediation=Inspect submodule dependency fan-out or re-run on clean idle AC-powered host.",
            file=sys.stderr,
        )
        failed = True
sys.exit(1 if failed else 0)
'
```

Expected outcome: Exits **`0`** with identical toolchain, spread `<= 10.0%`, and `delta <= +5.0%` on both `cargo check --all-targets` and `cargo build --release`.

### 3.5 Verify Benchmark Compatibility & DSP Group Non-Regression (`FR-009`, `SC-008`)

Run all 4 unmodified workspace benchmark suites and enforce the fail-closed `GATE-BENCH` wrapper: verifies identical toolchain, fails closed on any non-zero exit OR missing/stale (`mtime < run_start`)/malformed estimate JSON, and triggers at most 1 clean idle AC-powered confirmation run ONLY when `median delta > +5.0%` or `dsp_extract_tap_features >= 4.0 ms` (ignoring sub-5% `p < 0.05` statistical-significance noise flags):

```bash
python3 -c '
import json, math, subprocess, sys, tempfile, time
from pathlib import Path

temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
meta = json.loads((temp_root / "baseline_meta.json").read_text(encoding="utf-8"))
cur_rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
cur_cargo = subprocess.check_output(["cargo", "--version"], text=True).strip()
if cur_rustc != meta["rustc_version"] or cur_cargo != meta["cargo_version"]:
    exp_rustc, exp_cargo = meta["rustc_version"], meta["cargo_version"]
    print(
        f"FAIL [GATE-BENCH] toolchain comparability | delta=n/a | "
        f"remediation=Use identical toolchain ({exp_rustc}, {exp_cargo}) for baseline and post benchmarks.",
        file=sys.stderr,
    )
    sys.exit(1)

def run_bench():
    start = time.time() - 1.0
    proc = subprocess.run(
        ["cargo", "bench", "--bench", "training_benchmarks", "--", "--baseline", "durian007_pre"],
    )
    if proc.returncode != 0:
        print(
            f"FAIL [GATE-BENCH] cargo bench --bench training_benchmarks | delta=exit {proc.returncode} | "
            "remediation=Fix benchmark build/runtime failure across all workspace benchmark suites.",
            file=sys.stderr,
        )
        sys.exit(1)
    return start

def load_estimate(path: Path, run_start: float):
    if not path.is_file():
        print(
            f"FAIL [GATE-BENCH] {path.as_posix()} | delta=n/a | "
            "remediation=Ensure Criterion baseline durian007_pre exists and benchmark suite wrote estimate artifact.",
            file=sys.stderr,
        )
        sys.exit(1)
    if path.stat().st_mtime < run_start:
        print(
            f"FAIL [GATE-BENCH] {path.as_posix()} | delta=stale artifact | "
            "remediation=Re-run cargo bench so estimate artifacts are freshly generated.",
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = float(data["median"]["point_estimate"])
        if not math.isfinite(val):
            raise ValueError("non-finite point_estimate")
        return val
    except Exception as exc:
        print(
            f"FAIL [GATE-BENCH] {path.as_posix()} | delta=malformed ({exc}) | "
            "remediation=Inspect Criterion JSON artifact integrity and re-run benchmark.",
            file=sys.stderr,
        )
        sys.exit(1)

def evaluate_dsp_group(run_start: float):
    root = Path("target/criterion/dsp_pipeline")
    failures = []
    for name in ("dsp_extract_tap_features", "dsp_extract_tap_impulses"):
        delta = load_estimate(root / name / "change" / "estimates.json", run_start)
        med_ms = load_estimate(root / name / "new" / "estimates.json", run_start) / 1_000_000.0
        print(f"dsp_pipeline/{name}: median={med_ms:.3f} ms, delta={delta:+.2%}")
        if delta > 0.05:
            failures.append((
                f"dsp_pipeline/{name}",
                f"{delta:+.2%} median delta (> +5.0%)",
                "Verify single-pass STFT in extract_tap_features and zero extra allocations in hot path.",
            ))
        if name == "dsp_extract_tap_features" and med_ms >= 4.0:
            failures.append((
                f"dsp_pipeline/{name}",
                f"{med_ms:.3f} ms (>= 4.0 ms target)",
                "Restore single-pass STFT latency under 4.0 ms per tap.",
            ))
    return failures

run_start = run_bench()
failures = evaluate_dsp_group(run_start)
if failures:
    print("Quantitative DSP benchmark threshold exceeded; running 1 clean idle AC-powered confirmation run...")
    run_start = run_bench()
    failures = evaluate_dsp_group(run_start)

if failures:
    for subj, delta_str, rem in failures:
        print(f"FAIL [GATE-BENCH] {subj} | delta={delta_str} | remediation={rem}", file=sys.stderr)
    sys.exit(1)
print("PASS [GATE-BENCH]: All workspace benchmarks executed cleanly and dsp_pipeline met <= +5.0% & < 4.0 ms targets.")
'
```

Expected outcome: Exits **`0`**; all 4 benchmark suites pass without modification, all estimate artifacts are fresh and valid, `dsp_pipeline` deltas are `<= +5.0%`, and `dsp_pipeline/dsp_extract_tap_features` median latency is strictly `< 4.0 ms`.

### 3.6 Verify Pre-Merge Workspace Hygiene, Zero External Diffs & Clean Up Temp Workspace (`FR-002`, `FR-005`, `FR-006`, `FR-008`, `FR-009`)

```bash
python3 -c '
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

failed = False
temp_root = Path(tempfile.gettempdir()) / "durian_007_validation"
meta_path = temp_root / "baseline_meta.json"
if not meta_path.is_file():
    print(
        f"FAIL [GATE-HYGIENE-PREMERGE] {meta_path.as_posix()} | delta=n/a | "
        "remediation=Ensure baseline_meta.json exists from Step 1.1 before running final hygiene gate.",
        file=sys.stderr,
    )
    sys.exit(1)
baseline_commit = json.loads(meta_path.read_text(encoding="utf-8"))["baseline_commit"]

# 1. Confirm zero tracked or untracked temporary parity driver files (or stray untracked examples)
driver = Path("examples/durian_007_dsp_parity_driver.rs")
if driver.exists():
    print(
        f"FAIL [GATE-HYGIENE-PREMERGE] {driver.as_posix()} | delta=n/a | "
        "remediation=Remove temporary parity validation driver from the repository before merge.",
        file=sys.stderr,
    )
    failed = True

untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
for rel in untracked:
    posix_rel = Path(rel).as_posix()
    if posix_rel.startswith("examples/") or "parity" in Path(rel).name.lower():
        print(
            f"FAIL [GATE-HYGIENE-PREMERGE] {posix_rel} | delta=n/a | "
            "remediation=Remove untracked temporary example or parity file before merge.",
            file=sys.stderr,
        )
        failed = True

# 2. Confirm zero committed temporary-path references outside specs/
tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
forbidden_tokens = (
    "durian_007_pre",
    "durian_007_post",
    "durian_007_baseline",
    "durian_007_dsp_parity_driver",
    "durian_007_validation",
)
for rel in tracked:
    if rel.startswith("specs/"):
        continue
    p = Path(rel)
    if not p.is_file():
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for tok in forbidden_tokens:
        if tok in text:
            print(
                f"FAIL [GATE-HYGIENE-PREMERGE] {p.as_posix()} | delta=n/a | "
                f"remediation=Remove temporary reference {tok!r} before merge.",
                file=sys.stderr,
            )
            failed = True

# 3. Confirm zero diffs (working tree, staged, or committed) against BASELINE_COMMIT on all unmodified external files
external_paths = [
    "Cargo.toml", "Cargo.lock",
    "src/lib.rs", "src/main.rs", "src/config.rs", "src/dataset.rs", "src/augment.rs",
    "src/model", "src/training",
    "tests", "benches", "examples",
]
diff_stat = subprocess.check_output(["git", "diff", baseline_commit, "--stat", "--", *external_paths], text=True).strip()
if diff_stat:
    print(
        f"FAIL [GATE-HYGIENE-PREMERGE] external files modified vs {baseline_commit[:8]} | delta=n/a | "
        f"remediation=Revert unintended edits to external files:\n{diff_stat}",
        file=sys.stderr,
    )
    failed = True

if not failed and temp_root.exists():
    shutil.rmtree(temp_root)

if failed:
    sys.exit(1)
print("PASS [GATE-HYGIENE-PREMERGE]: Zero temporary drivers/references, zero unintended external diffs vs baseline_commit, and OS temp artifacts cleaned.")
'
git status --short
```

Expected outcome:

- Exits **`0`** with zero tracked or untracked temporary parity files, zero temporary-path references outside `specs/`, zero edits to any external file/test/benchmark/Cargo manifest, and OS temp artifacts cleaned.
- `git status --short` shows only `src/dsp.rs` (deleted), `src/dsp/*.rs` (6 new files), `scripts/verify_dsp_modules.py` (new), `.github/workflows/ci.yml` (modified), and `Makefile` (modified) in the implementation diff.
