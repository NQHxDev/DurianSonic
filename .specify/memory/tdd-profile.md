---
detected_at: 336db78
ecosystems: [rust]
default: rust
stacks:
    rust:
        cwd: .
        runner: cargo test
        single: 'cargo test {name} -- --exact'
        file: 'cargo test {file}'
        suite: 'cargo test --all-targets'
        watch: null
        coverage: null
        mutation: null
        acceptance: 'cargo test --test {file}'
        property: null
        approval: null
        contract: null
        test_glob: '{src,tests}/**/*.rs'
        exemplar:
            unit: src/dsp/dynamic.rs
            acceptance: tests/integration_test.rs
        helpers: []
verified: [single, file, suite, acceptance]
suite_baseline: green
suite_seconds: 22
---

# TDD Stack Profile

## Conventions to match

- **Unit tests** live inline at the bottom of each Rust source module inside `#[cfg(test)] mod tests { use super::*; ... }`. Name tests `test_<subject>_<behavior>` in `snake_case`.
- **Integration / acceptance tests** live in `tests/<target>.rs` (currently `tests/integration_test.rs`) and import exclusively from the public crate facade `durian_sonic::*`. Submodules under `src/dsp/`, `src/model/`, and `src/training/` are strictly private behind their `mod.rs` facades and enforced by CI audit scripts (`scripts/verify_dsp_modules.py`, `scripts/verify_model_modules.py`, `scripts/verify_training_modules.py`).
- **Assertions**: Use standard Rust `assert!`, `assert_eq!`, and `Result::is_ok()` / `is_err()` for exact checks, and `approx::assert_relative_eq!` (dev-dependency `approx = "0.7.0"`) for floating-point DSP and ML comparisons. No mocking library is installed; tests use pure inputs, deterministic seeds (`rand_chacha`), and synthetic WAV/CSV fixtures.
- **Temporary filesystem fixtures**: Use `tempfile::tempdir()` or `tempfile::NamedTempFile` (dev-dependency `tempfile = "3.27.0"`) for any test that writes configs, checkpoints, or synthetic datasets. Never write into `artifacts/` or mutate `data/` during tests.
- **Shared test utilities**: There is no dedicated shared test-helper module (`helpers: []`). Per-module fixture builders are kept private inside each module's `#[cfg(test)] mod tests` (for example, `make_source_metadata` and `create_synthetic_platform_dataset` in `src/training/pipeline.rs` for end-to-end synthetic training tests).
- **Compute device in tests**: Training and model tests use Burn's CPU backend (`burn::tensor::Device::flex()` or `Device::flex().autodiff()`) and set `config.model.use_pretrained = false` so tests run deterministically without GPU hardware or gitignored pretrained weights.
- **Architectural constraints**: Production code outside `#[cfg(test)]` must obey strict per-file physical line ceilings (`<= 800` lines in `src/training/`, `<= 500` lines in `src/model/` and `src/dsp/`) and strict acyclic layering; `#[cfg(test)]` blocks are excluded from upward-layer and line-count limits except `src/model/legacy_cnn.rs` isolation. No emojis anywhere in code or tests.
- **Exemplars to imitate**:
    - Unit test: `src/dsp/dynamic.rs` (`#[cfg(test)] mod tests` demonstrating exact assertions, `approx::assert_relative_eq!`, edge-case coverage, and `Result` validation checks).
    - Acceptance / integration test: `tests/integration_test.rs` (crate-boundary tests exercising the public `durian_sonic` API). For multi-stage end-to-end training tests with synthetic audio/CSV fixtures in `tempfile::tempdir()`, also refer to `src/training/pipeline.rs`.

## Notes and constraints

- **Suite baseline & timing**: `cargo test --all-targets` (the authoritative CI `test` job command in `.github/workflows/ci.yml`) is **green** at `336db78`: 351 tests passed, 0 failed, 0 ignored (`src/lib.rs`: 342, `src/main.rs`: 6, `tests/integration_test.rs`: 3), plus 8 Criterion benchmark smoke checks in `benches/training_benchmarks.rs` and 0 tests in `examples/config_demo.rs`. Observed wall time is 22 seconds (4.87s build + ~12.1s test execution), which is fast enough for per-cycle full runs.
- **Doctests**: CI runs `cargo test --doc` separately in the `doc` job (78 passed, 0 failed in 48 seconds). Run `cargo test --doc` before commits when touching public rustdoc examples rather than on every inner-loop red-green cycle.
- **Single-test zero-match caveat**: `cargo test {name} -- --exact` prints `running 0 tests` and `0 passed; 0 failed; ... filtered out` when `{name}` matches nothing, **but exits with code 0** (standard Rust `libtest` behavior). Every red-phase check MUST verify `running 1 test` in stdout rather than relying on exit status alone. Installing `cargo-nextest` (which fails on zero matched tests) would enforce this via exit code.
- **Module vs. file filtering**: Cargo does not accept filesystem paths as test filters. For `file: 'cargo test {file}'`, pass the Rust module path (for example `dsp::dynamic::tests`). For `acceptance: 'cargo test --test {file}'`, pass the integration test target stem in `tests/` (for example `integration_test` for `tests/integration_test.rs`).
- **Environment variables**: CI sets `CI=true` and `CARGO_TERM_COLOR=always`. In `src/main.rs`, `CI` forces `--device auto` onto CPU (`Device::flex().autodiff()`). No secrets are required to run tests (`CODECOV_TOKEN` is used only for CI coverage upload).
- **Read-only local dataset tests**: Several unit tests in `src/dataset.rs`, `src/dsp/audio_io.rs`, `src/dsp/onset.rs`, and `src/dsp/physics.rs` read real fixture files under `data/` read-only. They do not mutate `data/`.
- **Absent capabilities (`null`)**:
    - `coverage`: CI and `Makefile` use `cargo llvm-cov --all-features --workspace --lcov --output-path lcov.info`, but `cargo-llvm-cov` is not installed locally (not verified; audit falls back to acceptance-criteria trace checking).
    - `mutation`: `cargo-mutants` is not installed (audit falls back to deliberate-mutant spot checks on high-risk behaviors).
    - `property`: Neither `proptest` nor `quickcheck` is in `Cargo.toml`/`Cargo.lock` (invariants are tested via explicit boundary examples).
    - `approval`: No snapshot crate (`insta`) is installed.
    - `contract`: No contract-testing tool is configured.
    - `watch`: `cargo-watch` is not installed locally (`Makefile` `make watch` runs `cargo watch -x run` for app reload, not tests).
- **Areas with no test runner**:
    - `scripts/` (`verify_training_modules.py`, `verify_model_modules.py`, `verify_dsp_modules.py`, `prepare_mobilenetv4_weights.sh`) has no automated unit test suite (neither `pytest` nor `unittest` tests exist). Changes to these scripts require characterization tests or manual verification against known-good and known-bad fixtures.
    - Several Rust submodules currently have 0 unit tests (`src/training/evaluation.rs`, `src/training/visualization/{fonts,mod,png,svg}.rs`, `src/model/checkpoint.rs`, `src/model/types.rs`) and rely only on indirect coverage from higher-layer tests; add characterization tests before refactoring them.
