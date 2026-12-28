.DEFAULT_GOAL := help

.PHONY: help
help:
	@echo "Available commands:"
	@echo ""
	@echo "Development:"
	@echo "  make run               - Run the project"
	@echo "  make build             - Build debug version"
	@echo "  make release           - Build optimized release"
	@echo "  make watch             - Run with auto-reload"
	@echo ""
	@echo "Training:"
	@echo "  make train-iphone      - Train iPhone model (auto GPU/CPU)"
	@echo "  make train-android     - Train Android model (auto GPU/CPU)"
	@echo "  make train-iphone-cpu  - Train iPhone model (force CPU)"
	@echo "  make train-iphone-gpu  - Train iPhone model (force GPU)"
	@echo ""
	@echo "Testing & Quality:"
	@echo "  make test              - Run tests"
	@echo "  make test-all          - Run tests with output"
	@echo "  make verify-data       - Verify dataset"
	@echo "  make bench             - Run benchmarks"
	@echo "  make bench-save        - Save benchmark baseline"
	@echo "  make coverage          - Generate code coverage report"
	@echo ""
	@echo "Code Quality:"
	@echo "  make check             - Check code without building"
	@echo "  make clippy            - Run clippy linter"
	@echo "  make fmt               - Format code"
	@echo "  make fmt-check         - Check formatting"
	@echo "  make arch-audit        - Run training, model, and DSP architecture audits"
	@echo "  make doc-check         - Verify rustdoc warnings and run doctests"
	@echo "  make ci                - Run all CI checks locally"
	@echo ""
	@echo "Documentation:"
	@echo "  make doc               - Generate documentation"
	@echo "  make doc-open          - Generate and open docs"
	@echo ""
	@echo "Utilities:"
	@echo "  make install           - Install binary"
	@echo "  make install-hooks     - Install git hooks"
	@echo "  make uninstall         - Uninstall binary"
	@echo "  make clean             - Clean build artifacts"
	@echo "  make all               - Format, lint, test, and build"
	@echo "  make kill              - Kill process Cargo"

.PHONY: run
run:
	cargo run

.PHONY: build
build:
	cargo build

.PHONY: release
release:
	cargo build --release

.PHONY: test
test:
	cargo test

.PHONY: test-all
test-all:
	cargo test -- --nocapture --test-threads=1

.PHONY: verify-data
verify-data:
	cargo run -- verify-dataset --config configs/default.toml --data-dir data

.PHONY: train-iphone
train-iphone:
	cargo run --release -- train --platform iphone --device auto

.PHONY: train-android
train-android:
	cargo run --release -- train --platform android --device auto

.PHONY: train-iphone-cpu
train-iphone-cpu:
	cargo run --release -- train --platform iphone --device cpu

.PHONY: train-iphone-gpu
train-iphone-gpu:
	cargo run --release -- train --platform iphone --device gpu

.PHONY: train-android-cpu
train-android-cpu:
	cargo run --release -- train --platform android --device cpu

.PHONY: train-android-gpu
train-android-gpu:
	cargo run --release -- train --platform android --device gpu

.PHONY: bench
bench:
	cargo bench

.PHONY: bench-save
bench-save:
	cargo bench -- --save-baseline main

.PHONY: coverage
coverage:
	cargo install cargo-llvm-cov --locked || true
	cargo llvm-cov --all-features --workspace --lcov --output-path lcov.info
	cargo llvm-cov report --html
	@echo "Coverage report generated in target/llvm-cov/html/index.html"

.PHONY: check
check:
	cargo check --all-targets

.PHONY: clippy
clippy:
	cargo clippy --all-targets -- -D warnings

.PHONY: fmt
fmt:
	cargo fmt --all

.PHONY: fmt-check
fmt-check:
	cargo fmt --all -- --check

.PHONY: arch-audit
arch-audit:
	python3 scripts/verify_training_modules.py
	python3 scripts/verify_model_modules.py
	python3 scripts/verify_dsp_modules.py

.PHONY: doc-check
doc-check:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items
	cargo test --doc

.PHONY: ci
ci: fmt-check clippy test doc-check arch-audit bench
	@echo "PASS: All CI checks passed"

.PHONY: doc
doc:
	cargo doc --no-deps --document-private-items

.PHONY: doc-open
doc-open:
	cargo doc --no-deps --document-private-items --open

.PHONY: install
install:
	cargo install --path .

.PHONY: install-hooks
install-hooks:
	./.githooks/install.sh

.PHONY: uninstall
uninstall:
	cargo uninstall durian-sonic

.PHONY: clean
clean:
	cargo clean
	rm -f lcov.info
	rm -rf target/llvm-cov

.PHONY: watch
watch:
	cargo watch -x run

.PHONY: all
all: fmt clippy test build

.PHONY: kill
kill:
	-pkill -9 cargo && sleep 1
	@echo "Killed Cargo Processes..."
