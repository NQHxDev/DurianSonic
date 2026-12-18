# Feature Specification: Training Module Refactoring

**Feature Branch**: `005-training-module-refactoring`

**Created**: 2026-12-17

**Status**: Draft

**Input**: User description: "tạo lại sao cho đúng cấu trúc của spec giúp tôi"

## Clarifications

### Session 2026-12-17

- Q: Should the refactored training capabilities remain inside the existing core package or be split into separate standalone packages? → A: Keep all training sub-components within the existing single package; measure build performance by ensuring no regression against the current baseline rather than targeting unrealistic multi-fold speedups, and enforce cycle-free component dependencies through architectural rules and automated audits.
- Q: How should existing internal unit tests embedded in the training component be handled during the split? → A: Move each group of unit tests alongside its corresponding sub-component while preserving 100% of test logic and assertions (updating only internal references as needed), and keep all external test suites and performance benchmarks completely unmodified.
- Q: How should internal sub-components be exposed to the rest of the system? → A: Keep all internal sub-components private and expose the entire public interface exclusively through a single unified entry point, sharing internal helpers only within the training boundary unless explicitly required elsewhere.
- Q: What execution environment and comparison rules should verify identical training outcomes? → A: Run a deterministic one-epoch training pass with a fixed random seed on standard CPU hardware, confirm the resulting trained model checkpoint is bit-for-bit identical via cryptographic checksum comparison, and confirm all recorded training and evaluation metrics match with zero differences (excluding volatile metadata such as timestamps or output locations).
- Q: How should the size limit (at most 800 lines) and sub-component count guidelines be enforced? → A: Enforce a strict cap of at most 800 lines of production logic per sub-component (excluding co-located unit tests), and remove any rigid minimum file count so sub-components follow natural responsibility boundaries (expected roughly 10 to 15 focused sub-components).
- Q: Which build-time and performance benchmark verification gates should apply for this refactoring? → A: Measure incremental verification and release build times (<= +5% vs. baseline) using a small, meaningful functional edit to a single sub-component (excluding clean-build regression gating from FR-004), and both compile and execute the existing training performance benchmark suites to verify zero performance regression in compliance with Constitution §IV.
- Q: How should the strict baseline test-count freeze (SC-002) be reconciled with per-public-API unit test expectations and zero-test sub-components? → A: Maintain the strict baseline test count freeze (total passing tests equal to pre-refactoring baseline, relocating all existing unit tests verbatim with zero new tests during this structural refactoring); document that evaluation and visualization sub-components remain indirectly covered by existing report and orchestration tests as an approved scope deferral for follow-up test expansion, clarify that US-3's new-test scenarios describe post-refactoring capability, and replace the unverified >80% coverage assumption with an explicit statement of actual baseline coverage and accepted risk.
- Q: What exact deterministic 1-epoch CPU parity scope and report-artifact comparison rules should apply? → A: Scope deterministic validation to the core split-based one-epoch training pass on CPU using a fixed seed, fixed deterministically prepared splits (excluding unseeded external augmentation randomness outside the training boundary), and disabled stochastic dropout, executed via a standalone temporary validation driver (never modifying external tests or package manifests) targeting the same canonical output directory path for both baseline and refactored runs (archiving baseline checksums and JSON snapshot before clearing and re-running); require bit-for-bit identical parity for the trained model checkpoint AND all six non-JSON report artifacts (tabular CSVs, Markdown report, vector SVG, and raster PNG), plus zero differences across all non-volatile fields of the JSON metrics report (excluding volatile output path metadata).
- Q: What strictness rules should govern public API compatibility, internal helper visibility, and pre-existing error-handling code? → A: Enforce strict encapsulation keeping all shared internal helpers exclusively within the training boundary (superseding the earlier allowance for expanding helper visibility outside the training boundary); freeze the exact public interface set with zero missing and zero unintended extra public exports—including all public type internals (fields, variants, trait derivations, and method signatures) plus verbatim public API documentation and runnable documentation examples with zero broken cross-references; and move pre-existing error-handling code verbatim without altering runtime behavior (tracking any legacy unannotated panic/unwrap calls for follow-up remediation rather than modifying them during this structural split).
- Q: What exact line-counting rules, dependency audit scope (production vs. tests), ongoing CI governance, and qualitative target classification should apply? → A: Count total physical lines (including blank lines, inline comments, and documentation comments) outside co-located unit-test blocks toward the <= 800-line limit; enforce strict one-way layering on production dependencies (excluding test-only imports from the production layering gate while keeping tests cycle-free); integrate the automated architectural audit into ongoing continuous integration / pre-merge checks after refactoring; and classify developer-experience targets (< 10s navigation, < 2m overview comprehension, reduced merge conflicts) as qualitative non-gating outcomes backed by objective structural checks.

## User Scenarios & Testing _(mandatory)_

### User Story 1 - Modify Individual Training Capabilities Safely (Priority: P1)

As an engineering team member updating part of the model training workflow (such as loss calculation, batch preparation, or evaluation metrics), I need to edit a single, focused sub-component without sifting through thousands of unrelated lines or colliding with teammates' changes, while keeping project build times at or better than baseline.

**Why this priority**: Maintaining a single ~6,000-line training component is the team's primary productivity bottleneck. It slows down daily changes, complicates peer reviews, and creates frequent conflicts during parallel work. Separating responsibilities addresses this core maintainability risk without disrupting overall package structure.

**Independent Test**: Make a small, targeted change to a single training capability (for example, adjusting a loss calculation parameter), confirm that only that one sub-component changes, verify all automated tests pass, and measure incremental verification and release build times to ensure no regression beyond baseline.

**Acceptance Scenarios**:

1. **Given** the training system is organized into focused sub-components within the existing package, **When** a team member updates loss calculation behavior, **Then** only the loss sub-component is modified, project verification succeeds without build-time regression compared to baseline, and unrelated sub-components remain untouched
2. **Given** a team member adds a new evaluation metric, **When** they update the metrics sub-component, **Then** the change stays isolated to that sub-component and all existing tests continue to pass without build-time regression
3. **Given** multiple team members update different training capabilities in parallel, **When** they submit their work concurrently, **Then** version-control merge conflicts between unrelated changes are minimized or eliminated _(qualitative non-gating outcome backed by isolated sub-component boundaries)_

---

### User Story 2 - Locate Training Functionality Rapidly (Priority: P1)

As a new team member onboarding to the project or a reviewer inspecting a proposed change, I need to quickly find where a specific training responsibility lives (for example, confusion matrix calculation or batch preparation) so I can understand, review, or update behavior without searching through an oversized monolithic file.

**Why this priority**: Finding and reviewing code happens every day across the team. Scrolling and searching through roughly 6,000 lines wastes substantial time and slows onboarding and review turnaround.

**Independent Test**: Verify via structural inspection (qualitative non-gating outcome) that every distinct training capability maps 1-to-1 to a descriptively named sub-component of at most 800 production lines listed in the unified entry-point catalog, enabling a reviewer or team member to locate a capability (such as recording-level prediction aggregation) in under 10 seconds without searching a ~6,000-line monolith.

**Acceptance Scenarios**:

1. **Given** a team member needs to understand how training batches are assembled, **When** they browse the training component structure, **Then** they can navigate directly to the dedicated batch-preparation sub-component (a few hundred lines) instead of searching through ~6,000 lines
2. **Given** a reviewer inspects a change to evaluation metrics, **When** they open the change summary, **Then** they see only the focused metrics sub-component rather than a massive all-in-one training file
3. **Given** a team member searches for a specific prediction aggregation function, **When** they jump to its definition, **Then** they land directly inside the compact aggregation sub-component with clear surrounding context

---

### User Story 3 - Verify Individual Training Components in Isolation (Priority: P2)

As an engineer fixing a defect or adding a new rule, I need to run focused unit tests for an individual training sub-component (such as prediction aggregation or metric calculation) without starting the full model training pipeline, so I can verify correctness rapidly.

**Why this priority**: A monolithic structure couples test setup and encourages slow, end-to-end tests. Co-locating focused unit tests with each sub-component improves defect detection speed and long-term reliability, though it follows the immediate P1 productivity and compatibility needs.

**Independent Test**: Run relocated pure-logic unit tests (such as recording-level prediction aggregation, metrics computation, batch preparation, or optimization) in isolation using synthetic inputs. Success is in-harness test execution completing in under 100 milliseconds (excluding build/process startup overhead) without initializing a machine learning model, loading audio datasets, or requiring specialized accelerator hardware. Note: scenarios below that describe adding new unit tests represent post-refactoring development capability enabled by this split, not additional tests required during the structural refactoring itself.

**Acceptance Scenarios**:

1. **Given** recording-level prediction aggregation lives in its own dedicated sub-component, **When** an engineer adds a unit test for voting behavior, **Then** the test runs in isolation without model initialization or dataset loading
2. **Given** a defect is found in confusion matrix calculation, **When** an engineer adds a regression test, **Then** they can verify only the metrics sub-component with synthetic inputs in milliseconds
3. **Given** a new team member is onboarding, **When** they read the unit tests co-located with batch preparation, **Then** they can understand expected batch behavior without reading thousands of unrelated lines

---

### User Story 4 - Enforce Clear Architectural Boundaries (Priority: P2)

As a technical lead or reviewer, I need clear, documented boundaries and one-way dependency rules across training sub-components (for example, chart rendering handles only visual output and never metric computation), so the system stays easy to reason about and free from tangled circular dependencies.

**Why this priority**: Explicit boundaries prevent architectural drift and recurring technical debt after the refactoring is complete.

**Independent Test**: Run an automated dependency audit across all training sub-components. Success is the project building cleanly and the dependency graph being strictly one-way with zero circular dependencies.

**Acceptance Scenarios**:

1. **Given** component responsibilities, facade boundaries, layering hierarchy, and placement guidelines are documented at the training entry point, **When** a team member reads that overview, **Then** they can understand all exposed capabilities and the component hierarchy in under 2 minutes _(qualitative non-gating outcome verified by completeness of the required overview documentation sections)_
2. **Given** the documented dependency hierarchy allows higher-level training orchestration to depend on evaluation, **When** someone attempts to introduce a reverse dependency from low-level batch preparation back to high-level training orchestration, **Then** the layering violation is caught by automated dependency auditing and peer review
3. **Given** explicit responsibility guidelines exist for each sub-component, **When** a review evaluates a new visualization feature, **Then** reviewers can immediately verify it is placed exclusively within the dedicated visualization area

---

### User Story 5 - Preserve 100% Backward Compatibility for Existing Consumers (Priority: P1)

As an owner of existing workflows, command-line tools, and performance benchmarks that rely on the training system, I need the entire public interface and training behavior to remain completely unchanged after refactoring so no downstream callers, test suites, or benchmarks break or require updates.

**Why this priority**: Breaking existing interfaces would create ripple effects across dependent applications, tests, and benchmarks, inflating cost and delivery risk. Zero breaking changes is mandatory for a safe refactoring.

**Independent Test**: Run the full existing automated test suite and verify all existing performance benchmarks build and execute cleanly without regression, with zero edits to downstream consumers, external tests, or benchmarks, and with identical verification assertions in relocated unit tests.

**Acceptance Scenarios**:

1. **Given** the refactoring is complete, **When** any existing consumer references a previously available training data type or function through the public training interface, **Then** it continues to work without changing a single reference
2. **Given** existing performance benchmarks rely on training optimization and scheduling components, **When** the benchmark suite is built and executed, **Then** every referenced public capability remains accessible at its original public path and runs without performance regression
3. **Given** the existing automated test suite covers training behavior, **When** the full suite runs after refactoring, **Then** 100% of tests pass with zero modifications to external tests or benchmarks and identical logic and assertions in relocated internal unit tests

---

### Edge Cases

- What happens when a new cross-cutting helper does not belong cleanly to any single existing sub-component? → Document clear placement rules in the training overview, or place genuinely shared logic in a dedicated private shared-helper sub-component.
- How are accidental circular dependencies caught if the underlying platform allows mutual references inside the same package? → Prevent cycles through documented layering rules at the training entry point, mandatory peer review checks, and an automated static dependency audit that fails if any cycle is introduced.
- What happens when two internal sub-components need to share helper logic? → Extract or expose the shared logic strictly within the private training boundary using the narrowest internal visibility possible, never widening visibility outside the training module.
- How is bulky static visualization data (such as embedded font glyph tables) prevented from cluttering chart-rendering logic? → Isolate static glyph data into its own dedicated data-only sub-component inside the visualization area.
- What happens if refactored training produces even slight numerical or rendering differences in trained models, metrics, or reports? → Validation fails immediately; deterministic one-epoch CPU validation (core training pass with fixed seed, fixed deterministically prepared splits, and disabled stochastic dropout via a standalone temporary driver writing to the same canonical output directory path across baseline and refactored runs) must produce bit-for-bit identical checksums for the model checkpoint and all non-JSON report artifacts (CSVs, Markdown, SVG, PNG) plus exact metric parity across all non-volatile JSON metrics.

## Requirements _(mandatory)_

### Functional Requirements

- **FR-001**: The system MUST divide the existing ~6,000-line monolithic training component into focused sub-components organized naturally by responsibility (roughly 10 to 15 logical domain sub-components plus the unified entry point and any nested sub-area files, with no rigid minimum or maximum file count), with every individual source file containing at most 800 physical lines of production content — counting all physical lines (including blank lines, inline comments, and documentation comments) outside co-located unit-test blocks (with co-located unit tests placed in trailing test blocks, and excluding any mid-file test blocks if present)
- **FR-002**: The system MUST preserve 100% backward compatibility of the public training interface through a unified entry point — keeping all internal sub-components strictly private, restricting all shared internal helpers exclusively to the training boundary (never widening visibility outside the training module), enforcing exact public interface set equality (every existing public type, operation, field visibility, enum variant, trait behavior, and method signature preserved with zero missing items and zero unintended extra public exports), preserving all existing public API documentation and runnable examples verbatim with zero broken intra-documentation links, and moving pre-existing error-handling logic verbatim (logging any legacy unannotated panic paths for post-refactoring cleanup rather than altering runtime behavior) so existing consumers require zero modifications
- **FR-003**: The system MUST produce bit-identical training and reporting outputs on deterministic CPU execution — running the core split-based one-epoch training pass with a fixed random seed, fixed deterministically prepared data splits (excluding unseeded external augmentation randomness outside the training module), and disabled stochastic dropout via a standalone temporary validation driver targeting the same canonical output directory path for both baseline and refactored runs (archiving baseline checksums and JSON snapshot before clearing and re-running, while leaving external tests and package manifests untouched) MUST yield identical values across all non-volatile training and evaluation metrics in the JSON metrics output (excluding volatile output-location metadata), a bit-for-bit identical trained model checkpoint, and bit-for-bit identical content across all generated report artifacts (tabular CSVs, Markdown report, vector SVG chart, and raster PNG chart) compared to the pre-refactoring baseline
- **FR-004**: The system MUST keep all training sub-components inside the existing single package (without splitting into separate standalone packages) and without regressing incremental verification or release build times compared to the pre-refactoring baseline (measured via a small functional edit to a single sub-component rather than a no-op comment change)
- **FR-005**: The system MUST organize all training sub-components into a strictly one-way, cycle-free production dependency hierarchy (zero circular dependencies and zero upward or same-layer dependencies across production imports, enforcing strict downward layer order `layer(source) > layer(target)`; co-located unit-test imports are excluded from the strict production layering check to allow clean test fixture setup while remaining cycle-free), documented at the training entry point, verified by peer review, and enforced permanently via an automated architectural audit integrated into continuous integration / pre-merge checks
- **FR-006**: The system MUST cleanly separate concerns across distinct responsibilities: core data definitions, audio feature extraction, batch preparation, optimization, mathematical loss calculation, recording-level prediction aggregation, classification metrics computation, model evaluation, report export, core epoch training execution (in-memory training loop, checkpointing, and early stopping), end-to-end platform orchestration with cross-platform anti-leakage validation, and isolated visual chart rendering
- **FR-007**: The system MUST relocate existing internal unit tests into the sub-components they verify with 100% preserved test logic and assertions (updating only internal references as needed), add zero new tests during this pure structural refactoring, leave all external test suites and benchmarks completely unmodified, and pass 100% of automated tests with zero failures (sub-components without direct baseline unit tests—specifically standalone model evaluation and visual chart rendering—remain covered indirectly by existing report-export and orchestration tests, with direct unit test additions explicitly deferred to post-refactoring follow-up)
- **FR-008**: The system MUST keep all existing performance benchmark suites building and executing cleanly without any modifications and without statistically significant performance regressions (zero benchmarks flagged as regressed beyond statistical noise threshold, or median delta `<= +5%` on idle-host verification)
- **FR-009**: The system MUST isolate visual chart rendering (including vector charts, raster images, and embedded font glyph data) into a dedicated visualization sub-area separate from core training and evaluation logic, strictly restricting visualization imports to shared core data definitions and internal visualization-only assets (prohibiting dependencies on training orchestration, evaluation, optimization, loss, batching, or audio extraction)
- **FR-010**: The system MUST document the modular architecture in the overview header of the unified training entry point containing four mandatory sections: (1) a responsibility catalog for every sub-component and nested sub-area, (2) the public interface encapsulation boundary and internal visibility rules, (3) the strict one-way dependency layer hierarchy, and (4) placement guidelines for future cross-cutting helpers and visualization additions
- **FR-011**: Every automated verification gate (architectural audit, deterministic parity validation, incremental build-time check, benchmark non-regression check, and static linting) MUST fail closed with actionable diagnostics reporting the exact violating file, rule identifier or measured metric delta, and required remediation (fix before merge or revert the offending change)

### Key Entities

- **Training Sub-Component**: A private, focused unit of training logic with a single clear responsibility (such as loss calculation or metrics computation) containing at most 800 physical lines of production content (counting blank lines and comments outside co-located unit-test blocks)
- **Unified Public Entry Point**: The single public boundary for the training system that keeps internal sub-components private while exposing all supported public types and operations to maintain backward compatibility without leaking internal organization
- **Dependency Hierarchy**: A documented, strictly cycle-free directional map defining which higher-level sub-components may rely on lower-level sub-components (for example, training orchestration depends on evaluation, which depends on metrics, which depends on core data definitions)
- **Validation Baseline**: A pre-refactoring snapshot capturing deterministic one-epoch CPU core-training outputs (trained model checkpoint checksum, non-volatile JSON metrics, and checksums of all six non-JSON report artifacts), incremental build timings, benchmark baselines, and total passing test count, used to verify zero behavioral or performance regression after refactoring

## Success Criteria _(mandatory)_

### Measurable Outcomes

- **SC-001**: No build-time regression — incremental verification and release build times after making a small functional logic or constant edit to a single training sub-component do not exceed the pre-refactoring baseline by more than 5%
- **SC-002**: Full automated test preservation — 100% of existing automated tests pass with zero failures, the total passing test count strictly equals the pre-refactoring baseline (zero tests added or removed during this structural refactoring), all external tests remain unmodified, and all relocated unit tests retain identical logic and assertions (with indirect-only baseline coverage of standalone evaluation and visualization sub-components explicitly accepted and tracked for post-refactoring follow-up)
- **SC-003**: Deterministic training and reporting parity — a one-epoch deterministic CPU core-training pass (fixed seed, fixed deterministically prepared splits, disabled stochastic dropout, run via a standalone temporary validation driver targeting the same canonical output directory path across baseline and refactored runs) produces zero differences across all non-volatile JSON training and evaluation metrics and exact bit-for-bit checksum matches on the resulting model checkpoint and all six non-JSON report artifacts (tabular CSVs, Markdown summary, vector SVG, and raster PNG) compared to the pre-refactoring baseline
- **SC-004**: Zero breaking changes and strictly encapsulated internals — 100% of existing external callers continue to work without modification, the public entry point exposes the exact baseline public interface set (zero missing items and zero unintended extra public exports), zero internal training sub-components or internal helpers are exposed outside the unified entry point, and all public API documentation builds with zero broken links and 100% passing documentation examples
- **SC-005**: Faster code navigation _(qualitative non-gating outcome)_ — every training responsibility maps to a named sub-component of at most 800 physical production lines listed in the entry-point responsibility catalog, targeting navigation from over 30 seconds (searching a ~6,000-line monolith) to under 10 seconds without requiring a formal timed human trial as a merge gate
- **SC-006**: Bounded sub-component size — every individual training source file contains at most 800 physical lines of production content (including blank lines and comments, excluding co-located unit-test blocks)
- **SC-007**: Zero circular dependencies and ongoing governance — the automated architectural dependency audit reports 0 circular dependencies and 0 upward or same-layer production dependency violations among training sub-components, and is wired into continuous integration / pre-merge checks to prevent future regressions
- **SC-008**: Benchmark compatibility and non-regression — 100% of existing training performance benchmark suites build and execute cleanly without modification, with zero benchmarks flagged as `Performance has regressed` beyond the statistical noise threshold (or median delta `<= +5%` on idle-host confirmation) against the pre-refactoring baseline

## Assumptions

- Team members have the project's standard build and verification toolchain available locally and in continuous integration
- The existing automated test suite (internal unit tests, integration tests, CLI tests, and documentation examples) provides baseline regression protection for core training workflows; standalone model evaluation and visual chart-rendering sub-components currently have zero dedicated direct unit tests and rely on indirect coverage through report-export and orchestration tests, which is documented as an accepted, unmeasured-coverage risk to be addressed after this structural refactoring completes
- Version control is used with feature branches so refactoring work can be reviewed incrementally and rolled back safely if needed
- Standard code editor navigation and symbol lookup features are available when measuring navigation speed
- Incremental builds are enabled by default in the standard development workflow for realistic build-time comparisons
- Existing performance benchmarks are present in the repository for compatibility verification
- No new third-party dependencies are introduced; the refactoring relies exclusively on packages already approved in the project
- The 800-line ceiling applies strictly to production logic per sub-component (excluding co-located unit tests); the exact number of sub-components is governed by cohesive responsibility boundaries rather than an arbitrary file count target
