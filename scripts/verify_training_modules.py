#!/usr/bin/env python3
"""
Architectural Audit CLI for Training Module Refactoring (FR-005, SC-007)

Enforces 5 fail-closed gates against src/training/ modular structure:
- GATE-LAYOUT: Modular directory exists, monolith removed
- GATE-SIZE: All files <= max production lines (default 800)
- GATE-FACADE: 0 pub mod, 0 pub(crate) widening, exact 40-symbol set equality, 4 mandatory doc sections
- GATE-ACYCLIC: 0 cycles, 0 upward layer violations, FR-009 visualization boundary
- GATE-HYGIENE: 0 wildcard sibling imports, 0 decorative separators, 0 emojis

Usage:
    python3 scripts/verify_training_modules.py [--root <repo_root>] [--max-lines 800] [--json]

Exit Codes:
    0 = All gates PASS
    1 = One or more gates FAILED (prints actionable diagnostics)
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# Layer assignments per data-model.md
LAYER_MAP = {
    "types.rs": 0,
    "optim.rs": 0,
    "loss.rs": 0,
    "aggregation.rs": 0,
    "visualization/fonts.rs": 0,
    "run_dir.rs": 1,
    "metrics.rs": 1,
    "extraction.rs": 1,
    "batch.rs": 1,
    "visualization/svg.rs": 1,
    "visualization/png.rs": 1,
    "visualization/mod.rs": 2,
    "evaluation.rs": 2,
    "reports.rs": 3,
    "trainer.rs": 4,
    "pipeline.rs": 5,
    "mod.rs": 6,
}

# Exact 40 public symbols: 38 from training-run-artifacts.md + 2 from gpu-augmentation-pipeline.md
REQUIRED_PUBLIC_SYMBOLS = {
    # Types (15 = 9 existing + 6 new)
    "DataSplits",
    "DualLevelEvaluation",
    "DurianBatch",
    "EpochHistoryEntry",
    "EvaluationReport",
    "RecordingPredictionDetail",
    "TapSample",
    "TrainingOptions",
    "TrainingOutcome",
    "RunOutputMode",
    "ResolvedRunDir",
    "RunInvocationContext",
    "LatestRunMetricsSummary",
    "LatestRunReference",
    "ResolvedWarmStart",
    # Optimizers & Control (4)
    "EarlyStopping",
    "EarlyStoppingAction",
    "GradientDescent",
    "LearningRateSchedule",
    # Loss (1)
    "weighted_cross_entropy_loss",
    # Aggregation (2)
    "aggregate_recording_probas",
    "aggregate_recording_probabilities",
    # Metrics (1)
    "ConfusionMatrix3x3",
    # Extraction (2)
    "extract_dataset_tap_samples",
    "extract_tap_samples_from_waveform",
    # Batch & Normalization (5 = 3 existing + 2 new GPU-accelerated on-device batch prep)
    "collate_tap_batch",
    "collate_tap_batch_3ch",
    "compute_channel_norm_stats",
    "compute_delta_on_device",
    "OnDeviceBatchPreparer",
    # Evaluation (1)
    "evaluate_model",
    # Reports (1)
    "export_training_reports",
    # Training Loop (1)
    "train_model_on_splits",
    # Pipeline & Anti-Leakage (2)
    "run_platform_training",
    "verify_cross_platform_anti_leakage",
    # Run Directory Lifecycle (5 new)
    "default_platform_artifact_root",
    "prepare_training_run_dir",
    "prepare_training_run_dir_under",
    "resolve_warm_start_checkpoint",
    "read_latest_run_reference",
}

# 4 mandatory documentation section markers in mod.rs (FR-010)
REQUIRED_DOC_SECTIONS = [
    "Submodule Responsibility Catalog",
    "Public Facade Boundary",
    "Acyclic Dependency Hierarchy",
    "Placement Guidelines",
]


def strip_comments_and_strings(source: str) -> str:
    """Strip line comments, block comments, char literals, and string literals while preserving line structure."""
    result: List[str] = []
    i = 0
    n = len(source)

    while i < n:
        # Line comments
        if source[i : i + 2] == "//":
            end = source.find("\n", i)
            if end == -1:
                result.append(" " * (n - i))
                break
            result.append(" " * (end - i))
            i = end
            continue

        # Nested block comments
        if source[i : i + 2] == "/*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif source[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            block = source[i:j]
            result.append(re.sub(r"[^\n]", " ", block))
            i = j
            continue

        # Raw string literals: r"..." or r#"..."# (also br"..." / br#"..."#)
        if source[i] == "r" or (source[i] == "b" and i + 1 < n and source[i + 1] == "r"):
            # Ensure not part of an identifier (e.g., foo_r"...")
            if i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"):
                r_idx = i + 1 if source[i] == "b" else i
                j = r_idx + 1
                hash_count = 0
                while j < n and source[j] == "#":
                    hash_count += 1
                    j += 1
                if j < n and source[j] == '"':
                    end_pattern = '"' + "#" * hash_count
                    end = source.find(end_pattern, j + 1)
                    if end != -1:
                        block = source[i : end + len(end_pattern)]
                        result.append(re.sub(r"[^\n]", " ", block))
                        i = end + len(end_pattern)
                        continue

        # Normal string literals
        if source[i] == '"':
            result.append(" ")
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    result.append("\n" if source[i + 1] == "\n" else "  ")
                    i += 2
                elif source[i] == '"':
                    result.append(" ")
                    i += 1
                    break
                else:
                    result.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue

        # Char literals (avoiding Rust lifetimes like 'a or 'static)
        if source[i] == "'":
            if i + 2 < n and source[i + 1] != "\\" and source[i + 1] != "\n" and source[i + 2] == "'":
                result.append("   ")
                i += 3
                continue
            if i + 2 < n and source[i + 1] == "\\":
                end = source.find("'", i + 2)
                newline = source.find("\n", i + 2)
                if end != -1 and (newline == -1 or end < newline):
                    result.append(" " * (end - i + 1))
                    i = end + 1
                    continue

        result.append(source[i])
        i += 1

    return "".join(result)


def compute_test_line_mask(stripped_content: str) -> List[bool]:
    """
    Return a per-line boolean mask indicating whether each line lies inside a #[cfg(test)] block.

    Operates on comment- and string-stripped Rust source so doc comments mentioning
    `#[cfg(test)]` never trigger false positives, and exits mid-file `#[cfg(test)]`
    blocks cleanly as soon as the block's opening brace closes (`test_brace_depth == 0`).
    """
    lines = stripped_content.split("\n")
    mask: List[bool] = []

    in_test_block = False
    saw_brace = False
    test_brace_depth = 0

    for line in lines:
        if not in_test_block and re.search(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", line):
            in_test_block = True
            saw_brace = False
            test_brace_depth = 0

        if in_test_block:
            mask.append(True)
            opens = line.count("{")
            closes = line.count("}")
            if opens > 0:
                saw_brace = True
            test_brace_depth += opens - closes

            if saw_brace and test_brace_depth <= 0:
                in_test_block = False
                saw_brace = False
                test_brace_depth = 0
            elif not saw_brace and ";" in line:
                # Single-statement #[cfg(test)] item without braces (e.g. `#[cfg(test)] use ...;`)
                in_test_block = False
        else:
            mask.append(False)

    return mask


def count_production_lines(file_path: Path) -> int:
    """Count all physical lines (including blank lines and comments) outside #[cfg(test)] blocks."""
    content = file_path.read_text(encoding="utf-8")
    raw_lines = content.splitlines()
    if not raw_lines:
        return 0

    stripped = strip_comments_and_strings(content)
    # Align stripped lines with raw physical lines (dropping trailing empty split after final \n)
    stripped_lines = stripped.splitlines()
    mask = compute_test_line_mask("\n".join(stripped_lines))

    return sum(1 for is_test in mask[: len(raw_lines)] if not is_test)


def split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split text by `sep` at brace nesting depth 0."""
    parts: List[str] = []
    current: List[str] = []
    depth = 0

    for ch in text:
        if ch == "{":
            depth += 1
            current.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch == sep and depth == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
        else:
            current.append(ch)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def expand_use_tree(tree: str) -> List[str]:
    """Recursively expand nested Rust `use` trees into flat import paths."""
    cleaned = re.sub(r"\s+", " ", tree).strip()
    if not cleaned:
        return []

    brace_idx = cleaned.find("{")
    if brace_idx == -1:
        # Strip optional `as Alias`
        path = re.split(r"\s+as\s+", cleaned, maxsplit=1)[0].strip()
        return [path] if path else []

    # Find matching closing brace for the first `{`
    depth = 0
    end_idx = -1
    for idx in range(brace_idx, len(cleaned)):
        if cleaned[idx] == "{":
            depth += 1
        elif cleaned[idx] == "}":
            depth -= 1
            if depth == 0:
                end_idx = idx
                break

    if end_idx == -1:
        return []

    prefix = cleaned[:brace_idx].strip()
    inner = cleaned[brace_idx + 1 : end_idx].strip()
    results: List[str] = []

    for item in split_top_level(inner, ","):
        if item == "self" or item.startswith("self "):
            base = prefix.rstrip(":").strip()
            if base:
                results.append(base)
        else:
            joined = f"{prefix}{item}" if prefix.endswith("::") or not prefix else f"{prefix}::{item}"
            results.extend(expand_use_tree(joined))

    return results


def extract_public_symbols(mod_rs_path: Path) -> Set[str]:
    """Extract all public symbols exported from mod.rs via pub use, pub fn, pub struct, etc."""
    content = mod_rs_path.read_text(encoding="utf-8")
    stripped = strip_comments_and_strings(content)
    mask = compute_test_line_mask(stripped)
    prod_content = "\n".join(
        line for line, is_test in zip(stripped.split("\n"), mask) if not is_test
    )

    symbols: Set[str] = set()

    # Expand all `pub use ...;` statements (including multi-line and nested trees)
    for match in re.finditer(r"\bpub\s+use\s+([^;]+);", prod_content, re.MULTILINE):
        tree = match.group(1)
        for path in expand_use_tree(tree):
            if path.endswith("::*") or path == "*":
                continue
            leaf = path.split("::")[-1].strip()
            if leaf:
                symbols.add(leaf)

    # Match pub fn
    for match in re.finditer(r"\bpub\s+(?:async\s+)?fn\s+([\w]+)\s*[<(]", prod_content):
        symbols.add(match.group(1))

    # Match pub struct/enum/type/const/trait
    for match in re.finditer(r"\bpub\s+(?:struct|enum|type|const|trait)\s+([\w]+)", prod_content):
        symbols.add(match.group(1))

    return symbols


def check_pub_mod(file_path: Path, rel_label: str) -> List[str]:
    """Check for any pub mod declarations in production code (should be 0)."""
    content = file_path.read_text(encoding="utf-8")
    stripped = strip_comments_and_strings(content)
    mask = compute_test_line_mask(stripped)

    violations: List[str] = []
    for i, (line, is_test) in enumerate(zip(stripped.split("\n"), mask), 1):
        if is_test:
            continue
        if re.search(r"\bpub(?:\s*\([^)]*\))?\s+mod\s+\w+", line):
            violations.append(f"{rel_label}:{i}: {line.strip()}")

    return violations


def check_pub_crate_widening(training_root: Path) -> List[str]:
    """Check for any pub(crate) visibility widening across src/training/**/*.rs production code."""
    violations: List[str] = []
    for rs_file in sorted(training_root.rglob("*.rs")):
        content = rs_file.read_text(encoding="utf-8")
        stripped = strip_comments_and_strings(content)
        mask = compute_test_line_mask(stripped)
        rel_path = rs_file.relative_to(training_root)

        for i, (line, is_test) in enumerate(zip(stripped.split("\n"), mask), 1):
            if is_test:
                continue
            if re.search(r"\bpub\s*\(\s*crate\s*\)", line):
                violations.append(
                    f"src/training/{rel_path}:{i}: pub(crate) visibility widening is forbidden (use pub(super))"
                )

    return violations


def check_glob_imports(mod_rs_path: Path) -> List[str]:
    """Check for glob pub use statements (should be 0)."""
    content = mod_rs_path.read_text(encoding="utf-8")
    stripped = strip_comments_and_strings(content)
    mask = compute_test_line_mask(stripped)

    violations: List[str] = []
    for i, (line, is_test) in enumerate(zip(stripped.split("\n"), mask), 1):
        if is_test:
            continue
        if re.search(r"\bpub\s+use\s+.*::\*", line):
            violations.append(f"src/training/mod.rs:{i}: {line.strip()}")

    return violations


def check_doc_sections(mod_rs_path: Path) -> List[str]:
    """Check for 4 mandatory documentation sections in mod.rs."""
    content = mod_rs_path.read_text(encoding="utf-8")

    missing = []
    for section in REQUIRED_DOC_SECTIONS:
        if section not in content:
            missing.append(section)

    return missing


def resolve_target_segments(segments: List[str], training_root: Path) -> Optional[str]:
    """Resolve a module path segment list under src/training/ to a canonical relative `.rs` file."""
    if not segments:
        return None

    # Check longest matching module path first (e.g. ["visualization", "fonts"] -> visualization/fonts.rs)
    for length in range(len(segments), 0, -1):
        sub = segments[:length]
        rel_dir_mod = "/".join(sub) + "/mod.rs"
        rel_file = "/".join(sub) + ".rs"

        if (training_root / rel_file).is_file() or rel_file in LAYER_MAP:
            return rel_file
        if (training_root / rel_dir_mod).is_file() or rel_dir_mod in LAYER_MAP:
            return rel_dir_mod

    return None


def resolve_super_path(
    current_file: Path,
    super_count: int,
    remaining_segments: List[str],
    training_root: Path,
) -> Optional[str]:
    """
    Resolve `super::...::<segments>` relative to `current_file` (relative to `training_root`).

    Examples:
    - `visualization/png.rs` (`["visualization", "png"]`) + `super::fonts` -> `visualization/fonts.rs`
    - `visualization/png.rs` + `super::super::types` -> `types.rs`
    - `reports.rs` (`["reports"]`) + `super::visualization` -> `visualization/mod.rs`
    - `visualization/mod.rs` (`["visualization"]`) + `super::types` -> `types.rs`
    """
    if not remaining_segments:
        return None

    if current_file.name == "mod.rs":
        module_segments = list(current_file.parts[:-1])
    else:
        module_segments = list(current_file.parts[:-1]) + [current_file.stem]

    if super_count > len(module_segments):
        # Escapes above src/training/ (e.g. crate root)
        return None

    base = module_segments[: len(module_segments) - super_count]
    return resolve_target_segments(base + remaining_segments, training_root)


def resolve_use_path(use_path: str, current_file: Path, training_root: Path) -> Set[str]:
    """Resolve a (possibly nested/grouped) Rust `use` tree to concrete module keys under src/training/."""
    deps: Set[str] = set()

    for flat_path in expand_use_tree(use_path):
        parts = [p.strip() for p in flat_path.split("::") if p.strip()]
        if not parts:
            continue

        if parts[0] == "super":
            super_count = 0
            while super_count < len(parts) and parts[super_count] == "super":
                super_count += 1
            remaining = parts[super_count:]
            resolved = resolve_super_path(current_file, super_count, remaining, training_root)
            if resolved:
                deps.add(resolved)
        elif parts[0] == "crate" and len(parts) >= 3 and parts[1] == "training":
            resolved = resolve_target_segments(parts[2:], training_root)
            if resolved:
                deps.add(resolved)
        elif current_file.name == "mod.rs":
            # Relative child import inside mod.rs or visualization/mod.rs (e.g. `use png::...;`)
            base = list(current_file.parts[:-1])
            resolved = resolve_target_segments(base + parts, training_root)
            if resolved:
                deps.add(resolved)

    return deps


def extract_dependencies(file_path: Path, training_root: Path) -> Tuple[Set[str], Set[str]]:
    """
    Extract production and test dependencies from a Rust file.
    Returns (production_deps, test_deps) as sets of canonical module keys.
    """
    content = file_path.read_text(encoding="utf-8")
    rel_path = file_path.relative_to(training_root)
    self_key = rel_path.as_posix()

    stripped = strip_comments_and_strings(content)
    in_test = compute_test_line_mask(stripped)

    production_deps: Set[str] = set()
    test_deps: Set[str] = set()

    # 1. Module ownership declarations (`mod <child>;`) inside mod.rs / visualization/mod.rs
    if rel_path.name == "mod.rs":
        base = list(rel_path.parts[:-1])
        for match in re.finditer(r"\bmod\s+([\w]+)\s*;", stripped):
            line_num = stripped[: match.start()].count("\n")
            is_test_line = line_num < len(in_test) and in_test[line_num]
            child_mod = match.group(1)
            resolved = resolve_target_segments(base + [child_mod], training_root)
            if resolved and resolved != self_key:
                if is_test_line:
                    test_deps.add(resolved)
                else:
                    production_deps.add(resolved)

    # 2. All semicolon-terminated `use ...;` statements (supporting multi-line and nested trees)
    for match in re.finditer(r"\buse\s+([^;]+);", stripped, re.MULTILINE):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        deps = resolve_use_path(match.group(1), rel_path, training_root)
        deps.discard(self_key)

        if is_test_line:
            test_deps.update(deps)
        else:
            production_deps.update(deps)

    # 3. Inline relative paths (`super::<mod>::...`, `super::super::<mod>::...`)
    for match in re.finditer(r"\b(super(?:::super)*)::([\w]+(?:::[\w]+)*)::", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]

        super_count = match.group(1).count("super")
        remaining = match.group(2).split("::")
        resolved = resolve_super_path(rel_path, super_count, remaining, training_root)
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    # 4. Inline absolute paths (`crate::training::<mod>::...`)
    for match in re.finditer(r"\bcrate::training::([\w]+(?:::[\w]+)*)::", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]

        remaining = match.group(1).split("::")
        resolved = resolve_target_segments(remaining, training_root)
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    return production_deps, test_deps


def build_dependency_graph(training_root: Path) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Build production and test dependency graphs."""
    prod_graph: Dict[str, Set[str]] = {}
    test_graph: Dict[str, Set[str]] = {}

    for rs_file in sorted(training_root.rglob("*.rs")):
        rel_path = rs_file.relative_to(training_root)
        module_key = rel_path.as_posix()

        prod_deps, test_deps = extract_dependencies(rs_file, training_root)
        prod_graph[module_key] = prod_deps
        test_graph[module_key] = test_deps

    return prod_graph, test_graph


def detect_cycles(graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Detect cycles using Kahn's topological sort. Returns list of cycles found."""
    in_degree = {node: 0 for node in graph}
    for node in graph:
        for dep in graph[node]:
            if dep in in_degree:
                in_degree[dep] += 1

    queue = [node for node, degree in in_degree.items() if degree == 0]
    sorted_nodes = []

    while queue:
        node = queue.pop(0)
        sorted_nodes.append(node)

        for dep in graph[node]:
            if dep in in_degree:
                in_degree[dep] -= 1
                if in_degree[dep] == 0:
                    queue.append(dep)

    if len(sorted_nodes) != len(graph):
        cycle_nodes = sorted(node for node in in_degree if in_degree[node] > 0)
        return [cycle_nodes]

    return []


def check_layer_violations(graph: Dict[str, Set[str]]) -> List[str]:
    """Check for upward or same-layer dependency violations."""
    violations = []

    for source, deps in sorted(graph.items()):
        source_layer = LAYER_MAP.get(source)
        if source_layer is None:
            violations.append(f"{source}: Unregistered module missing from LAYER_MAP")
            continue

        for dep in sorted(deps):
            dep_layer = LAYER_MAP.get(dep)
            if dep_layer is None:
                violations.append(f"{source} -> {dep}: Dependency target missing from LAYER_MAP")
                continue

            # Strict rule: layer(source) > layer(target)
            if source_layer <= dep_layer:
                violations.append(
                    f"{source} (Layer {source_layer}) -> {dep} (Layer {dep_layer}): "
                    f"Upward or same-layer violation"
                )

    return violations


def check_visualization_boundary(graph: Dict[str, Set[str]]) -> List[str]:
    """Check FR-009 visualization import boundary."""
    violations = []

    for source, deps in sorted(graph.items()):
        if source.startswith("visualization/"):
            for dep in sorted(deps):
                if dep != "types.rs" and not dep.startswith("visualization/"):
                    violations.append(
                        f"{source} imports {dep}: Visualization boundary violation (FR-009)"
                    )

    return violations


def check_hygiene(training_root: Path) -> List[str]:
    """Check for use super::* in production code, decorative separators, and emojis."""
    violations = []

    for rs_file in sorted(training_root.rglob("*.rs")):
        content = rs_file.read_text(encoding="utf-8")
        rel_path = rs_file.relative_to(training_root)

        stripped = strip_comments_and_strings(content)
        lines = content.split("\n")
        stripped_lines = stripped.split("\n")
        test_mask = compute_test_line_mask(stripped)

        for i, (line, stripped_line, is_test) in enumerate(
            zip(lines, stripped_lines, test_mask), 1
        ):
            # Decorative separators and emojis are banned across the entire file
            if re.search(r"//\s*[=]{3,}", line) or re.search(r"//\s*[-]{3,}", line):
                violations.append(f"{rel_path}:{i}: Decorative separator")

            if re.search(
                r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]",
                line,
            ):
                violations.append(f"{rel_path}:{i}: Emoji character")

            # `use super::*;` is forbidden in production code (allowed in #[cfg(test)] mod tests)
            if not is_test and re.search(r"\buse\s+super::\*", stripped_line):
                violations.append(f"{rel_path}:{i}: use super::* in production code")

    return violations


def main():
    parser = argparse.ArgumentParser(
        description="Architectural audit for training module refactoring"
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Repository root path (default: current directory)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=800,
        help="Maximum production lines per file (default: 800)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    args = parser.parse_args()

    repo_root = Path(args.root).resolve()
    training_dir = repo_root / "src" / "training"
    training_rs = repo_root / "src" / "training.rs"
    mod_rs = training_dir / "mod.rs"
    viz_mod_rs = training_dir / "visualization" / "mod.rs"

    failures: List[str] = []
    results = {
        "gate_layout": {"passed": False, "violations": []},
        "gate_size": {"passed": False, "violations": [], "line_counts": {}},
        "gate_facade": {"passed": False, "violations": []},
        "gate_acyclic": {"passed": False, "violations": [], "prod_edges": {}},
        "gate_hygiene": {"passed": False, "violations": []},
    }

    # GATE-LAYOUT
    if not training_dir.exists():
        results["gate_layout"]["violations"].append("src/training/ directory does not exist")
        failures.append("GATE-LAYOUT FAILED: src/training/ directory does not exist")

    if training_rs.exists():
        results["gate_layout"]["violations"].append(
            "src/training.rs still exists (should be removed)"
        )
        failures.append("GATE-LAYOUT FAILED: src/training.rs still exists")

    if not mod_rs.exists() and training_dir.exists():
        results["gate_layout"]["violations"].append("src/training/mod.rs does not exist")
        failures.append("GATE-LAYOUT FAILED: src/training/mod.rs does not exist")

    if not results["gate_layout"]["violations"]:
        results["gate_layout"]["passed"] = True

    # GATE-SIZE
    if training_dir.exists():
        for rs_file in sorted(training_dir.rglob("*.rs")):
            rel_key = rs_file.relative_to(training_dir).as_posix()
            line_count = count_production_lines(rs_file)
            results["gate_size"]["line_counts"][rel_key] = line_count
            if line_count > args.max_lines:
                rel_path = rs_file.relative_to(repo_root)
                violation = f"{rel_path}: {line_count} lines (max: {args.max_lines})"
                results["gate_size"]["violations"].append(violation)
                failures.append(f"GATE-SIZE FAILED: {violation}")

        if not results["gate_size"]["violations"]:
            results["gate_size"]["passed"] = True

    # GATE-FACADE
    if mod_rs.exists():
        # Check pub mod in mod.rs and visualization/mod.rs
        pub_mod_violations = check_pub_mod(mod_rs, "src/training/mod.rs")
        if viz_mod_rs.exists():
            pub_mod_violations.extend(
                check_pub_mod(viz_mod_rs, "src/training/visualization/mod.rs")
            )
        if pub_mod_violations:
            results["gate_facade"]["violations"].extend(pub_mod_violations)
            failures.append(
                f"GATE-FACADE FAILED: Found {len(pub_mod_violations)} pub mod declarations"
            )

        # Check pub(crate) visibility widening across src/training/**/*.rs
        pub_crate_violations = check_pub_crate_widening(training_dir)
        if pub_crate_violations:
            results["gate_facade"]["violations"].extend(pub_crate_violations)
            failures.append(
                f"GATE-FACADE FAILED: Found {len(pub_crate_violations)} pub(crate) widening violations"
            )

        # Check glob imports
        glob_violations = check_glob_imports(mod_rs)
        if glob_violations:
            results["gate_facade"]["violations"].extend(glob_violations)
            failures.append(
                f"GATE-FACADE FAILED: Found {len(glob_violations)} glob pub use statements"
            )

        # Check symbol set equality
        actual_symbols = extract_public_symbols(mod_rs)
        missing = REQUIRED_PUBLIC_SYMBOLS - actual_symbols
        extra = actual_symbols - REQUIRED_PUBLIC_SYMBOLS

        if missing:
            violation = f"Missing required symbols: {', '.join(sorted(missing))}"
            results["gate_facade"]["violations"].append(violation)
            failures.append(f"GATE-FACADE FAILED: {violation}")

        if extra:
            violation = f"Extra unexpected symbols: {', '.join(sorted(extra))}"
            results["gate_facade"]["violations"].append(violation)
            failures.append(f"GATE-FACADE FAILED: {violation}")

        # Check documentation sections
        missing_docs = check_doc_sections(mod_rs)
        if missing_docs:
            violation = f"Missing doc sections: {', '.join(missing_docs)}"
            results["gate_facade"]["violations"].append(violation)
            failures.append(f"GATE-FACADE FAILED: {violation}")

        if not results["gate_facade"]["violations"]:
            results["gate_facade"]["passed"] = True

    # GATE-ACYCLIC
    if training_dir.exists():
        prod_graph, test_graph = build_dependency_graph(training_dir)
        results["gate_acyclic"]["prod_edges"] = {
            k: sorted(v) for k, v in sorted(prod_graph.items())
        }

        # Check production cycles
        prod_cycles = detect_cycles(prod_graph)
        if prod_cycles:
            for cycle in prod_cycles:
                violation = f"Cycle detected: {' -> '.join(cycle)}"
                results["gate_acyclic"]["violations"].append(violation)
                failures.append(f"GATE-ACYCLIC FAILED: {violation}")

        # Check test cycles
        test_cycles = detect_cycles(test_graph)
        if test_cycles:
            for cycle in test_cycles:
                violation = f"Test cycle detected: {' -> '.join(cycle)}"
                results["gate_acyclic"]["violations"].append(violation)
                failures.append(f"GATE-ACYCLIC FAILED: {violation}")

        # Check layer violations
        layer_violations = check_layer_violations(prod_graph)
        if layer_violations:
            results["gate_acyclic"]["violations"].extend(layer_violations)
            for v in layer_violations:
                failures.append(f"GATE-ACYCLIC FAILED: {v}")

        # Check visualization boundary
        viz_violations = check_visualization_boundary(prod_graph)
        if viz_violations:
            results["gate_acyclic"]["violations"].extend(viz_violations)
            for v in viz_violations:
                failures.append(f"GATE-ACYCLIC FAILED: {v}")

        if not results["gate_acyclic"]["violations"]:
            results["gate_acyclic"]["passed"] = True

    # GATE-HYGIENE
    if training_dir.exists():
        hygiene_violations = check_hygiene(training_dir)
        if hygiene_violations:
            results["gate_hygiene"]["violations"].extend(hygiene_violations)
            for v in hygiene_violations:
                failures.append(f"GATE-HYGIENE FAILED: {v}")

        if not results["gate_hygiene"]["violations"]:
            results["gate_hygiene"]["passed"] = True

    # Output results
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        if failures:
            print("ARCHITECTURAL AUDIT FAILED\n", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            print(
                "\nRemediation: Fix the violations above and re-run the audit.",
                file=sys.stderr,
            )
        else:
            print("ARCHITECTURAL AUDIT PASSED")
            print(
                "All 5 gates (LAYOUT, SIZE, FACADE, ACYCLIC, HYGIENE) validated successfully."
            )

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
