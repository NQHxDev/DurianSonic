#!/usr/bin/env python3
"""
Architectural Audit CLI for Model Module Refactoring (FR-001, FR-002, FR-007, FR-010, FR-011)

Enforces 5 fail-closed gates against src/model/ modular structure:
- GATE-LAYOUT: Modular directory exists, monolith removed, every .rs file mapped in LAYER_MAP
- GATE-SIZE: All files <= max physical production lines outside #[cfg(test)] (default 500)
- GATE-FACADE: 0 pub mod, 0 pub(crate)/pub(in ...), 0 bare pub in checkpoint.rs,
               0 glob pub use, exact 14-symbol set equality, 4 mandatory doc headings & 7 catalog entries
- GATE-ACYCLIC: 0 prod cycles, 0 test cycles, strict layer(src) > layer(dst) across Layers 0..=4,
                lower-layer pretrained inherent call guard, bidirectional legacy_cnn.rs isolation (prod & test)
- GATE-HYGIENE: 0 use super::* in prod, 0 non-doc decorative separators, 0 Unicode emojis

Usage:
    python3 scripts/verify_model_modules.py [--root <repo_root>] [--max-lines 500] [--json]

Exit Codes:
    0 = All gates PASS
    1 = One or more gates FAILED (prints actionable fail-closed diagnostics)
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# Layer assignments per specs/006-model-module-refactoring/data-model.md
LAYER_MAP: Dict[str, int] = {
    "types.rs": 0,
    "blocks.rs": 0,
    "checkpoint.rs": 0,
    "backbone.rs": 1,
    "legacy_cnn.rs": 1,
    "pretrained.rs": 2,
    "mobilenetv4.rs": 3,
    "mod.rs": 4,
}

# Domain submodules required to appear in mod.rs catalog (FR-010)
DOMAIN_SUBMODULES: List[str] = [
    "types.rs",
    "blocks.rs",
    "checkpoint.rs",
    "backbone.rs",
    "legacy_cnn.rs",
    "pretrained.rs",
    "mobilenetv4.rs",
]

# Exact 14 public symbols per contracts/model-public-api.md Section 1.2
REQUIRED_PUBLIC_SYMBOLS: Set[str] = {
    # Shared model types & metadata schemas (4)
    "PoolingMode",
    "BackboneInitMode",
    "PretrainedManifest",
    "ModelBundleMetadata",
    # Reusable neural network building blocks (3)
    "ConvBnAct",
    "FusedInvertedBottleneck",
    "UniversalInvertedBottleneck",
    # Primary MobileNetV4-Conv-Small backbone (1)
    "MobileNetV4Backbone",
    # Pretrained weight constants (2)
    "DEFAULT_PRETRAINED_SOURCE_REPO",
    "EXPECTED_BACKBONE_TENSORS",
    # Acoustic fusion head & composed MobileNetV4 model (2)
    "AcousticFusionHead",
    "DurianMobileNetV4",
    # Legacy/baseline acoustic CNN architecture (2)
    "ConvBlock",
    "DurianAudioCnn",
}

# 4 mandatory structured overview documentation headings in src/model/mod.rs (FR-010)
REQUIRED_DOC_HEADINGS: List[str] = [
    "//! ## Submodule Responsibility Catalog",
    "//! ## Public Facade Boundary",
    "//! ## Acyclic Dependency Hierarchy",
    "//! ## Placement Guidelines",
]

# Layer 0-1 submodules forbidden from calling Layer 2 pretrained inherent methods in production code
LOWER_LAYER_FILES: Set[str] = {
    "types.rs",
    "blocks.rs",
    "checkpoint.rs",
    "backbone.rs",
    "legacy_cnn.rs",
}

PRETRAINED_INHERENT_METHODS: Tuple[str, ...] = (
    "load_pretrained_package",
    "load_pretrained_package_with_pooling",
    "prepare_from_safetensors_with_source",
    "prepare_from_safetensors",
)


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

        # Raw string literals: r"..." / r#"..."# / br"..." / br#"..."#
        if source[i] == "r" or (source[i] == "b" and i + 1 < n and source[i + 1] == "r"):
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
    blocks cleanly as soon as the block's opening brace closes (`test_brace_depth == 0`)
    or a single-statement `#[cfg(test)] ...;` item terminates.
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
        path = re.split(r"\s+as\s+", cleaned, maxsplit=1)[0].strip()
        return [path] if path else []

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
    """Extract all public symbols exported from src/model/mod.rs via pub use or pub items."""
    content = mod_rs_path.read_text(encoding="utf-8")
    stripped = strip_comments_and_strings(content)
    mask = compute_test_line_mask(stripped)
    prod_content = "\n".join(
        line for line, is_test in zip(stripped.split("\n"), mask) if not is_test
    )

    symbols: Set[str] = set()

    for match in re.finditer(r"\bpub\s+use\s+([^;]+);", prod_content, re.MULTILINE):
        tree = match.group(1)
        for path in expand_use_tree(tree):
            if path.endswith("::*") or path == "*":
                continue
            leaf = path.split("::")[-1].strip()
            if leaf:
                symbols.add(leaf)

    for match in re.finditer(r"\bpub\s+(?:async\s+)?fn\s+([\w]+)\s*[<(]", prod_content):
        symbols.add(match.group(1))

    for match in re.finditer(r"\bpub\s+(?:struct|enum|type|const|trait|static)\s+([\w]+)", prod_content):
        symbols.add(match.group(1))

    return symbols


def resolve_target_segments(segments: List[str], model_root: Path) -> Optional[str]:
    """Resolve a module path segment list under src/model/ to a canonical relative `.rs` file."""
    if not segments:
        return None

    for length in range(len(segments), 0, -1):
        sub = segments[:length]
        rel_dir_mod = "/".join(sub) + "/mod.rs"
        rel_file = "/".join(sub) + ".rs"

        if (model_root / rel_file).is_file() or rel_file in LAYER_MAP:
            return rel_file
        if (model_root / rel_dir_mod).is_file() or rel_dir_mod in LAYER_MAP:
            return rel_dir_mod

    return None


def resolve_super_path(
    current_file: Path,
    super_count: int,
    remaining_segments: List[str],
    model_root: Path,
    extra_mod_depth: int = 0,
) -> Optional[str]:
    """Resolve `super::...::<segments>` relative to `current_file` under `src/model/`."""
    if not remaining_segments:
        return None

    if current_file.name == "mod.rs":
        module_segments = list(current_file.parts[:-1])
    else:
        module_segments = list(current_file.parts[:-1]) + [current_file.stem]

    if extra_mod_depth > 0:
        module_segments = module_segments + ["tests"] * extra_mod_depth

    if super_count > len(module_segments):
        return None

    base = module_segments[: len(module_segments) - super_count]
    return resolve_target_segments(base + remaining_segments, model_root)


def resolve_use_path(
    use_path: str,
    current_file: Path,
    model_root: Path,
    extra_mod_depth: int = 0,
) -> Set[str]:
    """Resolve a Rust `use` tree to concrete module keys under src/model/."""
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
            resolved = resolve_super_path(
                current_file, super_count, remaining, model_root, extra_mod_depth=extra_mod_depth
            )
            if resolved:
                deps.add(resolved)
        elif parts[0] == "crate" and len(parts) >= 3 and parts[1] == "model":
            resolved = resolve_target_segments(parts[2:], model_root)
            if resolved:
                deps.add(resolved)
        elif current_file.name == "mod.rs":
            base = list(current_file.parts[:-1])
            resolved = resolve_target_segments(base + parts, model_root)
            if resolved:
                deps.add(resolved)

    return deps


def extract_dependencies(file_path: Path, model_root: Path) -> Tuple[Set[str], Set[str]]:
    """Extract production and test dependencies from a Rust file under src/model/."""
    content = file_path.read_text(encoding="utf-8")
    rel_path = file_path.relative_to(model_root)
    self_key = rel_path.as_posix()

    stripped = strip_comments_and_strings(content)
    in_test = compute_test_line_mask(stripped)

    production_deps: Set[str] = set()
    test_deps: Set[str] = set()

    # 1. Module ownership declarations (`mod <child>;`) inside mod.rs
    if rel_path.name == "mod.rs":
        base = list(rel_path.parts[:-1])
        for match in re.finditer(r"\bmod\s+([\w]+)\s*;", stripped):
            line_num = stripped[: match.start()].count("\n")
            is_test_line = line_num < len(in_test) and in_test[line_num]
            child_mod = match.group(1)
            resolved = resolve_target_segments(base + [child_mod], model_root)
            if resolved and resolved != self_key:
                if is_test_line:
                    test_deps.add(resolved)
                else:
                    production_deps.add(resolved)

    # 2. All semicolon-terminated `use ...;` statements
    for match in re.finditer(r"\buse\s+([^;]+);", stripped, re.MULTILINE):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        extra_depth = 1 if is_test_line else 0
        deps = resolve_use_path(match.group(1), rel_path, model_root, extra_mod_depth=extra_depth)
        deps.discard(self_key)
        if is_test_line:
            test_deps.update(deps)
        else:
            production_deps.update(deps)

    # 3. Inline relative paths (`super::<mod>::...`)
    for match in re.finditer(r"\b(super(?:::super)*)::([\w]+(?:::[\w]+)*)::", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        extra_depth = 1 if is_test_line else 0
        super_count = match.group(1).count("super")
        remaining = match.group(2).split("::")
        resolved = resolve_super_path(
            rel_path, super_count, remaining, model_root, extra_mod_depth=extra_depth
        )
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    # 4. Inline absolute paths (`crate::model::<mod>::...`)
    for match in re.finditer(r"\bcrate::model::([\w]+(?:::[\w]+)*)::", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        remaining = match.group(1).split("::")
        resolved = resolve_target_segments(remaining, model_root)
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    return production_deps, test_deps


def build_dependency_graph(model_root: Path) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Build independent production and co-located test dependency graphs."""
    prod_graph: Dict[str, Set[str]] = {}
    test_graph: Dict[str, Set[str]] = {}

    for rs_file in sorted(model_root.rglob("*.rs")):
        rel_path = rs_file.relative_to(model_root)
        module_key = rel_path.as_posix()
        prod_deps, test_deps = extract_dependencies(rs_file, model_root)
        prod_graph[module_key] = prod_deps
        test_graph[module_key] = test_deps

    return prod_graph, test_graph


def detect_cycles(graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Detect cycles using Kahn's topological sort."""
    in_degree = {node: 0 for node in graph}
    for node in graph:
        for dep in graph[node]:
            if dep in in_degree:
                in_degree[dep] += 1

    queue = [node for node, degree in in_degree.items() if degree == 0]
    sorted_nodes: List[str] = []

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


def add_diagnostic(
    diagnostics: List[Dict[str, str]],
    gates: Dict[str, Dict],
    gate_id: str,
    subject: str,
    metric_delta: str,
    remediation: str,
) -> None:
    """Record a structured fail-closed diagnostic matching FR-011 and Contract Section 3.1."""
    diag = {
        "gate_id": gate_id,
        "subject": subject,
        "metric_delta": metric_delta,
        "remediation": remediation,
    }
    diagnostics.append(diag)
    gates[gate_id]["violations"].append(
        f"FAIL [{gate_id}] {subject} | delta={metric_delta} | remediation={remediation}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Architectural audit for model module refactoring"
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
        default=500,
        help="Maximum physical production lines per file outside #[cfg(test)] (default: 500)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON report",
    )

    args = parser.parse_args()

    repo_root = Path(args.root).resolve()
    model_dir = repo_root / "src" / "model"
    model_rs = repo_root / "src" / "model.rs"
    mod_rs = model_dir / "mod.rs"

    diagnostics: List[Dict[str, str]] = []
    gates: Dict[str, Dict] = {
        "GATE-LAYOUT": {"passed": False, "violations": []},
        "GATE-SIZE": {"passed": False, "line_counts": {}, "violations": []},
        "GATE-FACADE": {"passed": False, "violations": []},
        "GATE-ACYCLIC": {"passed": False, "prod_edges": {}, "test_edges": {}, "violations": []},
        "GATE-HYGIENE": {"passed": False, "violations": []},
    }

    # 1. GATE-LAYOUT
    if not model_dir.is_dir():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/model/",
            "missing directory",
            "Create src/model/ modular directory and decompose src/model.rs into layered submodules.",
        )

    if model_rs.exists():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/model.rs",
            "monolith still present",
            "Complete extraction into src/model/ and remove monolithic src/model.rs.",
        )

    if model_dir.is_dir() and not mod_rs.is_file():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/model/mod.rs",
            "missing facade file",
            "Create src/model/mod.rs with 7 private mod declarations, 14 explicit pub use re-exports, and 4 overview doc sections.",
        )

    if model_dir.is_dir():
        for rs_file in sorted(model_dir.rglob("*.rs")):
            rel_key = rs_file.relative_to(model_dir).as_posix()
            if rel_key not in LAYER_MAP:
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-LAYOUT",
                    f"src/model/{rel_key}",
                    "unmapped file",
                    "Remove unmapped file (including standalone test helpers) or register it in LAYER_MAP with architectural review.",
                )

    gates["GATE-LAYOUT"]["passed"] = len(gates["GATE-LAYOUT"]["violations"]) == 0

    # 2. GATE-SIZE
    if model_dir.is_dir():
        for rs_file in sorted(model_dir.rglob("*.rs")):
            rel_key = rs_file.relative_to(model_dir).as_posix()
            line_count = count_production_lines(rs_file)
            gates["GATE-SIZE"]["line_counts"][rel_key] = line_count
            if line_count > args.max_lines:
                excess = line_count - args.max_lines
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-SIZE",
                    f"src/model/{rel_key}",
                    f"+{excess} lines ({line_count} vs <= {args.max_lines})",
                    f"Split responsibilities so physical production lines outside #[cfg(test)] are <= {args.max_lines}.",
                )
        gates["GATE-SIZE"]["passed"] = len(gates["GATE-SIZE"]["violations"]) == 0

    # 3. GATE-FACADE
    if model_dir.is_dir() and mod_rs.is_file():
        for rs_file in sorted(model_dir.rglob("*.rs")):
            rel_key = rs_file.relative_to(model_dir).as_posix()
            subject_file = f"src/model/{rel_key}"
            content = rs_file.read_text(encoding="utf-8")
            stripped = strip_comments_and_strings(content)
            mask = compute_test_line_mask(stripped)

            for i, (line, is_test) in enumerate(zip(stripped.split("\n"), mask), 1):
                if is_test:
                    continue

                if re.search(r"\bpub(?:\s*\([^)]*\))?\s+mod\s+\w+", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        "pub mod declaration",
                        "Declare all child submodules strictly private (`mod <name>;`).",
                    )

                if re.search(r"\bpub\s*\(\s*crate\s*\)", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        "pub(crate) visibility leak",
                        "Replace pub(crate) with pub(super) so internal helpers stay inside src/model/.",
                    )

                if re.search(r"\bpub\s*\(\s*in\b[^)]*\)", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        "pub(in ...) path-scoped visibility",
                        "Replace pub(in ...) with pub(super) for cross-submodule internal helpers.",
                    )

                if rel_key == "checkpoint.rs":
                    # checkpoint.rs must have 0 bare `pub` (or non-pub(super)) items in production code
                    if re.search(r"\bpub\b(?!\s*\(\s*super\s*\))", line):
                        add_diagnostic(
                            diagnostics,
                            gates,
                            "GATE-FACADE",
                            f"{subject_file}:{i}",
                            "bare pub item in checkpoint.rs",
                            "Scope all shared helpers in src/model/checkpoint.rs strictly to pub(super) or private.",
                        )

        # Glob `pub use ...::*;` check in mod.rs
        mod_content = mod_rs.read_text(encoding="utf-8")
        mod_stripped = strip_comments_and_strings(mod_content)
        mod_mask = compute_test_line_mask(mod_stripped)
        for i, (line, is_test) in enumerate(zip(mod_stripped.split("\n"), mod_mask), 1):
            if is_test:
                continue
            if re.search(r"\bpub\s+use\s+.*::\*", line):
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"src/model/mod.rs:{i}",
                    "glob pub use",
                    "Replace glob `pub use ...::*;` with explicit named `pub use` re-exports.",
                )

        # Exact 14-symbol public interface set equality
        actual_symbols = extract_public_symbols(mod_rs)
        missing = sorted(REQUIRED_PUBLIC_SYMBOLS - actual_symbols)
        extra = sorted(actual_symbols - REQUIRED_PUBLIC_SYMBOLS)

        for sym in missing:
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-FACADE",
                f"src/model/mod.rs::{sym}",
                f"missing public export ({len(actual_symbols)} vs 14)",
                f"Re-export `{sym}` explicitly in src/model/mod.rs to preserve 100% public API parity.",
            )

        for sym in extra:
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-FACADE",
                f"src/model/mod.rs::{sym}",
                f"unexpected public export ({len(actual_symbols)} vs 14)",
                f"Remove unintended public export `{sym}` from src/model/mod.rs (exact 14 symbols required).",
            )

        # 4 mandatory overview doc headings
        for heading in REQUIRED_DOC_HEADINGS:
            if not re.search(rf"^{re.escape(heading)}(?:\s|$)", mod_content, re.MULTILINE):
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"src/model/mod.rs ({heading})",
                    "missing required heading",
                    f"Add structured overview heading `{heading}` to src/model/mod.rs header docs (FR-010).",
                )

        # All 7 domain submodule filenames in mod.rs catalog
        for submod_name in DOMAIN_SUBMODULES:
            if submod_name not in mod_content:
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"src/model/mod.rs ({submod_name})",
                    "missing catalog entry",
                    f"Document `{submod_name}` inside `//! ## Submodule Responsibility Catalog` in src/model/mod.rs.",
                )

        gates["GATE-FACADE"]["passed"] = len(gates["GATE-FACADE"]["violations"]) == 0

    # 4. GATE-ACYCLIC
    if model_dir.is_dir():
        prod_graph, test_graph = build_dependency_graph(model_dir)
        gates["GATE-ACYCLIC"]["prod_edges"] = {
            k: sorted(v) for k, v in sorted(prod_graph.items())
        }
        gates["GATE-ACYCLIC"]["test_edges"] = {
            k: sorted(v) for k, v in sorted(test_graph.items())
        }

        for cycle in detect_cycles(prod_graph):
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-ACYCLIC",
                " -> ".join(cycle),
                f"production cycle ({len(cycle)} nodes)",
                "Break circular production imports so dependencies flow strictly downward in Layers 0..=4.",
            )

        for cycle in detect_cycles(test_graph):
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-ACYCLIC",
                " -> ".join(cycle),
                f"test cycle ({len(cycle)} nodes)",
                "Remove circular imports inside #[cfg(test)] blocks so the test graph is cycle-free.",
            )

        # Strict downward production layering: layer(src) > layer(dst)
        for source, deps in sorted(prod_graph.items()):
            source_layer = LAYER_MAP.get(source)
            if source_layer is None:
                continue
            for dep in sorted(deps):
                dep_layer = LAYER_MAP.get(dep)
                if dep_layer is None:
                    continue
                if source_layer <= dep_layer:
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/model/{source} -> src/model/{dep}",
                        f"Layer {source_layer} -> Layer {dep_layer} (must be strictly downward)",
                        "Move shared items to a lower layer or invert dependency so layer(src) > layer(dst).",
                    )

        # Cross-module inherent call guard for pretrained.rs methods from Layers 0-1 prod code
        pretrained_call_re = re.compile(
            r"\b(" + "|".join(PRETRAINED_INHERENT_METHODS) + r")\s*\("
        )
        for rel_key in sorted(LOWER_LAYER_FILES):
            rs_file = model_dir / rel_key
            if not rs_file.is_file():
                continue
            content = rs_file.read_text(encoding="utf-8")
            stripped = strip_comments_and_strings(content)
            mask = compute_test_line_mask(stripped)
            for i, (line, is_test) in enumerate(zip(stripped.split("\n"), mask), 1):
                if is_test:
                    continue
                m = pretrained_call_re.search(line)
                if m:
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/model/{rel_key}:{i}",
                        f"forbidden lower-layer call to pretrained::{m.group(1)}",
                        "Invoke pretrained MobileNetV4Backbone methods only from pretrained.rs (Layer 2) or mobilenetv4.rs (Layer 3).",
                    )

        # Bidirectional legacy_cnn.rs isolation across BOTH production and #[cfg(test)] graphs
        for graph_kind, graph in (("production", prod_graph), ("test", test_graph)):
            for dep in sorted(graph.get("legacy_cnn.rs", set())):
                if dep != "checkpoint.rs":
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/model/legacy_cnn.rs -> src/model/{dep}",
                        f"forbidden legacy_cnn outbound {graph_kind} dependency",
                        "Keep legacy_cnn.rs isolated: it may import only checkpoint.rs in both production and test code.",
                    )
            for source, deps in sorted(graph.items()):
                if source in ("mod.rs", "legacy_cnn.rs"):
                    continue
                if "legacy_cnn.rs" in deps:
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/model/{source} -> src/model/legacy_cnn.rs",
                        f"forbidden legacy_cnn inbound {graph_kind} dependency",
                        "Remove imports from legacy_cnn.rs outside mod.rs to preserve bidirectional isolation.",
                    )

        gates["GATE-ACYCLIC"]["passed"] = len(gates["GATE-ACYCLIC"]["violations"]) == 0

    # 5. GATE-HYGIENE
    if model_dir.is_dir():
        emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]")
        non_doc_sep_re = re.compile(r"(?:^|[^/])//(?![!/])\s*(?:={3,}|-{3,})")

        for rs_file in sorted(model_dir.rglob("*.rs")):
            rel_key = rs_file.relative_to(model_dir).as_posix()
            subject_file = f"src/model/{rel_key}"
            content = rs_file.read_text(encoding="utf-8")
            stripped = strip_comments_and_strings(content)
            lines = content.split("\n")
            stripped_lines = stripped.split("\n")
            test_mask = compute_test_line_mask(stripped)

            for i, (line, stripped_line, is_test) in enumerate(
                zip(lines, stripped_lines, test_mask), 1
            ):
                if not re.match(r"^\s*//[!/]", line) and non_doc_sep_re.search(line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-HYGIENE",
                        f"{subject_file}:{i}",
                        "decorative separator comment",
                        "Remove non-doc `// ===` or `// ---` decorative separator comments (Constitution Section V).",
                    )

                if emoji_re.search(line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-HYGIENE",
                        f"{subject_file}:{i}",
                        "Unicode emoji character",
                        "Remove Unicode emoji characters from source/comments/tests (Constitution Section I).",
                    )

                if not is_test and re.search(r"\buse\s+super::\*", stripped_line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-HYGIENE",
                        f"{subject_file}:{i}",
                        "wildcard `use super::*;` in production code",
                        "Replace `use super::*;` with explicit named sibling imports in production code.",
                    )

        gates["GATE-HYGIENE"]["passed"] = len(gates["GATE-HYGIENE"]["violations"]) == 0

    overall_passed = all(g["passed"] for g in gates.values()) and len(diagnostics) == 0
    report = {
        "passed": overall_passed,
        "gates": gates,
        "diagnostics": diagnostics,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if not overall_passed:
            for d in diagnostics:
                print(
                    f"FAIL [{d['gate_id']}] {d['subject']} | delta={d['metric_delta']} | remediation={d['remediation']}",
                    file=sys.stderr,
                )
        else:
            print("MODEL ARCHITECTURAL AUDIT PASSED")
            print(
                "All 5 gates (GATE-LAYOUT, GATE-SIZE, GATE-FACADE, GATE-ACYCLIC, GATE-HYGIENE) validated successfully."
            )

    sys.exit(0 if overall_passed else 1)


if __name__ == "__main__":
    main()
