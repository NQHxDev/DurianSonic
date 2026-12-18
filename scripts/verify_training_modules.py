#!/usr/bin/env python3
"""
Architectural Audit CLI for Training Module Refactoring (FR-005, SC-007)

Enforces 5 fail-closed gates against src/training/ modular structure:
- GATE-LAYOUT: Modular directory exists, monolith removed
- GATE-SIZE: All files <= max production lines (default 800)
- GATE-FACADE: 0 pub mod, exact 27-symbol set equality, 4 mandatory doc sections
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
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional


# Layer assignments per data-model.md
LAYER_MAP = {
    "types.rs": 0,
    "optim.rs": 0,
    "loss.rs": 0,
    "aggregation.rs": 0,
    "visualization/fonts.rs": 0,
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

# Exact 27 public symbols per contracts/training-public-api.md Section 1.2
REQUIRED_PUBLIC_SYMBOLS = {
    # Types (9)
    "DataSplits", "DualLevelEvaluation", "DurianBatch", "EpochHistoryEntry",
    "EvaluationReport", "RecordingPredictionDetail", "TapSample",
    "TrainingOptions", "TrainingOutcome",
    # Optimizers & Control (4)
    "EarlyStopping", "EarlyStoppingAction", "GradientDescent", "LearningRateSchedule",
    # Loss (1)
    "weighted_cross_entropy_loss",
    # Aggregation (2)
    "aggregate_recording_probas", "aggregate_recording_probabilities",
    # Metrics (1)
    "ConfusionMatrix3x3",
    # Extraction (2)
    "extract_dataset_tap_samples", "extract_tap_samples_from_waveform",
    # Batch & Normalization (3)
    "collate_tap_batch", "collate_tap_batch_3ch", "compute_channel_norm_stats",
    # Evaluation (1)
    "evaluate_model",
    # Reports (1)
    "export_training_reports",
    # Training Loop (1)
    "train_model_on_splits",
    # Pipeline & Anti-Leakage (2)
    "run_platform_training", "verify_cross_platform_anti_leakage",
}

# 4 mandatory documentation section markers in mod.rs (FR-010)
REQUIRED_DOC_SECTIONS = [
    "Submodule Responsibility Catalog",
    "Public Facade Boundary",
    "Acyclic Dependency Hierarchy",
    "Placement Guidelines",
]


def strip_comments_and_strings(source: str) -> str:
    """Strip line comments, block comments, and string literals to prevent false positives."""
    result = []
    i = 0
    while i < len(source):
        # Skip line comments
        if source[i:i+2] == '//':
            # Find end of line
            end = source.find('\n', i)
            if end == -1:
                break
            result.append(' ' * (end - i))  # Preserve line structure
            i = end
            continue

        # Skip block comments
        if source[i:i+2] == '/*':
            end = source.find('*/', i + 2)
            if end == -1:
                break
            # Preserve newlines in block comments
            block = source[i:end+2]
            result.append('\n' * block.count('\n'))
            i = end + 2
            continue

        # Skip string literals (handle escape sequences)
        if source[i] == '"':
            result.append(' ')
            i += 1
            while i < len(source):
                if source[i] == '\\' and i + 1 < len(source):
                    result.append('  ')
                    i += 2
                elif source[i] == '"':
                    result.append(' ')
                    i += 1
                    break
                else:
                    result.append(' ')
                    i += 1
            continue

        # Skip raw string literals
        if source[i] == 'r' and i + 1 < len(source) and source[i+1] == '#':
            # Count hash marks
            hash_count = 0
            j = i + 1
            while j < len(source) and source[j] == '#':
                hash_count += 1
                j += 1
            if j < len(source) and source[j] == '"':
                # Find matching end
                end_pattern = '"' + '#' * hash_count
                end = source.find(end_pattern, j + 1)
                if end != -1:
                    block = source[i:end + len(end_pattern)]
                    result.append(' ' * (len(block) - block.count('\n')) + '\n' * block.count('\n'))
                    i = end + len(end_pattern)
                    continue

        result.append(source[i])
        i += 1

    return ''.join(result)


def count_production_lines(file_path: Path) -> int:
    """Count physical lines outside #[cfg(test)] blocks."""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    in_test_block = False
    test_brace_depth = 0
    base_brace_depth = 0
    brace_depth = 0
    production_lines = 0

    for line in lines:
        stripped = line.strip()

        # Track if we're entering a #[cfg(test)] block
        if not in_test_block and '#[cfg(test)]' in line:
            # Next significant line should be opening brace of test module
            in_test_block = True
            test_brace_depth = 0
            base_brace_depth = brace_depth
            continue

        # Count braces
        brace_depth += line.count('{') - line.count('}')

        if in_test_block:
            # Track depth within test block
            if test_brace_depth == 0 and '{' in line:
                test_brace_depth = 1
            else:
                test_brace_depth += line.count('{') - line.count('}')

            # Exit test block when we return to base depth
            if test_brace_depth <= 0 and brace_depth <= base_brace_depth:
                in_test_block = False
                test_brace_depth = 0
        else:
            # Production line
            production_lines += 1

    return production_lines


def extract_public_symbols(mod_rs_path: Path) -> Set[str]:
    """Extract all public symbols exported from mod.rs via pub use, pub fn, pub struct, etc."""
    with open(mod_rs_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Strip comments to avoid false positives
    content = strip_comments_and_strings(content)

    symbols = set()

    # Match pub use statements
    # Pattern: pub use <path>::{Symbol1, Symbol2, ...};
    # or: pub use <path>::Symbol;
    pub_use_pattern = r'pub\s+use\s+[\w:]+::\s*\{([^}]+)\}'
    for match in re.finditer(pub_use_pattern, content):
        items = match.group(1).split(',')
        for item in items:
            symbol = item.strip()
            if symbol and not symbol.endswith('::*'):
                symbols.add(symbol)

    # Also match single pub use
    single_use_pattern = r'pub\s+use\s+[\w:]+::([\w]+);'
    for match in re.finditer(single_use_pattern, content):
        symbols.add(match.group(1))

    # Match pub fn
    pub_fn_pattern = r'pub\s+fn\s+([\w]+)\s*[<(]'
    for match in re.finditer(pub_fn_pattern, content):
        symbols.add(match.group(1))

    # Match pub struct/enum/type/const
    pub_item_pattern = r'pub\s+(?:struct|enum|type|const)\s+([\w]+)'
    for match in re.finditer(pub_item_pattern, content):
        symbols.add(match.group(1))

    return symbols


def check_pub_mod(mod_rs_path: Path) -> List[str]:
    """Check for any pub mod declarations (should be 0)."""
    with open(mod_rs_path, 'r', encoding='utf-8') as f:
        content = f.read()

    content = strip_comments_and_strings(content)

    violations = []
    for i, line in enumerate(content.split('\n'), 1):
        if re.search(r'\bpub\s+mod\s+\w+', line):
            violations.append(f"Line {i}: {line.strip()}")

    return violations


def check_glob_imports(mod_rs_path: Path) -> List[str]:
    """Check for glob pub use statements (should be 0)."""
    with open(mod_rs_path, 'r', encoding='utf-8') as f:
        content = f.read()

    content = strip_comments_and_strings(content)

    violations = []
    for i, line in enumerate(content.split('\n'), 1):
        if re.search(r'pub\s+use\s+.*::\*', line):
            violations.append(f"Line {i}: {line.strip()}")

    return violations


def check_doc_sections(mod_rs_path: Path) -> List[str]:
    """Check for 4 mandatory documentation sections in mod.rs."""
    with open(mod_rs_path, 'r', encoding='utf-8') as f:
        content = f.read()

    missing = []
    for section in REQUIRED_DOC_SECTIONS:
        if section not in content:
            missing.append(section)

    return missing


def extract_dependencies(file_path: Path, training_root: Path) -> Tuple[Set[str], Set[str]]:
    """
    Extract production and test dependencies from a Rust file.
    Returns (production_deps, test_deps) as sets of module names.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Determine relative path from training root
    rel_path = file_path.relative_to(training_root)
    module_depth = len(rel_path.parts) - 1  # Depth for super:: resolution

    # Strip comments and strings
    content = strip_comments_and_strings(content)

    # Track test blocks
    lines = content.split('\n')
    in_test = []
    test_depth = 0
    base_depth = 0
    brace_depth = 0
    is_in_test = False

    for line in lines:
        if not is_in_test and '#[cfg(test)]' in line:
            is_in_test = True
            test_depth = 0
            base_depth = brace_depth

        brace_depth += line.count('{') - line.count('}')

        if is_in_test:
            if test_depth == 0 and '{' in line:
                test_depth = 1
            else:
                test_depth += line.count('{') - line.count('}')

            if test_depth <= 0 and brace_depth <= base_depth:
                is_in_test = False
                test_depth = 0

        in_test.append(is_in_test)

    production_deps = set()
    test_deps = set()

    # Extract use statements
    use_pattern = r'use\s+([\w:]+(?:::\{[^}]+\})?);'
    for i, match in enumerate(re.finditer(use_pattern, content, re.MULTILINE)):
        # Find which line this match is on
        line_num = content[:match.start()].count('\n')
        is_test_line = line_num < len(in_test) and in_test[line_num]

        use_path = match.group(1)
        deps = resolve_use_path(use_path, rel_path, module_depth)

        if is_test_line:
            test_deps.update(deps)
        else:
            production_deps.update(deps)

    # Extract inline paths (super::<mod>, super::super::<mod>, etc.)
    inline_pattern = r'(super(?:::super)*)::([\w]+)::'
    for i, match in enumerate(re.finditer(inline_pattern, content)):
        line_num = content[:match.start()].count('\n')
        is_test_line = line_num < len(in_test) and in_test[line_num]

        super_chain = match.group(1)
        module = match.group(2)

        # Resolve super chain
        super_count = super_chain.count('super')
        resolved = resolve_super_path(rel_path, super_count, module)

        if resolved:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    return production_deps, test_deps


def resolve_use_path(use_path: str, current_file: Path, depth: int) -> Set[str]:
    """Resolve a use path to concrete module names."""
    deps = set()

    # Handle grouped imports: super::{types, batch::collate_tap_batch}
    if '{' in use_path:
        prefix, rest = use_path.split('{', 1)
        rest = rest.rstrip('}')
        items = [item.strip() for item in rest.split(',')]

        for item in items:
            full_path = prefix + item
            deps.update(resolve_use_path(full_path, current_file, depth))

        return deps

    parts = use_path.split('::')

    # Handle super:: paths
    if parts[0] == 'super':
        super_count = 0
        while super_count < len(parts) and parts[super_count] == 'super':
            super_count += 1

        if super_count < len(parts):
            module = parts[super_count]
            resolved = resolve_super_path(current_file, super_count, module)
            if resolved:
                deps.add(resolved)

    # Handle crate::training:: paths
    elif parts[0] == 'crate' and len(parts) > 2 and parts[1] == 'training':
        if len(parts) > 2:
            deps.add(parts[2])

    return deps


def resolve_super_path(current_file: Path, super_count: int, module: str) -> Optional[str]:
    """Resolve super::...::module to a canonical module name."""
    parts = list(current_file.parts[:-1])  # Remove filename

    # Go up super_count levels
    for _ in range(super_count):
        if parts:
            parts.pop()

    # module is the first component after super chain
    if parts:
        # We're in a subdirectory like visualization/
        return f"{parts[-1]}/{module}.rs" if module != "mod" else f"{parts[-1]}/mod.rs"
    else:
        # We're at training root
        return f"{module}.rs"


def normalize_module_name(name: str) -> str:
    """Normalize module name for layer lookup."""
    # Remove .rs extension
    if name.endswith('.rs'):
        name = name[:-3]

    # Handle visualization/ prefix
    if name.startswith('visualization/'):
        return name + '.rs'

    return name + '.rs'


def build_dependency_graph(training_root: Path) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Build production and test dependency graphs."""
    prod_graph = {}
    test_graph = {}

    for rs_file in training_root.rglob('*.rs'):
        rel_path = rs_file.relative_to(training_root)
        module_key = str(rel_path)

        prod_deps, test_deps = extract_dependencies(rs_file, training_root)

        prod_graph[module_key] = prod_deps
        test_graph[module_key] = test_deps

    return prod_graph, test_graph


def detect_cycles(graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Detect cycles using Kahn's topological sort. Returns list of cycles found."""
    # Build in-degree map
    in_degree = {node: 0 for node in graph}
    for node in graph:
        for dep in graph[node]:
            if dep in in_degree:
                in_degree[dep] += 1

    # Kahn's algorithm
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

    # If we couldn't sort all nodes, there are cycles
    if len(sorted_nodes) != len(graph):
        # Find nodes involved in cycles
        cycle_nodes = [node for node in in_degree if in_degree[node] > 0]
        return [cycle_nodes]  # Simplified: return all cycle nodes

    return []


def check_layer_violations(graph: Dict[str, Set[str]]) -> List[str]:
    """Check for upward or same-layer dependency violations."""
    violations = []

    for source, deps in graph.items():
        source_layer = LAYER_MAP.get(source)
        if source_layer is None:
            continue

        for dep in deps:
            dep_layer = LAYER_MAP.get(dep)
            if dep_layer is None:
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

    forbidden_imports = {
        'evaluation.rs', 'reports.rs', 'trainer.rs', 'pipeline.rs',
        'optim.rs', 'loss.rs', 'batch.rs', 'extraction.rs',
        'metrics.rs', 'aggregation.rs'
    }

    for source, deps in graph.items():
        if source.startswith('visualization/'):
            for dep in deps:
                # Normalize dep for comparison
                dep_normalized = normalize_module_name(dep) if not dep.endswith('.rs') else dep

                if dep_normalized in forbidden_imports:
                    violations.append(
                        f"{source} imports {dep}: Visualization boundary violation (FR-009)"
                    )

    return violations


def check_hygiene(training_root: Path) -> List[str]:
    """Check for use super::*, decorative separators, and emojis."""
    violations = []

    for rs_file in training_root.rglob('*.rs'):
        with open(rs_file, 'r', encoding='utf-8') as f:
            content = f.read()

        rel_path = rs_file.relative_to(training_root)

        # Check for use super::* in production code
        stripped = strip_comments_and_strings(content)
        lines = content.split('\n')
        stripped_lines = stripped.split('\n')

        # Track test blocks using the same logic as strip_test_blocks
        in_test_block = False
        test_brace_depth = 0
        brace_depth = 0

        for i, (line, stripped_line) in enumerate(zip(lines, stripped_lines), 1):
            # Update brace depth for the entire file
            brace_depth += line.count('{') - line.count('}')

            # Check if we're entering a test block
            if '#[cfg(test)]' in line and not in_test_block:
                in_test_block = True
                test_brace_depth = 0
                continue

            # Track brace depth within test block
            if in_test_block:
                test_brace_depth += line.count('{') - line.count('}')
                # Exit test block when braces balance out
                if test_brace_depth < 0:
                    in_test_block = False
                    test_brace_depth = 0
                continue

            if not in_test_block:
                # Check use super::*
                if re.search(r'use\s+super::\*', stripped_line):
                    violations.append(f"{rel_path}:{i}: use super::* in production code")

                # Check decorative separators
                if re.search(r'//\s*[=]{3,}', line) or re.search(r'//\s*[-]{3,}', line):
                    violations.append(f"{rel_path}:{i}: Decorative separator")

                # Check for emojis (basic check for common unicode ranges)
                if re.search(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF]', line):
                    violations.append(f"{rel_path}:{i}: Emoji character")

    return violations


def main():
    parser = argparse.ArgumentParser(
        description='Architectural audit for training module refactoring'
    )
    parser.add_argument('--root', type=str, default='.',
                        help='Repository root path (default: current directory)')
    parser.add_argument('--max-lines', type=int, default=800,
                        help='Maximum production lines per file (default: 800)')
    parser.add_argument('--json', action='store_true',
                        help='Output results as JSON')

    args = parser.parse_args()

    repo_root = Path(args.root).resolve()
    training_dir = repo_root / 'src' / 'training'
    training_rs = repo_root / 'src' / 'training.rs'
    mod_rs = training_dir / 'mod.rs'

    failures = []
    results = {
        'gate_layout': {'passed': False, 'violations': []},
        'gate_size': {'passed': False, 'violations': []},
        'gate_facade': {'passed': False, 'violations': []},
        'gate_acyclic': {'passed': False, 'violations': []},
        'gate_hygiene': {'passed': False, 'violations': []},
    }

    # GATE-LAYOUT
    if not training_dir.exists():
        results['gate_layout']['violations'].append('src/training/ directory does not exist')
        failures.append('GATE-LAYOUT FAILED: src/training/ directory does not exist')

    if training_rs.exists():
        results['gate_layout']['violations'].append('src/training.rs still exists (should be removed)')
        failures.append('GATE-LAYOUT FAILED: src/training.rs still exists')

    if not mod_rs.exists() and training_dir.exists():
        results['gate_layout']['violations'].append('src/training/mod.rs does not exist')
        failures.append('GATE-LAYOUT FAILED: src/training/mod.rs does not exist')

    if not results['gate_layout']['violations']:
        results['gate_layout']['passed'] = True

    # GATE-SIZE
    if training_dir.exists():
        for rs_file in training_dir.rglob('*.rs'):
            line_count = count_production_lines(rs_file)
            if line_count > args.max_lines:
                rel_path = rs_file.relative_to(repo_root)
                violation = f"{rel_path}: {line_count} lines (max: {args.max_lines})"
                results['gate_size']['violations'].append(violation)
                failures.append(f'GATE-SIZE FAILED: {violation}')

        if not results['gate_size']['violations']:
            results['gate_size']['passed'] = True

    # GATE-FACADE
    if mod_rs.exists():
        # Check pub mod
        pub_mod_violations = check_pub_mod(mod_rs)
        if pub_mod_violations:
            results['gate_facade']['violations'].extend(pub_mod_violations)
            failures.append(f'GATE-FACADE FAILED: Found {len(pub_mod_violations)} pub mod declarations')

        # Check glob imports
        glob_violations = check_glob_imports(mod_rs)
        if glob_violations:
            results['gate_facade']['violations'].extend(glob_violations)
            failures.append(f'GATE-FACADE FAILED: Found {len(glob_violations)} glob pub use statements')

        # Check symbol set equality
        actual_symbols = extract_public_symbols(mod_rs)
        missing = REQUIRED_PUBLIC_SYMBOLS - actual_symbols
        extra = actual_symbols - REQUIRED_PUBLIC_SYMBOLS

        if missing:
            violation = f"Missing required symbols: {', '.join(sorted(missing))}"
            results['gate_facade']['violations'].append(violation)
            failures.append(f'GATE-FACADE FAILED: {violation}')

        if extra:
            violation = f"Extra unexpected symbols: {', '.join(sorted(extra))}"
            results['gate_facade']['violations'].append(violation)
            failures.append(f'GATE-FACADE FAILED: {violation}')

        # Check documentation sections
        missing_docs = check_doc_sections(mod_rs)
        if missing_docs:
            violation = f"Missing doc sections: {', '.join(missing_docs)}"
            results['gate_facade']['violations'].append(violation)
            failures.append(f'GATE-FACADE FAILED: {violation}')

        if not results['gate_facade']['violations']:
            results['gate_facade']['passed'] = True

    # GATE-ACYCLIC
    if training_dir.exists():
        prod_graph, test_graph = build_dependency_graph(training_dir)

        # Check production cycles
        prod_cycles = detect_cycles(prod_graph)
        if prod_cycles:
            for cycle in prod_cycles:
                violation = f"Cycle detected: {' -> '.join(cycle)}"
                results['gate_acyclic']['violations'].append(violation)
                failures.append(f'GATE-ACYCLIC FAILED: {violation}')

        # Check test cycles
        test_cycles = detect_cycles(test_graph)
        if test_cycles:
            for cycle in test_cycles:
                violation = f"Test cycle detected: {' -> '.join(cycle)}"
                results['gate_acyclic']['violations'].append(violation)
                failures.append(f'GATE-ACYCLIC FAILED: {violation}')

        # Check layer violations
        layer_violations = check_layer_violations(prod_graph)
        if layer_violations:
            results['gate_acyclic']['violations'].extend(layer_violations)
            for v in layer_violations:
                failures.append(f'GATE-ACYCLIC FAILED: {v}')

        # Check visualization boundary
        viz_violations = check_visualization_boundary(prod_graph)
        if viz_violations:
            results['gate_acyclic']['violations'].extend(viz_violations)
            for v in viz_violations:
                failures.append(f'GATE-ACYCLIC FAILED: {v}')

        if not results['gate_acyclic']['violations']:
            results['gate_acyclic']['passed'] = True

    # GATE-HYGIENE
    if training_dir.exists():
        hygiene_violations = check_hygiene(training_dir)
        if hygiene_violations:
            results['gate_hygiene']['violations'].extend(hygiene_violations)
            for v in hygiene_violations:
                failures.append(f'GATE-HYGIENE FAILED: {v}')

        if not results['gate_hygiene']['violations']:
            results['gate_hygiene']['passed'] = True

    # Output results
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        if failures:
            print("ARCHITECTURAL AUDIT FAILED\n", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            print("\nRemediation: Fix the violations above and re-run the audit.", file=sys.stderr)
        else:
            print("ARCHITECTURAL AUDIT PASSED")
            print("All 5 gates (LAYOUT, SIZE, FACADE, ACYCLIC, HYGIENE) validated successfully.")

    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
