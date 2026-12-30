#!/usr/bin/env python3
"""
Architectural Audit CLI for DSP Module Refactoring (FR-001, FR-002, FR-007, FR-010, FR-011)

Enforces GATE-TOOLING and 5 fail-closed gates against src/dsp/ modular structure:
- GATE-TOOLING: Valid CLI flags, --max-lines > 0, and readable valid UTF-8 source files
- GATE-LAYOUT: Flat src/dsp/ directory exists, src/dsp.rs monolith removed, 0 nested subdirs,
               0 non-.rs files, every .rs file explicitly mapped in LAYER_MAP
- GATE-SIZE: Every .rs file <= max physical production lines outside simple/compound
             test-gated blocks or standalone test-gated helper items (default 500)
- GATE-FACADE: 0 pub mod / pub(...) mod, 0 pub(self)/pub(crate)/pub(in ...),
               0 bare pub top-level items outside exact 20 REQUIRED_PUBLIC_SYMBOLS,
               0 pub members on private internal structs (pub members only on 4 baseline structs),
               0 glob pub use in mod.rs, exact 20-symbol set equality in mod.rs,
               4 exact case- and level-sensitive overview headings & all 5 catalog filenames
- GATE-ACYCLIC: 0 prod cycles, 0 test cycles, strict layer(src) > layer(dst) across Layers 0..=2,
                explicit ALLOWED_PROD_EDGES isolating Layer 0 stages and restricting physics.rs
                exclusively to spectrogram.rs, catching super::<sym>, crate::dsp::<sym>,
                and durian_sonic::dsp::<sym> indirect facade-re-export bypasses
- GATE-HYGIENE: 0 intra-DSP production wildcard imports (including brace-grouped forms),
                0 decorative separators (=== / ---) on non-doc line (//) and non-doc block (/* */)
                comments (exempting //! /// /*! /** doc comments), 0 banned Unicode emojis

Usage:
    python3 scripts/verify_dsp_modules.py [--root <repo_root>] [--max-lines 500] [--json]

Exit Codes:
    0 = All gates PASS
    1 = One or more gates FAILED or tooling error encountered
"""

import argparse
import bisect
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Layer assignments per specs/007-dsp-module-refactoring/data-model.md
LAYER_MAP: Dict[str, int] = {
    "audio_io.rs": 0,
    "onset.rs": 0,
    "spectrogram.rs": 0,
    "dynamic.rs": 0,
    "physics.rs": 1,
    "mod.rs": 2,
}

# Domain submodules required to appear in mod.rs catalog (FR-010)
DOMAIN_SUBMODULES: List[str] = [
    "audio_io.rs",
    "onset.rs",
    "spectrogram.rs",
    "physics.rs",
    "dynamic.rs",
]

# Explicit allowed intra-DSP production edges (FR-007)
ALLOWED_PROD_EDGES: Dict[str, Set[str]] = {
    "audio_io.rs": set(),
    "onset.rs": set(),
    "spectrogram.rs": set(),
    "dynamic.rs": set(),
    "physics.rs": {"spectrogram.rs"},
    "mod.rs": {"audio_io.rs", "onset.rs", "spectrogram.rs", "physics.rs", "dynamic.rs"},
}

# Symbol ownership map for exact 20 public symbols + indirect facade-bypass detection
SYMBOL_OWNER_MAP: Dict[str, str] = {
    # Audio decoding & resampling (2)
    "decode_audio_to_mono": "audio_io.rs",
    "resample_mono": "audio_io.rs",
    # Transient tap onset detection & window extraction (4)
    "ImpulseConfig": "onset.rs",
    "detect_onset_centers": "onset.rs",
    "extract_tap_impulses": "onset.rs",
    "normalize_peak": "onset.rs",
    # Time-frequency spectrogram & Mel filterbank transforms (6)
    "SpectrogramConfig": "spectrogram.rs",
    "build_mel_filterbank": "spectrogram.rs",
    "compute_log_mel_spectrogram": "spectrogram.rs",
    "compute_power_spectrogram": "spectrogram.rs",
    "hz_to_mel": "spectrogram.rs",
    "mel_to_hz": "spectrogram.rs",
    # Acoustic physics features & single-pass dual-branch extraction (4)
    "TapFeatures": "physics.rs",
    "extract_physics_features": "physics.rs",
    "extract_physics_features_from_power_spec": "physics.rs",
    "extract_tap_features": "physics.rs",
    # 3-channel dynamic spectrogram construction & Z-score normalization (4)
    "ChannelNormStats": "dynamic.rs",
    "build_3ch_spectrogram": "dynamic.rs",
    "compute_delta": "dynamic.rs",
    "normalize_3ch_spectrogram": "dynamic.rs",
}

REQUIRED_PUBLIC_SYMBOLS: Set[str] = set(SYMBOL_OWNER_MAP.keys())

# Only these 4 baseline public structs may expose pub fields/methods/constants
BASELINE_PUBLIC_STRUCTS: Set[str] = {
    "ImpulseConfig",
    "SpectrogramConfig",
    "TapFeatures",
    "ChannelNormStats",
}

# 4 mandatory case- and level-sensitive overview doc headings in src/dsp/mod.rs (FR-010)
REQUIRED_DOC_HEADINGS: List[str] = [
    "//! ## Submodule Responsibility Catalog",
    "//! ## Public Facade Boundary",
    "//! ## Acyclic Dependency Hierarchy",
    "//! ## Placement Guidelines",
]

# Test-only cfg attribute matchers: simple #[cfg(test)] or compound #[cfg(all(test, ...))]
# Supports nested balanced parentheses (e.g., `not(...)`, `any(...)`, nested `all(...)`).
CFG_ATTR_START_RE = re.compile(r"#\s*\[\s*cfg\s*\(")
_NESTED_PAREN = r"\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
_CFG_ARG = rf"(?:[^(),]|{_NESTED_PAREN})+"
TEST_CFG_ATTR_RE = re.compile(
    rf"#\s*\[\s*cfg\s*\(\s*(?:test|all\s*\(\s*(?:{_CFG_ARG},)*\s*test\s*(?:,{_CFG_ARG})*,?\s*\))\s*\)\s*\]"
)

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]")
SEP_RUN_RE = re.compile(r"(?:={3,}|-{3,})")

class FailClosedArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises ValueError instead of exiting with argparse usage text."""

    def error(self, message: str) -> None:
        raise ValueError(message)

def emit_tooling_failure(
    subject: str,
    metric_delta: Optional[str],
    remediation: str,
    as_json: bool,
) -> None:
    """Emit a fail-closed GATE-TOOLING diagnostic and exit with code 1."""
    diag = {
        "gate_id": "GATE-TOOLING",
        "subject": subject,
        "metric_delta": metric_delta,
        "remediation": remediation,
    }
    text_delta = "n/a" if metric_delta is None else metric_delta
    if as_json:
        report = {
            "passed": False,
            "gates": {
                "GATE-TOOLING": {
                    "passed": False,
                    "violations": [
                        f"FAIL [GATE-TOOLING] {subject} | delta={text_delta} | remediation={remediation}"
                    ],
                },
                "GATE-LAYOUT": {"passed": False, "violations": []},
                "GATE-SIZE": {"passed": False, "line_counts": {}, "violations": []},
                "GATE-FACADE": {"passed": False, "violations": []},
                "GATE-ACYCLIC": {"passed": False, "prod_edges": {}, "test_edges": {}, "violations": []},
                "GATE-HYGIENE": {"passed": False, "violations": []},
            },
            "diagnostics": [diag],
        }
        print(json.dumps(report, indent=2))
    else:
        print(
            f"FAIL [GATE-TOOLING] {subject} | delta={text_delta} | remediation={remediation}",
            file=sys.stderr,
        )
    sys.exit(1)

def read_utf8_file(
    file_path: Path,
    subject: str,
    diagnostics: List[Dict[str, Optional[str]]],
    gates: Dict[str, Dict],
) -> Optional[str]:
    """Read a file strictly as UTF-8, recording a GATE-TOOLING failure on OSError or UnicodeDecodeError."""
    try:
        return file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-TOOLING",
            subject,
            None,
            f"Ensure file is readable valid UTF-8 ({type(exc).__name__}: {exc}).",
        )
        return None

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

def split_top_level_parens(text: str, sep: str = ",") -> List[str]:
    """Split text by `sep` at parenthesis nesting depth 0."""
    parts: List[str] = []
    current: List[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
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

def is_test_only_cfg_expr(expr: str) -> bool:
    """
    Return True iff a `cfg(...)` predicate expression is guaranteed test-only:
    either bare `test`, or `all(...)` containing at least one test-only direct conjunct
    (supporting arbitrary nested parentheses such as `not(...)`, `any(...)`, and nested `all(...)`).
    """
    s = expr.strip()
    if s == "test":
        return True
    m = re.match(r"^all\s*\((.*)\)$", s, re.DOTALL)
    if not m:
        return False
    inner = m.group(1)
    depth = 0
    for ch in inner:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    return any(is_test_only_cfg_expr(arg) for arg in split_top_level_parens(inner, ","))

def iter_test_cfg_attr_spans(stripped_content: str) -> List[Tuple[int, int]]:
    """
    Find (start_idx, end_idx) character spans of every outer `#[cfg(...)]` attribute
    whose predicate is test-only, using balanced parenthesis scanning so arbitrarily
    nested `not(...)`/`any(...)`/`all(...)` clauses are parsed accurately.
    """
    spans: List[Tuple[int, int]] = []
    n = len(stripped_content)
    for match in CFG_ATTR_START_RE.finditer(stripped_content):
        open_paren = match.end() - 1
        depth = 0
        idx = open_paren
        close_paren = -1
        while idx < n:
            ch = stripped_content[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = idx
                    break
            idx += 1
        if close_paren == -1:
            continue

        j = close_paren + 1
        while j < n and stripped_content[j].isspace():
            j += 1
        if j >= n or stripped_content[j] != "]":
            continue

        inner_expr = stripped_content[open_paren + 1 : close_paren]
        if is_test_only_cfg_expr(inner_expr):
            spans.append((match.start(), j + 1))

    return spans

def skip_stacked_attrs(stripped_content: str, idx: int) -> int:
    """Advance past whitespace and any stacked outer attributes `#[...]`."""
    n = len(stripped_content)
    while idx < n:
        if stripped_content[idx].isspace():
            idx += 1
            continue
        attr_m = re.match(r"#\s*\[", stripped_content[idx:])
        if attr_m:
            idx += attr_m.end() - 1
            bracket_depth = 0
            while idx < n:
                if stripped_content[idx] == "[":
                    bracket_depth += 1
                elif stripped_content[idx] == "]":
                    bracket_depth -= 1
                    if bracket_depth == 0:
                        idx += 1
                        break
                idx += 1
            continue
        break
    return idx

def compute_test_line_mask(stripped_content: str) -> List[bool]:
    """
    Return a per-line boolean mask indicating whether each line lies inside a test-gated
    block or standalone test-gated helper item annotated with simple `#[cfg(test)]` or
    compound `#[cfg(all(test, ...))]` attributes (with arbitrary nested parentheses).

    Supports multiple test-gated blocks/items per file on comment- and string-stripped source.
    """
    lines = stripped_content.split("\n")
    mask: List[bool] = [False] * len(lines)
    n = len(stripped_content)

    for attr_start_idx, attr_end_idx in iter_test_cfg_attr_spans(stripped_content):
        attr_start_line = stripped_content[:attr_start_idx].count("\n")
        idx = skip_stacked_attrs(stripped_content, attr_end_idx)

        # Find either matching '{ ... }' or terminating ';' at depth 0
        # (tracking bracket/paren depth so array types `[T; N]` or repeats `[v; N]`
        # inside signatures, consts, or tuple structs do not terminate early)
        brace_depth = 0
        paren_depth = 0
        bracket_depth = 0
        saw_brace = False
        end_idx = n - 1
        while idx < n:
            ch = stripped_content[idx]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch == "{":
                if brace_depth == 0 and paren_depth == 0 and bracket_depth == 0:
                    saw_brace = True
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
                if saw_brace and brace_depth == 0 and paren_depth == 0 and bracket_depth == 0:
                    end_idx = idx
                    next_idx = idx + 1
                    while next_idx < n and stripped_content[next_idx].isspace():
                        next_idx += 1
                    if next_idx < n and stripped_content[next_idx] == ";":
                        end_idx = next_idx
                    break
            elif (
                ch == ";"
                and not saw_brace
                and brace_depth == 0
                and paren_depth == 0
                and bracket_depth == 0
            ):
                end_idx = idx
                break
            idx += 1

        end_line = stripped_content[: end_idx + 1].count("\n")
        for ln in range(attr_start_line, min(end_line + 1, len(mask))):
            mask[ln] = True

    return mask

def compute_test_mod_mask(stripped_content: str) -> List[bool]:
    """
    Return a per-line boolean mask indicating whether each line lies inside a `#[cfg(test)] mod ... { ... }`
    (or compound `#[cfg(all(test, ...))] mod ... { ... }`) block where `super::` climbs one extra
    module level into the parent file.
    """
    lines = stripped_content.split("\n")
    mask: List[bool] = [False] * len(lines)
    n = len(stripped_content)

    for attr_start_idx, attr_end_idx in iter_test_cfg_attr_spans(stripped_content):
        idx = skip_stacked_attrs(stripped_content, attr_end_idx)

        # Check whether the annotated item is `mod <ident> { ... }`
        mod_m = re.match(r"(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*\{", stripped_content[idx:])
        if not mod_m:
            continue
        start_line = stripped_content[:attr_start_idx].count("\n")
        brace_pos = idx + mod_m.end() - 1
        depth = 0
        end_idx = n - 1
        j = brace_pos
        while j < n:
            if stripped_content[j] == "{":
                depth += 1
            elif stripped_content[j] == "}":
                depth -= 1
                if depth == 0:
                    end_idx = j
                    break
            j += 1
        end_line = stripped_content[: end_idx + 1].count("\n")
        for ln in range(start_line, min(end_line + 1, len(mask))):
            mask[ln] = True

    return mask

def count_production_lines_from_text(content: str) -> int:
    """Count all physical lines (including blank lines and comments) outside test-gated blocks/items."""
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

def expand_use_tree_with_aliases(tree: str) -> List[Tuple[str, Optional[str]]]:
    """
    Recursively expand nested Rust `use` trees into `(source_path, alias)` pairs.
    `alias` is None when no `as <ident|_>` clause is present, `"_"` for anonymous
    `as _` imports, or the renamed exported identifier otherwise.
    """
    cleaned = re.sub(r"\s+", " ", tree).strip()
    if not cleaned:
        return []

    brace_idx = cleaned.find("{")
    if brace_idx == -1:
        parts = re.split(r"\s+as\s+", cleaned, maxsplit=1)
        path = parts[0].strip()
        alias = parts[1].strip() if len(parts) == 2 and parts[1].strip() else None
        return [(path, alias)] if path else []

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
    results: List[Tuple[str, Optional[str]]] = []

    for item in split_top_level(inner, ","):
        m_self = re.match(r"^self(?:\s+as\s+((?:r#)?[\w]+))?$", item)
        if m_self:
            base = prefix.rstrip(":").strip()
            alias = m_self.group(1)
            if base:
                results.append((base, alias))
        else:
            joined = f"{prefix}{item}" if prefix.endswith("::") or not prefix else f"{prefix}::{item}"
            results.extend(expand_use_tree_with_aliases(joined))

    return results

def expand_use_tree(tree: str) -> List[str]:
    """Recursively expand nested Rust `use` trees into flat import paths."""
    return [path for path, _alias in expand_use_tree_with_aliases(tree)]

def mask_nested_braces(text: str) -> str:
    """Replace characters inside `{ ... }` blocks (depth >= 1) with spaces while preserving newlines."""
    out: List[str] = []
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
            out.append(" ")
        elif ch == "}":
            depth = max(0, depth - 1)
            out.append(" ")
        elif depth == 0:
            out.append(ch)
        else:
            out.append("\n" if ch == "\n" else " ")
    return "".join(out)

def extract_public_symbols_from_text(content: str) -> Set[str]:
    """Extract all public symbols exported from src/dsp/mod.rs via pub use or pub items."""
    stripped = strip_comments_and_strings(content)
    mask = compute_test_line_mask(stripped)
    prod_content = "\n".join(
        line for line, is_test in zip(stripped.split("\n"), mask) if not is_test
    )

    symbols: Set[str] = set()

    for match in re.finditer(r"\bpub\s+use\s+([^;]+);", prod_content, re.MULTILINE):
        tree = match.group(1)
        for path, alias in expand_use_tree_with_aliases(tree):
            if path.endswith("::*") or path == "*":
                continue
            if alias is not None:
                if alias == "_":
                    continue
                symbols.add(alias)
            else:
                leaf = path.split("::")[-1].strip()
                if leaf:
                    symbols.add(leaf)

    top_level_prod = mask_nested_braces(prod_content)

    for match in re.finditer(
        r"\bpub\s+(?:(?:async|unsafe|const)\s+)*fn\s+([\w]+)\s*[<(]", top_level_prod
    ):
        symbols.add(match.group(1))

    for match in re.finditer(
        r"\bpub\s+(?:struct|enum|type|const|trait|static)\s+([\w]+)", top_level_prod
    ):
        symbols.add(match.group(1))

    return symbols

def resolve_dsp_segments(segments: List[str], dsp_root: Path) -> Optional[str]:
    """
    Resolve module or symbol segments relative to src/dsp/ root.
    Supports both submodule names (`spectrogram`) and re-exported public symbols
    (`compute_power_spectrogram` -> `spectrogram.rs` via SYMBOL_OWNER_MAP).
    """
    if not segments:
        return None

    first = segments[0]
    candidate = f"{first}.rs"
    if candidate in LAYER_MAP or (dsp_root / candidate).is_file():
        return candidate

    # Indirect facade-re-export bypass resolution via SYMBOL_OWNER_MAP
    if first in SYMBOL_OWNER_MAP:
        return SYMBOL_OWNER_MAP[first]

    return None

def resolve_super_path(
    current_file: Path,
    super_count: int,
    remaining_segments: List[str],
    dsp_root: Path,
    extra_mod_depth: int = 0,
) -> Optional[str]:
    """
    Resolve `super::...::<segments>` relative to `current_file` under `src/dsp/`.

    Models the full module path from the crate root (`["dsp", ...]`) so relative-parent
    round-trips climbing to crate root and re-entering `dsp::...` (e.g.,
    `super::super::dsp::spectrogram::...` or `super::super::dsp::hz_to_mel`) are
    resolved accurately alongside direct sibling imports (`super::spectrogram::...`).
    """
    if not remaining_segments:
        return None

    if current_file.name == "mod.rs":
        module_segments = ["dsp"] + list(current_file.parts[:-1])
    else:
        module_segments = ["dsp"] + list(current_file.parts[:-1]) + [current_file.stem]

    if extra_mod_depth > 0:
        module_segments = module_segments + ["tests"] * extra_mod_depth

    if super_count > len(module_segments):
        return None

    full_segments = module_segments[: len(module_segments) - super_count] + remaining_segments
    if len(full_segments) >= 2 and full_segments[0] == "dsp":
        return resolve_dsp_segments(full_segments[1:], dsp_root)
    return None

def resolve_use_path(
    use_path: str,
    current_file: Path,
    dsp_root: Path,
    extra_mod_depth: int = 0,
) -> Set[str]:
    """Resolve a Rust `use` tree to concrete module keys under src/dsp/."""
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
                current_file, super_count, remaining, dsp_root, extra_mod_depth=extra_mod_depth
            )
            if resolved:
                deps.add(resolved)
        elif parts[0] == "self":
            if extra_mod_depth == 0:
                if current_file.name == "mod.rs":
                    base_segments = list(current_file.parts[:-1])
                else:
                    base_segments = list(current_file.parts[:-1]) + [current_file.stem]
                resolved = resolve_dsp_segments(base_segments + parts[1:], dsp_root)
                if resolved:
                    deps.add(resolved)
        elif parts[0] in ("crate", "durian_sonic") and len(parts) >= 3 and parts[1] == "dsp":
            resolved = resolve_dsp_segments(parts[2:], dsp_root)
            if resolved:
                deps.add(resolved)
        elif current_file.name == "mod.rs" and extra_mod_depth == 0:
            resolved = resolve_dsp_segments(parts, dsp_root)
            if resolved:
                deps.add(resolved)

    return deps

def extract_dependencies_from_text(
    content: str,
    rel_path: Path,
    dsp_root: Path,
) -> Tuple[Set[str], Set[str]]:
    """Extract production and test dependencies from a Rust file under src/dsp/."""
    self_key = rel_path.as_posix()
    stripped = strip_comments_and_strings(content)
    in_test = compute_test_line_mask(stripped)
    in_test_mod = compute_test_mod_mask(stripped)

    production_deps: Set[str] = set()
    test_deps: Set[str] = set()

    # 1. Module ownership declarations (`mod <child>;`) inside mod.rs
    if rel_path.name == "mod.rs":
        for match in re.finditer(r"\bmod\s+([\w]+)\s*;", stripped):
            line_num = stripped[: match.start()].count("\n")
            is_test_line = line_num < len(in_test) and in_test[line_num]
            child_mod = match.group(1)
            resolved = resolve_dsp_segments([child_mod], dsp_root)
            if resolved and resolved != self_key:
                if is_test_line:
                    test_deps.add(resolved)
                else:
                    production_deps.add(resolved)

    # 2. All semicolon-terminated `use ...;` statements
    for match in re.finditer(r"\buse\s+([^;]+);", stripped, re.MULTILINE):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        extra_depth = 1 if (line_num < len(in_test_mod) and in_test_mod[line_num]) else 0
        deps = resolve_use_path(match.group(1), rel_path, dsp_root, extra_mod_depth=extra_depth)
        deps.discard(self_key)
        if is_test_line:
            test_deps.update(deps)
        else:
            production_deps.update(deps)

    # 3. Inline relative paths (`super::<mod_or_sym>...`, with or without trailing `::`)
    for match in re.finditer(r"\b(super(?:::super)*)::([\w]+(?:::[\w]+)*)", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        extra_depth = 1 if (line_num < len(in_test_mod) and in_test_mod[line_num]) else 0
        super_count = match.group(1).count("super")
        remaining = match.group(2).split("::")
        resolved = resolve_super_path(
            rel_path, super_count, remaining, dsp_root, extra_mod_depth=extra_depth
        )
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    # 3b. Inline `self::<mod_or_sym>...` paths inside mod.rs (at module root)
    if rel_path.name == "mod.rs":
        for match in re.finditer(r"\bself::([\w]+(?:::[\w]+)*)", stripped):
            line_num = stripped[: match.start()].count("\n")
            is_test_line = line_num < len(in_test) and in_test[line_num]
            extra_depth = 1 if (line_num < len(in_test_mod) and in_test_mod[line_num]) else 0
            if extra_depth == 0:
                remaining = match.group(1).split("::")
                resolved = resolve_dsp_segments(remaining, dsp_root)
                if resolved and resolved != self_key:
                    if is_test_line:
                        test_deps.add(resolved)
                    else:
                        production_deps.add(resolved)

    # 4. Inline crate & full package paths (`crate::dsp::<mod_or_sym>` and `durian_sonic::dsp::<mod_or_sym>`)
    for match in re.finditer(r"\b(?:crate|durian_sonic)::dsp::([\w]+(?:::[\w]+)*)", stripped):
        line_num = stripped[: match.start()].count("\n")
        is_test_line = line_num < len(in_test) and in_test[line_num]
        remaining = match.group(1).split("::")
        resolved = resolve_dsp_segments(remaining, dsp_root)
        if resolved and resolved != self_key:
            if is_test_line:
                test_deps.add(resolved)
            else:
                production_deps.add(resolved)

    return production_deps, test_deps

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

def build_line_starts(text: str) -> List[int]:
    """Return sorted character offsets where each 0-based line begins."""
    starts = [0]
    idx = 0
    while True:
        nl = text.find("\n", idx)
        if nl == -1:
            break
        starts.append(nl + 1)
        idx = nl + 1
    return starts

def offset_to_line_idx(line_starts: List[int], offset: int) -> int:
    """Map a character offset in text to its 0-based line index."""
    return bisect.bisect_right(line_starts, offset) - 1

def skip_balanced_angles(text: str, start: int) -> int:
    """Advance past balanced `<...>` generics starting at `start`, ignoring `->` and `=>`."""
    n = len(text)
    if start >= n or text[start] != "<":
        return start
    depth = 0
    idx = start
    while idx < n:
        ch = text[idx]
        if ch == "<":
            depth += 1
        elif ch == ">":
            if idx > 0 and text[idx - 1] in ("-", "="):
                idx += 1
                continue
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return start

def find_matching_delimiter(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Find the index of `close_ch` matching `open_ch` at `start`, or -1 if unbalanced."""
    n = len(text)
    if start >= n or text[start] != open_ch:
        return -1
    depth = 0
    idx = start
    while idx < n:
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return -1

def is_impl_block_start(stripped: str, impl_offset: int) -> bool:
    """Return True if `impl` at `impl_offset` starts an `impl` block rather than an `impl Trait` type."""
    j = impl_offset - 1
    while j >= 0 and stripped[j].isspace():
        j -= 1
    # Skip optional preceding `unsafe` keyword
    if j >= 5 and stripped[j - 5 : j + 1] == "unsafe":
        before_unsafe = j - 6
        if before_unsafe < 0 or not (stripped[before_unsafe].isalnum() or stripped[before_unsafe] == "_"):
            j = before_unsafe
            while j >= 0 and stripped[j].isspace():
                j -= 1
    if j < 0:
        return True
    return stripped[j] in (";", "}", "{", "]")

def extract_impl_owner_type(header: str) -> Optional[str]:
    """
    Extract the target type name from an `impl` header (between `impl [<generics>]` and `{`).
    Handles inherent impls, trait impls (`Trait for Type`), `where` clauses, generics,
    higher-ranked trait bounds (`for<'a>`), and module paths.
    """
    n = len(header)
    # 1. Truncate any top-level `where` clause
    angle_depth = 0
    paren_depth = 0
    bracket_depth = 0
    where_pos = -1
    i = 0
    while i < n:
        ch = header[i]
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and not (i > 0 and header[i - 1] in ("-", "=")):
            angle_depth = max(0, angle_depth - 1)
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif angle_depth == 0 and paren_depth == 0 and bracket_depth == 0:
            if header[i : i + 5] == "where":
                prev_ok = i == 0 or not (header[i - 1].isalnum() or header[i - 1] == "_")
                next_ok = i + 5 >= n or not (header[i + 5].isalnum() or header[i + 5] == "_")
                if prev_ok and next_ok:
                    where_pos = i
                    break
        i += 1
    if where_pos != -1:
        header = header[:where_pos]

    # 2. Split on top-level `for` (ignoring higher-ranked `for<...>`)
    n = len(header)
    angle_depth = 0
    paren_depth = 0
    bracket_depth = 0
    for_end = -1
    i = 0
    while i < n:
        ch = header[i]
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and not (i > 0 and header[i - 1] in ("-", "=")):
            angle_depth = max(0, angle_depth - 1)
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif angle_depth == 0 and paren_depth == 0 and bracket_depth == 0:
            if header[i : i + 3] == "for":
                prev_ok = i == 0 or not (header[i - 1].isalnum() or header[i - 1] == "_")
                next_ok = i + 3 >= n or not (header[i + 3].isalnum() or header[i + 3] == "_")
                if prev_ok and next_ok:
                    k = i + 3
                    while k < n and header[k].isspace():
                        k += 1
                    if k < n and header[k] != "<":
                        for_end = i + 3
                        break
        i += 1

    target = header[for_end:].strip() if for_end != -1 else header.strip()
    if not target:
        return None

    # 3. Strip balanced `<...>` generic arguments from target type
    cleaned_chars: List[str] = []
    idx = 0
    tlen = len(target)
    while idx < tlen:
        if target[idx] == "<":
            next_idx = skip_balanced_angles(target, idx)
            if next_idx > idx:
                idx = next_idx
                continue
        cleaned_chars.append(target[idx])
        idx += 1
    target_no_generics = "".join(cleaned_chars).strip()

    idents = re.findall(r"\b([A-Za-z_]\w*)\b", target_no_generics)
    if idents:
        return idents[-1]
    return target_no_generics or None

def check_private_struct_pub_members(
    subject_file: str,
    stripped: str,
    mask: List[bool],
    diagnostics: List[Dict[str, Optional[str]]],
    gates: Dict[str, Dict],
) -> None:
    """
    Enforce across all files in src/dsp/ (including src/dsp/mod.rs):
    Zero `pub` fields, inherent methods, or associated constants on private internal structs
    across single-line braced structs, multi-line braced structs, tuple structs, and `impl`
    blocks (allowing `pub` members ONLY on the 4 BASELINE_PUBLIC_STRUCTS).
    """
    line_starts = build_line_starts(stripped)
    n = len(stripped)
    disallowed_pub_re = re.compile(r"\bpub\b(?!\s*\(\s*super\s*\))")

    # 1. Inspect all non-test `struct` definitions (single-line braced, multi-line braced, and tuple structs)
    for match in re.finditer(r"(?<!r#)\bstruct\s+([\w]+)", stripped):
        decl_line_idx = offset_to_line_idx(line_starts, match.start())
        if decl_line_idx < len(mask) and mask[decl_line_idx]:
            continue

        struct_name = match.group(1)
        if struct_name in BASELINE_PUBLIC_STRUCTS:
            continue

        idx = match.end()
        while idx < n and stripped[idx].isspace():
            idx += 1
        if idx < n and stripped[idx] == "<":
            idx = skip_balanced_angles(stripped, idx)
        while idx < n and stripped[idx].isspace():
            idx += 1
        if idx >= n:
            continue

        body_start = -1
        body_end = -1
        if stripped[idx] == "(":
            # Tuple struct: `struct Foo(pub f32, ...);`
            close_paren = find_matching_delimiter(stripped, idx, "(", ")")
            if close_paren != -1:
                body_start = idx + 1
                body_end = close_paren
        elif stripped[idx] != ";":
            # Braced struct (possibly with a `where` clause before `{`)
            paren_depth = 0
            bracket_depth = 0
            j = idx
            open_brace = -1
            while j < n:
                ch = stripped[j]
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif ch == "[":
                    bracket_depth += 1
                elif ch == "]":
                    bracket_depth = max(0, bracket_depth - 1)
                elif paren_depth == 0 and bracket_depth == 0:
                    if ch == "{":
                        open_brace = j
                        break
                    if ch == ";":
                        break
                j += 1
            if open_brace != -1:
                close_brace = find_matching_delimiter(stripped, open_brace, "{", "}")
                if close_brace != -1:
                    body_start = open_brace + 1
                    body_end = close_brace

        if body_start != -1 and body_end > body_start:
            body = stripped[body_start:body_end]
            for pm in disallowed_pub_re.finditer(body):
                abs_pos = body_start + pm.start()
                pm_line_idx = offset_to_line_idx(line_starts, abs_pos)
                if pm_line_idx < len(mask) and mask[pm_line_idx]:
                    continue
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"{subject_file}:{pm_line_idx + 1} ({struct_name})",
                    None,
                    f"Remove `pub` member on private internal type `{struct_name}`; public members are permitted only on the 4 baseline public structs.",
                )

    # 2. Inspect all non-test `impl` blocks (single-line and multi-line)
    for match in re.finditer(r"(?<!r#)\bimpl\b", stripped):
        decl_line_idx = offset_to_line_idx(line_starts, match.start())
        if decl_line_idx < len(mask) and mask[decl_line_idx]:
            continue
        if not is_impl_block_start(stripped, match.start()):
            continue

        idx = match.end()
        while idx < n and stripped[idx].isspace():
            idx += 1
        if idx < n and stripped[idx] == "<":
            idx = skip_balanced_angles(stripped, idx)

        paren_depth = 0
        bracket_depth = 0
        open_brace = -1
        j = idx
        while j < n:
            ch = stripped[j]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif paren_depth == 0 and bracket_depth == 0:
                if ch == "{":
                    open_brace = j
                    break
                if ch == ";":
                    break
            j += 1

        if open_brace == -1:
            continue

        owner = extract_impl_owner_type(stripped[idx:open_brace])
        if owner is None or owner in BASELINE_PUBLIC_STRUCTS:
            continue

        close_brace = find_matching_delimiter(stripped, open_brace, "{", "}")
        if close_brace == -1:
            continue

        # Build a depth-0 mask for the impl body so direct items (pub fn/const/type) are inspected
        # even on single-line impls (`impl Helper { pub fn foo() {} }`) while skipping nested fn bodies.
        body_start = open_brace + 1
        body = stripped[body_start:close_brace]
        depth_zero_chars: List[str] = []
        rel_depth = 0
        for ch in body:
            if ch == "{":
                rel_depth += 1
                depth_zero_chars.append(" ")
            elif ch == "}":
                rel_depth = max(0, rel_depth - 1)
                depth_zero_chars.append(" ")
            elif rel_depth == 0:
                depth_zero_chars.append(ch)
            else:
                depth_zero_chars.append("\n" if ch == "\n" else " ")
        top_body = "".join(depth_zero_chars)

        for pm in disallowed_pub_re.finditer(top_body):
            abs_pos = body_start + pm.start()
            pm_line_idx = offset_to_line_idx(line_starts, abs_pos)
            if pm_line_idx < len(mask) and mask[pm_line_idx]:
                continue
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-FACADE",
                f"{subject_file}:{pm_line_idx + 1} ({owner})",
                None,
                f"Remove `pub` member on private internal type `{owner}`; public members are permitted only on the 4 baseline public structs.",
            )

def check_domain_pub_boundaries(
    rel_key: str,
    subject_file: str,
    stripped: str,
    mask: List[bool],
    diagnostics: List[Dict[str, Optional[str]]],
    gates: Dict[str, Dict],
) -> None:
    """
    Enforce visibility boundaries across `src/dsp/*.rs`:
    1. Inside domain submodules (`rel_key != 'mod.rs'`): zero bare `pub use` and zero bare
       `pub` top-level items outside exact 20 REQUIRED_PUBLIC_SYMBOLS.
    2. Across ALL files (domain submodules AND `src/dsp/mod.rs`): zero `pub` fields,
       inherent methods, or associated constants on private internal structs across
       single-line braced structs, multi-line braced structs, tuple structs, and `impl`
       blocks (allowing `pub` members ONLY on the 4 BASELINE_PUBLIC_STRUCTS).
    """
    if rel_key != "mod.rs":
        top_level_text = mask_nested_braces(stripped)
        top_item_re = re.compile(
            r"\bpub\b(?!\s*\()\s+(?:(?:async|unsafe|const)\s+)*(?:fn|struct|enum|type|const|trait|static)\s+([\w]+)"
        )
        top_pub_use_re = re.compile(r"\bpub\b(?!\s*\()\s+use\b")

        for i, (line, is_test) in enumerate(zip(top_level_text.split("\n"), mask), 1):
            if is_test:
                continue

            for _m_use in top_pub_use_re.finditer(line):
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"{subject_file}:{i}",
                    None,
                    "Remove bare `pub use` from domain submodule; re-export exclusively from src/dsp/mod.rs.",
                )

            for m_item in top_item_re.finditer(line):
                sym = m_item.group(1)
                if sym not in REQUIRED_PUBLIC_SYMBOLS:
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i} ({sym})",
                        None,
                        f"Scope internal item `{sym}` to `pub(super)` or private (only the 20 baseline symbols may be `pub`).",
                    )

    check_private_struct_pub_members(subject_file, stripped, mask, diagnostics, gates)

def find_non_doc_decorative_separators(content: str) -> List[Tuple[int, str]]:
    """
    Scan raw source respecting string literals and report (line_num, comment_kind) for any
    decorative separator (`===` or `---` runs of >= 3 chars) inside non-doc line comments (`//`)
    or non-doc block comments (`/* ... */`), explicitly exempting doc comments (`//!`, `///`,
    `/*! ... */`, `/** ... */`).
    """
    violations: List[Tuple[int, str]] = []
    i = 0
    n = len(content)
    line_num = 1

    while i < n:
        ch = content[i]

        # Raw string literals
        if ch == "r" or (ch == "b" and i + 1 < n and content[i + 1] == "r"):
            if i == 0 or not (content[i - 1].isalnum() or content[i - 1] == "_"):
                r_idx = i + 1 if ch == "b" else i
                j = r_idx + 1
                hashes = 0
                while j < n and content[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and content[j] == '"':
                    end_pat = '"' + "#" * hashes
                    end = content.find(end_pat, j + 1)
                    if end != -1:
                        line_num += content[i : end + len(end_pat)].count("\n")
                        i = end + len(end_pat)
                        continue

        # Normal string literal
        if ch == '"':
            i += 1
            while i < n:
                if content[i] == "\\" and i + 1 < n:
                    if content[i + 1] == "\n":
                        line_num += 1
                    i += 2
                elif content[i] == '"':
                    i += 1
                    break
                else:
                    if content[i] == "\n":
                        line_num += 1
                    i += 1
            continue

        # Char literal
        if ch == "'":
            if i + 2 < n and content[i + 1] != "\\" and content[i + 1] != "\n" and content[i + 2] == "'":
                i += 3
                continue
            if i + 2 < n and content[i + 1] == "\\":
                end = content.find("'", i + 2)
                nl = content.find("\n", i + 2)
                if end != -1 and (nl == -1 or end < nl):
                    i = end + 1
                    continue

        # Line comments
        if content[i : i + 2] == "//":
            end = content.find("\n", i)
            comment = content[i:] if end == -1 else content[i:end]
            # Doc comments start with `//!` or `///` (note `////` is non-doc)
            is_doc = (
                comment.startswith("//!")
                or (comment.startswith("///") and not comment.startswith("////"))
            )
            if not is_doc and SEP_RUN_RE.search(comment[2:]):
                violations.append((line_num, "non-doc line comment"))
            if end == -1:
                break
            i = end
            continue

        # Block comments (nested)
        if content[i : i + 2] == "/*":
            start_line = line_num
            # Doc block comments start with `/*!` or `/**` (excluding `/**/` and `/***`)
            is_doc = (
                content[i : i + 3] == "/*!"
                or (
                    content[i : i + 3] == "/**"
                    and content[i : i + 4] not in ("/**/", "/***")
                )
            )
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if content[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif content[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    if content[j] == "\n":
                        line_num += 1
                    j += 1
            block_text = content[i:j]
            if not is_doc:
                inner = block_text[2:-2] if block_text.endswith("*/") else block_text[2:]
                for offset, b_line in enumerate(inner.split("\n")):
                    if SEP_RUN_RE.search(b_line):
                        violations.append((start_line + offset, "non-doc block comment"))
            i = j
            continue

        if ch == "\n":
            line_num += 1
        i += 1

    return violations

def is_intra_dsp_wildcard(flat_path: str, is_mod_rs: bool) -> bool:
    """Return True if an expanded `use` path is an intra-DSP wildcard import."""
    if not (flat_path == "*" or flat_path.endswith("::*")):
        return False
    parts = [p.strip() for p in flat_path.split("::") if p.strip()]
    if not parts:
        return False
    if parts[0] in ("super", "self"):
        return True
    if parts[0] in ("crate", "durian_sonic") and len(parts) >= 2 and parts[1] == "dsp":
        return True
    if is_mod_rs and (f"{parts[0]}.rs" in LAYER_MAP):
        return True
    return False

def add_diagnostic(
    diagnostics: List[Dict[str, Optional[str]]],
    gates: Dict[str, Dict],
    gate_id: str,
    subject: str,
    metric_delta: Optional[str],
    remediation: str,
) -> None:
    """Record a structured fail-closed diagnostic matching FR-011 and Contract Section 3.1."""
    diag: Dict[str, Optional[str]] = {
        "gate_id": gate_id,
        "subject": subject,
        "metric_delta": metric_delta,
        "remediation": remediation,
    }
    diagnostics.append(diag)
    text_delta = "n/a" if metric_delta is None else metric_delta
    if gate_id not in gates:
        gates[gate_id] = {"passed": False, "violations": []}
    gates[gate_id]["violations"].append(
        f"FAIL [{gate_id}] {subject} | delta={text_delta} | remediation={remediation}"
    )

def main() -> None:
    as_json_hint = "--json" in sys.argv[1:]

    parser = FailClosedArgumentParser(
        description="Architectural audit for DSP module refactoring",
        add_help=True,
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Repository root path (default: current directory)",
    )
    parser.add_argument(
        "--max-lines",
        type=str,
        default="500",
        help="Maximum physical production lines per file outside test-gated blocks/items (default: 500)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON report",
    )

    try:
        args = parser.parse_args()
    except ValueError as exc:
        emit_tooling_failure(
            "cli arguments",
            None,
            f"Pass valid CLI flags (--root <dir>, --max-lines <positive int>, --json). Detail: {exc}",
            as_json_hint,
        )

    as_json = bool(args.json)

    try:
        max_lines = int(args.max_lines)
    except ValueError:
        emit_tooling_failure(
            "--max-lines",
            None,
            f"Pass a positive integer for --max-lines (received {args.max_lines!r}).",
            as_json,
        )

    if max_lines <= 0:
        emit_tooling_failure(
            "--max-lines",
            f"{max_lines} (must be > 0)",
            "Pass a positive integer > 0 for --max-lines (default 500).",
            as_json,
        )

    repo_root = Path(args.root).resolve()
    dsp_dir = repo_root / "src" / "dsp"
    dsp_rs = repo_root / "src" / "dsp.rs"
    mod_rs = dsp_dir / "mod.rs"

    diagnostics: List[Dict[str, Optional[str]]] = []
    gates: Dict[str, Dict] = {
        "GATE-LAYOUT": {"passed": False, "violations": []},
        "GATE-SIZE": {"passed": False, "line_counts": {}, "violations": []},
        "GATE-FACADE": {"passed": False, "violations": []},
        "GATE-ACYCLIC": {"passed": False, "prod_edges": {}, "test_edges": {}, "violations": []},
        "GATE-HYGIENE": {"passed": False, "violations": []},
    }

    # 1. GATE-LAYOUT
    if not dsp_dir.is_dir():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/dsp/",
            None,
            "Create flat src/dsp/ modular directory and decompose src/dsp.rs into layered submodules.",
        )

    if dsp_rs.exists():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/dsp.rs",
            None,
            "Complete extraction into src/dsp/ and remove monolithic src/dsp.rs.",
        )

    if dsp_dir.is_dir() and not mod_rs.is_file():
        add_diagnostic(
            diagnostics,
            gates,
            "GATE-LAYOUT",
            "src/dsp/mod.rs",
            None,
            "Create src/dsp/mod.rs with 5 private mod declarations, 20 explicit pub use re-exports, and 4 overview doc sections.",
        )

    rs_files: List[Path] = []
    if dsp_dir.is_dir():
        try:
            all_entries = sorted(dsp_dir.rglob("*"))
        except OSError as exc:
            emit_tooling_failure(
                "src/dsp/",
                None,
                f"Unable to traverse src/dsp/ directory ({exc}).",
                as_json,
            )

        for entry in all_entries:
            rel_posix = entry.relative_to(dsp_dir).as_posix()
            if entry.is_dir():
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-LAYOUT",
                    f"src/dsp/{rel_posix}/",
                    None,
                    "Keep src/dsp/ strictly flat; remove nested subdirectories.",
                )
                continue

            if entry.suffix != ".rs":
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-LAYOUT",
                    f"src/dsp/{rel_posix}",
                    None,
                    "Remove non-.rs files from src/dsp/.",
                )
                continue

            rs_files.append(entry)
            if rel_posix not in LAYER_MAP:
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-LAYOUT",
                    f"src/dsp/{rel_posix}",
                    None,
                    "Remove unmapped .rs file (including standalone test helpers) or register it in LAYER_MAP.",
                )

    gates["GATE-LAYOUT"]["passed"] = len(gates["GATE-LAYOUT"]["violations"]) == 0

    # Read all .rs files strictly as UTF-8 once (fail closed via GATE-TOOLING on read/decode errors)
    file_contents: Dict[str, str] = {}
    for rs_file in rs_files:
        rel_key = rs_file.relative_to(dsp_dir).as_posix()
        text = read_utf8_file(rs_file, f"src/dsp/{rel_key}", diagnostics, gates)
        if text is not None:
            file_contents[rel_key] = text

    # 2. GATE-SIZE
    if dsp_dir.is_dir():
        for rs_file in rs_files:
            rel_key = rs_file.relative_to(dsp_dir).as_posix()
            content = file_contents.get(rel_key)
            if content is None:
                continue
            line_count = count_production_lines_from_text(content)
            gates["GATE-SIZE"]["line_counts"][rel_key] = line_count
            if line_count > max_lines:
                excess = line_count - max_lines
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-SIZE",
                    f"src/dsp/{rel_key}",
                    f"+{excess} lines ({line_count} vs <= {max_lines})",
                    f"Split responsibilities so physical production lines outside test-gated blocks/items are <= {max_lines}.",
                )
        gates["GATE-SIZE"]["passed"] = (
            len(gates["GATE-SIZE"]["violations"]) == 0
            and "GATE-TOOLING" not in gates
        )

    # 3. GATE-FACADE
    if dsp_dir.is_dir() and "mod.rs" in file_contents:
        for rs_file in rs_files:
            rel_key = rs_file.relative_to(dsp_dir).as_posix()
            content = file_contents.get(rel_key)
            if content is None:
                continue
            subject_file = f"src/dsp/{rel_key}"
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
                        None,
                        "Declare all child submodules strictly private (`mod <name>;`).",
                    )

                if re.search(r"\bpub\s*\(\s*self\s*\)", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        None,
                        "Remove `pub(self)`; use private or `pub(super)` for internal DSP helpers.",
                    )

                if re.search(r"\bpub\s*\(\s*crate\s*\)", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        None,
                        "Replace `pub(crate)` with `pub(super)` so internal helpers stay inside src/dsp/.",
                    )

                if re.search(r"\bpub\s*\(\s*in\b[^)]*\)", line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"{subject_file}:{i}",
                        None,
                        "Replace `pub(in ...)` with `pub(super)` for cross-submodule internal helpers.",
                    )

            check_domain_pub_boundaries(
                rel_key, subject_file, stripped, mask, diagnostics, gates
            )

        # Glob `pub use ...::*;` check in mod.rs (including brace-grouped `{..., *}` forms)
        mod_content = file_contents["mod.rs"]
        mod_stripped = strip_comments_and_strings(mod_content)
        mod_mask = compute_test_line_mask(mod_stripped)
        for match in re.finditer(r"\bpub\s+use\s+([^;]+);", mod_stripped, re.MULTILINE):
            line_num = mod_stripped[: match.start()].count("\n")
            if line_num < len(mod_mask) and mod_mask[line_num]:
                continue
            for flat_path in expand_use_tree(match.group(1)):
                if flat_path == "*" or flat_path.endswith("::*"):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-FACADE",
                        f"src/dsp/mod.rs:{line_num + 1}",
                        None,
                        "Replace glob `pub use ...::*;` with explicit named `pub use` re-exports.",
                    )

        # Exact 20-symbol public interface set equality
        actual_symbols = extract_public_symbols_from_text(mod_content)
        missing = sorted(REQUIRED_PUBLIC_SYMBOLS - actual_symbols)
        extra = sorted(actual_symbols - REQUIRED_PUBLIC_SYMBOLS)

        for sym in missing:
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-FACADE",
                f"src/dsp/mod.rs::{sym}",
                f"{len(actual_symbols)} vs 20",
                f"Re-export `{sym}` explicitly in src/dsp/mod.rs to preserve 100% public API parity.",
            )

        for sym in extra:
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-FACADE",
                f"src/dsp/mod.rs::{sym}",
                f"{len(actual_symbols)} vs 20",
                f"Remove unintended public export `{sym}` from src/dsp/mod.rs (exact 20 symbols required).",
            )

        # 4 mandatory case- and level-sensitive overview doc headings
        for heading in REQUIRED_DOC_HEADINGS:
            if not re.search(rf"^{re.escape(heading)}[ \t]*$", mod_content, re.MULTILINE):
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"src/dsp/mod.rs ({heading})",
                    None,
                    f"Add exact case- and level-sensitive heading `{heading}` to src/dsp/mod.rs header docs (FR-010).",
                )

        # All 5 domain submodule filenames in mod.rs catalog
        for submod_name in DOMAIN_SUBMODULES:
            if submod_name not in mod_content:
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-FACADE",
                    f"src/dsp/mod.rs ({submod_name})",
                    None,
                    f"Document `{submod_name}` inside `//! ## Submodule Responsibility Catalog` in src/dsp/mod.rs.",
                )

        gates["GATE-FACADE"]["passed"] = (
            len(gates["GATE-FACADE"]["violations"]) == 0
            and "GATE-TOOLING" not in gates
        )

    # 4. GATE-ACYCLIC
    if dsp_dir.is_dir() and file_contents:
        prod_graph: Dict[str, Set[str]] = {}
        test_graph: Dict[str, Set[str]] = {}

        for rs_file in rs_files:
            rel_path = rs_file.relative_to(dsp_dir)
            module_key = rel_path.as_posix()
            content = file_contents.get(module_key)
            if content is None:
                continue
            prod_deps, test_deps = extract_dependencies_from_text(content, rel_path, dsp_dir)
            prod_graph[module_key] = prod_deps
            test_graph[module_key] = test_deps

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
                f"{len(cycle)} nodes in production cycle",
                "Break circular production imports so dependencies flow strictly downward in Layers 0..=2.",
            )

        for cycle in detect_cycles(test_graph):
            add_diagnostic(
                diagnostics,
                gates,
                "GATE-ACYCLIC",
                " -> ".join(cycle),
                f"{len(cycle)} nodes in test cycle",
                "Remove circular imports inside test-gated blocks so the test graph is cycle-free.",
            )

        # Strict downward production layering + explicit ALLOWED_PROD_EDGES isolation
        for source, deps in sorted(prod_graph.items()):
            source_layer = LAYER_MAP.get(source)
            allowed = ALLOWED_PROD_EDGES.get(source, set())
            for dep in sorted(deps):
                dep_layer = LAYER_MAP.get(dep)
                if source_layer is not None and dep_layer is not None and source_layer <= dep_layer:
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/dsp/{source} -> src/dsp/{dep}",
                        f"Layer {source_layer} -> Layer {dep_layer} (must be strictly downward)",
                        "Invert or remove dependency so production edges flow strictly downward (layer(src) > layer(dst)).",
                    )
                elif dep not in allowed:
                    allowed_str = ", ".join(sorted(allowed)) if allowed else "none"
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-ACYCLIC",
                        f"src/dsp/{source} -> src/dsp/{dep}",
                        None,
                        f"Remove forbidden production dependency; src/dsp/{source} may import only: {allowed_str}.",
                    )

        gates["GATE-ACYCLIC"]["passed"] = (
            len(gates["GATE-ACYCLIC"]["violations"]) == 0
            and "GATE-TOOLING" not in gates
        )

    # 5. GATE-HYGIENE
    if dsp_dir.is_dir() and file_contents:
        for rs_file in rs_files:
            rel_key = rs_file.relative_to(dsp_dir).as_posix()
            content = file_contents.get(rel_key)
            if content is None:
                continue
            subject_file = f"src/dsp/{rel_key}"
            stripped = strip_comments_and_strings(content)
            test_mask = compute_test_line_mask(stripped)

            # 5a. Non-doc decorative separators on both // line comments and /* */ block comments
            for line_num, comment_kind in find_non_doc_decorative_separators(content):
                add_diagnostic(
                    diagnostics,
                    gates,
                    "GATE-HYGIENE",
                    f"{subject_file}:{line_num}",
                    None,
                    f"Remove decorative `===`/`---` separator in {comment_kind} (Constitution Section V).",
                )

            # 5b. Banned Unicode emojis across entire file (non-emoji math/prose symbols such as → permitted)
            for i, line in enumerate(content.split("\n"), 1):
                if EMOJI_RE.search(line):
                    add_diagnostic(
                        diagnostics,
                        gates,
                        "GATE-HYGIENE",
                        f"{subject_file}:{i}",
                        None,
                        "Remove Unicode emoji character from source/comments/tests (Constitution Section I).",
                    )

            # 5c. Intra-DSP production wildcard imports (including brace-grouped {..., *} forms)
            is_mod = rel_key == "mod.rs"
            for match in re.finditer(r"\buse\s+([^;]+);", stripped, re.MULTILINE):
                line_num = stripped[: match.start()].count("\n")
                if line_num < len(test_mask) and test_mask[line_num]:
                    continue
                for flat_path in expand_use_tree(match.group(1)):
                    if is_intra_dsp_wildcard(flat_path, is_mod):
                        add_diagnostic(
                            diagnostics,
                            gates,
                            "GATE-HYGIENE",
                            f"{subject_file}:{line_num + 1}",
                            None,
                            f"Replace intra-DSP wildcard import `{flat_path}` with explicit named imports in production code.",
                        )

        gates["GATE-HYGIENE"]["passed"] = (
            len(gates["GATE-HYGIENE"]["violations"]) == 0
            and "GATE-TOOLING" not in gates
        )

    overall_passed = all(g["passed"] for g in gates.values()) and len(diagnostics) == 0
    report = {
        "passed": overall_passed,
        "gates": gates,
        "diagnostics": diagnostics,
    }

    if as_json:
        print(json.dumps(report, indent=2))
    else:
        if not overall_passed:
            for d in diagnostics:
                text_delta = "n/a" if d["metric_delta"] is None else d["metric_delta"]
                print(
                    f"FAIL [{d['gate_id']}] {d['subject']} | delta={text_delta} | remediation={d['remediation']}",
                    file=sys.stderr,
                )
        else:
            print("DSP ARCHITECTURAL AUDIT PASSED")
            print(
                "All 5 gates (GATE-LAYOUT, GATE-SIZE, GATE-FACADE, GATE-ACYCLIC, GATE-HYGIENE) validated successfully."
            )

    sys.exit(0 if overall_passed else 1)

if __name__ == "__main__":
    main()
