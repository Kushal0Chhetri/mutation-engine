"""
Mutation Testing Framework - Shared Utilities
==============================================

Common types, color handling, and diff generation used by both
the MutationEngine and MutationRunner.
"""

import difflib
from typing import List, Optional, Tuple
from dataclasses import dataclass, field


# =========================================================================
# ANSI COLOR CODES FOR TERMINAL OUTPUT
# =========================================================================

class Colors:
    """
    ANSI escape codes for terminal coloring.

    Unlike a naive class-attribute approach, this uses an instance so
    that disabling colors in the runner doesn't clobber the engine's
    color state (or vice versa).  A module-level singleton is provided
    for convenience.
    """

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._apply()

    # ---- public colour attributes (set by _apply) ----
    RESET = RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = ""
    BOLD = DIM = BG_RED = BG_GREEN = ""

    def _apply(self):
        if self._enabled:
            self.RESET   = "\033[0m"
            self.RED     = "\033[91m"
            self.GREEN   = "\033[92m"
            self.YELLOW  = "\033[93m"
            self.BLUE    = "\033[94m"
            self.MAGENTA = "\033[95m"
            self.CYAN    = "\033[96m"
            self.BOLD    = "\033[1m"
            self.DIM     = "\033[2m"
            self.BG_RED  = "\033[41m"
            self.BG_GREEN = "\033[42m"
            self.GRAY    = "\033[90m"
        else:
            for attr in (
                "RESET", "RED", "GREEN", "YELLOW", "BLUE", "MAGENTA",
                "CYAN", "BOLD", "DIM", "BG_RED", "BG_GREEN", "GRAY",
            ):
                setattr(self, attr, "")

    def disable(self):
        self._enabled = False
        self._apply()

    def enable(self):
        self._enabled = True
        self._apply()

    @property
    def enabled(self) -> bool:
        return self._enabled


# Module-level default instance (colors ON).
COLORS = Colors(enabled=True)


# =========================================================================
# DATA CLASSES
# =========================================================================

@dataclass
class MutationLocation:
    """Precise location of a mutation in source code."""
    line: int                          # 1-indexed line number
    column: int                        # 0-indexed column offset
    end_line: Optional[int] = None
    end_column: Optional[int] = None

    def __str__(self):
        if self.end_line and self.end_line != self.line:
            return f"L{self.line}:{self.column}-L{self.end_line}:{self.end_column}"
        return f"L{self.line}:{self.column}"

    def as_tuple(self) -> Tuple[int, int]:
        """Return (line, column) for simple serialisation."""
        return (self.line, self.column)


@dataclass
class MutationDiff:
    """Represents a diff between original and mutated code."""
    unified_diff: str
    changed_lines: List[int]
    context_before: str
    context_after: str
    old_text: str
    new_text: str


@dataclass
class MutationResult:
    """Result of a single first-order mutation attempt."""
    original_code: str
    mutated_code: str
    pattern_name: str
    is_valid: bool
    validation_errors: List[str] = field(default_factory=list)
    location: Optional[MutationLocation] = None
    diff: Optional[MutationDiff] = None
    mutation_id: Optional[str] = None
    description: Optional[str] = None  # Human-readable: "Changed '+' to '-' on line 5"

    def get_summary(self) -> str:
        loc = f" at {self.location}" if self.location else ""
        status = "✓" if self.is_valid else "✗"
        desc = f" — {self.description}" if self.description else ""
        return f"[{status}] {self.pattern_name}{loc}{desc}"

    def show_diff(self, context_lines: int = 3, use_colors: bool = True) -> str:
        if self.diff:
            return DiffGenerator.format_diff(self.diff.unified_diff, use_colors)
        return DiffGenerator.compute_unified(
            self.original_code, self.mutated_code, context_lines, use_colors
        )

    def to_dict(self) -> dict:
        """Full serialisation for JSON output with all mutation details."""
        d = {
            "mutation_id": self.mutation_id,
            "pattern_name": self.pattern_name,
            "description": self.description,
            "is_valid": self.is_valid,
        }
        # Location
        if self.location:
            d["location"] = {
                "line": self.location.line,
                "column": self.location.column,
                "end_line": self.location.end_line,
                "end_column": self.location.end_column,
            }
        else:
            d["location"] = None

        # Before / after snippets from diff
        if self.diff:
            d["change"] = {
                "before": self.diff.old_text,
                "after": self.diff.new_text,
                "changed_lines": self.diff.changed_lines,
            }
            d["unified_diff"] = self.diff.unified_diff
        else:
            d["change"] = None
            d["unified_diff"] = None

        if self.validation_errors:
            d["validation_errors"] = self.validation_errors

        return d


@dataclass
class CombinedMutationResult:
    """Result of applying multiple mutations (higher-order)."""
    original_code: str
    mutated_code: str
    applied_mutations: List[int]
    mutation_names: List[str]
    is_valid: bool
    conflicts: List[str] = field(default_factory=list)
    skipped_mutations: List[int] = field(default_factory=list)


@dataclass
class TemplateMutation:
    """Definition of a template-based mutation pattern."""
    name: str
    precondition_checker: callable
    transformer: callable


# =========================================================================
# DIFF UTILITIES
# =========================================================================

class DiffGenerator:
    """Stateless utilities for generating and formatting diffs."""

    @staticmethod
    def compute(original: str, mutated: str, context_lines: int = 3) -> MutationDiff:
        """Compute a detailed diff between original and mutated code."""
        original_lines = original.splitlines(keepends=True)
        mutated_lines = mutated.splitlines(keepends=True)

        diff_iter = difflib.unified_diff(
            original_lines, mutated_lines,
            fromfile="original", tofile="mutated",
            lineterm="", n=context_lines,
        )
        unified_diff = "\n".join(diff_iter)

        changed_lines: List[int] = []
        old_text_parts: List[str] = []
        new_text_parts: List[str] = []

        matcher = difflib.SequenceMatcher(None, original_lines, mutated_lines)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace":
                changed_lines.extend(range(i1 + 1, i2 + 1))
                old_text_parts.extend(original_lines[i1:i2])
                new_text_parts.extend(mutated_lines[j1:j2])
            elif tag == "delete":
                changed_lines.extend(range(i1 + 1, i2 + 1))
                old_text_parts.extend(original_lines[i1:i2])
            elif tag == "insert":
                if i1 > 0:
                    changed_lines.append(i1)
                new_text_parts.extend(mutated_lines[j1:j2])

        if changed_lines:
            first = min(changed_lines)
            last = max(changed_lines)
            ctx_start = max(0, first - 1 - context_lines)
            ctx_end = min(len(original_lines), last + context_lines)
            context_before = "".join(original_lines[ctx_start : first - 1]).rstrip("\n")
            context_after = "".join(original_lines[last:ctx_end]).rstrip("\n")
        else:
            context_before = context_after = ""

        return MutationDiff(
            unified_diff=unified_diff,
            changed_lines=changed_lines,
            context_before=context_before,
            context_after=context_after,
            old_text="".join(old_text_parts).rstrip("\n"),
            new_text="".join(new_text_parts).rstrip("\n"),
        )

    @staticmethod
    def compute_unified(
        original: str, mutated: str,
        context_lines: int = 3, use_colors: bool = True,
    ) -> str:
        """Quick one-shot: compute diff then format it."""
        orig = original.splitlines(keepends=True)
        mut = mutated.splitlines(keepends=True)
        raw = "\n".join(difflib.unified_diff(
            orig, mut, fromfile="original", tofile="mutated",
            lineterm="", n=context_lines,
        ))
        return DiffGenerator.format_diff(raw, use_colors)

    @staticmethod
    def format_diff(diff_text: str, use_colors: bool = True) -> str:
        """Colorise a unified-diff string."""
        if not use_colors:
            return diff_text
        c = COLORS
        lines = []
        for line in diff_text.split("\n"):
            if line.startswith("---") or line.startswith("+++"):
                lines.append(f"{c.BOLD}{line}{c.RESET}")
            elif line.startswith("@@"):
                lines.append(f"{c.CYAN}{line}{c.RESET}")
            elif line.startswith("-"):
                lines.append(f"{c.RED}{line}{c.RESET}")
            elif line.startswith("+"):
                lines.append(f"{c.GREEN}{line}{c.RESET}")
            else:
                lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def inline_diff(
        old_line: str, new_line: str, use_colors: bool = True,
    ) -> Tuple[str, str]:
        """Character-level inline diff for a single-line change."""
        c = COLORS
        matcher = difflib.SequenceMatcher(None, old_line, new_line)
        old_parts, new_parts = [], []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                old_parts.append(old_line[i1:i2])
                new_parts.append(new_line[j1:j2])
            elif tag == "replace":
                if use_colors:
                    old_parts.append(f"{c.BG_RED}{old_line[i1:i2]}{c.RESET}")
                    new_parts.append(f"{c.BG_GREEN}{new_line[j1:j2]}{c.RESET}")
                else:
                    old_parts.append(f"[-{old_line[i1:i2]}-]")
                    new_parts.append(f"[+{new_line[j1:j2]}+]")
            elif tag == "delete":
                if use_colors:
                    old_parts.append(f"{c.BG_RED}{old_line[i1:i2]}{c.RESET}")
                else:
                    old_parts.append(f"[-{old_line[i1:i2]}-]")
            elif tag == "insert":
                if use_colors:
                    new_parts.append(f"{c.BG_GREEN}{new_line[j1:j2]}{c.RESET}")
                else:
                    new_parts.append(f"[+{new_line[j1:j2]}+]")

        return "".join(old_parts), "".join(new_parts)
