#!/usr/bin/env python3
"""
Mutation Testing with Test Suites (pytest, unittest, FastAPI, etc.)
===================================================================

Adapter that plugs the MutationEngine into real test suites instead
of stdin/stdout comparison.

How it works:
  1. MutationEngine generates mutants (unchanged)
  2. Each mutant is written to a temp file replacing the target module
  3. Your test command (pytest, unittest, etc.) runs against the mutant
  4. Tests FAIL → mutant KILLED ✓  |  Tests PASS → mutant SURVIVED ✗

Usage:
  # Basic — pytest
  python mutate_with_tests.py mymodule.py --test-cmd "pytest tests/ -x -q"

  # FastAPI
  python mutate_with_tests.py app/main.py --test-cmd "pytest tests/test_api.py -x -q"

  # unittest
  python mutate_with_tests.py mymodule.py --test-cmd "python -m unittest tests.test_mymodule"

  # Any shell command (exit 0 = tests pass, non-zero = tests fail)
  python mutate_with_tests.py solver.py --test-cmd "./run_tests.sh"

  # With mutation filters
  python mutate_with_tests.py mymodule.py --test-cmd "pytest tests/ -x -q" --behavior-only
  python mutate_with_tests.py mymodule.py --test-cmd "pytest tests/ -x -q" -m 24 25 28

  # Dry run — just see what mutations would be generated
  python mutate_with_tests.py mymodule.py --dry-run --behavior-only
"""

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from mutation_engine import MutationEngine, MutationCombiner
from mutation_runner import MutantResult, MutationReport
from common import Colors, COLORS

# Re-use the category lists from mutate_and_test.py
SEMANTIC_PRESERVING = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 20, 21, 22
]
BEHAVIOR_CHANGING = [
    13, 18, 19, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
    38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55
]


# ============================================================================
# TEST EXECUTOR — runs a shell command and checks exit code
# ============================================================================

def _run_test_command(
    test_cmd: str,
    target_file: Path,
    mutant_code: str,
    timeout: int,
    env_extra: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Write mutant code to target_file, run test_cmd, return result.

    Returns dict with: status, stdout, stderr, exit_code, runtime_ms
    """
    # Back up original
    original_bytes = target_file.read_bytes()
    start = time.time()

    try:
        # Overwrite target with mutant
        target_file.write_text(mutant_code, encoding="utf-8")

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        if env_extra:
            env.update(env_extra)

        # Use explicit cwd if given, otherwise current working directory
        work_dir = cwd or os.getcwd()

        proc = subprocess.run(
            test_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=work_dir,
        )

        runtime_ms = int((time.time() - start) * 1000)

        if proc.returncode == 0:
            # Tests passed → mutant survived
            return {
                "status": "survived",
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
                "exit_code": 0,
                "runtime_ms": runtime_ms,
            }
        else:
            # Tests failed → mutant killed
            return {
                "status": "killed",
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
                "exit_code": proc.returncode,
                "runtime_ms": runtime_ms,
            }

    except subprocess.TimeoutExpired:
        runtime_ms = int((time.time() - start) * 1000)
        return {
            "status": "timeout",
            "stdout": "",
            "stderr": "Test command timed out",
            "exit_code": -1,
            "runtime_ms": runtime_ms,
        }
    except Exception as e:
        runtime_ms = int((time.time() - start) * 1000)
        return {
            "status": "runtime_error",
            "stdout": "",
            "stderr": str(e),
            "exit_code": -2,
            "runtime_ms": runtime_ms,
        }
    finally:
        # ALWAYS restore original — even if something crashed
        target_file.write_bytes(original_bytes)


# Module-level worker for ProcessPoolExecutor (must be picklable)
def _worker(args: Tuple) -> MutantResult:
    (mutant_id, mutant_code, target_file_str, test_cmd,
     timeout, pattern, location, diff_str, description, cwd) = args

    result = _run_test_command(
        test_cmd=test_cmd,
        target_file=Path(target_file_str),
        mutant_code=mutant_code,
        timeout=timeout,
        cwd=cwd,
    )

    return MutantResult(
        id=mutant_id,
        status=result["status"],
        pattern=pattern,
        location=location,
        original_output=None,
        mutant_output=result["stdout"][:500] if result["stdout"] else None,
        stderr=result["stderr"][:500] if result["stderr"] else None,
        runtime_ms=result["runtime_ms"],
        diff=diff_str,
        error_message=result["stderr"][:200] if result["status"] == "runtime_error" else None,
        description=description,
    )


# ============================================================================
# TEST-SUITE MUTATION RUNNER
# ============================================================================

class TestSuiteRunner:
    """
    Mutation runner that uses a test suite (pytest, unittest, etc.)
    instead of stdin/stdout comparison.

    Usage:
        engine = MutationEngine()
        results = engine.mutate(source_code, mutations=[24, 25, 28])

        runner = TestSuiteRunner(
            target_file="mymodule.py",
            test_cmd="pytest tests/ -x -q",
        )
        runner.load_mutants(results, engine)
        report = runner.run()
        runner.print_report()
        runner.save_results("results.json")
    """

    def __init__(
        self,
        target_file: str,
        test_cmd: str,
        timeout: int = 30,
        max_workers: int = 1,       # default 1 — parallel can conflict
        use_colors: bool = True,
        test_dir: Optional[str] = None,   # working directory for tests
    ):
        self.target_file = Path(target_file).resolve()
        self.test_cmd = test_cmd
        self.timeout = timeout
        self.max_workers = max_workers
        self.colors = Colors(enabled=use_colors)

        # Where to run the test command from.
        # Defaults to cwd (NOT the target file dir, which may be deep in site-packages).
        self.test_dir = test_dir or os.getcwd()

        self.mutants: List[Dict[str, Any]] = []
        self.report: Optional[MutationReport] = None
        self._engine: Optional[MutationEngine] = None
        self._engine_results: Dict[str, Any] = {}

        if not self.target_file.exists():
            raise FileNotFoundError(f"Target file not found: {self.target_file}")

    # ------------------------------------------------------------------ load
    def load_mutants(self, mutation_results: List[Any], engine: Optional[MutationEngine] = None):
        """
        Load mutants from MutationEngine output.

        Handles both:
          - MutationResult (first-order): has mutation_id, pattern_name, location, diff
          - CombinedMutationResult (higher-order): has mutation_names, applied_mutations
        """
        if engine:
            self._engine = engine

        for i, mr in enumerate(mutation_results):
            # Detect CombinedMutationResult (higher-order)
            is_combined = (
                hasattr(mr, "mutation_names")
                and isinstance(getattr(mr, "mutation_names", None), list)
            )

            if is_combined:
                mutant_id = f"combined_{i+1:04d}"
                pattern = "+".join(mr.mutation_names)

                # Compute unified diff from original vs mutated
                orig_lines = mr.original_code.splitlines(keepends=False)
                mut_lines = mr.mutated_code.splitlines(keepends=False)
                diff_str = "\n".join(difflib.unified_diff(
                    orig_lines, mut_lines,
                    fromfile="original", tofile="mutant", lineterm=""
                ))

                # Extract changed line numbers from diff hunk headers
                import re
                changed_lines = []
                for hunk in re.finditer(r'^@@ -(\d+)', diff_str, re.MULTILINE):
                    changed_lines.append(int(hunk.group(1)))

                # Use first changed line as the primary location
                location = (changed_lines[0], 0) if changed_lines else None

                # Build a description showing each mutation with its line context
                desc_parts = []
                for name in mr.mutation_names:
                    friendly = self._engine._PATTERN_DESCRIPTIONS.get(
                        name, name.replace("_", " ").title()
                    ) if self._engine else name.replace("_", " ").title()
                    desc_parts.append(friendly)

                # Include changed line numbers in the description
                if changed_lines:
                    lines_str = ", ".join(f"L{ln}" for ln in changed_lines[:5])
                    if len(changed_lines) > 5:
                        lines_str += f" (+{len(changed_lines)-5} more)"
                    description = (
                        f"Higher-order (k={len(mr.applied_mutations)}): "
                        f"{' + '.join(desc_parts)} [{lines_str}]"
                    )
                else:
                    description = (
                        f"Higher-order (k={len(mr.applied_mutations)}): "
                        f"{' + '.join(desc_parts)}"
                    )
            else:
                # First-order mutation
                location = None
                if hasattr(mr, "location") and mr.location:
                    location = (mr.location.line, mr.location.column)

                diff_str = None
                if hasattr(mr, "diff") and mr.diff:
                    diff_str = mr.diff.unified_diff

                mutant_id = getattr(mr, "mutation_id", None) or f"mutant_{i+1:04d}"
                pattern = getattr(mr, "pattern_name", "unknown")
                description = getattr(mr, "description", None)

            self.mutants.append({
                "id": mutant_id,
                "source": mr.mutated_code,
                "pattern": pattern,
                "location": location,
                "is_valid": mr.is_valid,
                "diff": diff_str,
                "description": description,
            })

            if hasattr(mr, "pattern_name"):
                self._engine_results[mutant_id] = mr

    # -------------------------------------------------------- sanity check
    def verify_tests_pass(self) -> bool:
        """Run the test suite against the unmodified target. Must pass."""
        c = self.colors
        print(f"\n{c.CYAN}[0/3] Sanity check — running tests on original code...{c.RESET}")

        try:
            proc = subprocess.run(
                self.test_cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.test_dir,
            )
        except subprocess.TimeoutExpired:
            print(f"  {c.RED}✗ Tests TIMED OUT after {self.timeout}s on original code — cannot proceed{c.RESET}")
            print(f"  Command: {self.test_cmd}")
            print(f"  Working dir: {self.test_dir}")
            print(f"\n  {c.YELLOW}Hints:{c.RESET}")
            print(f"    • Increase timeout with -t (e.g. -t 60)")
            print(f"    • Make sure the test command runs correctly on its own:")
            print(f"      {self.test_cmd}")
            print(f"    • On Windows, use: python -m pytest <test_file> -x -q")
            return False

        if proc.returncode == 0:
            print(f"  {c.GREEN}✓ Tests pass on original code{c.RESET}")
            return True
        else:
            print(f"  {c.RED}✗ Tests FAIL on original code — cannot proceed{c.RESET}")
            print(f"  Command: {self.test_cmd}")
            print(f"  Exit code: {proc.returncode}")
            if proc.stdout.strip():
                for line in proc.stdout.strip().splitlines()[-10:]:
                    print(f"    {line}")
            if proc.stderr.strip():
                for line in proc.stderr.strip().splitlines()[-5:]:
                    print(f"    {c.RED}{line}{c.RESET}")
            return False

    # ------------------------------------------------------------------- run
    def run(self, parallel: bool = False) -> MutationReport:
        """
        Run mutation testing using the test suite.

        Args:
            parallel: Use parallel workers (careful — tests may share state).
                      Default False because most test suites assume a single
                      target file. Set True only if you know it's safe.
        """
        c = self.colors
        start_time = time.time()

        # Step 0: Sanity check
        if not self.verify_tests_pass():
            raise RuntimeError("Tests must pass on original code before mutation testing")

        # Step 1: Filter valid mutants
        print(f"\n{c.CYAN}[1/3] Preparing mutants...{c.RESET}")
        valid_mutants = [m for m in self.mutants if m["is_valid"]]
        invalid_count = len(self.mutants) - len(valid_mutants)
        print(f"  Total: {len(self.mutants)}  Valid: {len(valid_mutants)}  Invalid: {invalid_count}")

        # Step 2: Execute
        print(f"\n{c.CYAN}[2/3] Testing {len(valid_mutants)} mutants against: {self.test_cmd}{c.RESET}")
        print(f"  Timeout: {self.timeout}s per mutant")
        if parallel and self.max_workers > 1:
            print(f"  Workers: {self.max_workers} (parallel)")
        else:
            print(f"  Mode: sequential")
        print()

        if parallel and self.max_workers > 1:
            test_results = self._run_parallel(valid_mutants)
        else:
            test_results = self._run_sequential(valid_mutants)

        # Add invalid mutants
        results: List[MutantResult] = []
        for m in self.mutants:
            if not m["is_valid"]:
                results.append(MutantResult(
                    id=m["id"],
                    status="invalid",
                    pattern=m["pattern"],
                    location=m["location"],
                    description=m.get("description"),
                ))
        results.extend(test_results)

        # Step 3: Build report
        elapsed = time.time() - start_time
        killed = len([r for r in results if r.status == "killed"])
        survived = len([r for r in results if r.status == "survived"])
        runtime_errors = len([r for r in results if r.status == "runtime_error"])
        timeouts = len([r for r in results if r.status == "timeout"])
        invalid = len([r for r in results if r.status == "invalid"])

        denom = killed + survived + runtime_errors + timeouts
        score = killed / denom if denom > 0 else 0.0

        self.report = MutationReport(
            total_mutants=len(self.mutants),
            killed=killed,
            survived=survived,
            runtime_errors=runtime_errors,
            timeouts=timeouts,
            invalid=invalid,
            mutation_score=score,
            time_taken_seconds=elapsed,
            results=results,
        )

        return self.report

    # ---------------------------------------------------------- sequential
    def _run_sequential(self, mutants: List[Dict]) -> List[MutantResult]:
        c = self.colors
        results = []

        for i, m in enumerate(mutants, 1):
            test_result = _run_test_command(
                test_cmd=self.test_cmd,
                target_file=self.target_file,
                mutant_code=m["source"],
                timeout=self.timeout,
                cwd=self.test_dir,
            )

            mr = MutantResult(
                id=m["id"],
                status=test_result["status"],
                pattern=m["pattern"],
                location=m["location"],
                mutant_output=test_result["stdout"][:300] if test_result["stdout"] else None,
                stderr=test_result["stderr"][:300] if test_result["stderr"] else None,
                runtime_ms=test_result["runtime_ms"],
                diff=m.get("diff"),
                description=m.get("description"),
                error_message=(
                    test_result["stderr"][:200]
                    if test_result["status"] == "runtime_error" else None
                ),
            )
            results.append(mr)

            status_color = {
                "killed": c.GREEN,
                "survived": c.RED,
                "runtime_error": c.YELLOW,
                "timeout": c.MAGENTA,
            }.get(mr.status, c.GRAY)

            desc_short = (m.get("description") or m["pattern"])[:60]
            print(
                f"  [{i}/{len(mutants)}] {m['id']}: "
                f"{status_color}{mr.status}{c.RESET}  "
                f"{c.DIM}{desc_short}{c.RESET}  "
                f"({mr.runtime_ms}ms)"
            )

        return results

    # ------------------------------------------------------------ parallel
    def _run_parallel(self, mutants: List[Dict]) -> List[MutantResult]:
        """
        Parallel execution — use with caution.
        Only safe if the test command doesn't share mutable state
        (e.g. each worker copies the target to a unique temp dir).
        """
        c = self.colors
        results = []

        # For true parallel safety, we'd need per-worker copies.
        # This simple version just warns and limits concurrency.
        print(f"  {c.YELLOW}⚠ Parallel mode writes to the same file — "
              f"results may be unreliable. Use --no-parallel for safety.{c.RESET}\n")

        tasks = [
            (
                m["id"], m["source"], str(self.target_file), self.test_cmd,
                self.timeout, m["pattern"], m["location"], m.get("diff"),
                m.get("description"), self.test_dir,
            )
            for m in mutants
        ]

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_worker, t): t[0] for t in tasks}
            completed = 0

            for future in as_completed(futures):
                mid = futures[future]
                try:
                    result = future.result(timeout=self.timeout + 10)
                    results.append(result)
                    completed += 1

                    sc = {
                        "killed": c.GREEN, "survived": c.RED,
                        "runtime_error": c.YELLOW, "timeout": c.MAGENTA,
                    }.get(result.status, c.GRAY)
                    print(f"  [{completed}/{len(mutants)}] {mid}: {sc}{result.status}{c.RESET}")
                except Exception as e:
                    completed += 1
                    results.append(MutantResult(
                        id=mid, status="runtime_error",
                        error_message=str(e)[:200],
                    ))
                    print(f"  [{completed}/{len(mutants)}] {mid}: {c.YELLOW}error{c.RESET}")

        return results

    # --------------------------------------------------------- print report
    def print_report(self, show_diffs: bool = True, show_survived_only: bool = False):
        """Print formatted mutation testing report."""
        if not self.report:
            print("No results yet. Call run() first.")
            return

        r = self.report
        c = self.colors

        print(f"\n{c.BOLD}{'='*60}{c.RESET}")
        print(f"{c.BOLD}MUTATION TESTING REPORT  (test-suite mode){c.RESET}")
        print(f"{'='*60}")
        print(f"  Target:    {self.target_file}")
        print(f"  Test cmd:  {self.test_cmd}")
        print(f"{'='*60}\n")

        print(f"  {c.GREEN}Killed:         {r.killed}{c.RESET}")
        print(f"  {c.RED}Survived:       {r.survived}{c.RESET}")
        print(f"  {c.YELLOW}Runtime errors: {r.runtime_errors}{c.RESET}")
        print(f"  {c.MAGENTA}Timeouts:       {r.timeouts}{c.RESET}")
        print(f"  {c.DIM}Invalid:        {r.invalid}{c.RESET}")
        print()

        sc = c.GREEN if r.mutation_score >= 0.8 else c.YELLOW if r.mutation_score >= 0.6 else c.RED
        denom = r.killed + r.survived + r.runtime_errors + r.timeouts
        print(f"  {c.BOLD}Score: {sc}{r.killed}/{denom} = {r.mutation_score*100:.1f}%{c.RESET}")
        print(f"  Time:  {r.time_taken_seconds:.2f}s")
        print(f"{'='*60}\n")

        if not show_diffs:
            return

        # Detail section
        for res in r.results:
            if show_survived_only and res.status != "survived":
                continue
            if res.status in ("invalid",):
                continue

            self._print_detail(res)

    def _print_detail(self, res: MutantResult):
        """Print one mutant's detail block."""
        c = self.colors
        sc = {
            "killed": c.GREEN, "survived": c.RED,
            "runtime_error": c.YELLOW, "timeout": c.MAGENTA,
        }.get(res.status, c.GRAY)

        # Use engine's pretty-printer if available
        if self._engine and res.id in self._engine_results:
            engine_result = self._engine_results[res.id]
            print(f"\n{c.BOLD}[{sc}{res.status.upper()}{c.RESET}{c.BOLD}]{c.RESET}")
            print(self._engine.show_mutation(engine_result))
            if res.status == "survived":
                print(f"  {c.RED}⚠ All tests still pass with this mutation!{c.RESET}")
            return

        # Fallback — used for combined/higher-order mutations
        print(f"\n{c.BOLD}┌─ [{sc}{res.status.upper()}{c.RESET}{c.BOLD}] {res.id}{c.RESET}")
        if res.pattern:
            print(f"│  Pattern: {res.pattern}")
        if res.location:
            print(f"│  Location: line {res.location[0]}, col {res.location[1]}")
        if res.description:
            print(f"│  {c.CYAN}✏ {res.description}{c.RESET}")
        print(f"│  Runtime: {res.runtime_ms}ms")

        # Show the diff if available
        if res.diff:
            print(f"│")
            for line in res.diff.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    print(f"│  {c.GREEN}{line}{c.RESET}")
                elif line.startswith("-") and not line.startswith("---"):
                    print(f"│  {c.RED}{line}{c.RESET}")
                elif line.startswith("@@"):
                    print(f"│  {c.CYAN}{line}{c.RESET}")
                else:
                    print(f"│  {c.DIM}{line}{c.RESET}")
            print(f"│")

        if res.status == "survived":
            print(f"│  {c.RED}⚠ All tests still pass with this mutation!{c.RESET}")
        if res.error_message:
            print(f"│  Error: {res.error_message[:120]}")
        print(f"└─")

    # --------------------------------------------------------- save results
    def save_results(self, filepath: str = "mutation_results.json"):
        """Save results to JSON with full mutation detail."""
        if not self.report:
            print("No results yet.")
            return

        data = {
            "mode": "test_suite",
            "target_file": str(self.target_file),
            "test_command": self.test_cmd,
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_mutants": self.report.total_mutants,
                "killed": self.report.killed,
                "survived": self.report.survived,
                "runtime_errors": self.report.runtime_errors,
                "timeouts": self.report.timeouts,
                "invalid": self.report.invalid,
                "mutation_score": round(self.report.mutation_score * 100, 2),
                "time_taken_seconds": round(self.report.time_taken_seconds, 2),
            },
            "mutants": [
                {
                    "id": r.id,
                    "pattern": r.pattern,
                    "description": r.description,
                    "location": (
                        {"line": r.location[0], "column": r.location[1]}
                        if r.location else None
                    ),
                    "status": r.status,
                    "runtime_ms": r.runtime_ms,
                    "diff": r.diff,
                    "test_output": r.mutant_output[:300] if r.mutant_output else None,
                    "error_message": r.error_message,
                }
                for r in self.report.results
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Results saved to {filepath}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Mutation testing with test suites (pytest, unittest, etc.)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # pytest
  python mutate_with_tests.py mymodule.py --test-cmd "pytest tests/ -x -q"

  # FastAPI
  python mutate_with_tests.py app/main.py --test-cmd "pytest tests/test_api.py -x -q"

  # unittest
  python mutate_with_tests.py mymodule.py --test-cmd "python -m unittest test_module"

  # behavior-changing mutations only (recommended)
  python mutate_with_tests.py mymodule.py --test-cmd "pytest -x -q" --behavior-only

  # specific mutations
  python mutate_with_tests.py mymodule.py --test-cmd "pytest -x -q" -m 24 25 28

  # dry run (just show what mutations would be applied)
  python mutate_with_tests.py mymodule.py --dry-run --behavior-only

  # only show survived (weak spots in your tests)
  python mutate_with_tests.py mymodule.py --test-cmd "pytest -x -q" --show-survived

  # higher-order mutations (k=2 combinations)
  python mutate_with_tests.py mymodule.py --test-cmd "pytest -x -q" -k 2 --behavior-only

  # incremental: generate k=1, k=2, k=3 combinations
  python mutate_with_tests.py mymodule.py --test-cmd "pytest -x -q" --max-k 3 --behavior-only

  # dry-run with higher-order
  python mutate_with_tests.py mymodule.py --dry-run --max-k 3 --behavior-only
        """,
    )

    parser.add_argument("target", help="Python file to mutate")
    parser.add_argument("--test-cmd", required=False,
                        help="Test command (e.g. 'pytest tests/ -x -q')")

    # Mutation selection
    mg = parser.add_argument_group("Mutation Selection")
    mg.add_argument("-m", "--mutations", type=int, nargs="+",
                    help="Specific mutation indices to apply")
    mg.add_argument("--behavior-only", action="store_true",
                    help="Only behavior-changing mutations (recommended)")
    mg.add_argument("--semantic-only", action="store_true",
                    help="Only semantics-preserving mutations")
    mg.add_argument("--lines", "-l", type=int, nargs=2, metavar=("START", "END"),
                    help="Only mutate lines in this range")
    mg.add_argument("--coverage", type=float,
                    help="Mutate only the first N%% of code lines")
    mg.add_argument("-k", "--order", type=int, default=1,
                    help="Mutation order / combination size (default: 1)")
    mg.add_argument("--max-k", type=int, default=None,
                    help="Generate k=1 through k=max-k (incremental)")
    mg.add_argument("--max-per-k", type=int, default=100,
                    help="Max combinations per k level (default: 100)")
    mg.add_argument("--valid-only", action="store_true", default=True,
                    help="Skip invalid mutants (default: True)")

    # Execution
    eg = parser.add_argument_group("Execution")
    eg.add_argument("-t", "--timeout", type=int, default=30,
                    help="Timeout per mutant in seconds (default: 30)")
    eg.add_argument("-w", "--workers", type=int, default=1,
                    help="Parallel workers (default: 1 — sequential is safest)")
    eg.add_argument("--parallel", action="store_true",
                    help="Enable parallel execution (use with care)")
    eg.add_argument("--test-dir", default=None,
                    help="Directory to run test command from (default: current dir)")

    # Output
    og = parser.add_argument_group("Output")
    og.add_argument("-o", "--output", help="Save JSON results to this file")
    og.add_argument("--summary", action="store_true", help="Summary only, no per-mutant detail")
    og.add_argument("--show-survived", action="store_true",
                    help="Only show survived mutants (weak spots)")
    og.add_argument("--no-color", action="store_true", help="Disable colors")
    og.add_argument("-q", "--quiet", action="store_true", help="Minimal output")

    # Info
    ig = parser.add_argument_group("Info")
    ig.add_argument("--dry-run", action="store_true",
                    help="Generate and display mutants without running tests")
    ig.add_argument("--list", action="store_true",
                    help="List all available mutation patterns")

    args = parser.parse_args()

    if args.no_color:
        COLORS.disable()
    c = COLORS

    # --list
    if args.list:
        engine = MutationEngine(use_colors=not args.no_color)
        print(f"\n{c.BOLD}Available Mutation Patterns:{c.RESET}\n")
        for i in range(len(engine.templates)):
            name = engine.get_mutation_name(i)
            marker = f"{c.GREEN}●" if i in BEHAVIOR_CHANGING else f"{c.YELLOW}○"
            print(f"  {marker} {i:2}: {name}{c.RESET}")
        print(f"\n{c.GREEN}● = behavior-changing{c.RESET}  "
              f"{c.YELLOW}○ = semantics-preserving{c.RESET}")
        return 0

    # Load target
    target = Path(args.target)
    if not target.exists():
        print(f"{c.RED}Error: File not found: {target}{c.RESET}")
        return 1

    source_code = target.read_text()

    # Select mutations
    if args.behavior_only:
        mutations = BEHAVIOR_CHANGING
        category_label = "behavior-changing"
    elif args.semantic_only:
        mutations = SEMANTIC_PRESERVING
        category_label = "semantics-preserving"
    elif args.mutations:
        mutations = args.mutations
        category_label = f"custom ({len(mutations)} selected)"
    else:
        mutations = None
        category_label = "all applicable"

    # Generate mutants
    engine = MutationEngine(use_colors=not args.no_color)
    line_range = tuple(args.lines) if args.lines else None
    is_higher_order = args.order > 1 or args.max_k is not None

    print(f"\n{'═'*60}")
    print(f"{c.BOLD}MUTATION TESTING  (test-suite mode){c.RESET}")
    print(f"{'═'*60}")
    print(f"  Target:     {target.resolve()}")
    print(f"  Source:     {len(source_code.splitlines())} lines")
    print(f"  Mutations:  {category_label}")
    if is_higher_order:
        if args.max_k:
            print(f"  Order:      k=1..{args.max_k} (incremental, max {args.max_per_k}/k)")
        else:
            print(f"  Order:      k={args.order} (max {args.max_per_k} combinations)")
    if args.test_cmd:
        print(f"  Test cmd:   {args.test_cmd}")
    print(f"{'═'*60}")

    if is_higher_order:
        # Higher-order mutation mode using MutationCombiner
        combiner = MutationCombiner(engine)
        applicable = engine.get_applicable(source_code)

        if mutations:
            mutations_to_use = [m for m in mutations if m in applicable]
        else:
            mutations_to_use = applicable

        if args.max_k:
            all_results = combiner.generate_incremental_combinations(
                source_code, mutations_to_use,
                max_k=args.max_k, max_per_k=args.max_per_k,
            )
            mutation_results = []
            for k in range(1, args.max_k + 1):
                k_results = all_results.get(k, [])
                mutation_results.extend(k_results)
        else:
            mutation_results = combiner.generate_combinations(
                source_code, mutations_to_use,
                k=args.order, max_combinations=args.max_per_k,
            )
    else:
        # Standard first-order mutations
        mutation_results = engine.mutate(
            source_code,
            mutations=mutations,
            line_range=line_range,
            coverage_percent=args.coverage,
        )

    valid = [r for r in mutation_results if r.is_valid]
    print(f"\n  Generated {len(mutation_results)} mutations ({len(valid)} valid)\n")

    # --dry-run
    if args.dry_run:
        print(f"{c.BOLD}DRY RUN — Showing mutations (no tests executed){c.RESET}\n")
        for r in mutation_results:
            if r.is_valid:
                # CombinedMutationResult has mutation_names list
                is_combined = (
                    hasattr(r, "mutation_names")
                    and isinstance(getattr(r, "mutation_names", None), list)
                )
                if is_combined:
                    k = len(r.applied_mutations)
                    names = " + ".join(r.mutation_names)
                    print(f"  {c.CYAN}[k={k}] {names}{c.RESET}")
                    # Show a compact diff
                    orig_lines = r.original_code.splitlines()
                    mut_lines = r.mutated_code.splitlines()
                    diff_count = sum(1 for a, b in zip(orig_lines, mut_lines) if a != b)
                    diff_count += abs(len(orig_lines) - len(mut_lines))
                    print(f"    {diff_count} lines changed")
                    print()
                else:
                    print(engine.show_mutation(r))
                    print()

        print(f"{c.BOLD}{'═'*60}{c.RESET}")
        print(f"  Valid mutations: {len(valid)}")
        print(f"  To run tests:  add --test-cmd \"pytest tests/ -x -q\"")
        print(f"{'═'*60}\n")
        return 0

    # Require --test-cmd for actual testing
    if not args.test_cmd:
        parser.error("--test-cmd is required (or use --dry-run to preview mutations)")

    # Run
    runner = TestSuiteRunner(
        target_file=str(target),
        test_cmd=args.test_cmd,
        timeout=args.timeout,
        max_workers=args.workers,
        use_colors=not args.no_color,
        test_dir=args.test_dir,
    )
    runner.load_mutants(mutation_results, engine)

    try:
        report = runner.run(parallel=args.parallel)
    except RuntimeError as e:
        print(f"\n{c.RED}Error: {e}{c.RESET}")
        return 1

    # Report
    if not args.quiet:
        runner.print_report(
            show_diffs=not args.summary,
            show_survived_only=args.show_survived,
        )

    # Save
    if args.output:
        runner.save_results(args.output)
    else:
        results_dir = SCRIPT_DIR / "results"
        results_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = results_dir / f"{target.stem}_testsuite_{ts}.json"
        runner.save_results(str(out_path))

    if report.mutation_score < 0.6:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
