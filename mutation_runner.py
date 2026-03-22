"""
Mutation Testing Runner - Integrated with MutationEngine
=========================================================
A clean mutation runner that works directly with MutationEngine output.

TIER 1 (Essential):
  ✓ Execute original + mutants with input file
  ✓ Compare outputs (killed/survived)
  ✓ Categorize: killed, survived, runtime_error, timeout, invalid
  ✓ Detailed report with mutation score
  ✓ Diff display (uses engine.show_mutation())
  ✓ Timeout protection

TIER 2 (Recommended):
  ✓ JSON results logging
  ✓ --only-survived mode
  ✓ Colorized CLI output
  ✓ Per-mutant execution stats

TIER 3 (Optional):
  ✓ Parallel execution
  ✓ Sandboxed subprocess execution

Usage:
    from mutation_engine import MutationEngine
    from mutation_runner import MutationRunner
    
    # Generate mutants
    engine = MutationEngine()
    mutants = engine.mutate(source_code)
    
    # Run mutation testing
    runner = MutationRunner(original_source=source_code)
    runner.set_input("5\\n3")
    runner.add_mutants_from_engine(mutants)
    results = runner.run()
    runner.print_report()
"""

import subprocess
import json
import time
import os
import sys
import hashlib
import argparse
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict, field
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import difflib

from common import Colors, COLORS, DiffGenerator as _CommonDiffGenerator
#from runtime_coverage import CoverageCollector, CoverageReport, MutantCoverageInfo


# Colors imported from common.py



# ============================================================================
# INPUT CATEGORIES FOR AUTO-DISCOVERY
# ============================================================================

INPUT_CATEGORIES = {
    # Single value categories
    "zero": ["0"],
    "one": ["1"],  
    "positive_small": ["5"],
    "positive_medium": ["42"],
    "positive_large": ["1000"],
    "negative_small": ["-1"],
    "negative_medium": ["-5"],
    "negative_large": ["-1000"],
    "float_positive": ["3.14"],
    "float_negative": ["-2.5"],
    "string_word": ["hello"],
    "string_empty": [""],
    "string_space": [" "],
    
    # Multiple value categories (count + values)
    "multi_3_positive": ["3", "10", "20", "30"],
    "multi_3_mixed": ["3", "10", "-5", "0"],
    "multi_3_negative": ["3", "-10", "-20", "-30"],
    "multi_5_positive": ["5", "1", "2", "3", "4", "5"],
    "multi_5_mixed": ["5", "100", "-50", "0", "25", "-25"],
    "multi_1_element": ["1", "42"],
    "multi_0_elements": ["0"],
    
    # Edge cases for lists/arrays
    "boundary_empty_list": ["0"],
    "boundary_single": ["1", "99"],
    "boundary_duplicates": ["4", "5", "5", "5", "5"],
    "boundary_sorted": ["5", "1", "2", "3", "4", "5"],
    "boundary_reverse": ["5", "5", "4", "3", "2", "1"],
    
    # Mathematical edge cases
    "math_zero_division": ["2", "10", "0"],
    "math_large_numbers": ["3", "999999", "888888", "777777"],
    "math_small_floats": ["3", "0.001", "0.002", "0.003"],
}


# ============================================================================
# INPUT DISCOVERY ENGINE  
# ============================================================================

@dataclass
class InputCategoryResult:
    """Result of testing an input category on the original program"""
    category_name: str
    inputs: List[str]
    is_valid: bool
    output: Optional[str] = None
    error: Optional[str] = None
    runtime_ms: int = 0


class InputDiscovery:
    """
    Automatic Input Type Discovery Engine
    
    Tests various input categories against the original program to discover
    which types of inputs the program accepts. Only valid categories are
    then used for mutation testing.
    
    Usage:
        discovery = InputDiscovery(original_source, timeout=3)
        valid_categories = discovery.discover()
        # valid_categories = {"positive_small": {"inputs": ["5"], "output": "25"}, ...}
    """
    
    def __init__(self, original_source: str, timeout: int = 3, custom_categories: Dict = None):
        """
        Initialize input discovery.
        
        Args:
            original_source: Source code of the original program
            timeout: Timeout per category test
            custom_categories: Optional custom input categories to use instead of defaults
        """
        self.original_source = original_source
        self.timeout = timeout
        self.categories = custom_categories or INPUT_CATEGORIES
        self.results: List[InputCategoryResult] = []
        self.valid_categories: Dict[str, Dict] = {}
    
    def discover(self, verbose: bool = True) -> Dict[str, Dict]:
        """
        Discover which input categories work with the original program.
        
        Args:
            verbose: Print progress during discovery
            
        Returns:
            Dictionary of valid categories with their inputs and expected outputs
            Format: {category_name: {"inputs": [...], "output": "expected output"}}
        """
        if verbose:
            print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
            print(f"{COLORS.BOLD}PHASE 1: INPUT DISCOVERY{COLORS.RESET}")
            print(f"{'='*60}")
            print(f"Testing {len(self.categories)} input categories...\n")
        
        self.results = []
        self.valid_categories = {}
        
        for category_name, inputs in self.categories.items():
            stdin_data = "\n".join(inputs)
            
            result = SafeExecutor.execute(
                self.original_source,
                stdin_input=stdin_data,
                timeout=self.timeout
            )
            
            if result["status"] == "success":
                # Category works!
                self.valid_categories[category_name] = {
                    "inputs": inputs,
                    "output": result["stdout"]
                }
                
                self.results.append(InputCategoryResult(
                    category_name=category_name,
                    inputs=inputs,
                    is_valid=True,
                    output=result["stdout"],
                    runtime_ms=result["runtime_ms"]
                ))
                
                if verbose:
                    output_preview = result["stdout"][:30] + "..." if len(result["stdout"]) > 30 else result["stdout"]
                    output_preview = output_preview.replace("\n", "\\n")
                    print(f"  {COLORS.GREEN}✓{COLORS.RESET} {category_name:<25} → {output_preview}")
            else:
                # Category doesn't work
                self.results.append(InputCategoryResult(
                    category_name=category_name,
                    inputs=inputs,
                    is_valid=False,
                    error=result["stderr"][:100] if result["stderr"] else result["status"],
                    runtime_ms=result["runtime_ms"]
                ))
                
                if verbose:
                    error_type = "timeout" if result["status"] == "timeout" else "crash"
                    print(f"  {COLORS.RED}✗{COLORS.RESET} {category_name:<25} → {error_type}")
        
        if verbose:
            valid_count = len(self.valid_categories)
            total_count = len(self.categories)
            print(f"\n{COLORS.BOLD}Discovery complete:{COLORS.RESET} {valid_count}/{total_count} categories valid")
            
            if valid_count == 0:
                print(f"{COLORS.RED}WARNING: No valid input categories found!{COLORS.RESET}")
                print("The program may require specific input format.")
        
        return self.valid_categories
    
    def get_valid_inputs(self) -> List[Tuple[str, str, str]]:
        """
        Get list of (category_name, stdin_input, expected_output) for valid categories.
        
        Returns:
            List of tuples: (category_name, stdin_string, expected_output)
        """
        return [
            (name, "\n".join(data["inputs"]), data["output"])
            for name, data in self.valid_categories.items()
        ]
    
    def add_custom_category(self, name: str, inputs: List[str]):
        """Add a custom input category to test."""
        self.categories[name] = inputs
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of discovery results."""
        return {
            "total_categories": len(self.categories),
            "valid_categories": len(self.valid_categories),
            "invalid_categories": len(self.categories) - len(self.valid_categories),
            "valid_names": list(self.valid_categories.keys()),
            "results": [
                {
                    "category": r.category_name,
                    "valid": r.is_valid,
                    "runtime_ms": r.runtime_ms
                }
                for r in self.results
            ]
        }


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class MutantResult:
    """Result of executing a single mutant"""
    id: str
    status: str  # killed, survived, runtime_error, timeout, invalid
    pattern: Optional[str] = None
    location: Optional[Tuple[int, int]] = None  # (line, column)
    original_output: Optional[str] = None
    mutant_output: Optional[str] = None
    stderr: Optional[str] = None
    runtime_ms: int = 0
    diff: Optional[str] = None
    error_message: Optional[str] = None
    mutant_source: Optional[str] = None  # Store mutant code for re-display
    is_reachable: Optional[bool] = None   # Coverage: True if mutation line was executed
    description: Optional[str] = None     # Human-readable mutation description
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "id": self.id,
            "pattern": self.pattern,
            "description": self.description,
            "location": {"line": self.location[0], "column": self.location[1]} if self.location else None,
            "status": self.status,
            "error_message": self.error_message,
            "runtime_ms": self.runtime_ms,
            "diff": self.diff,
            "stdout_preview": (self.mutant_output[:100] + "...") if self.mutant_output and len(self.mutant_output) > 100 else self.mutant_output,
            "stderr_preview": (self.stderr[:100] + "...") if self.stderr and len(self.stderr) > 100 else self.stderr,
            "is_reachable": self.is_reachable,
            "timestamp": self.timestamp
        }


@dataclass
class MutationReport:
    """Final mutation testing report"""
    total_mutants: int
    killed: int
    survived: int
    runtime_errors: int
    timeouts: int
    invalid: int
    mutation_score: float
    time_taken_seconds: float
    results: List[MutantResult]

    # Coverage-aware fields (populated when run_with_coverage is used)
    # coverage: Optional[CoverageReport] = None
    reachable_mutants: int = 0
    unreachable_mutants: int = 0
    reachable_killed: int = 0
    reachable_survived: int = 0
    reachable_mutation_score: Optional[float] = None  # score over reachable only
    
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "summary": {
                "total_mutants": self.total_mutants,
                "killed": self.killed,
                "survived": self.survived,
                "runtime_errors": self.runtime_errors,
                "timeouts": self.timeouts,
                "invalid": self.invalid,
                "mutation_score": round(self.mutation_score, 4),
                "mutation_score_percent": f"{self.mutation_score * 100:.1f}%",
                "time_taken_seconds": round(self.time_taken_seconds, 2)
            },
            "results": [r.to_dict() for r in self.results]
        }
        # Add coverage section if available
        if self.coverage is not None:
            d["coverage"] = {
                "total_statements": self.coverage.total_statements,
                "covered_lines": sorted(self.coverage.covered_lines),
                "missing_lines": sorted(self.coverage.missing_lines),
                "line_coverage_percent": round(self.coverage.percent_covered, 2),
                "reachable_mutants": self.reachable_mutants,
                "unreachable_mutants": self.unreachable_mutants,
                "reachable_killed": self.reachable_killed,
                "reachable_survived": self.reachable_survived,
                "reachable_mutation_score": round(self.reachable_mutation_score, 4) if self.reachable_mutation_score is not None else None,
                "reachable_mutation_score_percent": f"{self.reachable_mutation_score * 100:.1f}%" if self.reachable_mutation_score is not None else None,
            }
            d["summary"]["reachable_mutation_score"] = d["coverage"]["reachable_mutation_score"]
            d["summary"]["reachable_mutation_score_percent"] = d["coverage"]["reachable_mutation_score_percent"]
        return d


# ============================================================================
# SUBPROCESS EXECUTOR (Sandboxed)
# ============================================================================

class SafeExecutor:
    """Execute code in isolated subprocess with timeout and resource limits"""
    
    DEFAULT_TIMEOUT = 3  # seconds
    
    @staticmethod
    def execute(code: str, stdin_input: str = "", timeout: int = DEFAULT_TIMEOUT) -> Dict[str, Any]:
        """
        Execute Python code safely in subprocess.
        
        Args:
            code: Python source code to execute
            stdin_input: Input to pass via stdin
            timeout: Max execution time in seconds
            
        Returns:
            Dict with: status, stdout, stderr, exit_code, runtime_ms
        """
        start_time = time.time()
        process = None
        
        try:
            # Create subprocess with isolated environment
            process = subprocess.Popen(
                [sys.executable, '-c', code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                start_new_session=(os.name != 'nt')  # Process group on Unix
            )
            
            try:
                stdout, stderr = process.communicate(input=stdin_input, timeout=timeout)
                exit_code = process.returncode
                
                if exit_code == 0:
                    status = "success"
                else:
                    status = "runtime_error"
                    
            except subprocess.TimeoutExpired:
                # Kill the process group
                SafeExecutor._kill_process(process)
                stdout, stderr = "", "Execution timed out"
                exit_code = -1
                status = "timeout"
                
        except Exception as e:
            if process:
                SafeExecutor._kill_process(process)
            stdout, stderr = "", str(e)
            exit_code = -2
            status = "error"
        
        runtime_ms = int((time.time() - start_time) * 1000)
        
        return {
            "status": status,
            "stdout": stdout.strip() if stdout else "",
            "stderr": stderr.strip() if stderr else "",
            "exit_code": exit_code,
            "runtime_ms": runtime_ms
        }
    
    @staticmethod
    def _kill_process(process):
        """Forcefully kill a process and all children"""
        try:
            process.kill()
            process.wait(timeout=1)
        except:
            pass


# ============================================================================
# DIFF GENERATOR (thin wrapper around common.DiffGenerator)
# ============================================================================

class DiffGenerator:
    """Generate readable diffs between original and mutant code."""

    @staticmethod
    def generate_diff(original: str, mutant: str, context_lines: int = 3) -> str:
        return _CommonDiffGenerator.compute_unified(original, mutant, context_lines, use_colors=False)

    @staticmethod
    def colorize_diff(diff: str) -> str:
        return _CommonDiffGenerator.format_diff(diff, use_colors=True)


# ============================================================================
# MUTANT EXECUTOR (Parallel-capable)
# ============================================================================

def _execute_mutant_task(args: Tuple) -> MutantResult:
    """
    Worker function for parallel execution.
    Must be module-level for multiprocessing.
    """
    (mutant_id, mutant_source, original_source, original_output, 
     stdin_input, pattern, location, timeout, diff_str, description) = args
    
    # Execute mutant
    result = SafeExecutor.execute(mutant_source, stdin_input=stdin_input, timeout=timeout)
    
    # Determine status
    if result["status"] == "timeout":
        status = "timeout"
        error_msg = "Execution timed out"
    elif result["status"] == "runtime_error":
        status = "runtime_error"
        error_msg = result["stderr"][:200] if result["stderr"] else None
    elif result["stdout"] != original_output:
        status = "killed"
        error_msg = None
    else:
        status = "survived"
        error_msg = None
    
    return MutantResult(
        id=mutant_id,
        status=status,
        pattern=pattern,
        location=location,
        original_output=original_output,
        mutant_output=result["stdout"],
        stderr=result["stderr"],
        runtime_ms=result["runtime_ms"],
        diff=diff_str,
        error_message=error_msg,
        mutant_source=mutant_source,
        description=description
    )


# ============================================================================
# MAIN MUTATION RUNNER
# ============================================================================

class MutationRunner:
    """
    Main mutation testing runner - integrates with MutationEngine.
    
    Usage:
        from mutation_engine import MutationEngine
        
        # Generate mutants
        engine = MutationEngine()
        mutation_results = engine.mutate(source_code)
        
        # Run mutation testing
        runner = MutationRunner(original_source=source_code)
        runner.set_input("5\\n3")
        runner.add_mutants_from_engine(mutation_results)  # Pass MutationResult objects
        results = runner.run()
        runner.print_report()
    """
    
    def __init__(
        self,
        original_source: Optional[str] = None,
        original_file: Optional[str] = None,
        input_file: Optional[str] = None,
        timeout: int = 3,
        max_workers: int = 4,
        use_colors: bool = True
    ):
        """
        Initialize the mutation runner.
        
        Args:
            original_source: Source code of original program (string)
            original_file: Path to original program file
            input_file: Path to input.txt file
            timeout: Per-mutant timeout in seconds
            max_workers: Number of parallel workers
            use_colors: Enable colored output
        """
        # Load original source
        if original_source:
            self.original_source = original_source
        elif original_file:
            self.original_source = Path(original_file).read_text()
        else:
            raise ValueError("Must provide either original_source or original_file")
        
        # Load input
        self.stdin_input = ""
        if input_file and Path(input_file).exists():
            self.stdin_input = Path(input_file).read_text()
        
        self.timeout = timeout
        self.max_workers = max_workers
        self.use_colors = use_colors
        
        if not use_colors:
            COLORS.disable()
        
        # Storage for mutants: list of dicts with normalized fields
        self.mutants: List[Dict[str, Any]] = []
        
        # Optional: store reference to engine for show_mutation()
        self._engine = None
        self._engine_results = {}  # mutation_id -> MutationResult from engine
        
        # Results
        self.original_output: Optional[str] = None
        self.report: Optional[MutationReport] = None
    
    def set_engine(self, engine):
        """
        Set reference to MutationEngine for using its show_mutation() method.
        
        Args:
            engine: MutationEngine instance
        """
        self._engine = engine
    
    def set_input(self, stdin_input: str):
        """Set the stdin input for program execution"""
        self.stdin_input = stdin_input
    
    def add_mutant(
        self,
        mutant_id: str,
        source: str,
        pattern: Optional[str] = None,
        location: Optional[Tuple[int, int]] = None,
        is_valid: bool = True,
        diff: Optional[str] = None
    ):
        """
        Add a mutant manually.
        
        Args:
            mutant_id: Unique identifier for this mutant
            source: Mutant source code
            pattern: Mutation pattern name (e.g., "arithmetic_op_replacement")
            location: (line, column) of mutation
            is_valid: If False, marks mutant as invalid (syntax error)
            diff: Pre-computed diff string
        """
        self.mutants.append({
            "id": mutant_id,
            "source": source,
            "pattern": pattern,
            "location": location,
            "is_valid": is_valid,
            "diff": diff or DiffGenerator.generate_diff(self.original_source, source)
        })
    
    def add_mutants_from_engine(self, mutation_results: List[Any], engine=None):
        """
        Add mutants directly from MutationEngine.mutate() output.
        
        Args:
            mutation_results: List of MutationResult or CombinedMutationResult objects
            engine: Optional MutationEngine reference for show_mutation()
        
        Handles both:
            - MutationResult (first-order): has mutation_id, pattern_name, location, diff
            - CombinedMutationResult (higher-order): has mutation_names, applied_mutations
        """
        if engine:
            self._engine = engine
        
        for i, mr in enumerate(mutation_results):
            # Check if it's a CombinedMutationResult (higher-order)
            is_combined = hasattr(mr, 'mutation_names') and isinstance(getattr(mr, 'mutation_names', None), list)
            
            if is_combined:
                # Higher-order mutation
                mutant_id = f"combined_{i+1:04d}"
                pattern = "+".join(mr.mutation_names)
                location = None  # Combined mutations don't have single location
                diff_str = None  # Would need to compute manually
                description = f"Combined mutation: {' + '.join(mr.mutation_names)}"
            else:
                # First-order mutation
                # Extract location tuple
                location = None
                if hasattr(mr, 'location') and mr.location:
                    location = (mr.location.line, mr.location.column)
                
                # Extract diff string
                diff_str = None
                if hasattr(mr, 'diff') and mr.diff:
                    diff_str = mr.diff.unified_diff
                elif hasattr(mr, 'show_diff'):
                    diff_str = mr.show_diff(use_colors=False)
                
                # Get mutation ID
                mutant_id = getattr(mr, 'mutation_id', None) or f"mutant_{len(self.mutants):04d}"
                pattern = mr.pattern_name
                description = getattr(mr, 'description', None)
            
            self.mutants.append({
                "id": mutant_id,
                "source": mr.mutated_code,
                "pattern": pattern,
                "location": location,
                "is_valid": mr.is_valid,
                "diff": diff_str,
                "description": description,
            })
            
            # Store engine result for show_mutation() (only works for first-order)
            if not is_combined:
                self._engine_results[mutant_id] = mr
    
    def run(self, only_survived: bool = False, parallel: bool = True) -> MutationReport:
        """
        Execute mutation testing.
        
        Args:
            only_survived: If True, only re-run previously survived mutants
            parallel: If True, use parallel execution
            
        Returns:
            MutationReport with all results
        """
        start_time = time.time()
        
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}MUTATION TESTING{COLORS.RESET}")
        print(f"{'='*60}")
        print(f"Total mutants: {len(self.mutants)}")
        print(f"Timeout: {self.timeout}s per mutant")
        print(f"Workers: {self.max_workers if parallel else 1}")
        print(f"{'='*60}\n")
        
        # Step 1: Run original program
        print(f"{COLORS.CYAN}[1/3] Running original program...{COLORS.RESET}")
        original_result = SafeExecutor.execute(
            self.original_source,
            stdin_input=self.stdin_input,
            timeout=self.timeout
        )
        
        if original_result["status"] != "success":
            print(f"{COLORS.RED}ERROR: Original program failed!{COLORS.RESET}")
            print(f"  Status: {original_result['status']}")
            print(f"  Stderr: {original_result['stderr']}")
            raise RuntimeError("Original program must execute successfully")
        
        self.original_output = original_result["stdout"]
        print(f"  Output: {self.original_output[:50]}{'...' if len(self.original_output) > 50 else ''}")
        print(f"  Runtime: {original_result['runtime_ms']}ms")
        
        # Step 2: Filter mutants
        print(f"\n{COLORS.CYAN}[2/3] Preparing mutants...{COLORS.RESET}")
        
        results: List[MutantResult] = []
        valid_mutants = []
        
        for m in self.mutants:
            if not m["is_valid"]:
                results.append(MutantResult(
                    id=m["id"],
                    status="invalid",
                    pattern=m["pattern"],
                    location=m["location"],
                    error_message="Syntax error or invalid mutation",
                    diff=m.get("diff"),
                    description=m.get("description")
                ))
            elif only_survived and hasattr(self, '_previous_results'):
                prev = next((r for r in self._previous_results if r.id == m["id"]), None)
                if prev and prev.status != "survived":
                    results.append(prev)  # Keep previous result
                else:
                    valid_mutants.append(m)
            else:
                valid_mutants.append(m)
        
        invalid_count = len([r for r in results if r.status == "invalid"])
        print(f"  Valid mutants: {len(valid_mutants)}")
        print(f"  Invalid mutants: {invalid_count}")
        
        # Step 3: Execute mutants
        print(f"\n{COLORS.CYAN}[3/3] Executing mutants...{COLORS.RESET}")
        
        if parallel and len(valid_mutants) > 1:
            results.extend(self._run_parallel(valid_mutants))
        else:
            results.extend(self._run_sequential(valid_mutants))
        
        # Step 4: Build report
        elapsed = time.time() - start_time
        
        killed = len([r for r in results if r.status == "killed"])
        survived = len([r for r in results if r.status == "survived"])
        runtime_errors = len([r for r in results if r.status == "runtime_error"])
        timeouts = len([r for r in results if r.status == "timeout"])
        invalid = len([r for r in results if r.status == "invalid"])
        
        # Mutation score = killed / (killed + survived + runtime_error + timeout)
        denominator = killed + survived + runtime_errors + timeouts
        mutation_score = killed / denominator if denominator > 0 else 0.0
        
        self.report = MutationReport(
            total_mutants=len(self.mutants),
            killed=killed,
            survived=survived,
            runtime_errors=runtime_errors,
            timeouts=timeouts,
            invalid=invalid,
            mutation_score=mutation_score,
            time_taken_seconds=elapsed,
            results=results
        )
        
        # Store for --only-survived reruns
        self._previous_results = results
        
        return self.report
    
    # ------------------------------------------------------------------
    # Coverage-aware mutation testing
    # ------------------------------------------------------------------

    def run_with_coverage(
        self,
        only_survived: bool = False,
        parallel: bool = True,
        skip_unreachable: bool = True,
        verbose: bool = True,
    ) -> MutationReport:
        """
        Run mutation testing with runtime coverage analysis.

        This first runs the original program under ``coverage.py`` to
        discover which source lines are actually executed, then uses
        that information to:
          - Tag each mutant as *reachable* or *unreachable*.
          - Optionally skip unreachable mutants (saves time).
          - Report a *reachable mutation score* alongside the raw score.

        Args:
            only_survived: Re-run only previously survived mutants.
            parallel: Use parallel execution.
            skip_unreachable: If True, don't execute mutants on lines
                              that the input never reaches.
            verbose: Print coverage details.

        Returns:
            MutationReport with coverage data populated.
        """
        start_time = time.time()

        # ---- Phase 0: Collect runtime coverage ----
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}COVERAGE-GUIDED MUTATION TESTING{COLORS.RESET}")
        print(f"{'='*60}")

        print(f"\n{COLORS.CYAN}[0/4] Collecting runtime coverage...{COLORS.RESET}")
        collector = CoverageCollector(timeout=self.timeout)
        cov_report = collector.collect(
            self.original_source,
            stdin_input=self.stdin_input,
            verbose=verbose,
        )

        if cov_report.status == "timeout":
            print(f"{COLORS.RED}ERROR: Original program timed out during coverage!{COLORS.RESET}")
            raise RuntimeError("Original program timed out under coverage")

        if verbose:
            CoverageCollector.print_source_with_coverage(
                self.original_source,
                cov_report.covered_lines,
                cov_report.missing_lines,
            )

        # ---- Phase 1: Run original program (normal, for output) ----
        print(f"{COLORS.CYAN}[1/4] Running original program...{COLORS.RESET}")
        original_result = SafeExecutor.execute(
            self.original_source,
            stdin_input=self.stdin_input,
            timeout=self.timeout,
        )
        if original_result["status"] != "success":
            print(f"{COLORS.RED}ERROR: Original program failed!{COLORS.RESET}")
            raise RuntimeError("Original program must execute successfully")
        self.original_output = original_result["stdout"]
        print(f"  Output: {self.original_output[:50]}{'...' if len(self.original_output) > 50 else ''}")

        # ---- Phase 2: Classify mutants by reachability ----
        print(f"\n{COLORS.CYAN}[2/4] Classifying mutant reachability...{COLORS.RESET}")

        cov_infos = CoverageCollector.classify_mutants(
            self.mutants, cov_report.covered_lines
        )
        # Build lookup: mutant_id -> is_reachable
        reachable_lookup = {ci.mutant_id: ci.is_reachable for ci in cov_infos}

        results: List[MutantResult] = []
        valid_mutants = []
        skipped_unreachable = 0

        for m in self.mutants:
            is_reach = reachable_lookup.get(m["id"], True)

            if not m["is_valid"]:
                results.append(MutantResult(
                    id=m["id"], status="invalid",
                    pattern=m["pattern"], location=m["location"],
                    error_message="Syntax error or invalid mutation",
                    diff=m.get("diff"),
                    description=m.get("description"), is_reachable=is_reach,
                ))
            elif skip_unreachable and not is_reach:
                # Mark unreachable mutants as "survived (unreachable)"
                results.append(MutantResult(
                    id=m["id"], status="survived",
                    pattern=m["pattern"], location=m["location"],
                    diff=m.get("diff"), is_reachable=False,
                    description=m.get("description"),
                    error_message="UNREACHABLE — mutation line not covered by input",
                    mutant_source=m["source"],
                ))
                skipped_unreachable += 1
            elif only_survived and hasattr(self, '_previous_results'):
                prev = next((r for r in self._previous_results if r.id == m["id"]), None)
                if prev and prev.status != "survived":
                    results.append(prev)
                else:
                    valid_mutants.append(m)
            else:
                valid_mutants.append(m)

        reachable_count = len(self.mutants) - skipped_unreachable - len([r for r in results if r.status == "invalid"])
        print(f"  Total mutants:      {len(self.mutants)}")
        print(f"  {COLORS.GREEN}Reachable:          {reachable_count}{COLORS.RESET}")
        print(f"  {COLORS.YELLOW}Unreachable (skip): {skipped_unreachable}{COLORS.RESET}")
        print(f"  To execute:         {len(valid_mutants)}")

        # ---- Phase 3: Execute reachable mutants ----
        print(f"\n{COLORS.CYAN}[3/4] Executing reachable mutants...{COLORS.RESET}")

        if parallel and len(valid_mutants) > 1:
            exec_results = self._run_parallel(valid_mutants)
        else:
            exec_results = self._run_sequential(valid_mutants)

        # Tag executed results with reachability
        for r in exec_results:
            r.is_reachable = reachable_lookup.get(r.id, True)
        results.extend(exec_results)

        # ---- Phase 4: Build report ----
        elapsed = time.time() - start_time
        report = self._build_coverage_report(results, cov_report, elapsed)
        self.report = report
        self._previous_results = results
        return report

    def run_with_auto_inputs_coverage(
        self,
        only_survived: bool = False,
        parallel: bool = True,
        skip_unreachable: bool = True,
        custom_categories: Dict = None,
        verbose: bool = True,
    ) -> MutationReport:
        """
        Auto-input discovery + coverage-guided mutation testing.

        Combines the multi-input approach with runtime coverage:
          1. Discover valid inputs.
          2. Run coverage under EACH valid input, union the results.
          3. Classify mutants as reachable / unreachable.
          4. Execute reachable mutants against all inputs.
        """
        start_time = time.time()

        # Phase 1: Discover valid inputs
        discovery = InputDiscovery(
            self.original_source,
            timeout=self.timeout,
            custom_categories=custom_categories,
        )
        valid_categories = discovery.discover(verbose=verbose)

        if not valid_categories:
            print(f"{COLORS.RED}ERROR: No valid input categories found!{COLORS.RESET}")
            raise RuntimeError("No valid input categories discovered")

        self._discovery = discovery
        self._valid_categories = valid_categories
        inputs = [v["inputs"][0] if isinstance(v["inputs"], list) else v["inputs"] for v in valid_categories.values()]
        labels = list(valid_categories.keys())

        # Phase 2: Multi-input coverage collection
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}PHASE 2: RUNTIME COVERAGE{COLORS.RESET}")
        print(f"{'='*60}")

        collector = CoverageCollector(timeout=self.timeout)
        cov_report = collector.collect_multi(
            self.original_source, inputs, labels, verbose=verbose,
        )

        if verbose:
            CoverageCollector.print_source_with_coverage(
                self.original_source,
                cov_report.covered_lines,
                cov_report.missing_lines,
            )

        # Phase 3: Classify & execute
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}PHASE 3: COVERAGE-GUIDED MUTATION TESTING{COLORS.RESET}")
        print(f"{'='*60}")
        print(f"Total mutants: {len(self.mutants)}")
        print(f"Input categories: {len(valid_categories)}")

        cov_infos = CoverageCollector.classify_mutants(
            self.mutants, cov_report.covered_lines,
        )
        reachable_lookup = {ci.mutant_id: ci.is_reachable for ci in cov_infos}

        results: List[MutantResult] = []
        valid_mutants = []
        skipped_unreachable = 0

        for m in self.mutants:
            is_reach = reachable_lookup.get(m["id"], True)

            if not m["is_valid"]:
                results.append(MutantResult(
                    id=m["id"], status="invalid",
                    pattern=m["pattern"], location=m["location"],
                    error_message="Syntax error or invalid mutation",
                    diff=m.get("diff"),
                    description=m.get("description"), is_reachable=is_reach,
                ))
            elif skip_unreachable and not is_reach:
                results.append(MutantResult(
                    id=m["id"], status="survived",
                    pattern=m["pattern"], location=m["location"],
                    diff=m.get("diff"), is_reachable=False,
                    description=m.get("description"),
                    error_message="UNREACHABLE — mutation line not covered by any input",
                    mutant_source=m["source"],
                ))
                skipped_unreachable += 1
            elif only_survived and hasattr(self, '_previous_results'):
                prev = next((r for r in self._previous_results if r.id == m["id"]), None)
                if prev and prev.status != "survived":
                    results.append(prev)
                else:
                    valid_mutants.append(m)
            else:
                valid_mutants.append(m)

        reachable_count = len(self.mutants) - skipped_unreachable - len([r for r in results if r.status == "invalid"])
        print(f"\n  {COLORS.GREEN}Reachable:          {reachable_count}{COLORS.RESET}")
        print(f"  {COLORS.YELLOW}Unreachable (skip): {skipped_unreachable}{COLORS.RESET}")
        print(f"  To execute:         {len(valid_mutants)}")

        # Execute reachable mutants against all inputs
        print(f"\n{COLORS.CYAN}Executing mutants against {len(valid_categories)} input categories...{COLORS.RESET}")

        kill_stats = {}
        for i, m in enumerate(valid_mutants, 1):
            mutant_result = self._test_mutant_multi_input(
                m, valid_categories, i, len(valid_mutants), verbose,
            )
            mutant_result.is_reachable = reachable_lookup.get(m["id"], True)
            results.append(mutant_result)
            if mutant_result.status == "killed" and mutant_result.error_message:
                killed_by = mutant_result.error_message
                kill_stats[killed_by] = kill_stats.get(killed_by, 0) + 1

        elapsed = time.time() - start_time
        report = self._build_coverage_report(results, cov_report, elapsed)
        self.report = report
        self._kill_stats = kill_stats
        self._previous_results = results
        return report

    def _build_coverage_report(
        self,
        results: List[MutantResult],
        #cov_report: CoverageReport,
        elapsed: float,
    ) -> MutationReport:
        """Build a MutationReport with coverage stats populated."""
        killed = len([r for r in results if r.status == "killed"])
        survived = len([r for r in results if r.status == "survived"])
        runtime_errors = len([r for r in results if r.status == "runtime_error"])
        timeouts = len([r for r in results if r.status == "timeout"])
        invalid = len([r for r in results if r.status == "invalid"])

        denominator = killed + survived + runtime_errors + timeouts
        mutation_score = killed / denominator if denominator > 0 else 0.0

        # Reachable-only stats
        reachable_results = [r for r in results if r.is_reachable is True]
        unreachable_results = [r for r in results if r.is_reachable is False]

        reach_killed = len([r for r in reachable_results if r.status == "killed"])
        reach_survived = len([r for r in reachable_results if r.status == "survived"])
        reach_errors = len([r for r in reachable_results if r.status in ("runtime_error", "timeout")])
        reach_denom = reach_killed + reach_survived + reach_errors
        reach_score = reach_killed / reach_denom if reach_denom > 0 else 0.0

        return MutationReport(
            total_mutants=len(results),
            killed=killed,
            survived=survived,
            runtime_errors=runtime_errors,
            timeouts=timeouts,
            invalid=invalid,
            mutation_score=mutation_score,
            time_taken_seconds=elapsed,
            results=results,
            coverage=cov_report,
            reachable_mutants=len(reachable_results),
            unreachable_mutants=len(unreachable_results),
            reachable_killed=reach_killed,
            reachable_survived=reach_survived,
            reachable_mutation_score=reach_score,
        )
    
    def _run_sequential(self, mutants: List[Dict]) -> List[MutantResult]:
        """Execute mutants one by one"""
        results = []
        
        for i, m in enumerate(mutants, 1):
            result = _execute_mutant_task((
                m["id"],
                m["source"],
                self.original_source,
                self.original_output,
                self.stdin_input,
                m["pattern"],
                m["location"],
                self.timeout,
                m.get("diff"),
                m.get("description")
            ))
            results.append(result)
            
            # Progress indicator with color
            status_color = {
                "killed": COLORS.GREEN,
                "survived": COLORS.RED,
                "runtime_error": COLORS.YELLOW,
                "timeout": COLORS.MAGENTA
            }.get(result.status, COLORS.GRAY)
            
            print(f"  [{i}/{len(mutants)}] {m['id']}: {status_color}{result.status}{COLORS.RESET} ({result.runtime_ms}ms)")
        
        return results
    
    def _run_parallel(self, mutants: List[Dict]) -> List[MutantResult]:
        """Execute mutants in parallel"""
        results = []
        
        tasks = [
            (m["id"], m["source"], self.original_source, self.original_output,
             self.stdin_input, m["pattern"], m["location"], self.timeout, m.get("diff"),
             m.get("description"))
            for m in mutants
        ]
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_execute_mutant_task, t): t[0] for t in tasks}
            
            completed = 0
            for future in as_completed(futures):
                mutant_id = futures[future]
                try:
                    result = future.result(timeout=self.timeout + 5)
                    results.append(result)
                    
                    completed += 1
                    status_color = {
                        "killed": COLORS.GREEN,
                        "survived": COLORS.RED,
                        "runtime_error": COLORS.YELLOW,
                        "timeout": COLORS.MAGENTA
                    }.get(result.status, COLORS.GRAY)
                    
                    print(f"  [{completed}/{len(mutants)}] {mutant_id}: {status_color}{result.status}{COLORS.RESET}")
                    
                except Exception as e:
                    results.append(MutantResult(
                        id=mutant_id,
                        status="runtime_error",
                        error_message=str(e)
                    ))
        
        return results
    
    def print_report(self, show_diffs: bool = True, show_survived_only: bool = False):
        """
        Print formatted mutation testing report.
        
        Args:
            show_diffs: Show diffs for killed/survived mutants
            show_survived_only: Only show details for survived mutants
        """
        if not self.report:
            print("No results yet. Run run() first.")
            return
        
        r = self.report
        
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}MUTATION TESTING REPORT{COLORS.RESET}")
        print(f"{'='*60}\n")
        
        # Summary
        print(f"{COLORS.GREEN}Killed:         {r.killed}{COLORS.RESET}")
        print(f"{COLORS.RED}Survived:       {r.survived}{COLORS.RESET}")
        print(f"{COLORS.YELLOW}Runtime errors: {r.runtime_errors}{COLORS.RESET}")
        print(f"{COLORS.MAGENTA}Timeouts:       {r.timeouts}{COLORS.RESET}")
        print(f"{COLORS.GRAY}Invalid:        {r.invalid}{COLORS.RESET}")
        print()
        
        # Mutation Score
        score_color = COLORS.GREEN if r.mutation_score >= 0.8 else COLORS.YELLOW if r.mutation_score >= 0.6 else COLORS.RED
        print(f"{COLORS.BOLD}Score: {score_color}{r.killed}/{r.killed + r.survived + r.runtime_errors + r.timeouts} = {r.mutation_score*100:.1f}%{COLORS.RESET}")

        # Coverage-aware section
        # if r.coverage is not None:
        #     print()
        #     print(f"{COLORS.BOLD}── Runtime Coverage ──{COLORS.RESET}")

        #     cov = r.coverage
        #     pct_color = COLORS.GREEN if cov.percent_covered >= 90 else COLORS.YELLOW if cov.percent_covered >= 70 else COLORS.RED
        #     print(f"  Line coverage:       {pct_color}{cov.percent_covered:.1f}%{COLORS.RESET} "
        #           f"({len(cov.covered_lines)}/{cov.total_statements} statements)")
        #     if cov.missing_lines:
        #         print(f"  Uncovered lines:     {sorted(cov.missing_lines)}")

        #     print(f"  Reachable mutants:   {COLORS.GREEN}{r.reachable_mutants}{COLORS.RESET}")
        #     print(f"  Unreachable mutants: {COLORS.YELLOW}{r.unreachable_mutants}{COLORS.RESET}")

        #     if r.reachable_mutation_score is not None:
        #         rs_color = COLORS.GREEN if r.reachable_mutation_score >= 0.8 else COLORS.YELLOW if r.reachable_mutation_score >= 0.6 else COLORS.RED
        #         reach_denom = r.reachable_killed + r.reachable_survived + len([
        #             x for x in r.results if x.is_reachable and x.status in ("runtime_error", "timeout")
        #         ])
        #         print(f"\n{COLORS.BOLD}  Reachable Score: {rs_color}"
        #               f"{r.reachable_killed}/{reach_denom} = "
        #               f"{r.reachable_mutation_score*100:.1f}%{COLORS.RESET}")
        #         if r.reachable_mutation_score != r.mutation_score:
        #             diff_pct = (r.reachable_mutation_score - r.mutation_score) * 100
        #             sign = "+" if diff_pct > 0 else ""
        #             print(f"  {COLORS.DIM}({sign}{diff_pct:.1f}% vs raw score — "
        #                   f"unreachable mutants excluded){COLORS.RESET}")

        print(f"\nTime:  {r.time_taken_seconds:.2f}s")
        print(f"{'='*60}\n")
        
        # Details
        if show_diffs:
            results_to_show = r.results
            if show_survived_only:
                results_to_show = [res for res in r.results if res.status == "survived"]
            
            for res in results_to_show:
                if res.status == "survived" or (not show_survived_only and res.status in ["killed", "runtime_error", "timeout"]):
                    self._print_mutant_detail(res)
    
    def _print_mutant_detail(self, res: MutantResult):
        """Print details for a single mutant result with clear description."""
        status_color = {
            "killed": COLORS.GREEN,
            "survived": COLORS.RED,
            "runtime_error": COLORS.YELLOW,
            "timeout": COLORS.MAGENTA
        }.get(res.status, COLORS.GRAY)

        # Reachability tag
        reach_tag = ""
        if res.is_reachable is False:
            reach_tag = f" {COLORS.YELLOW}(UNREACHABLE){COLORS.RESET}"
        
        # Try to use engine's show_mutation() if available
        if self._engine and res.id in self._engine_results:
            engine_result = self._engine_results[res.id]
            print(f"\n{COLORS.BOLD}[{status_color}{res.status.upper()}{COLORS.RESET}{COLORS.BOLD}]{reach_tag}{COLORS.RESET}")
            print(self._engine.show_mutation(engine_result))
            
            if res.status == "survived" and res.is_reachable is False:
                print(f"  {COLORS.YELLOW}\u26a0 Line not reached by input \u2014 cannot be killed{COLORS.RESET}")
            elif res.status == "survived":
                print(f"  {COLORS.RED}\u26a0 Test suite did not detect this mutation!{COLORS.RESET}")
            
            if res.error_message and "UNREACHABLE" not in (res.error_message or ""):
                print(f"  Error: {res.error_message[:100]}")
            return
        
        # Fallback: manual formatting with description support
        print(f"\n{COLORS.BOLD}\u250c\u2500 [{status_color}{res.status.upper()}{COLORS.RESET}{COLORS.BOLD}]{reach_tag} {res.id}{COLORS.RESET}")
        
        if res.pattern:
            print(f"\u2502  Pattern: {res.pattern}")
        if res.location:
            print(f"\u2502  Location: line {res.location[0]}, col {res.location[1]}")
        
        # Show human-readable description if available
        # Look it up from mutants list
        desc = None
        for m in self.mutants:
            if m["id"] == res.id:
                desc = m.get("description")
                break
        if desc:
            print(f"\u2502  {COLORS.CYAN}\u270f {desc}{COLORS.RESET}")
        
        print(f"\u2502  Runtime: {res.runtime_ms}ms")
        
        if res.status == "survived" and res.is_reachable is False:
            print(f"\u2502  {COLORS.YELLOW}\u26a0 Line not reached by input \u2014 cannot be killed{COLORS.RESET}")
        elif res.status == "survived":
            print(f"\u2502  {COLORS.RED}\u26a0 Test suite did not detect this mutation!{COLORS.RESET}")
        
        if res.error_message and "UNREACHABLE" not in (res.error_message or ""):
            print(f"\u2502  Error: {res.error_message[:100]}")
        
        if res.diff:
            print(f"\u2502")
            print(f"\u2502  {COLORS.DIM}--- Diff ---{COLORS.RESET}")
            for line in DiffGenerator.colorize_diff(res.diff).splitlines()[:15]:
                print(f"\u2502  {line}")
        
        print(f"\u2514\u2500")
    
    def save_results(self, filepath: str = "mutation_results.json"):
        """Save results to JSON file"""
        if not self.report:
            print("No results to save. Run run() first.")
            return
        
        with open(filepath, 'w') as f:
            json.dump(self.report.to_dict(), f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def get_survived_mutants(self) -> List[MutantResult]:
        """Get list of survived mutants for analysis"""
        if not self.report:
            return []
        return [r for r in self.report.results if r.status == "survived"]
    
    def get_killed_mutants(self) -> List[MutantResult]:
        """Get list of killed mutants"""
        if not self.report:
            return []
        return [r for r in self.report.results if r.status == "killed"]

    # ========================================================================
    # AUTO-INPUT DISCOVERY METHODS
    # ========================================================================
    
    def run_with_auto_inputs(
        self, 
        only_survived: bool = False,
        parallel: bool = True,
        custom_categories: Dict = None,
        verbose: bool = True
    ) -> MutationReport:
        """
        Run mutation testing with automatic input discovery.
        
        Instead of using a single input file, this method:
        1. Discovers which input categories work with the original program
        2. Uses ALL valid categories to test each mutant
        3. A mutant is KILLED if ANY category produces different output
        
        Args:
            only_survived: If True, only re-run previously survived mutants
            parallel: If True, use parallel execution
            custom_categories: Optional custom input categories dict
            verbose: Print detailed progress
            
        Returns:
            MutationReport with results
        """
        start_time = time.time()
        
        # Phase 1: Discover valid inputs
        discovery = InputDiscovery(
            self.original_source, 
            timeout=self.timeout,
            custom_categories=custom_categories
        )
        valid_categories = discovery.discover(verbose=verbose)
        
        if not valid_categories:
            print(f"{COLORS.RED}ERROR: No valid input categories found!{COLORS.RESET}")
            print("Please provide a manual input file with -i option.")
            raise RuntimeError("No valid input categories discovered")
        
        # Store discovery results
        self._discovery = discovery
        self._valid_categories = valid_categories
        
        # Phase 2: Run mutation testing with multiple inputs
        print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
        print(f"{COLORS.BOLD}PHASE 2: MUTATION TESTING{COLORS.RESET}")
        print(f"{'='*60}")
        print(f"Total mutants: {len(self.mutants)}")
        print(f"Input categories: {len(valid_categories)}")
        print(f"Timeout: {self.timeout}s per test")
        print(f"{'='*60}\n")
        
        # Prepare valid mutants
        print(f"{COLORS.CYAN}[1/2] Preparing mutants...{COLORS.RESET}")
        
        results: List[MutantResult] = []
        valid_mutants = []
        
        for m in self.mutants:
            if not m["is_valid"]:
                results.append(MutantResult(
                    id=m["id"],
                    status="invalid",
                    pattern=m["pattern"],
                    location=m["location"],
                    error_message="Syntax error or invalid mutation",
                    diff=m.get("diff"),
                    description=m.get("description")
                ))
            elif only_survived and hasattr(self, '_previous_results'):
                prev = next((r for r in self._previous_results if r.id == m["id"]), None)
                if prev and prev.status != "survived":
                    results.append(prev)
                else:
                    valid_mutants.append(m)
            else:
                valid_mutants.append(m)
        
        invalid_count = len([r for r in results if r.status == "invalid"])
        print(f"  Valid mutants: {len(valid_mutants)}")
        print(f"  Invalid mutants: {invalid_count}")
        
        # Execute mutants against all input categories
        print(f"\n{COLORS.CYAN}[2/2] Executing mutants against {len(valid_categories)} input categories...{COLORS.RESET}")
        
        kill_stats = {}  # Track which categories killed which mutants
        
        for i, m in enumerate(valid_mutants, 1):
            mutant_result = self._test_mutant_multi_input(
                m, valid_categories, i, len(valid_mutants), verbose
            )
            results.append(mutant_result)
            
            # Track kill statistics
            if mutant_result.status == "killed" and mutant_result.error_message:
                killed_by = mutant_result.error_message
                kill_stats[killed_by] = kill_stats.get(killed_by, 0) + 1
        
        # Build report
        elapsed = time.time() - start_time
        
        killed = len([r for r in results if r.status == "killed"])
        survived = len([r for r in results if r.status == "survived"])
        runtime_errors = len([r for r in results if r.status == "runtime_error"])
        timeouts = len([r for r in results if r.status == "timeout"])
        invalid = len([r for r in results if r.status == "invalid"])
        
        denominator = killed + survived + runtime_errors + timeouts
        mutation_score = killed / denominator if denominator > 0 else 0.0
        
        self.report = MutationReport(
            total_mutants=len(self.mutants),
            killed=killed,
            survived=survived,
            runtime_errors=runtime_errors,
            timeouts=timeouts,
            invalid=invalid,
            mutation_score=mutation_score,
            time_taken_seconds=elapsed,
            results=results
        )
        
        # Store kill statistics
        self._kill_stats = kill_stats
        self._previous_results = results
        
        return self.report
    
    def _test_mutant_multi_input(
        self, 
        mutant: Dict, 
        valid_categories: Dict,
        current: int,
        total: int,
        verbose: bool
    ) -> MutantResult:
        """
        Test a single mutant against all valid input categories.
        
        A mutant is KILLED if ANY category produces different output.
        A mutant SURVIVES only if ALL categories produce same output as original.
        
        Args:
            mutant: Mutant dict with id, source, pattern, location
            valid_categories: Dict of {category_name: {inputs, output}}
            current: Current mutant number (for progress)
            total: Total mutants (for progress)
            verbose: Print per-category results
            
        Returns:
            MutantResult with final status
        """
        mutant_id = mutant["id"]
        mutant_source = mutant["source"]
        
        for category_name, category_data in valid_categories.items():
            stdin_input = "\n".join(category_data["inputs"])
            expected_output = category_data["output"]
            
            # Execute mutant with this input
            result = SafeExecutor.execute(
                mutant_source,
                stdin_input=stdin_input,
                timeout=self.timeout
            )
            
            # Check result
            if result["status"] == "timeout":
                status_str = f"{COLORS.MAGENTA}timeout{COLORS.RESET}"
                print(f"  [{current}/{total}] {mutant_id}: {status_str} (on {category_name})")
                return MutantResult(
                    id=mutant_id,
                    status="timeout",
                    pattern=mutant["pattern"],
                    location=mutant["location"],
                    error_message=f"killed_by:{category_name}",
                    diff=mutant.get("diff"),
                    mutant_source=mutant_source,
                    description=mutant.get("description")
                )
            
            if result["status"] == "runtime_error":
                status_str = f"{COLORS.YELLOW}runtime_error{COLORS.RESET}"
                print(f"  [{current}/{total}] {mutant_id}: {status_str} (on {category_name})")
                return MutantResult(
                    id=mutant_id,
                    status="runtime_error",
                    pattern=mutant["pattern"],
                    location=mutant["location"],
                    stderr=result["stderr"],
                    error_message=f"killed_by:{category_name}",
                    diff=mutant.get("diff"),
                    mutant_source=mutant_source,
                    description=mutant.get("description")
                )
            
            # Compare outputs
            if result["stdout"] != expected_output:
                # KILLED by this category!
                status_str = f"{COLORS.GREEN}killed{COLORS.RESET}"
                print(f"  [{current}/{total}] {mutant_id}: {status_str} (by {category_name})")
                return MutantResult(
                    id=mutant_id,
                    status="killed",
                    pattern=mutant["pattern"],
                    location=mutant["location"],
                    original_output=expected_output,
                    mutant_output=result["stdout"],
                    error_message=f"killed_by:{category_name}",
                    diff=mutant.get("diff"),
                    mutant_source=mutant_source,
                    description=mutant.get("description")
                )
        
        # If we get here, mutant survived ALL categories
        status_str = f"{COLORS.RED}survived{COLORS.RESET}"
        print(f"  [{current}/{total}] {mutant_id}: {status_str} (all {len(valid_categories)} categories)")
        return MutantResult(
            id=mutant_id,
            status="survived",
            pattern=mutant["pattern"],
            location=mutant["location"],
            error_message="survived_all_categories",
            diff=mutant.get("diff"),
            mutant_source=mutant_source
        )
    
    def print_auto_input_report(self, show_diffs: bool = True, show_survived_only: bool = False):
        """
        Print report with auto-input discovery statistics.
        
        Extends the normal report with:
        - Input discovery summary
        - Kill breakdown by category
        """
        if not self.report:
            print("No results yet. Run run_with_auto_inputs() first.")
            return
        
        # Print discovery summary
        if hasattr(self, '_discovery') and self._discovery:
            discovery = self._discovery
            print(f"\n{COLORS.BOLD}{'='*60}{COLORS.RESET}")
            print(f"{COLORS.BOLD}INPUT DISCOVERY SUMMARY{COLORS.RESET}")
            print(f"{'='*60}")
            print(f"Categories tested: {len(discovery.categories)}")
            print(f"Valid categories:  {len(discovery.valid_categories)}")
            print(f"Invalid:           {len(discovery.categories) - len(discovery.valid_categories)}")
            print(f"\nValid categories used:")
            for name in discovery.valid_categories.keys():
                print(f"  • {name}")
        
        # Print main report
        self.print_report(show_diffs=show_diffs, show_survived_only=show_survived_only)
        
        # Print kill breakdown
        if hasattr(self, '_kill_stats') and self._kill_stats:
            print(f"\n{COLORS.BOLD}KILL BREAKDOWN BY CATEGORY{COLORS.RESET}")
            print(f"{'─'*40}")
            
            # Sort by kill count
            sorted_stats = sorted(self._kill_stats.items(), key=lambda x: -x[1])
            for category, count in sorted_stats:
                # Extract category name from "killed_by:category_name"
                cat_name = category.replace("killed_by:", "")
                bar = "█" * min(count, 20)
                print(f"  {cat_name:<25} {count:>3} {COLORS.GREEN}{bar}{COLORS.RESET}")
    
    def get_discovery_results(self) -> Optional[Dict]:
        """Get the input discovery results if auto-input was used."""
        if hasattr(self, '_discovery') and self._discovery:
            return self._discovery.get_summary()
        return None


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def run_mutation_testing(
    source_code: str,
    mutation_results: List[Any],
    stdin_input: str = "",
    engine=None,
    timeout: int = 3,
    parallel: bool = True,
    save_to: Optional[str] = None
) -> MutationReport:
    """
    Convenience function to run mutation testing in one call.
    
    Args:
        source_code: Original program source code
        mutation_results: List of MutationResult from engine.mutate()
        stdin_input: Input to provide to programs
        engine: Optional MutationEngine for show_mutation()
        timeout: Per-mutant timeout
        parallel: Use parallel execution
        save_to: Optional filepath to save JSON results
        
    Returns:
        MutationReport
        
    Example:
        from mutation_engine import MutationEngine
        from mutation_runner import run_mutation_testing
        
        engine = MutationEngine()
        mutants = engine.mutate(code)
        report = run_mutation_testing(code, mutants, stdin_input="5\\n3", engine=engine)
    """
    runner = MutationRunner(original_source=source_code, timeout=timeout)
    runner.set_input(stdin_input)
    runner.add_mutants_from_engine(mutation_results, engine=engine)
    
    report = runner.run(parallel=parallel)
    runner.print_report(show_survived_only=True)
    
    if save_to:
        runner.save_results(save_to)
    
    return report


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    """Command-line interface for mutation runner"""
    parser = argparse.ArgumentParser(
        description="Mutation Testing Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mutation_runner.py program.py --input input.txt --mutants mutants.json
  python mutation_runner.py program.py --auto-inputs --mutants mutants.json
  python mutation_runner.py program.py --only-survived --results prev_results.json
        """
    )
    
    parser.add_argument("program", help="Original program file")
    parser.add_argument("--input", "-i", help="Input file (stdin for program)")
    parser.add_argument("--auto-inputs", action="store_true", 
                        help="Auto-discover valid input categories (replaces -i)")
    parser.add_argument("--mutants", "-m", help="JSON file with mutants")
    parser.add_argument("--output", "-o", default="mutation_results.json", help="Output JSON file")
    parser.add_argument("--timeout", "-t", type=int, default=3, help="Timeout per mutant (seconds)")
    parser.add_argument("--workers", "-w", type=int, default=4, help="Parallel workers")
    parser.add_argument("--only-survived", action="store_true", help="Re-run only survived mutants")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel execution")
    parser.add_argument("--show-survived", action="store_true", help="Only show survived mutant details")
    
    args = parser.parse_args()
    
    # Initialize runner
    runner = MutationRunner(
        original_file=args.program,
        input_file=args.input if not args.auto_inputs else None,
        timeout=args.timeout,
        max_workers=args.workers,
        use_colors=not args.no_color
    )
    
    # Load mutants from JSON (format: list of {id, source, pattern, location, is_valid})
    if args.mutants:
        with open(args.mutants) as f:
            mutants_data = json.load(f)
        
        for m in mutants_data:
            location = None
            if "location" in m and m["location"]:
                loc = m["location"]
                if isinstance(loc, dict):
                    location = (loc.get("line", 0), loc.get("column", 0))
                elif isinstance(loc, (list, tuple)):
                    location = tuple(loc[:2])
            
            runner.add_mutant(
                mutant_id=m.get("id", f"mutant_{len(runner.mutants):04d}"),
                source=m["source"],
                pattern=m.get("pattern"),
                location=location,
                is_valid=m.get("is_valid", True)
            )
    else:
        print("No mutants file provided. Use --mutants to specify.")
        return
    
    # Run with auto-inputs or manual input
    if args.auto_inputs:
        runner.run_with_auto_inputs(
            only_survived=args.only_survived,
            parallel=not args.no_parallel
        )
        runner.print_auto_input_report(show_survived_only=args.show_survived)
    else:
        runner.run(
            only_survived=args.only_survived,
            parallel=not args.no_parallel
        )
        runner.print_report(show_survived_only=args.show_survived)
    
    runner.save_results(args.output)


if __name__ == "__main__":
    main()