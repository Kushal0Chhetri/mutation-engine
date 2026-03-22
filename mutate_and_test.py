#!/usr/bin/env python3
"""
Mutation Testing CLI with Pattern-Based Input Discovery
========================================================

Integrates:
- MutationEngine: Generate code mutations
- MutationRunner: Execute and compare mutations  
- InputPatternDiscovery: Auto-discover valid input patterns

All input patterns are configured via external files:
- test_inputs/patterns.json: Pattern definitions
- test_inputs/*.txt: Test input files

Usage:
  python mutate_and_test.py program.py -i input.txt --behavior-only
  python mutate_and_test.py program.py --auto-inputs --behavior-only
  python mutate_and_test.py program.py --auto-inputs --multi-pattern
  python mutate_and_test.py --init-inputs  # Create test_inputs folder
"""

import argparse
import json
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from mutation_engine import MutationEngine, MutationCombiner
from mutation_runner import MutationRunner, MutationReport
from common import COLORS as Colors
from input_pattern_discovery import (
    InputPatternDiscovery,
    initialize_test_inputs,
    discover_and_load_inputs,
)


# ============================================================================
# DEFAULT FOLDER CONFIGURATION
# ============================================================================

DEFAULT_PROGRAMS_DIR = SCRIPT_DIR / "programs"
DEFAULT_MUTANTS_DIR = SCRIPT_DIR / "mutants"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_TEST_INPUTS_DIR = SCRIPT_DIR / "test_inputs"


# ============================================================================
# MUTATION CATEGORIES
# ============================================================================

SEMANTIC_PRESERVING = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 20, 21, 22
]

BEHAVIOR_CHANGING = [
    13, 18, 19, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
    38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55
]

BEHAVIOR_CHANGING_SET = set(BEHAVIOR_CHANGING)
SEMANTIC_PRESERVING_SET = set(SEMANTIC_PRESERVING)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_timestamp() -> str:
    """Get current timestamp for folder/file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def categorize_mutation(mutation_indices: List[int]) -> str:
    """Categorize a mutation based on its components."""
    has_behavior = any(idx in BEHAVIOR_CHANGING_SET for idx in mutation_indices)
    return 'behavior' if has_behavior else 'semantic'


# ============================================================================
# FOLDER MANAGEMENT
# ============================================================================

def list_programs(programs_dir: Path) -> List[Path]:
    """List all Python programs in the programs directory."""
    if not programs_dir.exists():
        return []
    return sorted(programs_dir.glob("*.py"))


def save_mutants_to_folder(
    mutants: List[Any],
    program_name: str,
    mutants_dir: Path,
    timestamp: str
) -> Path:
    """Save all mutants to individual files in a timestamped folder."""
    folder_name = f"{program_name}_{timestamp}"
    mutant_folder = ensure_dir(mutants_dir / folder_name)
    
    saved_count = 0
    for i, m in enumerate(mutants):
        if not m.is_valid:
            continue
        
        if hasattr(m, 'mutation_names'):
            pattern = "_".join(m.mutation_names[:2])
            if len(m.mutation_names) > 2:
                pattern += f"_plus{len(m.mutation_names)-2}"
        else:
            pattern = m.pattern_name
        
        pattern_safe = pattern.replace("/", "_").replace("\\", "_")
        mutant_id = getattr(m, 'mutation_id', None) or f"mutant_{i+1:04d}"
        filename = f"{mutant_id}_{pattern_safe}.py"
        
        filepath = mutant_folder / filename
        filepath.write_text(m.mutated_code)
        saved_count += 1
    
    print(f"  Saved {saved_count} mutants to: {mutant_folder}")
    return mutant_folder


def save_results(
    report: MutationReport,
    program_name: str,
    results_dir: Path,
    timestamp: str,
    extra_data: dict = None
) -> Path:
    """Save results to JSON file in results directory with full mutation detail."""
    ensure_dir(results_dir)
    
    filename = f"{program_name}_result_{timestamp}.json"
    filepath = results_dir / filename
    
    results_data = {
        "program": program_name,
        "timestamp": timestamp,
        "summary": {
            "total_mutants": report.total_mutants,
            "killed": report.killed,
            "survived": report.survived,
            "runtime_errors": report.runtime_errors,
            "timeouts": report.timeouts,
            "invalid": report.invalid,
            "mutation_score": round(report.mutation_score * 100, 2),
            "time_taken_seconds": round(report.time_taken_seconds, 2),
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
                "original_output": (
                    r.original_output[:200] if r.original_output else None
                ),
                "mutant_output": (
                    r.mutant_output[:200] if r.mutant_output else None
                ),
                "error_message": r.error_message,
            }
            for r in report.results
        ]
    }
    
    if extra_data:
        results_data.update(extra_data)
    
    with open(filepath, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"  Results saved to: {filepath}")
    return filepath


# ============================================================================
# DISPLAY FUNCTIONS
# ============================================================================

def show_folder_structure(args):
    """Display the folder structure and contents."""
    programs_dir = Path(args.programs_dir) if args.programs_dir else DEFAULT_PROGRAMS_DIR
    mutants_dir = Path(args.mutants_dir) if args.mutants_dir else DEFAULT_MUTANTS_DIR
    results_dir = Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_DIR
    test_inputs_dir = Path(args.test_inputs_dir) if args.test_inputs_dir else DEFAULT_TEST_INPUTS_DIR
    
    print()
    print(f"{'═' * 70}")
    print(f"{Colors.BOLD}  MUTATION TESTING - FOLDER STRUCTURE{Colors.RESET}")
    print(f"{'═' * 70}")
    print()
    
    # Programs folder
    print(f"{Colors.GREEN}📁 programs/{Colors.RESET}  ({programs_dir})")
    programs = list_programs(programs_dir)
    if programs:
        for p in programs[:10]:
            print(f"   └── {p.name}")
        if len(programs) > 10:
            print(f"   └── ... and {len(programs) - 10} more")
    else:
        print(f"   └── {Colors.YELLOW}(empty - add .py files here){Colors.RESET}")
    print()
    
    # Test inputs folder
    print(f"{Colors.CYAN}📁 test_inputs/{Colors.RESET}  ({test_inputs_dir})")
    if test_inputs_dir.exists():
        patterns_file = test_inputs_dir / "patterns.json"
        if patterns_file.exists():
            with open(patterns_file) as f:
                patterns = json.load(f)
            print(f"   └── patterns.json ({len(patterns)} patterns)")
        txt_files = list(test_inputs_dir.glob("*.txt"))
        for tf in txt_files[:5]:
            print(f"   └── {tf.name}")
        if len(txt_files) > 5:
            print(f"   └── ... and {len(txt_files) - 5} more")
    else:
        print(f"   └── {Colors.YELLOW}(run --init-inputs to create){Colors.RESET}")
    print()
    
    # Mutants folder
    print(f"{Colors.MAGENTA}📁 mutants/{Colors.RESET}   ({mutants_dir})")
    if mutants_dir.exists():
        mutant_runs = sorted(mutants_dir.iterdir())[:5]
        if mutant_runs:
            for m in mutant_runs:
                if m.is_dir():
                    count = len(list(m.glob("*.py")))
                    print(f"   └── {m.name}/ ({count} files)")
        else:
            print(f"   └── {Colors.YELLOW}(no mutants generated yet){Colors.RESET}")
    else:
        print(f"   └── {Colors.YELLOW}(will be created on first run){Colors.RESET}")
    print()
    
    # Results folder
    print(f"{Colors.YELLOW}📁 results/{Colors.RESET}   ({results_dir})")
    if results_dir.exists():
        result_files = sorted(results_dir.glob("*.json"))[:5]
        if result_files:
            for r in result_files:
                print(f"   └── {r.name}")
        else:
            print(f"   └── {Colors.YELLOW}(no results yet){Colors.RESET}")
    else:
        print(f"   └── {Colors.YELLOW}(will be created on first run){Colors.RESET}")
    print()
    
    # Usage hint
    print(f"{Colors.BOLD}Quick Start:{Colors.RESET}")
    print(f"  1. Run: python mutate_and_test.py --init-inputs")
    print(f"  2. Add your Python programs to: {programs_dir}/")
    print(f"  3. Run: python mutate_and_test.py <program.py> --auto-inputs --behavior-only")
    print()


def show_options_table():
    """Display all CLI options in a formatted table."""
    categories = {
        "Engine": [
            ("-m 24 25 28", "Specific mutation indices"),
            ("--behavior-only", "Only behavior-changing mutations (recommended)"),
            ("--semantic-only", "Only semantics-preserving mutations"),
            ("--coverage 50", "First N% of code"),
            ("--lines 10 20", "Line range to mutate"),
            ("-k 2", "Higher-order mutations (k combinations)"),
            ("--max-k 5", "Generate k=1 through k=5"),
            ("--valid-only", "Skip invalid mutants"),
        ],
        "Runner": [
            ("-i input.txt", "Input file (stdin for program)"),
            ("--stdin \"5\\n3\"", "Direct stdin string"),
            ("--auto-inputs", "Auto-discover input pattern"),
            ("--multi-pattern", "Test with ALL matching patterns"),
            ("-t 5", "Timeout per mutant (seconds)"),
            ("-w 8", "Parallel workers"),
            ("--no-parallel", "Sequential execution mode"),
        ],
        "Folders": [
            ("--programs-dir DIR", "Custom programs directory"),
            ("--mutants-dir DIR", "Custom mutants directory"),
            ("--results-dir DIR", "Custom results directory"),
            ("--test-inputs-dir DIR", "Custom test inputs directory"),
            ("--save-mutants", "Save mutant files to disk"),
            ("--init-inputs", "Initialize test_inputs folder"),
        ],
        "Output": [
            ("-o results.json", "Output JSON file (overrides default)"),
            ("--summary", "No diff details, summary only"),
            ("--show-survived", "Show only survived mutants"),
            ("--show-killed", "Show only killed mutants"),
            ("-v, --verbose", "Show diffs for each mutant"),
            ("-q, --quiet", "Minimal output"),
            ("--no-color", "Disable colored output"),
        ],
        "Batch": [
            ("--all", "Run all programs in programs/ folder"),
            ("--pattern *.py", "File pattern for batch mode"),
        ],
        "Info": [
            ("--folders", "Show folder structure"),
            ("--list", "List all mutation patterns"),
            ("--list-categories", "List mutations by category"),
            ("--list-input-patterns", "List input patterns from patterns.json"),
            ("--table", "Show this options table"),
        ],
    }
    
    cat_width, flag_width = 10, 24
    colors = {
        "Engine": Colors.GREEN, "Runner": Colors.CYAN, "Folders": Colors.YELLOW,
        "Output": Colors.MAGENTA, "Batch": Colors.RED, "Info": Colors.GRAY,
    }
    
    print()
    print(f"{'═' * 82}")
    print(f"{Colors.BOLD}  MUTATION TESTING CLI - ALL OPTIONS{Colors.RESET}")
    print(f"{'═' * 82}")
    print()
    print(f"  {Colors.BOLD}{'Category':<{cat_width}}{'Flag':<{flag_width}}Description{Colors.RESET}")
    print(f"  {'─' * 78}")
    
    first = True
    for category, opts in categories.items():
        color = colors.get(category, "")
        if not first:
            print(f"  {'─' * 78}")
        first = False
        
        flag, desc = opts[0]
        print(f"  {color}{category:<{cat_width}}{Colors.RESET}{flag:<{flag_width}}{desc}")
        for flag, desc in opts[1:]:
            print(f"  {'':<{cat_width}}{flag:<{flag_width}}{desc}")
    
    print(f"  {'─' * 78}")
    print()


def list_mutations(categorized: bool = False):
    """List all available mutation patterns."""
    engine = MutationEngine()
    
    if categorized:
        print(f"\n{'═' * 60}")
        print(f"{Colors.BOLD}MUTATION CATEGORIES{Colors.RESET}")
        print(f"{'═' * 60}\n")
        
        print(f"{Colors.GREEN}{Colors.BOLD}BEHAVIOR-CHANGING ({len(BEHAVIOR_CHANGING)}):{Colors.RESET}")
        for idx in BEHAVIOR_CHANGING:
            name = engine.get_mutation_name(idx)
            if name:
                print(f"  {Colors.GREEN}{idx:2}: {name}{Colors.RESET}")
        
        print(f"\n{Colors.YELLOW}{Colors.BOLD}SEMANTICS-PRESERVING ({len(SEMANTIC_PRESERVING)}):{Colors.RESET}")
        for idx in SEMANTIC_PRESERVING:
            name = engine.get_mutation_name(idx)
            if name:
                print(f"  {Colors.YELLOW}{idx:2}: {name}{Colors.RESET}")
    else:
        print(f"\n{Colors.BOLD}Available Mutation Patterns:{Colors.RESET}\n")
        for i in range(len(engine.templates)):
            name = engine.get_mutation_name(i)
            if i in BEHAVIOR_CHANGING:
                print(f"  {Colors.GREEN}● {i:2}: {name}{Colors.RESET}")
            else:
                print(f"  {Colors.YELLOW}○ {i:2}: {name}{Colors.RESET}")
        print(f"\n{Colors.GREEN}● = behavior-changing{Colors.RESET}  {Colors.YELLOW}○ = semantics-preserving{Colors.RESET}")


def list_input_patterns(test_inputs_dir: Path):
    """List all available input patterns from patterns.json."""
    patterns_file = test_inputs_dir / "patterns.json"
    
    if not patterns_file.exists():
        print(f"{Colors.YELLOW}patterns.json not found at {patterns_file}")
        print(f"Run --init-inputs to create default files.{Colors.RESET}")
        return
    
    with open(patterns_file) as f:
        patterns = json.load(f)
    
    print(f"\n{'═' * 60}")
    print(f"{Colors.BOLD}INPUT PATTERNS{Colors.RESET}")
    print(f"{'═' * 60}")
    print(f"Directory: {test_inputs_dir}")
    print(f"Patterns: {len(patterns)}\n")
    
    for name, info in patterns.items():
        probe = info.get("probe", [])
        desc = info.get("description", "N/A")
        file = info.get("file", f"{name}.txt")
        
        print(f"{Colors.CYAN}{name}{Colors.RESET}")
        print(f"  Description: {desc}")
        print(f"  Probe: {probe}")
        print(f"  File: {file}")
        print()


# ============================================================================
# CORE TESTING FUNCTION
# ============================================================================

def run_single_program(
    program_path: Path,
    args,
    programs_dir: Path,
    mutants_dir: Path,
    results_dir: Path,
    test_inputs_dir: Path,
) -> Optional[MutationReport]:
    """Run mutation testing on a single program."""
    
    timestamp = get_timestamp()
    program_name = program_path.stem
    
    # Load source code
    if not program_path.exists():
        program_path = programs_dir / program_path.name
        if not program_path.exists():
            print(f"{Colors.RED}Error: Program not found: {program_path}{Colors.RESET}")
            return None
    
    source_code = program_path.read_text()
    
    print(f"\n{'═' * 60}")
    print(f"{Colors.BOLD}MUTATION TESTING: {program_name}.py{Colors.RESET}")
    print(f"{'═' * 60}")
    print(f"Source: {program_path} ({len(source_code.splitlines())} lines)")
    print(f"Timestamp: {timestamp}")
    
    # Determine mutations to use
    if args.behavior_only:
        mutations_to_apply = BEHAVIOR_CHANGING
        print(f"Category: behavior-changing ({len(BEHAVIOR_CHANGING)} patterns)")
    elif args.semantic_only:
        mutations_to_apply = SEMANTIC_PRESERVING
        print(f"Category: semantics-preserving ({len(SEMANTIC_PRESERVING)} patterns)")
    elif args.mutations:
        mutations_to_apply = args.mutations
        print(f"Mutations: {args.mutations}")
    else:
        mutations_to_apply = None
    
    # Generate mutations
    engine = MutationEngine(use_colors=not args.no_color)
    is_higher_order = args.order > 1 or args.max_k is not None
    
    if is_higher_order:
        print(f"\n{Colors.CYAN}Higher-order mutation mode (k={args.order}){Colors.RESET}")
        combiner = MutationCombiner(engine)
        applicable = engine.get_applicable(source_code)
        
        if mutations_to_apply:
            mutations_to_use = [m for m in mutations_to_apply if m in applicable]
        else:
            mutations_to_use = applicable
        
        if args.max_k:
            all_results = combiner.generate_incremental_combinations(
                source_code, mutations_to_use, max_k=args.max_k, max_per_k=args.max_per_k
            )
            mutation_results = []
            for k in range(1, args.max_k + 1):
                mutation_results.extend(all_results.get(k, []))
        else:
            mutation_results = combiner.generate_combinations(
                source_code, mutations_to_use, k=args.order, max_combinations=args.max_per_k
            )
    else:
        line_range = tuple(args.lines) if args.lines else None
        mutation_results = engine.mutate(
            source_code,
            mutations=mutations_to_apply,
            line_range=line_range,
            coverage_percent=args.coverage
        )
    
    # Filter valid only
    if args.valid_only:
        mutation_results = [m for m in mutation_results if m.is_valid]
    
    valid_count = len([m for m in mutation_results if m.is_valid])
    print(f"\nGenerated: {len(mutation_results)} mutations ({valid_count} valid)")
    
    # Save mutants to disk if requested
    if args.save_mutants and mutation_results:
        save_mutants_to_folder(mutation_results, program_name, mutants_dir, timestamp)
    
    # ========================================================================
    # INPUT HANDLING - Pattern Discovery or Manual
    # ========================================================================
    
    stdin_input = ""
    discovered_patterns = []
    all_test_inputs = {}
    
    if args.auto_inputs:
        # Use pattern discovery
        try:
            discovery = InputPatternDiscovery(
                test_inputs_dir=str(test_inputs_dir),
                timeout=args.timeout
            )
            
            if args.multi_pattern:
                # Find ALL matching patterns
                result = discovery.discover_all_patterns(
                    source_code, 
                    verbose=not args.quiet,
                    stop_on_first=False
                )
            else:
                # Find first matching pattern
                result = discovery.discover_pattern(
                    source_code,
                    verbose=not args.quiet
                )
            
            if result.success:
                if args.multi_pattern and result.all_patterns:
                    discovered_patterns = result.all_patterns
                    all_test_inputs = discovery.load_all_test_inputs(result.all_patterns)
                    print(f"\nUsing {len(all_test_inputs)} input patterns for testing")
                else:
                    # Single pattern - load as stdin_input
                    stdin_input = discovery.load_test_inputs(result.pattern.pattern_name) or ""
                    discovered_patterns = [result.pattern]
                    print(f"\nUsing pattern: {result.pattern.pattern_name}")
            else:
                print(f"{Colors.RED}Error: {result.error}{Colors.RESET}")
                print(f"Try using -i <input_file> instead, or add more patterns to patterns.json")
                return None
                
        except FileNotFoundError as e:
            print(f"{Colors.RED}Error: {e}{Colors.RESET}")
            print(f"Run: python mutate_and_test.py --init-inputs")
            return None
    else:
        # Manual input
        if args.input:
            input_path = Path(args.input)
            if not input_path.exists():
                input_path = program_path.parent / args.input
            if input_path.exists():
                stdin_input = input_path.read_text()
            else:
                print(f"{Colors.YELLOW}Warning: Input file not found: {args.input}{Colors.RESET}")
        elif args.stdin:
            stdin_input = args.stdin.replace("\\n", "\n")
        
        if not stdin_input:
            print(f"{Colors.YELLOW}Warning: No input specified. Use -i, --stdin, or --auto-inputs{Colors.RESET}")
    
    # ========================================================================
    # RUN MUTATION TESTING
    # ========================================================================
    
    runner = MutationRunner(
        original_source=source_code,
        timeout=args.timeout,
        max_workers=args.workers,
        use_colors=not args.no_color
    )
    runner.add_mutants_from_engine(mutation_results, engine=engine)
    
    try:
        if args.multi_pattern and all_test_inputs:
            # Multi-pattern testing
            report = run_multi_pattern_testing(
                runner, source_code, all_test_inputs, 
                parallel=not args.no_parallel,
                verbose=not args.quiet
            )
        else:
            # Single input testing
            runner.set_input(stdin_input)
            report = runner.run(parallel=not args.no_parallel)
    except RuntimeError as e:
        print(f"{Colors.RED}Error: {e}{Colors.RESET}")
        return None
    
    # Print report
    if not args.quiet:
        show_diffs = args.verbose if hasattr(args, 'verbose') else not args.summary
        runner.print_report(
            show_diffs=show_diffs,
            show_survived_only=args.show_survived if hasattr(args, 'show_survived') else False
        )
    
    # Save results
    extra_data = {}
    if discovered_patterns:
        extra_data["input_patterns"] = [p.pattern_name for p in discovered_patterns]
    
    if args.output:
        runner.save_results(args.output)
    else:
        save_results(report, program_name, results_dir, timestamp, extra_data)
    
    return report


def run_multi_pattern_testing(
    runner: MutationRunner,
    source_code: str,
    all_test_inputs: Dict[str, str],
    parallel: bool = True,
    verbose: bool = True
) -> MutationReport:
    """
    Run mutation testing with multiple input patterns.
    
    A mutant is KILLED if ANY pattern produces different output.
    A mutant SURVIVES only if ALL patterns produce same output.
    """
    from mutation_runner import SafeExecutor, MutantResult
    import time
    
    print(f"\n{'='*60}")
    print(f"{Colors.BOLD}MULTI-PATTERN MUTATION TESTING{Colors.RESET}")
    print(f"{'='*60}")
    print(f"Patterns: {len(all_test_inputs)}")
    for name in all_test_inputs.keys():
        print(f"  • {name}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    # Get expected outputs for each pattern
    print(f"{Colors.CYAN}[1/3] Running original with each pattern...{Colors.RESET}")
    expected_outputs = {}
    for pattern_name, test_input in all_test_inputs.items():
        result = SafeExecutor.execute(source_code, stdin_input=test_input, timeout=runner.timeout)
        if result["status"] == "success":
            expected_outputs[pattern_name] = result["stdout"]
            if verbose:
                preview = result["stdout"][:30].replace("\n", "\\n")
                print(f"  {pattern_name}: {preview}...")
        else:
            print(f"  {Colors.YELLOW}{pattern_name}: Failed ({result['status']}){Colors.RESET}")
    
    if not expected_outputs:
        raise RuntimeError("Original program failed on all input patterns")
    
    # Test each mutant against all patterns
    print(f"\n{Colors.CYAN}[2/3] Testing mutants against {len(expected_outputs)} patterns...{Colors.RESET}")
    
    results = []
    kill_stats = {}
    
    for i, m in enumerate(runner.mutants, 1):
        if not m["is_valid"]:
            results.append(MutantResult(
                id=m["id"],
                status="invalid",
                pattern=m["pattern"],
                location=m["location"],
                error_message="Invalid mutation",
                description=m.get("description")
            ))
            continue
        
        mutant_code = m["source"]
        killed_by = None
        final_status = "survived"
        
        for pattern_name, expected_output in expected_outputs.items():
            test_input = all_test_inputs[pattern_name]
            
            result = SafeExecutor.execute(mutant_code, stdin_input=test_input, timeout=runner.timeout)
            
            if result["status"] == "timeout":
                final_status = "timeout"
                killed_by = pattern_name
                break
            elif result["status"] == "runtime_error":
                final_status = "runtime_error"
                killed_by = pattern_name
                break
            elif result["stdout"] != expected_output:
                final_status = "killed"
                killed_by = pattern_name
                break
        
        # Record result
        status_colors = {
            "killed": Colors.GREEN,
            "survived": Colors.RED,
            "runtime_error": Colors.YELLOW,
            "timeout": Colors.MAGENTA
        }
        color = status_colors.get(final_status, "")
        
        if killed_by:
            print(f"  [{i}/{len(runner.mutants)}] {m['id']}: {color}{final_status}{Colors.RESET} (by {killed_by})")
            kill_stats[killed_by] = kill_stats.get(killed_by, 0) + 1
        else:
            print(f"  [{i}/{len(runner.mutants)}] {m['id']}: {color}{final_status}{Colors.RESET} (all patterns)")
        
        results.append(MutantResult(
            id=m["id"],
            status=final_status,
            pattern=m["pattern"],
            location=m["location"],
            error_message=f"killed_by:{killed_by}" if killed_by else None,
            mutant_source=mutant_code,
            description=m.get("description")
        ))
    
    # Build report
    elapsed = time.time() - start_time
    
    killed = len([r for r in results if r.status == "killed"])
    survived = len([r for r in results if r.status == "survived"])
    runtime_errors = len([r for r in results if r.status == "runtime_error"])
    timeouts = len([r for r in results if r.status == "timeout"])
    invalid = len([r for r in results if r.status == "invalid"])
    
    denominator = killed + survived + runtime_errors + timeouts
    mutation_score = killed / denominator if denominator > 0 else 0.0
    
    runner.report = MutationReport(
        total_mutants=len(runner.mutants),
        killed=killed,
        survived=survived,
        runtime_errors=runtime_errors,
        timeouts=timeouts,
        invalid=invalid,
        mutation_score=mutation_score,
        time_taken_seconds=elapsed,
        results=results
    )
    
    # Print kill breakdown
    if kill_stats:
        print(f"\n{Colors.BOLD}KILL BREAKDOWN BY PATTERN{Colors.RESET}")
        print(f"{'─'*40}")
        sorted_stats = sorted(kill_stats.items(), key=lambda x: -x[1])
        for pattern_name, count in sorted_stats:
            bar = "█" * min(count, 20)
            print(f"  {pattern_name:<25} {count:>3} {Colors.GREEN}{bar}{Colors.RESET}")
    
    return runner.report


def run_batch(args, programs_dir: Path, mutants_dir: Path, results_dir: Path, test_inputs_dir: Path):
    """Run mutation testing on all programs in the programs folder."""
    
    pattern = args.pattern or "*.py"
    programs = sorted(programs_dir.glob(pattern))
    
    if not programs:
        print(f"{Colors.YELLOW}No programs found in {programs_dir} matching '{pattern}'{Colors.RESET}")
        return
    
    print(f"\n{'═' * 60}")
    print(f"{Colors.BOLD}BATCH MUTATION TESTING{Colors.RESET}")
    print(f"{'═' * 60}")
    print(f"Programs: {len(programs)}")
    print(f"Pattern: {pattern}")
    if args.auto_inputs:
        print(f"Input mode: auto-discovery")
    print()
    
    results_summary = []
    skipped = []
    
    for i, program in enumerate(programs, 1):
        print(f"\n{Colors.CYAN}[{i}/{len(programs)}] Processing: {program.name}{Colors.RESET}")
        
        try:
            report = run_single_program(
                program, args, programs_dir, mutants_dir, results_dir, test_inputs_dir
            )
            
            if report:
                results_summary.append({
                    "program": program.name,
                    "score": report.mutation_score,
                    "killed": report.killed,
                    "survived": report.survived,
                    "total": report.total_mutants,
                })
            else:
                skipped.append(program.name)
        except Exception as e:
            print(f"{Colors.RED}Error processing {program.name}: {e}{Colors.RESET}")
            skipped.append(program.name)
    
    # Print batch summary
    print(f"\n{'═' * 60}")
    print(f"{Colors.BOLD}BATCH SUMMARY{Colors.RESET}")
    print(f"{'═' * 60}")
    print()
    print(f"  {'Program':<30}{'Score':<10}{'Killed':<10}{'Survived':<10}")
    print(f"  {'─' * 58}")
    
    for r in results_summary:
        score_color = Colors.GREEN if r['score'] >= 0.7 else (Colors.YELLOW if r['score'] >= 0.5 else Colors.RED)
        print(f"  {r['program']:<30}{score_color}{r['score']*100:>5.1f}%{Colors.RESET}    {r['killed']:<10}{r['survived']:<10}")
    
    print(f"  {'─' * 58}")
    
    if results_summary:
        avg_score = sum(r['score'] for r in results_summary) / len(results_summary)
        print(f"  {'Average':<30}{avg_score*100:>5.1f}%")
    
    if skipped:
        print(f"\n  {Colors.YELLOW}Skipped: {len(skipped)} programs{Colors.RESET}")
        for name in skipped[:5]:
            print(f"    • {name}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped) - 5} more")
    
    print()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Mutation Testing CLI with Pattern-Based Input Discovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Folder Structure:
  programs/      Original programs to test
  test_inputs/   Input patterns (patterns.json + *.txt files)
  mutants/       Generated mutant files (with --save-mutants)
  results/       Test result JSON files

Examples:
  python mutate_and_test.py --init-inputs                          # Initialize test_inputs
  python mutate_and_test.py program.py -i input.txt --behavior-only
  python mutate_and_test.py program.py --auto-inputs --behavior-only
  python mutate_and_test.py program.py --auto-inputs --multi-pattern
  python mutate_and_test.py --all --auto-inputs --behavior-only
  python mutate_and_test.py --list-input-patterns
        """
    )
    
    # Positional
    parser.add_argument("program", nargs="?", help="Program file to test")
    
    # Engine Options
    engine_group = parser.add_argument_group("Mutation Engine")
    engine_group.add_argument("-m", "--mutations", type=int, nargs="+", help="Specific mutation indices")
    engine_group.add_argument("--behavior-only", action="store_true", help="Behavior-changing only (recommended)")
    engine_group.add_argument("--semantic-only", action="store_true", help="Semantics-preserving only")
    engine_group.add_argument("--coverage", type=float, help="Percentage of code to mutate")
    engine_group.add_argument("--lines", "-l", type=int, nargs=2, help="Line range")
    engine_group.add_argument("-k", "--order", type=int, default=1, help="Mutation order")
    engine_group.add_argument("--max-k", type=int, help="Generate k=1 to max-k")
    engine_group.add_argument("--max-per-k", type=int, default=100, help="Max per k level")
    engine_group.add_argument("--valid-only", action="store_true", help="Valid mutants only")
    
    # Runner Options
    runner_group = parser.add_argument_group("Runner")
    runner_group.add_argument("-i", "--input", help="Input file")
    runner_group.add_argument("--stdin", help="Direct stdin string")
    runner_group.add_argument("--auto-inputs", action="store_true", 
                              help="Auto-discover input pattern from test_inputs/")
    runner_group.add_argument("--multi-pattern", action="store_true",
                              help="Test with ALL matching patterns (use with --auto-inputs)")
    runner_group.add_argument("-t", "--timeout", type=int, default=3, help="Timeout (seconds)")
    runner_group.add_argument("-w", "--workers", type=int, default=4, help="Parallel workers")
    runner_group.add_argument("--no-parallel", action="store_true", help="Sequential mode")
    
    # Folder Options
    folder_group = parser.add_argument_group("Folders")
    folder_group.add_argument("--programs-dir", help="Programs directory")
    folder_group.add_argument("--mutants-dir", help="Mutants output directory")
    folder_group.add_argument("--results-dir", help="Results output directory")
    folder_group.add_argument("--test-inputs-dir", help="Test inputs directory")
    folder_group.add_argument("--save-mutants", action="store_true", help="Save mutant files to disk")
    folder_group.add_argument("--init-inputs", action="store_true", 
                              help="Initialize test_inputs folder with defaults")
    
    # Output Options
    output_group = parser.add_argument_group("Output")
    output_group.add_argument("-o", "--output", help="Custom output file")
    output_group.add_argument("--summary", action="store_true", help="Summary only")
    output_group.add_argument("--show-survived", action="store_true", help="Show survived only")
    output_group.add_argument("--show-killed", action="store_true", help="Show killed only")
    output_group.add_argument("-v", "--verbose", action="store_true", help="Show diffs")
    output_group.add_argument("-q", "--quiet", action="store_true", help="Minimal output")
    output_group.add_argument("--no-color", action="store_true", help="Disable colors")
    
    # Batch Options
    batch_group = parser.add_argument_group("Batch Mode")
    batch_group.add_argument("--all", action="store_true", help="Run all programs")
    batch_group.add_argument("--pattern", help="File pattern for batch (default: *.py)")
    
    # Info Options
    info_group = parser.add_argument_group("Information")
    info_group.add_argument("--folders", action="store_true", help="Show folder structure")
    info_group.add_argument("--list", action="store_true", help="List mutations")
    info_group.add_argument("--list-categories", action="store_true", help="List by category")
    info_group.add_argument("--list-input-patterns", action="store_true", help="List input patterns")
    info_group.add_argument("--table", action="store_true", help="Show options table")
    
    args = parser.parse_args()
    
    # Disable colors early
    if args.no_color:
        Colors.disable()
    
    # Resolve directories
    programs_dir = Path(args.programs_dir) if args.programs_dir else DEFAULT_PROGRAMS_DIR
    mutants_dir = Path(args.mutants_dir) if args.mutants_dir else DEFAULT_MUTANTS_DIR
    results_dir = Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_DIR
    test_inputs_dir = Path(args.test_inputs_dir) if args.test_inputs_dir else DEFAULT_TEST_INPUTS_DIR
    
    # Initialize test_inputs
    if args.init_inputs:
        initialize_test_inputs(str(test_inputs_dir))
        return 0
    
    # Info commands
    if args.folders:
        show_folder_structure(args)
        return 0
    
    if args.list:
        list_mutations(categorized=False)
        return 0
    
    if args.list_categories:
        list_mutations(categorized=True)
        return 0
    
    if args.list_input_patterns:
        list_input_patterns(test_inputs_dir)
        return 0
    
    if args.table:
        show_options_table()
        return 0
    
    # Batch mode
    if args.all:
        run_batch(args, programs_dir, mutants_dir, results_dir, test_inputs_dir)
        return 0
    
    # Single program mode
    if not args.program:
        parser.error("Program file required (or use --all for batch mode)")
    
    program_path = Path(args.program)
    if not program_path.is_absolute() and not program_path.exists():
        program_path = programs_dir / args.program
    
    report = run_single_program(program_path, args, programs_dir, mutants_dir, results_dir, test_inputs_dir)
    
    if report and report.mutation_score < 0.6:
        return 2  # Weak test suite
    
    return 0 if report else 1


if __name__ == "__main__":
    sys.exit(main())
