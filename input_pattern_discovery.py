"""
Input Pattern Discovery for Mutation Testing
=============================================

Discovers what input pattern a program expects, then loads
the appropriate test file(s) for that pattern.

ALL patterns and test inputs are defined in external files:
- patterns.json: Pattern definitions with probes
- *.txt files: Test inputs for each pattern

NO HARDCODED VALUES - everything is configurable!

Usage:
    discovery = InputPatternDiscovery(test_inputs_dir="test_inputs")
    result = discovery.discover_all_patterns(source_code)
    
    if result.success:
        all_inputs = discovery.load_all_test_inputs(result.all_patterns)
        # Run mutation testing with all_inputs
"""

import subprocess
import json
import sys
import os
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class PatternResult:
    """Result of testing a single pattern"""
    pattern_name: str
    pattern_file: str
    description: str
    probe_used: List[str]
    output: str
    runtime_ms: int


@dataclass  
class DiscoveryResult:
    """Full discovery result"""
    success: bool
    pattern: Optional[PatternResult]  # Primary (first) match
    patterns_tried: int
    error: Optional[str] = None
    all_patterns: List[PatternResult] = field(default_factory=list)


# ============================================================================
# SUBPROCESS EXECUTOR
# ============================================================================

class SafeExecutor:
    """Execute code safely in subprocess"""
    
    @staticmethod
    def execute(code: str, stdin_input: str = "", timeout: int = 2) -> Dict[str, Any]:
        """Run code with stdin input, return result dict"""
        start_time = time.time()
        process = None
        
        try:
            process = subprocess.Popen(
                [sys.executable, '-c', code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
            )
            
            try:
                stdout, stderr = process.communicate(input=stdin_input, timeout=timeout)
                exit_code = process.returncode
                
                status = "success" if exit_code == 0 else "runtime_error"
                    
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
                stdout, stderr = "", "Timeout"
                exit_code = -1
                status = "timeout"
                
        except Exception as e:
            if process:
                process.kill()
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


# ============================================================================
# INPUT PATTERN DISCOVERY
# ============================================================================

class InputPatternDiscovery:
    """
    Discovers input patterns for stdin-based programs.
    
    ALL configuration comes from external files:
    - patterns.json: Defines patterns with probes and file mappings
    - *.txt: Test input files for each pattern
    
    Flow:
    1. Load pattern definitions from patterns.json
    2. Probe program with each pattern's test inputs
    3. Collect ALL patterns that succeed
    4. Load full test files for matched patterns
    """
    
    def __init__(self, test_inputs_dir: str = "test_inputs", timeout: int = 2):
        """
        Initialize discovery.
        
        Args:
            test_inputs_dir: Directory containing patterns.json and test files
            timeout: Timeout for each probe execution
        """
        self.test_inputs_dir = Path(test_inputs_dir)
        self.timeout = timeout
        self.patterns = self._load_patterns()
    
    def _load_patterns(self) -> Dict[str, Dict]:
        """Load patterns from patterns.json - NO DEFAULTS, file must exist"""
        patterns_file = self.test_inputs_dir / "patterns.json"
        
        if not patterns_file.exists():
            raise FileNotFoundError(
                f"patterns.json not found at {patterns_file}\n"
                f"Run 'python input_pattern_discovery.py --init' to create default files."
            )
        
        with open(patterns_file) as f:
            return json.load(f)
    
    def discover_pattern(self, code: str, verbose: bool = True) -> DiscoveryResult:
        """
        Discover first matching input pattern.
        
        Args:
            code: Program source code
            verbose: Print progress
            
        Returns:
            DiscoveryResult with first matching pattern
        """
        return self.discover_all_patterns(code, verbose=verbose, stop_on_first=True)
    
    def discover_all_patterns(
        self, 
        code: str, 
        verbose: bool = True,
        stop_on_first: bool = False
    ) -> DiscoveryResult:
        """
        Discover ALL input patterns the program accepts.
        
        Args:
            code: Program source code
            verbose: Print progress
            stop_on_first: If True, stop after first match
            
        Returns:
            DiscoveryResult with all matching patterns
        """
        if verbose:
            print(f"\n{'='*60}")
            print("INPUT PATTERN DISCOVERY")
            print(f"{'='*60}")
            mode = "first match" if stop_on_first else "all matches"
            print(f"Testing {len(self.patterns)} patterns (mode: {mode})...\n")
        
        patterns_tried = 0
        matched_patterns: List[PatternResult] = []
        
        for pattern_name, pattern_info in self.patterns.items():
            patterns_tried += 1
            probe = pattern_info.get("probe", [])
            
            if not probe:
                if verbose:
                    print(f"  ⚠ {pattern_name:<25} → No probe defined, skipping")
                continue
            
            stdin_data = "\n".join(str(p) for p in probe)
            
            result = SafeExecutor.execute(code, stdin_input=stdin_data, timeout=self.timeout)
            
            if result["status"] == "success":
                if verbose:
                    print(f"  ✓ {pattern_name:<25} → Success!")
                
                pattern_result = PatternResult(
                    pattern_name=pattern_name,
                    pattern_file=pattern_info.get("file", f"{pattern_name}.txt"),
                    description=pattern_info.get("description", ""),
                    probe_used=probe,
                    output=result["stdout"],
                    runtime_ms=result["runtime_ms"]
                )
                
                matched_patterns.append(pattern_result)
                
                if stop_on_first:
                    break
            else:
                if verbose:
                    error_type = "timeout" if result["status"] == "timeout" else "crash"
                    print(f"  ✗ {pattern_name:<25} → {error_type}")
        
        # Report results
        if matched_patterns:
            if verbose:
                print(f"\n{'─'*60}")
                print(f"Patterns matched: {len(matched_patterns)}")
                for p in matched_patterns:
                    print(f"  • {p.pattern_name}: {p.description}")
            
            return DiscoveryResult(
                success=True,
                pattern=matched_patterns[0],
                patterns_tried=patterns_tried,
                all_patterns=matched_patterns
            )
        else:
            if verbose:
                print(f"\n✗ No matching pattern found after {patterns_tried} attempts")
            
            return DiscoveryResult(
                success=False,
                pattern=None,
                patterns_tried=patterns_tried,
                error="No matching input pattern found",
                all_patterns=[]
            )
    
    def load_test_inputs(self, pattern_name: str) -> Optional[str]:
        """
        Load the test input file for a pattern.
        
        Args:
            pattern_name: Name of the pattern
            
        Returns:
            Contents of the test file, or None if not found
        """
        if pattern_name not in self.patterns:
            return None
        
        filename = self.patterns[pattern_name].get("file", f"{pattern_name}.txt")
        filepath = self.test_inputs_dir / filename
        
        if filepath.exists():
            return filepath.read_text()
        else:
            print(f"  Warning: Test file not found: {filepath}")
            return None
    
    def load_all_test_inputs(self, patterns: List[PatternResult]) -> Dict[str, str]:
        """
        Load test input files for multiple patterns.
        
        Args:
            patterns: List of PatternResult objects
            
        Returns:
            Dict mapping pattern_name -> file contents
        """
        inputs = {}
        for pattern in patterns:
            content = self.load_test_inputs(pattern.pattern_name)
            if content:
                inputs[pattern.pattern_name] = content
        return inputs
    
    def get_pattern_info(self, pattern_name: str) -> Optional[Dict]:
        """Get info about a specific pattern"""
        return self.patterns.get(pattern_name)
    
    def list_patterns(self) -> List[str]:
        """List all available pattern names"""
        return list(self.patterns.keys())
    
    def add_pattern(
        self, 
        name: str, 
        probe: List[str], 
        test_file: str = None,
        description: str = ""
    ):
        """
        Add a new pattern and save to patterns.json.
        
        Args:
            name: Pattern name
            probe: List of probe inputs to test
            test_file: Filename for full test inputs (defaults to name.txt)
            description: Human-readable description
        """
        self.patterns[name] = {
            "probe": probe,
            "file": test_file or f"{name}.txt",
            "description": description
        }
        
        # Save updated patterns
        self._save_patterns()
    
    def _save_patterns(self):
        """Save patterns to patterns.json"""
        patterns_file = self.test_inputs_dir / "patterns.json"
        with open(patterns_file, 'w') as f:
            json.dump(self.patterns, f, indent=2)


# ============================================================================
# INITIALIZATION - Create default files
# ============================================================================

def initialize_test_inputs(test_inputs_dir: str = "test_inputs"):
    """
    Create test_inputs folder with default patterns.json and test files.
    
    This is the ONLY place where default values are defined,
    and they're immediately written to files.
    """
    test_dir = Path(test_inputs_dir)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Default patterns - will be written to patterns.json
    default_patterns = {
        "single_int": {
            "probe": ["5"],
            "file": "single_int.txt",
            "description": "Single integer input"
        },
        "single_float": {
            "probe": ["3.14"],
            "file": "single_float.txt",
            "description": "Single float input"
        },
        "single_string": {
            "probe": ["hello"],
            "file": "single_string.txt",
            "description": "Single string input"
        },
        "two_ints": {
            "probe": ["10", "5"],
            "file": "two_ints.txt",
            "description": "Two integer inputs"
        },
        "two_floats": {
            "probe": ["3.14", "2.71"],
            "file": "two_floats.txt",
            "description": "Two float inputs"
        },
        "three_ints": {
            "probe": ["10", "5", "3"],
            "file": "three_ints.txt",
            "description": "Three integer inputs"
        },
        "count_then_ints": {
            "probe": ["3", "10", "20", "30"],
            "file": "count_then_ints.txt",
            "description": "First input is count, then N integer values"
        },
        "count_then_floats": {
            "probe": ["3", "1.5", "2.5", "3.5"],
            "file": "count_then_floats.txt",
            "description": "First input is count, then N float values"
        },
        "count_ints_extra1": {
            "probe": ["3", "10", "20", "30", "2"],
            "file": "count_ints_extra1.txt",
            "description": "Count + N ints + 1 extra (e.g., index query)"
        },
        "count_ints_extra2": {
            "probe": ["3", "10", "20", "30", "2", "1"],
            "file": "count_ints_extra2.txt",
            "description": "Count + N ints + 2 extras"
        },
        "count_ints_extra3": {
            "probe": ["3", "10", "20", "30", "2", "1", "5"],
            "file": "count_ints_extra3.txt",
            "description": "Count + N ints + 3 extras"
        },
        "multi_strings": {
            "probe": ["hello", "world", "test"],
            "file": "multi_strings.txt",
            "description": "Multiple string inputs"
        },
        "matrix_input": {
            "probe": ["2", "2", "1", "2", "3", "4"],
            "file": "matrix_input.txt",
            "description": "Matrix input (rows, cols, then values)"
        },
    }
    
    # Default test files content
    default_files = {
        "single_int.txt": """5
42
0
-10
100
1
-1
999
-999
2147483647""",

        "single_float.txt": """3.14
0.0
-2.5
100.0
0.001
-99.99
1.0
-1.0
0.5
-0.5""",

        "single_string.txt": """hello
world
test
foo
bar
a
ab
abc
test string
hello world""",

        "two_ints.txt": """10
5
0
0
-5
3
100
1
1
1
42
7
-10
-5
99
100""",

        "two_floats.txt": """3.14
2.71
0.0
0.0
-1.5
2.5
100.0
0.01
1.0
1.0
0.5
0.25""",

        "three_ints.txt": """10
5
3
0
0
0
-1
-2
-3
100
50
25
1
2
3""",

        "count_then_ints.txt": """5
10
20
30
40
50""",

        "count_then_floats.txt": """5
1.5
2.5
3.5
4.5
5.5""",

        "count_ints_extra1.txt": """5
10
20
30
40
50
2""",

        "count_ints_extra2.txt": """5
10
20
30
40
50
2
3""",

        "count_ints_extra3.txt": """5
10
20
30
40
50
2
3
1""",

        "multi_strings.txt": """hello
world
test
foo
bar""",

        "matrix_input.txt": """3
3
1
2
3
4
5
6
7
8
9""",
    }
    
    # Write patterns.json
    patterns_file = test_dir / "patterns.json"
    with open(patterns_file, 'w') as f:
        json.dump(default_patterns, f, indent=2)
    print(f"Created: {patterns_file}")
    
    # Write test files
    for filename, content in default_files.items():
        filepath = test_dir / filename
        filepath.write_text(content.strip())
        print(f"Created: {filepath}")
    
    print(f"\nInitialized {len(default_patterns)} patterns and {len(default_files)} test files")
    print(f"Location: {test_dir.absolute()}")


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def discover_and_load_inputs(
    code: str,
    test_inputs_dir: str = "test_inputs",
    verbose: bool = True,
    find_all: bool = False
) -> Tuple[bool, Any, Any]:
    """
    Convenience function: discover pattern(s) and load test inputs.
    
    Args:
        code: Program source code
        test_inputs_dir: Directory with patterns.json and test files
        verbose: Print progress
        find_all: If True, find all matching patterns
        
    Returns:
        If find_all=False: (success, pattern_name, test_input_content)
        If find_all=True:  (success, [pattern_names], {pattern: content})
    """
    discovery = InputPatternDiscovery(test_inputs_dir=test_inputs_dir)
    
    if find_all:
        result = discovery.discover_all_patterns(code, verbose=verbose, stop_on_first=False)
        
        if result.success and result.all_patterns:
            pattern_names = [p.pattern_name for p in result.all_patterns]
            all_inputs = discovery.load_all_test_inputs(result.all_patterns)
            return True, pattern_names, all_inputs
        else:
            return False, None, None
    else:
        result = discovery.discover_pattern(code, verbose=verbose)
        
        if result.success and result.pattern:
            test_inputs = discovery.load_test_inputs(result.pattern.pattern_name)
            return True, result.pattern.pattern_name, test_inputs
        else:
            return False, None, None


# ============================================================================
# CLI
# ============================================================================

def main():
    """CLI for input pattern discovery"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Input Pattern Discovery for Mutation Testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python input_pattern_discovery.py --init                    # Create default files
  python input_pattern_discovery.py --list                    # List all patterns
  python input_pattern_discovery.py program.py                # Discover pattern (first match)
  python input_pattern_discovery.py program.py --all          # Discover all matching patterns
  python input_pattern_discovery.py --add mypattern "1,2,3"   # Add new pattern
        """
    )
    
    parser.add_argument("program", nargs="?", help="Program file to analyze")
    parser.add_argument("--init", action="store_true", help="Initialize test_inputs folder with defaults")
    parser.add_argument("--list", action="store_true", help="List all patterns")
    parser.add_argument("--all", action="store_true", help="Find all matching patterns (not just first)")
    parser.add_argument("--add", nargs=2, metavar=("NAME", "PROBE"), 
                        help="Add new pattern (probe as comma-separated values)")
    parser.add_argument("--test-inputs-dir", default="test_inputs", help="Test inputs directory")
    parser.add_argument("-q", "--quiet", action="store_true", help="Minimal output")
    
    args = parser.parse_args()
    
    # Initialize
    if args.init:
        initialize_test_inputs(args.test_inputs_dir)
        return 0
    
    # Check if test_inputs exists
    if not Path(args.test_inputs_dir).exists():
        print(f"Error: {args.test_inputs_dir} not found.")
        print(f"Run 'python input_pattern_discovery.py --init' to create default files.")
        return 1
    
    discovery = InputPatternDiscovery(test_inputs_dir=args.test_inputs_dir)
    
    # List patterns
    if args.list:
        print(f"\n{'='*60}")
        print("AVAILABLE INPUT PATTERNS")
        print(f"{'='*60}")
        print(f"Directory: {discovery.test_inputs_dir.absolute()}\n")
        
        for name, info in discovery.patterns.items():
            print(f"{name}:")
            print(f"  Description: {info.get('description', 'N/A')}")
            print(f"  Probe: {info.get('probe', [])}")
            print(f"  File: {info.get('file', 'N/A')}")
            print()
        return 0
    
    # Add pattern
    if args.add:
        name, probe_str = args.add
        probe = [p.strip() for p in probe_str.split(",")]
        discovery.add_pattern(name, probe, description=f"Custom pattern: {name}")
        print(f"Added pattern '{name}' with probe {probe}")
        print(f"Don't forget to create: {args.test_inputs_dir}/{name}.txt")
        return 0
    
    # Discover pattern for program
    if args.program:
        code = Path(args.program).read_text()
        
        if args.all:
            result = discovery.discover_all_patterns(code, verbose=not args.quiet)
        else:
            result = discovery.discover_pattern(code, verbose=not args.quiet)
        
        if result.success:
            if args.all and result.all_patterns:
                print(f"\n✓ Found {len(result.all_patterns)} matching pattern(s)")
                all_inputs = discovery.load_all_test_inputs(result.all_patterns)
                for name, content in all_inputs.items():
                    lines = content.strip().split('\n')
                    print(f"  {name}: {len(lines)} test lines")
            else:
                print(f"\n✓ Pattern: {result.pattern.pattern_name}")
                inputs = discovery.load_test_inputs(result.pattern.pattern_name)
                if inputs:
                    print(f"  Test file: {len(inputs.splitlines())} lines")
            return 0
        else:
            print(f"\n✗ {result.error}")
            return 1
    
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
