# Mutation Engine

A Python AST-based mutation testing framework that generates first-order and higher-order code mutants, then validates them against your test suite to measure test effectiveness.

## How It Works

1. **mutation_engine.py** parses Python source into an AST and applies 56 mutation patterns (operator swaps, boundary changes, statement deletions, logic inversions, etc.) with precise line/column tracking and diff output.
2. **mutate_with_tests.py** plugs the engine into real test suites. Each mutant replaces the target module, your test command runs, and the result is recorded: tests fail = mutant killed, tests pass = mutant survived.
3. **mutation_runner.py** handles standalone mutation testing with auto-discovered inputs (stdin/stdout comparison mode).
4. **common.py** contains shared types (MutationLocation, MutationResult, DiffGenerator, etc.).

## Features

- 56 AST-based mutation patterns (semantic-preserving and behavior-changing categories)
- Higher-order mutation combinations (k=2, 3, ... with conflict detection)
- Line range and coverage percentage filtering
- Parallel test execution with configurable workers
- Colored terminal output with mutmut-style diffs
- JSON result reports with mutation scores
- Dry-run mode for previewing mutations without running tests
- Works with pytest, unittest, or any shell command (exit 0 = pass)

## Requirements

- Python 3.8+
- No external dependencies for the core engine (stdlib only)
- `pytest` recommended for running test suites

## Setup

```bash
git clone https://github.com/<your-username>/mutation-engine.git
cd mutation-engine
```

No `pip install` needed for the core tool. If your test suites use pytest:

```bash
pip install pytest
```

## Usage

### Preview mutations (dry run)

```bash
python mutate_with_tests.py calculator.py --dry-run
```

### Run mutation testing with pytest

```bash
python mutate_with_tests.py calculator.py --test-cmd "pytest test_calculator.py -x -q"
```

### Filter to behavior-changing mutations only

```bash
python mutate_with_tests.py calculator.py --test-cmd "pytest test_calculator.py -x -q" --behavior-only
```

### Select specific mutation patterns

```bash
python mutate_with_tests.py calculator.py --test-cmd "pytest test_calculator.py -x -q" -m 24 25 28
```

### Higher-order mutations (combine multiple mutations)

```bash
# All 2-mutation combinations
python mutate_with_tests.py calculator.py --test-cmd "pytest test_calculator.py -x -q" --order 2

# Incremental k=1 to k=3
python mutate_with_tests.py calculator.py --test-cmd "pytest test_calculator.py -x -q" --max-k 3
```

### Limit mutation scope

```bash
# Only mutate lines 10-20
python mutate_with_tests.py calculator.py --test-cmd "pytest tests/ -x -q" --lines 10 20

# Only mutate the first 50% of the file
python mutate_with_tests.py calculator.py --test-cmd "pytest tests/ -x -q" --coverage 50
```

### Use the engine directly

```bash
# List all 56 mutation patterns
python mutation_engine.py calculator.py --list

# Apply all mutations and show diffs
python mutation_engine.py calculator.py

# Apply specific mutations with summary
python mutation_engine.py calculator.py -m 24 25 --summary
```

## Project Structure

```
mutation-engine/
├── mutation_engine.py        # Core AST mutation engine (56 patterns)
├── mutate_with_tests.py      # Test-suite adapter (pytest/unittest/shell)
├── mutate_and_test.py        # Alternative test runner
├── mutation_runner.py         # Standalone runner with auto-input discovery
├── common.py                  # Shared types and utilities
├── input_pattern_discovery.py # Input pattern analysis
├── calculator.py              # Example target module
├── test_calculator.py         # Example test suite
└── results/                   # JSON reports (generated at runtime)
```

## Output

After a run, you get a terminal report with mutation score and a JSON file in `results/` with full details per mutant (pattern name, diff, killed/survived status, test output).
