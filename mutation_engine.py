"""
Mutation Engine — AST-Based Code Mutator
=========================================

Generates semantics-preserving and behaviour-changing code mutations
with precise location tracking and mutmut-style diff output.

Shared types (Colors, MutationLocation, MutationResult, DiffGenerator,
etc.) live in ``common.py`` so that the engine and runner stay in sync
without duplicating definitions.
"""

import ast
import copy
import difflib
import random
import itertools
from typing import List, Optional, Dict, Any, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum

# ---- Shared types from common.py ----
from common import (
    Colors, COLORS, MutationLocation, MutationDiff,
    MutationResult, CombinedMutationResult, TemplateMutation,
    DiffGenerator,
)

# =========================================================================
# LOCATION-TRACKING AST VISITOR
# =========================================================================

class LocationTrackingTransformer(ast.NodeTransformer):
    """Base class for transformers that track mutation locations."""
    
    def __init__(self):
        self.done = False
        self.mutated_node: Optional[ast.AST] = None
        self.mutation_location: Optional[MutationLocation] = None
    
    def record_mutation(self, node: ast.AST):
        """Record the location of a mutated node."""
        if hasattr(node, 'lineno') and hasattr(node, 'col_offset'):
            self.mutation_location = MutationLocation(
                line=node.lineno,
                column=node.col_offset,
                end_line=getattr(node, 'end_lineno', None),
                end_column=getattr(node, 'end_col_offset', None)
            )
        self.mutated_node = node
        self.done = True


# =========================================================================
# ENHANCED MUTATION ENGINE
# =========================================================================

class MutationEngine:
    """
    AST-based mutation engine with mutmut-style line change highlighting.
    
    Key enhancements over base version:
    - Tracks mutation locations (line/column)
    - Generates detailed diffs
    - Provides colored terminal output
    - Supports mutation IDs for tracking
    """
    
    def __init__(self, use_colors: bool = True):
        self.templates = self._initialize_templates()
        self.stats = {"attempted": 0, "success": 0}
        self.use_colors = use_colors
        self._mutation_counter = 0
        self.colors = Colors(enabled=use_colors)
    
    def _next_mutation_id(self) -> str:
        """Generate unique mutation ID."""
        self._mutation_counter += 1
        return f"mutant_{self._mutation_counter:04d}"
    
    def list_mutations(self) -> List[str]:
        """List all available mutation patterns with their indices."""
        return [f"{i}: {t.name}" for i, t in enumerate(self.templates)]
    
    def get_mutation_name(self, index: int) -> Optional[str]:
        """Get mutation name by index."""
        if 0 <= index < len(self.templates):
            return self.templates[index].name
        return None
    
    def get_mutation_index(self, name: str) -> Optional[int]:
        """Get mutation index by name."""
        for i, t in enumerate(self.templates):
            if t.name == name:
                return i
        return None
    
    def mutate(self, code: str, mutations: Optional[List[int]] = None, 
               compute_diff: bool = True,
               line_range: Optional[Tuple[int, int]] = None,
               coverage_percent: Optional[float] = None) -> List[MutationResult]:
        """
        Apply mutations to code with location tracking.
        
        Args:
            code: Python source code to mutate
            mutations: List of mutation indices to apply, or None for all applicable
            compute_diff: Whether to compute detailed diffs
            line_range: Optional (start_line, end_line) tuple to limit mutations.
                        Lines are 1-indexed. Only mutations within this range are applied.
                        Example: (1, 5) = only mutate lines 1-5
            coverage_percent: Optional float 0-100 to mutate only a percentage of lines.
                              Example: 50.0 = only mutate the first 50% of lines
                              If both line_range and coverage_percent are given, line_range takes precedence.
            
        Returns:
            List of MutationResult objects with location and diff info
        
        Examples:
            # Mutate only the first 5 lines
            engine.mutate(code, line_range=(1, 5))
            
            # Mutate only the first 50% of the code
            engine.mutate(code, coverage_percent=50.0)
            
            # Mutate lines 10-20 with specific mutations
            engine.mutate(code, mutations=[24, 25, 28], line_range=(10, 20))
        """
        # Calculate effective line range
        total_lines = len(code.splitlines())
        
        if line_range is not None:
            effective_start, effective_end = line_range
        elif coverage_percent is not None:
            effective_start = 1
            effective_end = max(1, int(total_lines * (coverage_percent / 100.0)))
        else:
            effective_start = 1
            effective_end = total_lines
        
        # Store for filtering
        self._mutation_line_range = (effective_start, effective_end)
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [MutationResult(
                original_code=code,
                mutated_code=code,
                pattern_name="parse_error",
                is_valid=False,
                validation_errors=[f"Failed to parse: {e}"]
            )]
        
        # Determine which mutations to apply
        if mutations is None:
            indices = [i for i, t in enumerate(self.templates) if t.precondition_checker(tree)]
        else:
            indices = [i for i in mutations if 0 <= i < len(self.templates)]
        
        results = []
        for idx in indices:
            template = self.templates[idx]
            
            if not template.precondition_checker(tree):
                results.append(MutationResult(
                    original_code=code,
                    mutated_code=code,
                    pattern_name=template.name,
                    is_valid=False,
                    validation_errors=["Precondition not met"]
                ))
                continue
            
            self.stats["attempted"] += 1
            try:
                mutated_code, location = template.transformer(code, tree)
                
                # Check if mutation is within the allowed line range
                if location is not None:
                    if not (effective_start <= location.line <= effective_end):
                        results.append(MutationResult(
                            original_code=code,
                            mutated_code=code,
                            pattern_name=template.name,
                            is_valid=False,
                            validation_errors=[f"Outside line range ({effective_start}-{effective_end}), mutation at line {location.line}"]
                        ))
                        continue
                
                if mutated_code.strip() == code.strip():
                    results.append(MutationResult(
                        original_code=code,
                        mutated_code=code,
                        pattern_name=template.name,
                        is_valid=False,
                        validation_errors=["No changes made"]
                    ))
                    continue
                
                # AST-normalized equivalence check: catch mutations where the
                # only "differences" come from ast.unparse reformatting (e.g.
                # collapsing multi-line imports, changing quote styles, removing
                # comments).  Normalize both through the same round-trip and
                # compare the canonical forms.
                try:
                    normalized_original = ast.unparse(ast.parse(code))
                    normalized_mutated  = ast.unparse(ast.parse(mutated_code))
                    if normalized_original == normalized_mutated:
                        results.append(MutationResult(
                            original_code=code,
                            mutated_code=code,
                            pattern_name=template.name,
                            is_valid=False,
                            validation_errors=["Equivalent mutant (AST-identical after normalization)"]
                        ))
                        continue
                except SyntaxError:
                    pass  # if either fails to parse, proceed normally
                
                # Validate syntax
                try:
                    ast.parse(mutated_code)
                    self.stats["success"] += 1
                    
                    # Compute diff if requested
                    diff = None
                    if compute_diff:
                        diff = DiffGenerator.compute(code, mutated_code)
                        # Infer location from diff if not provided
                        if location is None and diff.changed_lines:
                            location = MutationLocation(
                                line=diff.changed_lines[0],
                                column=0
                            )
                            # Re-check line range if we just inferred location
                            if not (effective_start <= location.line <= effective_end):
                                results.append(MutationResult(
                                    original_code=code,
                                    mutated_code=code,
                                    pattern_name=template.name,
                                    is_valid=False,
                                    validation_errors=[f"Outside line range ({effective_start}-{effective_end}), mutation at line {location.line}"]
                                ))
                                continue
                    
                    results.append(MutationResult(
                        original_code=code,
                        mutated_code=mutated_code,
                        pattern_name=template.name,
                        is_valid=True,
                        location=location,
                        diff=diff,
                        mutation_id=self._next_mutation_id(),
                        description=self._generate_description(template.name, diff, location, code, mutated_code)
                    ))
                except SyntaxError as e:
                    results.append(MutationResult(
                        original_code=code,
                        mutated_code=mutated_code,
                        pattern_name=template.name,
                        is_valid=False,
                        validation_errors=[f"Syntax error: {e}"]
                    ))
                    
            except Exception as e:
                results.append(MutationResult(
                    original_code=code,
                    mutated_code=code,
                    pattern_name=template.name,
                    is_valid=False,
                    validation_errors=[f"Transform failed: {e}"]
                ))
        
        return results
    
    def mutate_one(self, code: str, mutation: int) -> Optional[MutationResult]:
        """Apply a single mutation by index."""
        if not (0 <= mutation < len(self.templates)):
            return None
        results = self.mutate(code, [mutation])
        return results[0] if results else None
    
    def get_applicable(self, code: str) -> List[int]:
        """Get indices of mutations applicable to this code."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        return [i for i, t in enumerate(self.templates) if t.precondition_checker(tree)]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get mutation statistics."""
        rate = self.stats["success"] / self.stats["attempted"] if self.stats["attempted"] > 0 else 0
        return {**self.stats, "success_rate": rate}
    
    # =========================================================================
    # DESCRIPTION GENERATION
    # =========================================================================
    
    # Map pattern names to human-friendly category labels
    _PATTERN_DESCRIPTIONS: Dict[str, str] = {
        "variable_renaming":           "Renamed a variable",
        "dead_code_insertion":         "Inserted unreachable dead code",
        "boolean_rewriting":           "Rewrote a boolean expression",
        "arithmetic_add_zero":         "Added + 0 to an arithmetic expression (identity)",
        "arithmetic_zero_add":         "Prepended 0 + to an arithmetic expression (identity)",
        "arithmetic_sub_zero":         "Added - 0 to an arithmetic expression (identity)",
        "arithmetic_mul_one":          "Appended * 1 to an arithmetic expression (identity)",
        "arithmetic_one_mul":          "Prepended 1 * to an arithmetic expression (identity)",
        "arithmetic_div_one":          "Appended / 1 to an arithmetic expression (identity)",
        "arithmetic_pow_one":          "Appended ** 1 to an arithmetic expression (identity)",
        "arithmetic_double_neg":       "Applied double negation --x (identity)",
        "arithmetic_unary_pos":        "Prepended unary + to an expression (identity)",
        "constant_extraction":         "Extracted a constant into a named variable",
        "if_else_negation":            "Negated an if/else condition and swapped branches",
        "comment_insertion":           "Inserted a comment",
        "for_to_while":               "Converted a for-loop to a while-loop",
        "list_comp_to_loop":          "Converted a list comprehension to a for-loop",
        "lambda_to_def":              "Converted a lambda to a named function",
        "early_return_elimination":    "Eliminated an early return statement",
        "swap_binary_operands":        "Swapped operands of a commutative binary op",
        "inline_variable":             "Inlined a single-use variable",
        "extract_variable":            "Extracted a complex expression into a variable",
        "loop_unrolling":              "Unrolled a small loop",
        "off_by_one":                  "Introduced an off-by-one error in loop range",
        "arithmetic_op_replacement":   "Replaced an arithmetic operator",
        "logical_op_replacement":      "Replaced a logical operator (and ↔ or)",
        "remove_function_call":        "Removed a function call",
        "statement_deletion":          "Deleted a statement",
        "relational_op_replacement":   "Replaced a relational/comparison operator",
        "relational_op_all":           "Replaced a relational op (all variants)",
        "power_op_replacement":        "Replaced the ** power operator",
        "bitshift_op_replacement":     "Replaced a bit-shift operator (<< ↔ >>)",
        "bitwise_op_replacement":      "Replaced a bitwise operator (& ↔ | ↔ ^)",
        "remove_not":                  "Removed a `not` operator",
        "negate_unary":                "Negated a unary operator (+x ↔ -x)",
        "is_op_replacement":           "Replaced `is` with `is not` (or vice versa)",
        "in_op_replacement":           "Replaced `in` with `not in` (or vice versa)",
        "bool_constant_swap":          "Swapped a boolean constant (True ↔ False)",
        "zero_one_swap":               "Swapped a numeric literal (0 ↔ 1)",
        "empty_list_mutation":         "Replaced [] with [None]",
        "empty_dict_mutation":         "Replaced {} with {None: None}",
        "empty_tuple_mutation":        "Replaced () with (None,)",
        "if_true_to_false":            "Replaced if-condition with False",
        "remove_if_body":              "Replaced if-body with `pass`",
        "remove_else_body":            "Replaced else-body with `pass`",
        "while_to_false":              "Replaced while-condition with False",
        "for_to_empty":                "Replaced for-iterable with empty (no iterations)",
        "return_to_none":              "Changed return value to None",
        "return_none_to_one":          "Changed `return None` to `return 1`",
        "remove_raise":                "Removed a raise statement",
        "remove_except_body":          "Removed except handler body (replaced with pass)",
        "remove_break":                "Removed a break statement",
        "remove_continue":             "Removed a continue statement",
        "len_check_to_false":          "Replaced len() truth check with False",
        "len_eq_zero_to_true":         "Replaced len(x)==0 with True",
        "len_gt_zero_to_false":        "Replaced len(x)>0 with False",
    }
    
    @staticmethod
    def _is_type_union(node: ast.BinOp) -> bool:
        """
        Return True if a BinOp node looks like a PEP 604 type union (X | Y).
        
        In Python 3.10+ type annotations, `str | None` becomes
        BinOp(op=BitOr) in the AST.  These should NOT be mutated by
        swap_binary_operands or bitwise_op_replacement because swapping
        or changing the operator produces semantically equivalent or
        nonsensical type hints, not real behavioural mutations.
        """
        if not isinstance(node.op, ast.BitOr):
            return False
        
        def _is_type_like(n):
            """Check if a node looks like a type expression."""
            if isinstance(n, ast.Name):          # str, int, MyClass
                return True
            if isinstance(n, ast.Constant) and n.value is None:  # None
                return True
            if isinstance(n, ast.Subscript):     # List[int], Optional[str]
                return True
            if isinstance(n, ast.Attribute):     # typing.Optional
                return True
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
                return True                      # chained: int | str | None
            return False
        
        return _is_type_like(node.left) and _is_type_like(node.right)

    @staticmethod
    def _extract_original_at_line(original_code: str, target_line: int) -> str:
        """
        Extract the meaningful code at target_line from the original source.
        
        Returns a trimmed snippet of the line(s) at the mutation site.
        This is always reliable because we read from the un-reformatted original.
        """
        lines = original_code.splitlines()
        idx = target_line - 1  # 0-indexed
        if idx < 0 or idx >= len(lines):
            return ""
        
        snippet = lines[idx].strip()
        
        # If the line is very short (e.g. just a closing bracket), include
        # the next non-empty line too for more context
        if len(snippet) < 10 and idx + 1 < len(lines):
            next_line = lines[idx + 1].strip()
            if next_line:
                snippet = f"{snippet} {next_line}"
        
        return snippet

    def _generate_description(self, pattern_name: str, diff: Optional[MutationDiff],
                               location: Optional[MutationLocation],
                               original_code: str = "", mutated_code: str = "") -> str:
        """
        Build a concise, human-readable description of a mutation.
        
        Uses the ORIGINAL source line at the mutation site for context,
        since the mutated code is reformatted by ast.unparse and unreliable
        for line-by-line comparison.
        
        Examples:
            "Line 135: Removed a raise statement — `raise ValueError(...)`"
            "Line 168: Replaced a logical operator — `isinstance(o, ...) and o.value == ...`"
            "Line 95: Negated a unary operator — `] = -1,`"
        """
        parts: List[str] = []
        
        # WHERE: line number
        if location:
            parts.append(f"Line {location.line}")
        
        # WHAT: friendly pattern description
        friendly = self._PATTERN_DESCRIPTIONS.get(pattern_name, pattern_name.replace("_", " ").title())
        parts.append(friendly)
        
        # CONTEXT: the original code at the mutation site (always reliable)
        if location and original_code:
            snippet = self._extract_original_at_line(original_code, location.line)
            if snippet:
                if len(snippet) > 60:
                    snippet = snippet[:57] + "..."
                parts.append(f"`{snippet}`")
        
        # Join: "Line 135: Removed a raise statement — `raise ValueError(...)`"
        if len(parts) >= 3:
            return f"{parts[0]}: {parts[1]} — {parts[2]}"
        elif len(parts) == 2:
            return f"{parts[0]}: {parts[1]}"
        elif len(parts) == 1:
            return parts[0]
        return pattern_name
    
    def _unparse(self, tree: ast.AST) -> str:
        """Safely unparse AST tree to source code."""
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    
    # =========================================================================
    # DISPLAY METHODS
    # =========================================================================
    
    def show_mutation(self, result: MutationResult, context_lines: int = 3) -> str:
        """
        Display a mutation result with clear human-readable description.
        
        Example output:
        ┌─ mutant_0001: arithmetic_op_replacement at L5:8
        │  Line 5: Replaced an arithmetic operator — changed `a + b` to `a - b`
        │
        │  3 │ def add(a, b):
        │  4 │     c = a + b
        │  5 │-    return a + b
        │  5 │+    return a - b
        │  6 │
        │
        └─ Status: ✓ Valid
        """
        lines = []
        c = COLORS
        
        # Header
        loc_str = f" at {result.location}" if result.location else ""
        mid = result.mutation_id or "unnamed"
        lines.append(f"{c.BOLD}┌─ {mid}: {result.pattern_name}{loc_str}{c.RESET}")
        
        # Description — the key improvement
        if result.description:
            lines.append(f"│  {c.CYAN} {result.description}{c.RESET}")
        
        lines.append("│")
        
        # Show diff with line numbers
        if result.diff:
            diff_display = self._format_numbered_diff(result, context_lines)
            for line in diff_display.split('\n'):
                lines.append(f"│  {line}")
        else:
            lines.append(f"│  {c.DIM}(no diff available){c.RESET}")
        
        lines.append("│")
        
        # Status
        status = f"{c.GREEN}✓ Valid{c.RESET}" if result.is_valid else f"{c.RED}✗ Invalid: {', '.join(result.validation_errors)}{c.RESET}"
        lines.append(f"└─ Status: {status}")
        
        return '\n'.join(lines)
    
    def _format_numbered_diff(self, result: MutationResult, context_lines: int = 3) -> str:
        """Format diff with line numbers like mutmut."""
        if not result.diff:
            return ""
        
        original_lines = result.original_code.splitlines()
        mutated_lines = result.mutated_code.splitlines()
        
        # Find the changed region
        changed = result.diff.changed_lines
        if not changed:
            return ""
        
        first_change = min(changed)
        last_change = max(changed)
        
        # Calculate display range with context
        start_line = max(1, first_change - context_lines)
        end_line = min(len(original_lines), last_change + context_lines)
        
        c = COLORS
        output = []
        
        # Get detailed changes using SequenceMatcher
        matcher = difflib.SequenceMatcher(None, original_lines, mutated_lines)
        
        # Track which original lines are deleted/replaced
        deleted_lines = set()
        replaced_lines = {}  # original_idx -> new_content
        inserted_after = {}  # original_idx -> [new_lines]
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                for i in range(i1, i2):
                    deleted_lines.add(i)
                    if j1 + (i - i1) < j2:
                        replaced_lines[i] = mutated_lines[j1 + (i - i1)]
            elif tag == 'delete':
                for i in range(i1, i2):
                    deleted_lines.add(i)
            elif tag == 'insert':
                key = i1 - 1 if i1 > 0 else 0
                inserted_after.setdefault(key, []).extend(mutated_lines[j1:j2])
        
        # Format output
        line_width = len(str(end_line))
        
        for i in range(start_line - 1, end_line):
            line_num = i + 1  # 1-indexed
            line_num_str = str(line_num).rjust(line_width)
            
            if i in deleted_lines:
                # Show deleted line
                content = original_lines[i] if i < len(original_lines) else ""
                output.append(f"{c.RED}{line_num_str} │- {content}{c.RESET}")
                
                # Show replacement if exists
                if i in replaced_lines:
                    output.append(f"{c.GREEN}{line_num_str} │+ {replaced_lines[i]}{c.RESET}")
            else:
                # Show unchanged context line
                content = original_lines[i] if i < len(original_lines) else ""
                output.append(f"{c.DIM}{line_num_str} │  {content}{c.RESET}")
            
            # Show insertions after this line
            if i in inserted_after:
                for new_line in inserted_after[i]:
                    output.append(f"{c.GREEN}{''.rjust(line_width)} │+ {new_line}{c.RESET}")
        
        return '\n'.join(output)
    
    def show_all_mutations(self, results: List[MutationResult], 
                          only_valid: bool = False,
                          context_lines: int = 2) -> str:
        """Display all mutation results."""
        filtered = [r for r in results if r.is_valid] if only_valid else results
        
        output = []
        output.append(f"\n{COLORS.BOLD}{'='*60}")
        output.append(f"MUTATION RESULTS ({len(filtered)} mutations)")
        output.append(f"{'='*60}{COLORS.RESET}\n")
        
        for result in filtered:
            output.append(self.show_mutation(result, context_lines))
            output.append("")
        
        # Summary
        valid_count = sum(1 for r in results if r.is_valid)
        output.append(f"\n{COLORS.BOLD}Summary:{COLORS.RESET}")
        output.append(f"  Total: {len(results)}, Valid: {valid_count}, Invalid: {len(results) - valid_count}")
        
        return '\n'.join(output)
    
    # =========================================================================
    # TEMPLATE INITIALIZATION (same mutations as original)
    # =========================================================================
    
    def _initialize_templates(self) -> List[TemplateMutation]:
        """Initialize mutation patterns with location tracking."""
        return [
            # 0-2: Basic mutations
            TemplateMutation("variable_renaming", self._has_variables, self._rename_variable),
            TemplateMutation("dead_code_insertion", lambda _: True, self._insert_dead_code),
            TemplateMutation("boolean_rewriting", self._has_boolean_expr, self._rewrite_boolean),
            
            # 3-11: Arithmetic identities
            TemplateMutation("arithmetic_add_zero", self._has_arithmetic, self._make_arithmetic_identity(0)),
            TemplateMutation("arithmetic_zero_add", self._has_arithmetic, self._make_arithmetic_identity(1)),
            TemplateMutation("arithmetic_sub_zero", self._has_arithmetic, self._make_arithmetic_identity(2)),
            TemplateMutation("arithmetic_mul_one", self._has_arithmetic, self._make_arithmetic_identity(3)),
            TemplateMutation("arithmetic_one_mul", self._has_arithmetic, self._make_arithmetic_identity(4)),
            TemplateMutation("arithmetic_div_one", self._has_arithmetic, self._make_arithmetic_identity(5)),
            TemplateMutation("arithmetic_pow_one", self._has_arithmetic, self._make_arithmetic_identity(6)),
            TemplateMutation("arithmetic_double_neg", self._has_arithmetic, self._make_arithmetic_identity(7)),
            TemplateMutation("arithmetic_unary_pos", self._has_arithmetic, self._make_arithmetic_identity(8)),
            
            # 12-22: Refactoring mutations
            TemplateMutation("constant_extraction", self._has_literals, self._extract_constant),
            TemplateMutation("if_else_negation", self._has_if_else, self._negate_if_else),
            TemplateMutation("comment_insertion", lambda _: True, self._add_comment),
            TemplateMutation("for_to_while", self._has_for_range, self._for_to_while),
            TemplateMutation("list_comp_to_loop", self._has_list_comp, self._list_comp_to_loop),
            TemplateMutation("lambda_to_def", self._has_lambda, self._lambda_to_def),
            TemplateMutation("early_return_elimination", self._has_early_return, self._eliminate_early_return),
            TemplateMutation("swap_binary_operands", self._has_commutative_binop, self._swap_binary_operands),
            TemplateMutation("inline_variable", self._has_single_use_var, self._inline_variable),
            TemplateMutation("extract_variable", self._has_complex_expr, self._extract_variable),
            TemplateMutation("loop_unrolling", self._has_small_range_loop, self._unroll_loop),
            
            # 23-29: Core semantic-changing mutations
            TemplateMutation("off_by_one", self._has_for_range, self._off_by_one),
            TemplateMutation("arithmetic_op_replacement", self._has_binop, self._replace_arithmetic_op),
            TemplateMutation("logical_op_replacement", self._has_logical_op, self._replace_logical_op),
            TemplateMutation("remove_function_call", self._has_removable_call, self._remove_function_call),
            TemplateMutation("statement_deletion", self._has_deletable_stmt, self._delete_statement),
            TemplateMutation("relational_op_replacement", self._has_relational_op, self._replace_relational_op),
            TemplateMutation("relational_op_all", self._has_relational_op, self._replace_relational_op_all),
            
            # 30-55: Additional mutmut-style mutations
            TemplateMutation("power_op_replacement", self._has_power_op, self._replace_power_op),
            TemplateMutation("bitshift_op_replacement", self._has_bitshift_op, self._replace_bitshift_op),
            TemplateMutation("bitwise_op_replacement", self._has_bitwise_op, self._replace_bitwise_op),
            TemplateMutation("remove_not", self._has_not_op, self._remove_not),
            TemplateMutation("negate_unary", self._has_unary_op, self._negate_unary),
            TemplateMutation("is_op_replacement", self._has_is_op, self._replace_is_op),
            TemplateMutation("in_op_replacement", self._has_in_op, self._replace_in_op),
            TemplateMutation("bool_constant_swap", self._has_bool_constant, self._swap_bool_constant),
            TemplateMutation("zero_one_swap", self._has_zero_or_one, self._swap_zero_one),
            TemplateMutation("empty_list_mutation", self._has_empty_list, self._mutate_empty_list),
            TemplateMutation("empty_dict_mutation", self._has_empty_dict, self._mutate_empty_dict),
            TemplateMutation("empty_tuple_mutation", self._has_empty_tuple, self._mutate_empty_tuple),
            TemplateMutation("if_true_to_false", self._has_if_stmt, self._if_cond_to_false),
            TemplateMutation("remove_if_body", self._has_if_stmt, self._remove_if_body),
            TemplateMutation("remove_else_body", self._has_else_block, self._remove_else_body),
            TemplateMutation("while_to_false", self._has_while_stmt, self._while_cond_to_false),
            TemplateMutation("for_to_empty", self._has_for_stmt, self._for_to_empty_iter),
            TemplateMutation("return_to_none", self._has_return_value, self._return_to_none),
            TemplateMutation("return_none_to_one", self._has_return_none, self._return_none_to_one),
            TemplateMutation("remove_raise", self._has_raise, self._remove_raise),
            TemplateMutation("remove_except_body", self._has_try_except, self._remove_except_body),
            TemplateMutation("remove_break", self._has_break, self._remove_break),
            TemplateMutation("remove_continue", self._has_continue, self._remove_continue),
            TemplateMutation("len_check_to_false", self._has_len_check, self._len_check_to_false),
            TemplateMutation("len_eq_zero_to_true", self._has_len_eq_zero, self._len_eq_zero_to_true),
            TemplateMutation("len_gt_zero_to_false", self._has_len_gt_zero, self._len_gt_zero_to_false),
        ]
    
    def _make_arithmetic_identity(self, identity_type: int):
        """Factory for arithmetic identity transformers."""
        def transformer(code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
            return self._apply_arithmetic_identity(code, tree, identity_type)
        return transformer
    
    # =========================================================================
    # PRECONDITION CHECKERS (inherited from original)
    # =========================================================================
    
    def _has_variables(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                return True
        return False
    
    def _has_boolean_expr(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.BoolOp) for n in ast.walk(tree))
    
    def _has_arithmetic(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                if isinstance(node.value, (ast.Name, ast.Constant)):
                    return True
        return False
    
    def _has_literals(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if node.value not in [0, 1, -1]:
                    return True
        return False
    
    def _has_if_else(self, tree: ast.AST) -> bool:
        all_ifs = [n for n in ast.walk(tree) if isinstance(n, ast.If)]
        elif_nodes = set()
        for node in all_ifs:
            for item in node.orelse:
                if isinstance(item, ast.If):
                    elif_nodes.add(id(item))
        for node in all_ifs:
            if id(node) not in elif_nodes and node.orelse:
                if not any(isinstance(item, ast.If) for item in node.orelse):
                    return True
        return False
    
    def _has_for_range(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                if isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                    if 1 <= len(node.iter.args) <= 3:
                        return True
        return False
    
    def _has_list_comp(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp):
                if len(node.targets) == 1:
                    comp = node.value
                    if len(comp.generators) == 1 and not comp.generators[0].ifs:
                        return True
        return False
    
    def _has_lambda(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    return True
        return False
    
    def _has_early_return(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and len(node.body) >= 2:
                if not isinstance(node.body[-1], ast.Return):
                    continue
                for i, stmt in enumerate(node.body[:-1]):
                    if isinstance(stmt, ast.If):
                        if (len(stmt.body) == 1 and 
                            isinstance(stmt.body[0], ast.Return) and
                            not stmt.orelse):
                            return True
        return False
    
    def _has_commutative_binop(self, tree: ast.AST) -> bool:
        commutative_ops = (ast.Add, ast.Mult, ast.Eq, ast.NotEq, ast.BitAnd, ast.BitOr, ast.BitXor)
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, commutative_ops):
                return True
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    return True
        return False
    
    def _has_single_use_var(self, tree: ast.AST) -> bool:
        definition_counts = {}
        usages = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                if isinstance(node.targets[0], ast.Name):
                    var_name = node.targets[0].id
                    definition_counts[var_name] = definition_counts.get(var_name, 0) + 1
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                usages[node.id] = usages.get(node.id, 0) + 1
        for var_name, def_count in definition_counts.items():
            if def_count == 1 and usages.get(var_name, 0) == 1:
                return True
        return False
    
    def _has_complex_expr(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp):
                if isinstance(node.left, ast.BinOp) or isinstance(node.right, ast.BinOp):
                    return True
            if isinstance(node, ast.Call) and node.args:
                return True
        return False
    
    def _has_small_range_loop(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                if isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                    if len(node.iter.args) == 1:
                        arg = node.iter.args[0]
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                            if 2 <= arg.value <= 4:
                                return True
        return False
    
    def _has_binop(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.BinOp) for n in ast.walk(tree))
    
    def _has_logical_op(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.BoolOp):
                return True
            if isinstance(node, ast.Compare):
                return True
        return False
    
    def _has_removable_call(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                return True
        return False
    
    def _has_deletable_stmt(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef)):
                if len(node.body) >= 2:
                    return True
        return False
    
    def _has_relational_op(self, tree: ast.AST) -> bool:
        relational_ops = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, relational_ops):
                        return True
        return False
    
    def _has_power_op(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) for n in ast.walk(tree))
    
    def _has_bitshift_op(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.BinOp) and isinstance(n.op, (ast.LShift, ast.RShift)) for n in ast.walk(tree))
    
    def _has_bitwise_op(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.BinOp) and isinstance(n.op, (ast.BitAnd, ast.BitOr, ast.BitXor)) for n in ast.walk(tree))
    
    def _has_not_op(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) for n in ast.walk(tree))
    
    def _has_unary_op(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)) for n in ast.walk(tree))
    
    def _has_is_op(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, (ast.Is, ast.IsNot)):
                        return True
        return False
    
    def _has_in_op(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, (ast.In, ast.NotIn)):
                        return True
        return False
    
    def _has_bool_constant(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, bool):
                return True
        return False
    
    def _has_zero_or_one(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in (0, 1):
                if isinstance(node.value, int) and not isinstance(node.value, bool):
                    return True
        return False
    
    def _has_empty_list(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.List) and len(n.elts) == 0 for n in ast.walk(tree))
    
    def _has_empty_dict(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Dict) and len(n.keys) == 0 for n in ast.walk(tree))
    
    def _has_empty_tuple(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Tuple) and len(n.elts) == 0 for n in ast.walk(tree))
    
    def _has_if_stmt(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.If) for n in ast.walk(tree))
    
    def _has_else_block(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and node.orelse:
                if not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
                    return True
        return False
    
    def _has_while_stmt(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.While) for n in ast.walk(tree))
    
    def _has_for_stmt(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.For) for n in ast.walk(tree))
    
    def _has_return_value(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Return) and node.value is not None:
                if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                    return True
        return False
    
    def _has_return_none(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Return):
                if node.value is None:
                    return True
                if isinstance(node.value, ast.Constant) and node.value.value is None:
                    return True
        return False
    
    def _has_raise(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Raise) for n in ast.walk(tree))
    
    def _has_try_except(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Try) and n.handlers for n in ast.walk(tree))
    
    def _has_break(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Break) for n in ast.walk(tree))
    
    def _has_continue(self, tree: ast.AST) -> bool:
        return any(isinstance(n, ast.Continue) for n in ast.walk(tree))
    
    def _has_len_check(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test = node.test
                if isinstance(test, ast.Call):
                    if isinstance(test.func, ast.Name) and test.func.id == 'len':
                        return True
        return False
    
    def _has_len_eq_zero(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                if isinstance(node.ops[0], ast.Eq):
                    if isinstance(node.left, ast.Call):
                        if isinstance(node.left.func, ast.Name) and node.left.func.id == 'len':
                            if len(node.comparators) == 1:
                                comp = node.comparators[0]
                                if isinstance(comp, ast.Constant) and comp.value == 0:
                                    return True
        return False
    
    def _has_len_gt_zero(self, tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                if isinstance(node.ops[0], ast.Gt):
                    if isinstance(node.left, ast.Call):
                        if isinstance(node.left.func, ast.Name) and node.left.func.id == 'len':
                            if len(node.comparators) == 1:
                                comp = node.comparators[0]
                                if isinstance(comp, ast.Constant) and comp.value == 0:
                                    return True
        return False
    
    # =========================================================================
    # TRANSFORMERS WITH LOCATION TRACKING
    # =========================================================================
    
    def _rename_variable(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Rename a random variable with location tracking."""
        class Collector(ast.NodeVisitor):
            def __init__(self):
                self.vars = []
            def visit_Name(self, node):
                if isinstance(node.ctx, ast.Store):
                    self.vars.append((node.id, node.lineno, node.col_offset))
                self.generic_visit(node)
        
        collector = Collector()
        collector.visit(tree)
        
        builtins = {'print', 'len', 'range', 'str', 'int', 'list', 'dict', 'set', 'tuple'}
        renamable = [(v, ln, co) for v, ln, co in collector.vars 
                     if not v.startswith('_') and v not in builtins]
        
        if not renamable:
            return code, None
        
        old, line, col = random.choice(renamable)
        new = f"var_{random.randint(1000, 9999)}"
        location = MutationLocation(line=line, column=col)
        
        class Renamer(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id == old:
                    node.id = new
                return node
        
        new_tree = Renamer().visit(copy.deepcopy(tree))
        return self._unparse(new_tree), location
    
    def _insert_dead_code(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Insert dead code with location tracking."""
        class Inserter(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_Module(self, node):
                if not self.done and node.body:
                    dead = ast.If(test=ast.Constant(False), body=[ast.Pass()], orelse=[])
                    pos = random.randint(0, len(node.body))
                    node.body.insert(pos, dead)
                    self.done = True
                    # Location is line of first statement or 1
                    if node.body and hasattr(node.body[0], 'lineno'):
                        self.location = MutationLocation(line=node.body[0].lineno, column=0)
                    else:
                        self.location = MutationLocation(line=1, column=0)
                return self.generic_visit(node)
        
        inserter = Inserter()
        new_tree = inserter.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), inserter.location
    
    def _rewrite_boolean(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Apply De Morgan's law with location tracking."""
        class Rewriter(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_BoolOp(self, node):
                if not self.done:
                    not_vals = [ast.UnaryOp(op=ast.Not(), operand=v) for v in node.values]
                    if isinstance(node.op, ast.And):
                        inner = ast.BoolOp(op=ast.Or(), values=not_vals)
                    else:
                        inner = ast.BoolOp(op=ast.And(), values=not_vals)
                    self.done = True
                    self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                    return ast.UnaryOp(op=ast.Not(), operand=inner)
                return self.generic_visit(node)
        
        rewriter = Rewriter()
        new_tree = rewriter.visit(copy.deepcopy(tree))
        
        # If no rewrite was done, return original code unchanged
        if not rewriter.done:
            return code, None
        
        return self._unparse(new_tree), rewriter.location
    
    def _apply_arithmetic_identity(self, code: str, tree: ast.AST, 
                                   identity_type: int) -> Tuple[str, Optional[MutationLocation]]:
        """Apply arithmetic identity with location tracking."""
        class Adder(ast.NodeTransformer):
            def __init__(self, id_type: int):
                self.done = False
                self.identity_type = id_type
                self.location = None
            
            def _apply_identity(self, value_node):
                t = self.identity_type
                if t == 0:  # x + 0
                    return ast.BinOp(left=value_node, op=ast.Add(), right=ast.Constant(0))
                elif t == 1:  # 0 + x
                    return ast.BinOp(left=ast.Constant(0), op=ast.Add(), right=value_node)
                elif t == 2:  # x - 0
                    return ast.BinOp(left=value_node, op=ast.Sub(), right=ast.Constant(0))
                elif t == 3:  # x * 1
                    return ast.BinOp(left=value_node, op=ast.Mult(), right=ast.Constant(1))
                elif t == 4:  # 1 * x
                    return ast.BinOp(left=ast.Constant(1), op=ast.Mult(), right=value_node)
                elif t == 5:  # x / 1
                    return ast.BinOp(left=value_node, op=ast.Div(), right=ast.Constant(1))
                elif t == 6:  # x ** 1
                    return ast.BinOp(left=value_node, op=ast.Pow(), right=ast.Constant(1))
                elif t == 7:  # --x
                    return ast.UnaryOp(op=ast.USub(), 
                                       operand=ast.UnaryOp(op=ast.USub(), operand=value_node))
                elif t == 8:  # +x
                    return ast.UnaryOp(op=ast.UAdd(), operand=value_node)
                return value_node
            
            def visit_Assign(self, node):
                if not self.done and len(node.targets) == 1:
                    if isinstance(node.value, (ast.Name, ast.Constant)):
                        node.value = self._apply_identity(node.value)
                        self.done = True
                        self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                return node
        
        adder = Adder(identity_type)
        new_tree = adder.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), adder.location

    def _extract_constant(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Extract a numeric literal to a constant."""
        literals = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if node.value not in [0, 1, -1]:
                    literals.append((node.value, node.lineno, node.col_offset))
        
        if not literals:
            return code, None
        
        value, line, col = random.choice(literals)
        name = f"CONST_{random.randint(1000, 9999)}"
        location = MutationLocation(line=line, column=col)
        
        class Extractor(ast.NodeTransformer):
            def __init__(self):
                self.done = False
            def visit_Constant(self, node):
                if not self.done and node.value == value:
                    self.done = True
                    return ast.Name(id=name, ctx=ast.Load())
                return node
        
        new_tree = Extractor().visit(copy.deepcopy(tree))
        const_def = ast.Assign(
            targets=[ast.Name(id=name, ctx=ast.Store())],
            value=ast.Constant(value=value)
        )
        new_tree.body.insert(0, const_def)
        return self._unparse(new_tree), location
    
    def _negate_if_else(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Negate if condition and swap branches."""
        class Negator(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_If(self, node):
                if not self.done and node.orelse:
                    if not any(isinstance(i, ast.If) for i in node.orelse):
                        new_test = ast.UnaryOp(op=ast.Not(), operand=node.test)
                        result = ast.If(test=new_test, body=node.orelse, orelse=node.body)
                        self.done = True
                        self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                        return result
                return self.generic_visit(node)
        
        negator = Negator()
        new_tree = negator.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), negator.location
    
    def _add_comment(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Add a comment to the code."""
        comments = ["# Mutation applied", "# Semantically equivalent", "# Transformed code"]
        lines = code.split('\n')
        pos = random.randint(0, len(lines))
        lines.insert(pos, random.choice(comments))
        return '\n'.join(lines), MutationLocation(line=pos + 1, column=0)
    
    # Simplified stubs for remaining transformers - they follow the same pattern
    # Each returns (mutated_code, location) tuple
    
    def _for_to_while(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Convert for-range to while loop."""
        location = None
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                if isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                    location = MutationLocation(line=node.lineno, column=node.col_offset)
                    break
        
        # Use original transformer logic here (abbreviated for space)
        class Transformer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
            def visit_For(self, node):
                if self.done:
                    return node
                if isinstance(node.iter, ast.Call):
                    if isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                        args = node.iter.args
                        if not (1 <= len(args) <= 3):
                            return self.generic_visit(node)
                        var = node.target.id if isinstance(node.target, ast.Name) else 'i'
                        if len(args) == 1:
                            start, end, step = ast.Constant(0), args[0], ast.Constant(1)
                        elif len(args) == 2:
                            start, end, step = args[0], args[1], ast.Constant(1)
                        else:
                            start, end, step = args[0], args[1], args[2]
                        init = ast.Assign(targets=[ast.Name(id=var, ctx=ast.Store())], value=start)
                        test = ast.Compare(left=ast.Name(id=var, ctx=ast.Load()), 
                                          ops=[ast.Lt()], comparators=[end])
                        inc = ast.AugAssign(target=ast.Name(id=var, ctx=ast.Store()), 
                                           op=ast.Add(), value=step)
                        while_node = ast.While(test=test, body=node.body + [inc], orelse=[])
                        self.done = True
                        return [init, while_node]
                return self.generic_visit(node)
            def visit_Module(self, node):
                new_body = []
                for stmt in node.body:
                    result = self.visit(stmt)
                    if isinstance(result, list):
                        new_body.extend(result)
                    else:
                        new_body.append(result)
                node.body = new_body
                return node
            def visit_FunctionDef(self, node):
                new_body = []
                for stmt in node.body:
                    result = self.visit(stmt)
                    if isinstance(result, list):
                        new_body.extend(result)
                    else:
                        new_body.append(result)
                node.body = new_body
                return node
        
        transformer = Transformer()
        new_tree = transformer.visit(copy.deepcopy(tree))
        
        # If no transformation was done, return original code unchanged
        if not transformer.done:
            return code, None
        
        ast.fix_missing_locations(new_tree)
        return self._unparse(new_tree), location
    
    def _list_comp_to_loop(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Convert list comprehension to for loop."""
        location = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp):
                location = MutationLocation(line=node.lineno, column=node.col_offset)
                break
        
        class Transformer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
            
            def visit_Assign(self, node):
                if self.done:
                    return node
                if isinstance(node.value, ast.ListComp) and len(node.targets) == 1:
                    comp = node.value
                    if len(comp.generators) == 1 and not comp.generators[0].ifs:
                        gen = comp.generators[0]
                        target = node.targets[0]
                        
                        init = ast.Assign(targets=[target], value=ast.List(elts=[], ctx=ast.Load()))
                        append = ast.Expr(value=ast.Call(
                            func=ast.Attribute(value=target, attr='append', ctx=ast.Load()),
                            args=[comp.elt],
                            keywords=[]
                        ))
                        loop = ast.For(target=gen.target, iter=gen.iter, body=[append], orelse=[])
                        self.done = True
                        return [init, loop]
                return node
            
            def visit_Module(self, node):
                new_body = []
                for stmt in node.body:
                    result = self.visit(stmt)
                    if isinstance(result, list):
                        new_body.extend(result)
                    else:
                        new_body.append(result)
                node.body = new_body
                return node
        
        transformer = Transformer()
        new_tree = transformer.visit(copy.deepcopy(tree))
        
        # If no transformation was done, return original code unchanged
        if not transformer.done:
            return code, None
        
        ast.fix_missing_locations(new_tree)
        return self._unparse(new_tree), location
    
    def _lambda_to_def(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Convert lambda to function definition."""
        location = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                location = MutationLocation(line=node.lineno, column=node.col_offset)
                break
        
        class Transformer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
            
            def visit_Assign(self, node):
                if self.done:
                    return node
                if isinstance(node.value, ast.Lambda) and len(node.targets) == 1:
                    if isinstance(node.targets[0], ast.Name):
                        name = node.targets[0].id
                        lam = node.value
                        func = ast.FunctionDef(
                            name=name,
                            args=lam.args,
                            body=[ast.Return(value=lam.body)],
                            decorator_list=[],
                            returns=None
                        )
                        self.done = True
                        return func
                return node
        
        transformer = Transformer()
        new_tree = transformer.visit(copy.deepcopy(tree))
        
        # If no transformation was done, return original code unchanged
        if not transformer.done:
            return code, None
        
        return self._unparse(new_tree), location
    
    def _eliminate_early_return(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Eliminate early return pattern."""
        class Transformer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            
            def visit_FunctionDef(self, node):
                if self.done or len(node.body) < 2:
                    return node
                
                if not isinstance(node.body[-1], ast.Return):
                    return node
                
                early_return_idx = None
                for i, stmt in enumerate(node.body[:-1]):
                    if isinstance(stmt, ast.If):
                        if (len(stmt.body) == 1 and 
                            isinstance(stmt.body[0], ast.Return) and
                            not stmt.orelse):
                            early_return_idx = i
                            self.location = MutationLocation(line=stmt.lineno, column=stmt.col_offset)
                            break
                
                if early_return_idx is None:
                    return node
                
                if_node = node.body[early_return_idx]
                early_return_value = if_node.body[0].value
                code_before = node.body[:early_return_idx]
                code_after = node.body[early_return_idx + 1:]
                
                var = 'result'
                
                def transform_returns(stmts):
                    new_stmts = []
                    for stmt in stmts:
                        if isinstance(stmt, ast.Return):
                            new_stmts.append(ast.Assign(
                                targets=[ast.Name(id=var, ctx=ast.Store())],
                                value=stmt.value if stmt.value else ast.Constant(None)
                            ))
                        elif isinstance(stmt, ast.If):
                            new_stmt = copy.deepcopy(stmt)
                            new_stmt.body = transform_returns(stmt.body)
                            if stmt.orelse:
                                new_stmt.orelse = transform_returns(stmt.orelse)
                            new_stmts.append(new_stmt)
                        else:
                            new_stmts.append(copy.deepcopy(stmt))
                    return new_stmts
                
                init = ast.Assign(
                    targets=[ast.Name(id=var, ctx=ast.Store())],
                    value=ast.Constant(None)
                )
                
                if_assign = ast.Assign(
                    targets=[ast.Name(id=var, ctx=ast.Store())],
                    value=early_return_value if early_return_value else ast.Constant(None)
                )
                
                else_body = transform_returns(code_after)
                if not else_body:
                    else_body = [ast.Pass()]
                
                new_if = ast.If(
                    test=if_node.test,
                    body=[if_assign],
                    orelse=else_body
                )
                
                new_ret = ast.Return(value=ast.Name(id=var, ctx=ast.Load()))
                node.body = code_before + [init, new_if, new_ret]
                self.done = True
                
                return node
        
        transformer = Transformer()
        new_tree = transformer.visit(copy.deepcopy(tree))
        
        # If no transformation was done, return original code unchanged
        if not transformer.done:
            return code, None
        
        return self._unparse(new_tree), transformer.location
    
    def _swap_binary_operands(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Swap binary operands with location tracking."""
        is_type_union = self._is_type_union
        class Swapper(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_BinOp(self, node):
                if not self.done:
                    commutative = (ast.Add, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
                    if isinstance(node.op, commutative) and not is_type_union(node):
                        node.left, node.right = node.right, node.left
                        self.done = True
                        self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                return self.generic_visit(node)
        
        swapper = Swapper()
        new_tree = swapper.visit(copy.deepcopy(tree))
        
        # If no swap was done, return original code unchanged
        if not swapper.done:
            return code, None
        
        return self._unparse(new_tree), swapper.location
    
    def _inline_variable(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Inline a single-use variable (defined exactly once, used exactly once)."""
        # First pass: count definitions and usages
        definition_counts = {}
        definitions = {}
        usages = {}
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                if isinstance(node.targets[0], ast.Name):
                    var_name = node.targets[0].id
                    definition_counts[var_name] = definition_counts.get(var_name, 0) + 1
                    if var_name not in definitions:
                        definitions[var_name] = (node.value, node.lineno, node.col_offset)
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                usages[node.id] = usages.get(node.id, 0) + 1
        
        # Find first variable that is defined EXACTLY ONCE and used EXACTLY ONCE
        target_var = None
        target_value = None
        location = None
        for var_name, (value, line, col) in definitions.items():
            if definition_counts.get(var_name, 0) == 1 and usages.get(var_name, 0) == 1:
                target_var = var_name
                target_value = value
                location = MutationLocation(line=line, column=col)
                break
        
        if not target_var:
            return code, None
        
        # Check if removing the definition would leave an empty block
        def is_only_stmt_in_block(tree, var_name):
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.For, ast.While, ast.With)):
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                            if isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == var_name:
                                if len(node.body) == 1:
                                    return True
                    if hasattr(node, 'orelse') and node.orelse:
                        for stmt in node.orelse:
                            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                                if isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == var_name:
                                    if len(node.orelse) == 1:
                                        return True
            return False
        
        if is_only_stmt_in_block(tree, target_var):
            return code, None
        
        class Inliner(ast.NodeTransformer):
            def __init__(self, var_name, value):
                self.var_name = var_name
                self.value = value
                self.inlined = False
                self.removed_def = False
            
            def visit_Name(self, node):
                if not self.inlined and node.id == self.var_name and isinstance(node.ctx, ast.Load):
                    self.inlined = True
                    return copy.deepcopy(self.value)
                return node
            
            def visit_Assign(self, node):
                if not self.removed_def and len(node.targets) == 1:
                    if isinstance(node.targets[0], ast.Name) and node.targets[0].id == self.var_name:
                        self.removed_def = True
                        return None
                return self.generic_visit(node)
            
            def _filter_body(self, body):
                result = [self.visit(s) for s in body]
                result = [s for s in result if s is not None]
                if not result:
                    result = [ast.Pass()]
                return result
            
            def visit_Module(self, node):
                node.body = self._filter_body(node.body)
                return node
            
            def visit_FunctionDef(self, node):
                node.body = self._filter_body(node.body)
                return self.generic_visit(node)
            
            def visit_If(self, node):
                node.body = self._filter_body(node.body)
                if node.orelse:
                    node.orelse = self._filter_body(node.orelse)
                return self.generic_visit(node)
            
            def visit_For(self, node):
                node.body = self._filter_body(node.body)
                if node.orelse:
                    node.orelse = self._filter_body(node.orelse)
                return self.generic_visit(node)
            
            def visit_While(self, node):
                node.body = self._filter_body(node.body)
                if node.orelse:
                    node.orelse = self._filter_body(node.orelse)
                return self.generic_visit(node)
        
        new_tree = Inliner(target_var, target_value).visit(copy.deepcopy(tree))
        return self._unparse(new_tree), location
    
    def _extract_variable(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Extract a subexpression to a temporary variable."""
        class Extractor(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.extracted_expr = None
                self.temp_name = f"temp_{random.randint(1000, 9999)}"
                self.location = None
            
            def visit_BinOp(self, node):
                if not self.done:
                    # Extract left side if it's a complex expression
                    if isinstance(node.left, ast.BinOp):
                        self.extracted_expr = node.left
                        self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                        node.left = ast.Name(id=self.temp_name, ctx=ast.Load())
                        self.done = True
                        return node
                    elif isinstance(node.right, ast.BinOp):
                        self.extracted_expr = node.right
                        self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                        node.right = ast.Name(id=self.temp_name, ctx=ast.Load())
                        self.done = True
                        return node
                return self.generic_visit(node)
            
            def visit_Module(self, node):
                new_body = []
                for stmt in node.body:
                    new_stmt = self.visit(stmt)
                    if self.extracted_expr is not None and self.done:
                        assign = ast.Assign(
                            targets=[ast.Name(id=self.temp_name, ctx=ast.Store())],
                            value=self.extracted_expr
                        )
                        new_body.append(assign)
                        self.extracted_expr = None
                    new_body.append(new_stmt)
                node.body = new_body
                return node
        
        extractor = Extractor()
        new_tree = extractor.visit(copy.deepcopy(tree))
        
        # If no extraction was done, return original code unchanged
        if not extractor.done:
            return code, None
        
        return self._unparse(new_tree), extractor.location
    
    def _unroll_loop(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Unroll small range loops (range(2), range(3), range(4))."""
        class Unroller(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            
            def visit_For(self, node):
                if self.done:
                    return node
                if isinstance(node.iter, ast.Call):
                    if isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range':
                        if len(node.iter.args) == 1:
                            arg = node.iter.args[0]
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                                if 2 <= arg.value <= 4:
                                    var_name = node.target.id if isinstance(node.target, ast.Name) else 'i'
                                    self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                                    unrolled = []
                                    for i in range(arg.value):
                                        assign = ast.Assign(
                                            targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                            value=ast.Constant(i)
                                        )
                                        unrolled.append(assign)
                                        for stmt in node.body:
                                            unrolled.append(copy.deepcopy(stmt))
                                    self.done = True
                                    return unrolled
                return self.generic_visit(node)
            
            def visit_Module(self, node):
                new_body = []
                for stmt in node.body:
                    result = self.visit(stmt)
                    if isinstance(result, list):
                        new_body.extend(result)
                    else:
                        new_body.append(result)
                node.body = new_body
                return node
            
            def visit_FunctionDef(self, node):
                new_body = []
                for stmt in node.body:
                    result = self.visit(stmt)
                    if isinstance(result, list):
                        new_body.extend(result)
                    else:
                        new_body.append(result)
                node.body = new_body
                return node
        
        unroller = Unroller()
        new_tree = unroller.visit(copy.deepcopy(tree))
        
        # If no unrolling was done, return original code unchanged
        if not unroller.done:
            return code, None
        
        return self._unparse(new_tree), unroller.location
    
    def _off_by_one(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Off-by-one mutation with location tracking."""
        class OffByOne(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_Call(self, node):
                if not self.done:
                    if isinstance(node.func, ast.Name) and node.func.id == 'range':
                        if node.args:
                            idx = len(node.args) - 1
                            if len(node.args) <= 2:
                                idx = 0 if len(node.args) == 1 else 1
                            original = node.args[idx]
                            op = random.choice([ast.Add(), ast.Sub()])
                            node.args[idx] = ast.BinOp(left=original, op=op, right=ast.Constant(1))
                            self.done = True
                            self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                return self.generic_visit(node)
        
        mutator = OffByOne()
        new_tree = mutator.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), mutator.location
    
    def _replace_arithmetic_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Replace arithmetic operator with location tracking."""
        replacements = {
            ast.Add: ast.Sub, ast.Sub: ast.Add,
            ast.Mult: ast.Div, ast.Div: ast.Mult,
            ast.FloorDiv: ast.Div, ast.Mod: ast.Mult,
        }
        
        class Replacer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_BinOp(self, node):
                if not self.done:
                    for old_op, new_op in replacements.items():
                        if isinstance(node.op, old_op):
                            node.op = new_op()
                            self.done = True
                            self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                            return node
                return self.generic_visit(node)
        
        replacer = Replacer()
        new_tree = replacer.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), replacer.location
    
    def _replace_logical_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Replace logical operator with location tracking."""
        class Replacer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_BoolOp(self, node):
                if not self.done:
                    if isinstance(node.op, ast.And):
                        node.op = ast.Or()
                    else:
                        node.op = ast.And()
                    self.done = True
                    self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                return self.generic_visit(node)
            def visit_Compare(self, node):
                if not self.done and len(node.ops) == 1:
                    op = node.ops[0]
                    replacements = {
                        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
                        ast.Lt: ast.LtE, ast.LtE: ast.Lt,
                        ast.Gt: ast.GtE, ast.GtE: ast.Gt,
                    }
                    for old_op, new_op in replacements.items():
                        if isinstance(op, old_op):
                            node.ops[0] = new_op()
                            self.done = True
                            self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                            return node
                return self.generic_visit(node)
        
        replacer = Replacer()
        new_tree = replacer.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), replacer.location
    
    def _remove_function_call(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Remove function call with location tracking."""
        class Remover(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_Expr(self, node):
                if not self.done and isinstance(node.value, ast.Call):
                    self.done = True
                    self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                    return ast.Pass()
                return node
        
        remover = Remover()
        new_tree = remover.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), remover.location
    
    def _delete_statement(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """Delete statement with location tracking."""
        class Deleter(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def _delete_from_body(self, body):
                if self.done or len(body) < 2:
                    return body
                for i, stmt in enumerate(body):
                    if not isinstance(stmt, (ast.Return, ast.FunctionDef, ast.ClassDef)):
                        self.done = True
                        self.location = MutationLocation(line=stmt.lineno, column=stmt.col_offset)
                        return body[:i] + body[i+1:]
                return body
            def visit_Module(self, node):
                node.body = self._delete_from_body(node.body)
                return self.generic_visit(node)
            def visit_FunctionDef(self, node):
                if not self.done:
                    node.body = self._delete_from_body(node.body)
                return self.generic_visit(node)
        
        deleter = Deleter()
        new_tree = deleter.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), deleter.location
    
    def _replace_relational_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """ROR mutation with location tracking."""
        all_relational = [ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq]
        
        class Replacer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_Compare(self, node):
                if not self.done and len(node.ops) >= 1:
                    for i, op in enumerate(node.ops):
                        op_type = type(op)
                        if op_type in all_relational:
                            replacements = [r for r in all_relational if r != op_type]
                            if replacements:
                                node.ops[i] = random.choice(replacements)()
                                self.done = True
                                self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                                return node
                return self.generic_visit(node)
        
        replacer = Replacer()
        new_tree = replacer.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), replacer.location
    
    def _replace_relational_op_all(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        """ROR-ALL mutation (deterministic)."""
        all_relational = [ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq]
        
        class Replacer(ast.NodeTransformer):
            def __init__(self):
                self.done = False
                self.location = None
            def visit_Compare(self, node):
                if not self.done and len(node.ops) >= 1:
                    for i, op in enumerate(node.ops):
                        op_type = type(op)
                        if op_type in all_relational:
                            idx = all_relational.index(op_type)
                            new_idx = (idx + 1) % len(all_relational)
                            node.ops[i] = all_relational[new_idx]()
                            self.done = True
                            self.location = MutationLocation(line=node.lineno, column=node.col_offset)
                            return node
                return self.generic_visit(node)
        
        replacer = Replacer()
        new_tree = replacer.visit(copy.deepcopy(tree))
        return self._unparse(new_tree), replacer.location
    
    # Stub implementations for remaining mutations (30-55)
    # Each follows the same pattern: track location in visitor, return (code, location)
    
    def _replace_power_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_BinOp(self, n):
                if not self.done and isinstance(n.op, ast.Pow):
                    n.op = ast.Mult()
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _replace_bitshift_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_BinOp(self, n):
                if not self.done:
                    if isinstance(n.op, ast.LShift):
                        n.op = ast.RShift()
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    elif isinstance(n.op, ast.RShift):
                        n.op = ast.LShift()
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _replace_bitwise_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        replacements = {ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd, ast.BitXor: ast.BitAnd}
        is_type_union = self._is_type_union
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_BinOp(self, n):
                if not self.done and not is_type_union(n):
                    for old, new in replacements.items():
                        if isinstance(n.op, old):
                            n.op = new()
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                            return n
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_not(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_UnaryOp(self, n):
                if not self.done and isinstance(n.op, ast.Not):
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    return self.visit(n.operand)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _negate_unary(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_UnaryOp(self, n):
                if not self.done:
                    if isinstance(n.op, ast.UAdd):
                        n.op = ast.USub()
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    elif isinstance(n.op, ast.USub):
                        n.op = ast.UAdd()
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _replace_is_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Compare(self, n):
                if not self.done:
                    for i, op in enumerate(n.ops):
                        if isinstance(op, ast.Is):
                            n.ops[i] = ast.IsNot()
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                            return n
                        elif isinstance(op, ast.IsNot):
                            n.ops[i] = ast.Is()
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                            return n
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _replace_in_op(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Compare(self, n):
                if not self.done:
                    for i, op in enumerate(n.ops):
                        if isinstance(op, ast.In):
                            n.ops[i] = ast.NotIn()
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                            return n
                        elif isinstance(op, ast.NotIn):
                            n.ops[i] = ast.In()
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                            return n
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _swap_bool_constant(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Constant(self, n):
                if not self.done and isinstance(n.value, bool):
                    n.value = not n.value
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _swap_zero_one(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Constant(self, n):
                if not self.done and n.value in (0, 1) and isinstance(n.value, int) and not isinstance(n.value, bool):
                    n.value = 1 if n.value == 0 else 0
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _mutate_empty_list(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_List(self, n):
                if not self.done and len(n.elts) == 0:
                    n.elts = [ast.Constant(value=1)]
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _mutate_empty_dict(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Dict(self, n):
                if not self.done and len(n.keys) == 0:
                    n.keys = [ast.Constant(value='k')]
                    n.values = [ast.Constant(value=1)]
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _mutate_empty_tuple(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Tuple(self, n):
                if not self.done and len(n.elts) == 0:
                    n.elts = [ast.Constant(value=1)]
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _if_cond_to_false(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_If(self, n):
                if not self.done:
                    n.test = ast.Constant(value=False)
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_if_body(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_If(self, n):
                if not self.done:
                    n.body = [ast.Pass()]
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_else_body(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_If(self, n):
                if not self.done and n.orelse:
                    if not (len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)):
                        n.orelse = [ast.Pass()]
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _while_cond_to_false(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_While(self, n):
                if not self.done:
                    n.test = ast.Constant(value=False)
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _for_to_empty_iter(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_For(self, n):
                if not self.done:
                    n.iter = ast.List(elts=[], ctx=ast.Load())
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _return_to_none(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Return(self, n):
                if not self.done:
                    if not (isinstance(n.value, ast.Constant) and n.value.value is None):
                        n.value = ast.Constant(value=None)
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _return_none_to_one(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Return(self, n):
                if not self.done:
                    is_none = n.value is None or (isinstance(n.value, ast.Constant) and n.value.value is None)
                    if is_none:
                        n.value = ast.Constant(value=1)
                        self.done = True
                        self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_raise(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Raise(self, n):
                if not self.done:
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    return ast.Pass()
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_except_body(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_ExceptHandler(self, n):
                if not self.done:
                    n.body = [ast.Raise()]
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_break(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Break(self, n):
                if not self.done:
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    return ast.Pass()
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _remove_continue(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Continue(self, n):
                if not self.done:
                    self.done = True
                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                    return ast.Pass()
                return n
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _len_check_to_false(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_If(self, n):
                if not self.done:
                    test = n.test
                    if isinstance(test, ast.Call):
                        if isinstance(test.func, ast.Name) and test.func.id == 'len':
                            n.test = ast.Constant(value=False)
                            self.done = True
                            self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _len_eq_zero_to_true(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Compare(self, n):
                if not self.done and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
                    if isinstance(n.left, ast.Call):
                        if isinstance(n.left.func, ast.Name) and n.left.func.id == 'len':
                            if len(n.comparators) == 1:
                                comp = n.comparators[0]
                                if isinstance(comp, ast.Constant) and comp.value == 0:
                                    self.done = True
                                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                                    return ast.Constant(value=True)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location
    
    def _len_gt_zero_to_false(self, code: str, tree: ast.AST) -> Tuple[str, Optional[MutationLocation]]:
        class R(ast.NodeTransformer):
            def __init__(self): self.done, self.location = False, None
            def visit_Compare(self, n):
                if not self.done and len(n.ops) == 1 and isinstance(n.ops[0], ast.Gt):
                    if isinstance(n.left, ast.Call):
                        if isinstance(n.left.func, ast.Name) and n.left.func.id == 'len':
                            if len(n.comparators) == 1:
                                comp = n.comparators[0]
                                if isinstance(comp, ast.Constant) and comp.value == 0:
                                    self.done = True
                                    self.location = MutationLocation(line=n.lineno, column=n.col_offset)
                                    return ast.Constant(value=False)
                return self.generic_visit(n)
        r = R()
        return self._unparse(r.visit(copy.deepcopy(tree))), r.location


# =========================================================================
# CONVENIENCE FUNCTIONS
# =========================================================================

def mutate(code: str, mutations: Optional[List[int]] = None) -> List[MutationResult]:
    """Convenience function to mutate code with location tracking."""
    engine = MutationEngine()
    return engine.mutate(code, mutations)


def mutate_one(code: str, mutation: int) -> Optional[str]:
    """Convenience function to apply a single mutation."""
    engine = MutationEngine()
    result = engine.mutate_one(code, mutation)
    return result.mutated_code if result and result.is_valid else None


# =========================================================================
# MUTATION COMBINER (APPENDED)
# =========================================================================
"""
Mutation Combiner - Extends MutationEngine to support combining multiple mutations.

Handles:
1. Applying N mutations sequentially to create combined mutants
2. Conflict detection when mutations target the same AST nodes  
3. Generating all valid k-mutation combinations
4. Smart site tracking to avoid double-mutation of same location
"""

@dataclass
class MutationSite:
    """Represents a specific location in the AST that can be mutated."""
    mutation_type: int          # Which mutation can be applied here
    node_type: str              # Type of AST node (e.g., 'BinOp', 'Name')
    location: Tuple[int, int]   # (line, col) if available
    node_id: int                # Unique identifier (id of the node)
    category: str               # Category for conflict detection (e.g., 'arithmetic', 'variable')
    
    def conflicts_with(self, other: 'MutationSite') -> bool:
        """Check if this site conflicts with another (same location or node)."""
        return self.node_id == other.node_id


class MutationCategory(Enum):
    """Categories of mutations for conflict detection."""
    ARITHMETIC = "arithmetic"       # Mutations targeting arithmetic expressions
    VARIABLE = "variable"           # Mutations targeting variables
    CONTROL_FLOW = "control_flow"   # Mutations targeting if/for/while
    BOOLEAN = "boolean"             # Mutations targeting boolean expressions
    STRUCTURE = "structure"         # Mutations changing code structure
    COSMETIC = "cosmetic"           # Dead code, comments (rarely conflicts)


# Mapping of mutation indices to categories
MUTATION_CATEGORIES = {
    0: MutationCategory.VARIABLE,       # variable_renaming
    1: MutationCategory.COSMETIC,       # dead_code_insertion
    2: MutationCategory.BOOLEAN,        # boolean_rewriting
    3: MutationCategory.ARITHMETIC,     # arithmetic_add_zero
    4: MutationCategory.ARITHMETIC,     # arithmetic_zero_add
    5: MutationCategory.ARITHMETIC,     # arithmetic_sub_zero
    6: MutationCategory.ARITHMETIC,     # arithmetic_mul_one
    7: MutationCategory.ARITHMETIC,     # arithmetic_one_mul
    8: MutationCategory.ARITHMETIC,     # arithmetic_div_one
    9: MutationCategory.ARITHMETIC,     # arithmetic_pow_one
    10: MutationCategory.ARITHMETIC,    # arithmetic_double_neg
    11: MutationCategory.ARITHMETIC,    # arithmetic_unary_pos
    12: MutationCategory.VARIABLE,      # constant_extraction
    13: MutationCategory.CONTROL_FLOW,  # if_else_negation
    14: MutationCategory.COSMETIC,      # comment_insertion
    15: MutationCategory.CONTROL_FLOW,  # for_to_while
    16: MutationCategory.STRUCTURE,     # list_comp_to_loop
    17: MutationCategory.STRUCTURE,     # lambda_to_def
    18: MutationCategory.CONTROL_FLOW,  # early_return_elimination
    19: MutationCategory.ARITHMETIC,    # swap_binary_operands
    20: MutationCategory.VARIABLE,      # inline_variable
    21: MutationCategory.VARIABLE,      # extract_variable
    22: MutationCategory.CONTROL_FLOW,  # loop_unrolling
    23: MutationCategory.CONTROL_FLOW,  # off_by_one
    24: MutationCategory.ARITHMETIC,    # arithmetic_op_replacement
    25: MutationCategory.BOOLEAN,       # logical_op_replacement
    26: MutationCategory.STRUCTURE,     # remove_function_call
    27: MutationCategory.STRUCTURE,     # statement_deletion
}


class MutationCombiner:
    """
    Combines multiple mutations on a single piece of code.
    
    Handles conflict detection and resolution when multiple mutations
    target the same AST locations.
    """
    
    def __init__(self, engine):
        """
        Initialize with a MutationEngine instance.
        
        Args:
            engine: MutationEngine instance to use for applying mutations
        """
        self.engine = engine
        
    def find_mutation_sites(self, code: str) -> Dict[int, List[MutationSite]]:
        """
        Find all applicable mutation sites in the code.
        
        Returns:
            Dict mapping mutation index -> list of MutationSite objects
        """
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {}
        
        sites = {}
        
        # For each mutation, find all applicable sites
        for idx, template in enumerate(self.engine.templates):
            if template.precondition_checker(tree):
                # Find all nodes that this mutation could apply to
                mutation_sites = self._find_sites_for_mutation(tree, idx)
                if mutation_sites:
                    sites[idx] = mutation_sites
                    
        return sites
    
    def _find_sites_for_mutation(self, tree: ast.AST, mutation_idx: int) -> List[MutationSite]:
        """Find all sites where a specific mutation can be applied."""
        sites = []
        category = MUTATION_CATEGORIES.get(mutation_idx, MutationCategory.STRUCTURE)
        
        for node in ast.walk(tree):
            site = self._check_node_for_mutation(node, mutation_idx, category)
            if site:
                sites.append(site)
                
        return sites
    
    def _check_node_for_mutation(self, node: ast.AST, mutation_idx: int, 
                                  category: MutationCategory) -> Optional[MutationSite]:
        """Check if a node can be mutated by the given mutation type."""
        line = getattr(node, 'lineno', 0)
        col = getattr(node, 'col_offset', 0)
        
        # Arithmetic mutations (3-11, 19, 24) target assignment values or BinOps
        if mutation_idx in range(3, 12) or mutation_idx in [19, 24]:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                if isinstance(node.value, (ast.Name, ast.Constant)):
                    return MutationSite(
                        mutation_type=mutation_idx,
                        node_type=type(node).__name__,
                        location=(line, col),
                        node_id=id(node),
                        category=category.value
                    )
            if isinstance(node, ast.BinOp) and mutation_idx in [19, 24]:
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(line, col),
                    node_id=id(node),
                    category=category.value
                )
                
        # Variable renaming (0) targets variable assignments
        elif mutation_idx == 0:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(line, col),
                    node_id=id(node),
                    category=category.value
                )
                
        # Boolean rewriting (2) targets BoolOp
        elif mutation_idx == 2:
            if isinstance(node, ast.BoolOp):
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(line, col),
                    node_id=id(node),
                    category=category.value
                )
                
        # Control flow mutations
        elif mutation_idx in [13, 15, 18, 22, 23]:
            if isinstance(node, ast.If) and mutation_idx == 13:
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(line, col),
                    node_id=id(node),
                    category=category.value
                )
            if isinstance(node, ast.For) and mutation_idx in [15, 22, 23]:
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(line, col),
                    node_id=id(node),
                    category=category.value
                )
                
        # Cosmetic mutations (1, 14) can apply almost anywhere
        elif mutation_idx in [1, 14]:
            if isinstance(node, ast.Module):
                return MutationSite(
                    mutation_type=mutation_idx,
                    node_type=type(node).__name__,
                    location=(0, 0),
                    node_id=id(node),
                    category=category.value
                )
                
        return None
    
    def count_available_sites(self, code: str) -> Dict[int, int]:
        """
        Count how many times each mutation can be applied.
        
        Returns:
            Dict mapping mutation index -> count of available sites
        """
        sites = self.find_mutation_sites(code)
        return {idx: len(site_list) for idx, site_list in sites.items()}
    
    def check_conflicts(self, mutations: List[int], code: str) -> Dict[str, Any]:
        """
        Check if a set of mutations would conflict.
        
        Args:
            mutations: List of mutation indices to check
            code: Source code to analyze
            
        Returns:
            Dict with conflict analysis:
            - 'has_conflicts': bool
            - 'conflicts': List of conflict descriptions
            - 'feasible_count': How many of the requested mutations can be applied
            - 'site_counts': Available sites per mutation
        """
        sites = self.find_mutation_sites(code)
        site_counts = self.count_available_sites(code)
        
        conflicts = []
        feasible = []
        
        # Group mutations by category
        by_category = {}
        for mut_idx in mutations:
            cat = MUTATION_CATEGORIES.get(mut_idx, MutationCategory.STRUCTURE)
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(mut_idx)
        
        # Check conflicts within each category
        for category, muts in by_category.items():
            if len(muts) > 1:
                # Multiple mutations in same category - check available sites
                total_sites = sum(site_counts.get(m, 0) for m in muts)
                
                # For arithmetic mutations, they often share the same sites
                if category == MutationCategory.ARITHMETIC:
                    # Get unique sites (by node_id)
                    all_node_ids = set()
                    for m in muts:
                        if m in sites:
                            for site in sites[m]:
                                all_node_ids.add(site.node_id)
                    unique_sites = len(all_node_ids)
                    
                    if unique_sites < len(muts):
                        conflicts.append(
                            f"Category '{category.value}': {len(muts)} mutations requested "
                            f"but only {unique_sites} unique target site(s) available. "
                            f"Mutations: {[self.engine.get_mutation_name(m) for m in muts]}"
                        )
        
        return {
            'has_conflicts': len(conflicts) > 0,
            'conflicts': conflicts,
            'feasible_count': sum(1 for m in mutations if site_counts.get(m, 0) > 0),
            'site_counts': {m: site_counts.get(m, 0) for m in mutations}
        }
    
    def combine_mutations(self, code: str, mutations: List[int], 
                          skip_conflicts: bool = True) -> CombinedMutationResult:
        """
        Apply multiple mutations to code sequentially.
        
        Args:
            code: Source code to mutate
            mutations: List of mutation indices to apply
            skip_conflicts: If True, skip mutations that can't be applied due to conflicts
                           If False, stop and report when conflict detected
                           
        Returns:
            CombinedMutationResult with the combined mutant
        """
        current_code = code
        applied = []
        applied_names = []
        skipped = []
        conflicts = []
        
        # Track which node categories have been mutated
        mutated_categories = set()
        
        for mut_idx in mutations:
            if mut_idx < 0 or mut_idx >= len(self.engine.templates):
                skipped.append(mut_idx)
                conflicts.append(f"Invalid mutation index: {mut_idx}")
                continue
                
            template = self.engine.templates[mut_idx]
            category = MUTATION_CATEGORIES.get(mut_idx, MutationCategory.STRUCTURE)
            
            # Check if we've already mutated this category (potential conflict)
            # Cosmetic mutations rarely conflict
            if category != MutationCategory.COSMETIC and category.value in mutated_categories:
                # Try to apply anyway - it might target a different site
                pass
            
            try:
                tree = ast.parse(current_code)
            except SyntaxError:
                conflicts.append(f"Code became unparseable before applying {template.name}")
                break
                
            # Check precondition
            if not template.precondition_checker(tree):
                if skip_conflicts:
                    skipped.append(mut_idx)
                    conflicts.append(f"Precondition not met for {template.name}")
                    continue
                else:
                    return CombinedMutationResult(
                        original_code=code,
                        mutated_code=current_code,
                        applied_mutations=applied,
                        mutation_names=applied_names,
                        is_valid=False,
                        conflicts=[f"Cannot apply {template.name}: precondition not met"],
                        skipped_mutations=skipped
                    )
            
            # Apply the mutation
            try:
                result = template.transformer(current_code, tree)
                # Handle both tuple (new format) and string (old format) returns
                if isinstance(result, tuple):
                    mutated, _ = result  # Unpack (code, location)
                else:
                    mutated = result
                
                if mutated.strip() == current_code.strip():
                    # No change - mutation didn't apply
                    skipped.append(mut_idx)
                    conflicts.append(f"{template.name} made no changes (possibly already applied)")
                    continue
                    
                # Validate the mutation
                try:
                    ast.parse(mutated)
                    current_code = mutated
                    applied.append(mut_idx)
                    applied_names.append(template.name)
                    mutated_categories.add(category.value)
                except SyntaxError as e:
                    skipped.append(mut_idx)
                    conflicts.append(f"{template.name} produced invalid syntax: {e}")
                    
            except Exception as e:
                skipped.append(mut_idx)
                conflicts.append(f"{template.name} failed: {e}")
        
        return CombinedMutationResult(
            original_code=code,
            mutated_code=current_code,
            applied_mutations=applied,
            mutation_names=applied_names,
            is_valid=len(applied) > 0 and current_code != code,
            conflicts=conflicts,
            skipped_mutations=skipped
        )
    
    def generate_combinations(self, code: str, 
                               applicable_mutations: List[int],
                               k: int,
                               max_combinations: int = 100) -> List[CombinedMutationResult]:
        """
        Generate all valid k-mutation combinations.
        
        Args:
            code: Source code to mutate
            applicable_mutations: List of mutation indices that can be applied
            k: Number of mutations to combine
            max_combinations: Maximum combinations to generate (for performance)
            
        Returns:
            List of CombinedMutationResult objects
        """
        results = []
        
        # Generate all k-combinations
        combinations = list(itertools.combinations(applicable_mutations, k))
        
        # Limit combinations for performance
        if len(combinations) > max_combinations:
            combinations = combinations[:max_combinations]
        
        for combo in combinations:
            # Also try different orderings as order can matter
            for perm in itertools.permutations(combo):
                result = self.combine_mutations(code, list(perm), skip_conflicts=True)
                
                # Only keep if we actually applied k mutations
                if len(result.applied_mutations) == k and result.is_valid:
                    results.append(result)
                    break  # One valid ordering is enough
                    
        return results
    
    def generate_incremental_combinations(self, code: str,
                                           applicable_mutations: List[int],
                                           max_k: int,
                                           max_per_k: int = 50) -> Dict[int, List[CombinedMutationResult]]:
        """
        Generate combinations for k=1, 2, 3, ..., max_k.
        
        This is what the user originally asked for: generate mutants with
        1 mutation each, then 2 mutations each, then 3, etc.
        
        Args:
            code: Source code to mutate
            applicable_mutations: Mutations to combine
            max_k: Maximum number of mutations to combine
            max_per_k: Maximum results per k value
            
        Returns:
            Dict mapping k -> list of CombinedMutationResult
        """
        results = {}
        
        for k in range(1, max_k + 1):
            k_results = self.generate_combinations(
                code, 
                applicable_mutations, 
                k, 
                max_combinations=max_per_k
            )
            results[k] = k_results
            
            if not k_results:
                # If we can't generate k-combinations, we won't be able to do k+1
                print(f"Note: Could only generate valid combinations up to k={k-1}")
                break
                
        return results


def create_combined_mutants(engine, code: str, 
                            mutations_to_combine: List[int],
                            combination_sizes: List[int] = None) -> Dict[int, List[CombinedMutationResult]]:
    """
    Convenience function to create combined mutants.
    
    Args:
        engine: MutationEngine instance
        code: Source code
        mutations_to_combine: List of mutation indices to use
        combination_sizes: List of k values (default: [1, 2, 3, ...])
        
    Returns:
        Dict mapping combination size -> list of results
        
    Example:
        # Create mutants with 1, 2, and 3 mutations combined
        results = create_combined_mutants(engine, code, [3, 4, 5, 6, 7], [1, 2, 3])
        
        # Get all 2-mutation combinations
        two_mutation_mutants = results[2]
    """
    combiner = MutationCombiner(engine)
    
    if combination_sizes is None:
        max_k = len(mutations_to_combine)
        combination_sizes = list(range(1, max_k + 1))
    
    max_k = max(combination_sizes)
    all_results = combiner.generate_incremental_combinations(
        code, 
        mutations_to_combine, 
        max_k=max_k
    )
    
    # Filter to requested sizes
    return {k: all_results.get(k, []) for k in combination_sizes}


# =========================================================================
# SMART COMBINATION STRATEGY
# =========================================================================

class SmartMutationCombiner(MutationCombiner):
    """
    Enhanced combiner with smart conflict resolution strategies.
    
    Handles the specific case where:
    - User requests N mutations
    - But only M < N sites are available for some category
    
    Strategies:
    1. SKIP: Skip mutations that can't be applied
    2. SUBSTITUTE: Replace conflicting mutation with compatible one
    3. PARTIAL: Apply as many as possible, report partial result
    """
    
    def __init__(self, engine):
        super().__init__(engine)
        
    def smart_combine(self, code: str, 
                      requested_mutations: List[int],
                      strategy: str = 'partial') -> CombinedMutationResult:
        """
        Smart combination with conflict resolution.
        
        Args:
            code: Source code
            requested_mutations: Desired mutations
            strategy: 'skip', 'substitute', or 'partial'
            
        Returns:
            CombinedMutationResult with best effort
        """
        # Analyze conflicts
        conflict_info = self.check_conflicts(requested_mutations, code)
        
        if not conflict_info['has_conflicts']:
            # No conflicts, apply directly
            return self.combine_mutations(code, requested_mutations)
        
        if strategy == 'skip':
            # Apply what we can, skip conflicts
            return self.combine_mutations(code, requested_mutations, skip_conflicts=True)
            
        elif strategy == 'substitute':
            # Try to substitute conflicting mutations
            return self._substitute_conflicts(code, requested_mutations, conflict_info)
            
        else:  # 'partial'
            # Apply in order of least conflict
            return self._partial_apply(code, requested_mutations, conflict_info)
    
    def _substitute_conflicts(self, code: str, 
                              mutations: List[int],
                              conflict_info: Dict) -> CombinedMutationResult:
        """Try to substitute conflicting mutations with compatible ones."""
        available = set(self.engine.get_applicable(code))
        used = set()
        final_mutations = []
        substitutions = []
        
        # Group by category
        by_category = {}
        for m in mutations:
            cat = MUTATION_CATEGORIES.get(m, MutationCategory.STRUCTURE)
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(m)
        
        for category, cat_mutations in by_category.items():
            site_count = conflict_info['site_counts']
            
            if category == MutationCategory.ARITHMETIC:
                # For arithmetic, only keep one per available site
                available_arith = [m for m in available 
                                   if MUTATION_CATEGORIES.get(m) == MutationCategory.ARITHMETIC
                                   and m not in used]
                
                # Take min of requested and available
                for i, m in enumerate(cat_mutations):
                    if i < len(available_arith):
                        final_mutations.append(m)
                        used.add(m)
                    else:
                        # Try to find substitute from different category
                        for sub in available:
                            if sub not in used and MUTATION_CATEGORIES.get(sub) != category:
                                final_mutations.append(sub)
                                used.add(sub)
                                substitutions.append(f"Substituted {self.engine.get_mutation_name(m)} "
                                                    f"with {self.engine.get_mutation_name(sub)}")
                                break
            else:
                for m in cat_mutations:
                    if m in available and m not in used:
                        final_mutations.append(m)
                        used.add(m)
        
        result = self.combine_mutations(code, final_mutations, skip_conflicts=True)
        result.conflicts.extend(substitutions)
        return result
    
    def _partial_apply(self, code: str,
                       mutations: List[int],
                       conflict_info: Dict) -> CombinedMutationResult:
        """Apply mutations in order of least conflict potential."""
        # Sort by available sites (more sites = less conflict)
        sorted_mutations = sorted(
            mutations,
            key=lambda m: conflict_info['site_counts'].get(m, 0),
            reverse=True
        )
        
        return self.combine_mutations(code, sorted_mutations, skip_conflicts=True)


# =========================================================================
# DEMO / USAGE
# =========================================================================

def demo_basic_usage():
    """Demonstrate basic combination usage."""
    # Use the MutationEngine from this same file
    
    # Code with multiple mutation opportunities
    sample_code = '''
def process(a, b, c):
    x = a
    y = b
    z = c
    if x > y and y > z:
        return x + y + z
    else:
        return x - y
'''
    
    print("=" * 70)
    print("BASIC USAGE DEMO")
    print("=" * 70)
    print("\nOriginal code:")
    print(sample_code)
    
    engine = MutationEngine()
    combiner = MutationCombiner(engine)
    
    # Get what's applicable
    applicable = engine.get_applicable(sample_code)
    print(f"\n5 applicable mutations: {applicable[:5]}")
    
    # YOUR USE CASE: Generate 1-mutation, 2-mutation, 3-mutation variants
    print("\n--- Generating k=1,2,3,4,5 combinations ---")
    
    results = combiner.generate_incremental_combinations(
        sample_code,
        applicable_mutations=applicable,
        max_k=5,
        max_per_k=10
    )
    
    for k, k_results in results.items():
        print(f"\nk={k}: Generated {len(k_results)} valid {k}-mutation variant(s)")
        if k_results:
            print(f"  Example: {k_results[0].mutation_names}")


def demo_conflict_handling():
    """Demonstrate conflict detection and handling."""
    # (using MutationEngine from this module)
    
    # Code with LIMITED mutation sites - only ONE arithmetic target
    limited_code = '''
def single_target(val):
    x = val  # Only ONE assignment that arithmetic mutations can target!
    return x * 2
'''
    
    print("\n" + "=" * 70)
    print("CONFLICT HANDLING DEMO")
    print("=" * 70)
    print("\nCode with LIMITED mutation sites:")
    print(limited_code)
    
    engine = MutationEngine()
    combiner = MutationCombiner(engine)
    smart = SmartMutationCombiner(engine)
    
    # User wants 3 arithmetic mutations but only 1 site exists!
    requested = [3, 4, 5]  # arithmetic_add_zero, zero_add, sub_zero
    print(f"\nUser requests 3 mutations: {[engine.get_mutation_name(i) for i in requested]}")
    print("But all target the SAME assignment statement!")
    
    # Check conflicts BEFORE applying
    conflict_info = combiner.check_conflicts(requested, limited_code)
    print(f"\nConflict check:")
    print(f"  Has conflicts: {conflict_info['has_conflicts']}")
    for c in conflict_info['conflicts']:
        print(f"  - {c}")
    
    # Option 1: Skip conflicting mutations
    print("\n--- Option 1: skip_conflicts=True ---")
    result = combiner.combine_mutations(limited_code, requested, skip_conflicts=True)
    print(f"  Applied {len(result.applied_mutations)}: {result.mutation_names}")
    print(f"  Skipped {len(result.skipped_mutations)}: {result.skipped_mutations}")
    
    # Option 2: Smart substitute with different mutations
    print("\n--- Option 2: Smart substitute strategy ---")
    result = smart.smart_combine(limited_code, requested, strategy='substitute')
    print(f"  Applied: {result.mutation_names}")
    print(f"  Substitution notes: {result.conflicts}")


def demo_user_scenario():
    """
    YOUR EXACT SCENARIO:
    - 5 mutations available: [3, 4, 5, 6, 7]
    - Want: 1-mut each, 2-mut each, 3-mut each, 4-mut each, 5-mut each
    - Problem: Some mutations target same thing (e.g., only one 'x')
    """
    # (using MutationEngine from this module)
    
    print("\n" + "=" * 70)
    print("YOUR EXACT USE CASE")
    print("=" * 70)
    
    code = '''
def compute(n):
    x = n       # Target 1: can be mutated by arithmetic mutations
    y = 10      # Target 2: another assignment
    total = 0   # Target 3: another assignment
    for i in range(x):
        total = total + y
    return total
'''
    print("\nYour code:")
    print(code)
    
    engine = MutationEngine()
    combiner = MutationCombiner(engine)
    
    # Get applicable
    applicable = engine.get_applicable(code)
    print(f"\nApplicable mutations: {applicable}")
    print(f"Names: {[engine.get_mutation_name(i) for i in applicable]}")
    
    # Count sites per mutation
    sites = combiner.count_available_sites(code)
    print(f"\nAvailable sites per mutation type:")
    for idx, count in sites.items():
        print(f"  {engine.get_mutation_name(idx)}: {count} site(s)")
    
    # NOW: Generate k=1,2,3,4,5 combinations
    print("\n--- Generating all combination sizes ---")
    
    all_results = {}
    for k in range(1, len(applicable) + 1):
        results = combiner.generate_combinations(
            code, 
            applicable[:min(k+2, len(applicable))],  # Use subset for clarity
            k=k,
            max_combinations=20
        )
        all_results[k] = results
        
        print(f"\nk={k}: {len(results)} valid combination(s)")
        
        if not results:
            print(f"  ⚠️  Could not create {k}-mutation combinations!")
            print(f"  Reason: Not enough independent mutation sites")
            break
        else:
            # Show one example
            example = results[0]
            print(f"  Example: {example.mutation_names}")
            if example.conflicts:
                print(f"  Notes: {example.conflicts[:2]}")
    
    return all_results


# =========================================================================
# DEMO
# =========================================================================

if __name__ == "__main__":
    import sys
    import os
    import argparse

    # Create argument parser
    parser = argparse.ArgumentParser(
        description="AST-based mutation engine with mutmut-style line highlighting and higher-order mutations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (First-Order Mutations):
  python mutation_engine_enhanced.py program.py              # Apply all mutations
  python mutation_engine_enhanced.py program.py 50           # Apply to first 50%% of code
  python mutation_engine_enhanced.py program.py -m 24 25 28  # Apply only mutations 24, 25, 28
  python mutation_engine_enhanced.py program.py -l 10 20     # Apply to lines 10-20 only

Examples (Higher-Order Mutations - Combined):
  python mutation_engine_enhanced.py program.py -k 2         # Apply 2-mutation combinations
  python mutation_engine_enhanced.py program.py -k 3         # Apply 3-mutation combinations
  python mutation_engine_enhanced.py program.py --max-k 5    # Generate k=1,2,3,4,5 combinations
  python mutation_engine_enhanced.py program.py 50 -k 2      # 50%% coverage, 2nd order mutations
  python mutation_engine_enhanced.py program.py -k 2 -m 24 25 28 38  # Combine specific mutations

Other Options:
  python mutation_engine_enhanced.py --list                  # List all available mutations
        """
    )
    
    parser.add_argument("file", nargs="?", help="Python file to mutate")
    parser.add_argument("coverage", nargs="?", type=float, default=100.0,
                        help="Percentage of code to mutate (default: 100)")
    parser.add_argument("-l", "--lines", nargs=2, type=int, metavar=("START", "END"),
                        help="Line range to mutate (1-indexed, inclusive)")
    parser.add_argument("-m", "--mutations", nargs="+", type=int,
                        help="Specific mutation indices to apply/combine")
    parser.add_argument("-k", "--order", type=int, default=1,
                        help="Mutation order: 1=first-order (default), 2=second-order, etc.")
    parser.add_argument("--max-k", type=int,
                        help="Generate all combinations from k=1 to max-k")
    parser.add_argument("--max-per-k", type=int, default=50,
                        help="Maximum combinations per k value (default: 50)")
    parser.add_argument("--list", action="store_true",
                        help="List all available mutations and exit")
    parser.add_argument("--valid-only", action="store_true",
                        help="Show only valid mutations")
    parser.add_argument("--no-color", action="store_true",
                        help="Disable colored output")
    parser.add_argument("--summary", action="store_true",
                        help="Show only summary, not individual mutations")
    parser.add_argument("--show-conflicts", action="store_true",
                        help="Show conflict details for combined mutations")

    args = parser.parse_args()

    # Initialize engine
    use_colors = not args.no_color
    engine = MutationEngine(use_colors=use_colors)
    c = Colors(enabled=use_colors)

    # List mutations and exit
    if args.list:
        print(f"{c.BOLD}Available Mutations:{c.RESET}\n")
        print(f"{c.CYAN}Semantic-Preserving (0-22):{c.RESET}")
        for m in engine.list_mutations()[:23]:
            print(f"  {m}")
        print(f"\n{c.CYAN}Semantic-Changing (23-55):{c.RESET}")
        for m in engine.list_mutations()[23:]:
            print(f"  {m}")
        sys.exit(0)

    # Check if file is provided
    if not args.file:
        parser.print_help()
        sys.exit(1)

    file_path = args.file

    if not os.path.exists(file_path):
        print(f"{c.RED}Error: File '{file_path}' not found.{c.RESET}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        sample_code = f.read()

    # Display header
    total_lines = len(sample_code.splitlines())
    print(f"{c.BOLD}Loaded file:{c.RESET} {file_path}")
    print(f"{c.BOLD}Total lines:{c.RESET} {total_lines}")
    print("=" * 60)
    
    # Show original code with line numbers
    print(f"{c.BOLD}Original code:{c.RESET}")
    for i, line in enumerate(sample_code.splitlines(), 1):
        print(f"{c.DIM}{i:3}:{c.RESET} {line}")
    print("=" * 60)

    # Determine line range / coverage
    if args.lines:
        line_range = tuple(args.lines)
        coverage_percent = None
        print(f"\n{c.CYAN}Line range:{c.RESET} {line_range[0]}-{line_range[1]}")
    elif args.coverage < 100.0:
        line_range = None
        coverage_percent = args.coverage
        effective_end = max(1, int(total_lines * (coverage_percent / 100.0)))
        print(f"\n{c.CYAN}Coverage:{c.RESET} {coverage_percent}% (lines 1-{effective_end} of {total_lines})")
    else:
        line_range = None
        coverage_percent = None
        print(f"\n{c.CYAN}Coverage:{c.RESET} 100% (all lines)")

    # Determine mutation order
    is_higher_order = args.order > 1 or args.max_k is not None
    
    # Get applicable mutations
    applicable = engine.get_applicable(sample_code)
    mutations_to_use = args.mutations if args.mutations else applicable
    
    print(f"\n{c.CYAN}Applicable mutations:{c.RESET} {len(applicable)}")
    if args.mutations:
        mutation_names = [engine.get_mutation_name(i) for i in args.mutations if i is not None]
        print(f"{c.CYAN}Using mutations:{c.RESET} {args.mutations}")
        for i, name in zip(args.mutations, mutation_names):
            print(f"  {i}: {name}")
    
    # =========================================================================
    # HIGHER-ORDER MUTATIONS (k > 1)
    # =========================================================================
    if is_higher_order:
        print(f"\n{c.BOLD}{'='*60}{c.RESET}")
        print(f"{c.BOLD}HIGHER-ORDER MUTATION MODE{c.RESET}")
        print(f"{c.BOLD}{'='*60}{c.RESET}")
        
        combiner = MutationCombiner(engine)
        
        # Check for potential conflicts first
        if args.show_conflicts and len(mutations_to_use) > 1:
            conflict_info = combiner.check_conflicts(mutations_to_use, sample_code)
            print(f"\n{c.CYAN}Conflict Analysis:{c.RESET}")
            print(f"  Has conflicts: {conflict_info['has_conflicts']}")
            print(f"  Site counts: {conflict_info['site_counts']}")
            if conflict_info['conflicts']:
                for conf in conflict_info['conflicts']:
                    print(f"  {c.YELLOW}⚠ {conf}{c.RESET}")
        
        if args.max_k:
            # Generate all combinations from k=1 to max_k
            print(f"\n{c.CYAN}Generating combinations for k=1 to k={args.max_k}{c.RESET}")
            print(f"{c.CYAN}Max per k:{c.RESET} {args.max_per_k}")
            
            all_results = combiner.generate_incremental_combinations(
                sample_code,
                mutations_to_use,
                max_k=args.max_k,
                max_per_k=args.max_per_k
            )
            
            # Display results for each k
            total_valid = 0
            for k in range(1, args.max_k + 1):
                k_results = all_results.get(k, [])
                valid_k = [r for r in k_results if r.is_valid]
                total_valid += len(valid_k)
                
                print(f"\n{c.BOLD}--- k={k} ({len(valid_k)} valid combinations) ---{c.RESET}")
                
                if not args.summary:
                    for i, result in enumerate(valid_k[:10]):  # Limit display
                        print(f"\n{c.CYAN}[{k}-mutation #{i+1}]{c.RESET} {result.mutation_names}")
                        if result.conflicts and args.show_conflicts:
                            print(f"  {c.YELLOW}Notes: {result.conflicts[:2]}{c.RESET}")
                        # Show brief code diff
                        diff_lines = []
                        orig_lines = sample_code.splitlines()
                        mut_lines = result.mutated_code.splitlines()
                        for j, (o, m) in enumerate(zip(orig_lines, mut_lines)):
                            if o != m:
                                diff_lines.append(f"  L{j+1}: {c.RED}-{o[:50]}{c.RESET}")
                                diff_lines.append(f"  L{j+1}: {c.GREEN}+{m[:50]}{c.RESET}")
                        if diff_lines:
                            print('\n'.join(diff_lines[:6]))  # Show first 3 changes
                    
                    if len(valid_k) > 10:
                        print(f"  ... and {len(valid_k) - 10} more")
            
            # Summary
            print(f"\n{c.BOLD}{'='*60}{c.RESET}")
            print(f"{c.BOLD}SUMMARY{c.RESET}")
            print(f"{c.BOLD}{'='*60}{c.RESET}")
            print(f"  Total valid combinations: {total_valid}")
            for k in range(1, args.max_k + 1):
                k_results = all_results.get(k, [])
                valid_k = len([r for r in k_results if r.is_valid])
                print(f"    k={k}: {valid_k} combinations")
        
        else:
            # Generate only k-order combinations
            k = args.order
            print(f"\n{c.CYAN}Generating {k}-mutation combinations{c.RESET}")
            
            results = combiner.generate_combinations(
                sample_code,
                mutations_to_use,
                k=k,
                max_combinations=args.max_per_k
            )
            
            valid_results = [r for r in results if r.is_valid]
            
            print(f"\n{c.BOLD}{'='*60}{c.RESET}")
            print(f"{c.BOLD}{k}-MUTATION RESULTS ({len(valid_results)} valid){c.RESET}")
            print(f"{c.BOLD}{'='*60}{c.RESET}\n")
            
            if not args.summary:
                for i, result in enumerate(valid_results):
                    print(f"{c.BOLD}┌─ Combination #{i+1}: {result.mutation_names}{c.RESET}")
                    print(f"│  Applied: {result.applied_mutations}")
                    if result.skipped_mutations:
                        print(f"│  {c.YELLOW}Skipped: {result.skipped_mutations}{c.RESET}")
                    if result.conflicts and args.show_conflicts:
                        print(f"│  {c.YELLOW}Notes: {result.conflicts}{c.RESET}")
                    print(f"│")
                    
                    # Show code changes
                    orig_lines = sample_code.splitlines()
                    mut_lines = result.mutated_code.splitlines()
                    changes_shown = 0
                    for j in range(max(len(orig_lines), len(mut_lines))):
                        orig = orig_lines[j] if j < len(orig_lines) else ""
                        mut = mut_lines[j] if j < len(mut_lines) else ""
                        if orig != mut and changes_shown < 8:
                            print(f"│  {c.DIM}{j+1:3}:{c.RESET} {c.RED}-{orig[:60]}{c.RESET}")
                            print(f"│  {c.DIM}{j+1:3}:{c.RESET} {c.GREEN}+{mut[:60]}{c.RESET}")
                            changes_shown += 1
                    
                    print(f"└─ Status: {c.GREEN}✓ Valid{c.RESET}\n")
            
            # Summary
            print(f"{c.BOLD}{'='*60}{c.RESET}")
            print(f"{c.BOLD}SUMMARY{c.RESET}")
            print(f"{c.BOLD}{'='*60}{c.RESET}")
            print(f"  Order (k): {k}")
            print(f"  Mutations used: {mutations_to_use}")
            print(f"  Valid {k}-combinations: {len(valid_results)}")
    
    # =========================================================================
    # FIRST-ORDER MUTATIONS (k = 1, default)
    # =========================================================================
    else:
        print(f"\n{c.BOLD}{'='*60}{c.RESET}")
        print(f"{c.BOLD}FIRST-ORDER MUTATION MODE{c.RESET}")
        print(f"{c.BOLD}{'='*60}{c.RESET}\n")
        
        # Apply mutations
        results = engine.mutate(
            sample_code, 
            mutations=args.mutations,
            line_range=line_range,
            coverage_percent=coverage_percent
        )
        
        # Filter results if needed
        if args.valid_only:
            display_results = [r for r in results if r.is_valid]
        else:
            display_results = results

        # Display results
        if not args.summary:
            for result in display_results:
                print(engine.show_mutation(result))
                print()
        
        # Summary statistics
        valid_count = sum(1 for r in results if r.is_valid)
        invalid_count = len(results) - valid_count
        skipped_range = sum(1 for r in results if not r.is_valid and 
                            r.validation_errors and "Outside line range" in r.validation_errors[0])
        
        print(f"{c.BOLD}{'='*60}{c.RESET}")
        print(f"{c.BOLD}SUMMARY{c.RESET}")
        print(f"{c.BOLD}{'='*60}{c.RESET}")
        print(f"  Total mutations attempted: {len(results)}")
        print(f"  {c.GREEN}Valid:{c.RESET} {valid_count}")
        print(f"  {c.RED}Invalid:{c.RESET} {invalid_count}")
        if skipped_range > 0:
            print(f"  {c.YELLOW}Skipped (outside range):{c.RESET} {skipped_range}")
        print(f"\n{c.BOLD}Engine stats:{c.RESET} {engine.get_stats()}")