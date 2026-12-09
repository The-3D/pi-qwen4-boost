---
name: qwen4-general
description: Systematic accuracy and verification workflow for complex multi-step reasoning, mathematics, combinatorics, logic puzzles, algorithmic design, debugging, and multi-file software engineering. Use whenever solving non-trivial deductions, subtle specifications, edge-case-heavy algorithms, or multi-file code changes.
---

# General Reasoning & Software Engineering Accuracy Protocol

Follow this workflow whenever solving non-trivial mathematical/logical reasoning, algorithmic specifications, or multi-file software defects.

## 1. Pin Contracts, Types & Boundary Invariants Up Front

Before writing a formula or editing code, enumerate:
- **Exact domain & boundary values**: `0`, `1`, `-1`, empty inputs, singletons, ties/duplicates, `<` vs `<=` half-open/closed boundaries.
- **Language type-system traps**:
  - Python: `isinstance(True, int)` is `True` (`True == 1`, `True > 0`, `1 in [True]` unless `bool` is explicitly separated from `int`/`float`), falsy `0`/`""`/`[]` vs `None`, mutable defaults.
  - TypeScript/JavaScript: `NaN`, `-0`, `URIError` on malformed percent-escapes, microtask/promise race ordering when state is invalidated mid-flight.
- **Deep mutation & aliasing isolation**: Shallow copies (`dict(x)`, `list(x)`, `{ ...x }`, `arr.slice()`) share nested lists/dicts/Maps/Sets/Dates—use recursive deep cloning whenever caller inputs or cached/upstream outputs could be mutated in place.
- **Symmetry discipline**: Never divide by `2` "by symmetry" unless you verify an explicit bijection that preserves every constraint *and* reverses the target inequality.

## 2. Slice Symbols & Callers Before Editing (`code_slice`)

In multi-file repositories:
- Use `code_slice` to inspect target functions/methods alongside enclosing class state and cross-workspace upstream call sites.
- Never change a helper's return shape or exception behavior without checking how callers in other files handle its return value or thrown errors.

## 3. Probe With Zero Repo Residue (`verify_probe`)

- Use `verify_probe` (`python` or `node` — which natively executes TypeScript `.ts` syntax and relative `./src/...` imports from the workspace root and auto-deletes its temporary runner file!) instead of creating untracked scratch test files inside the repository.
- Test happy paths, boundary cases, nested mutation/aliasing isolation, and small-`N` brute-force oracles.

## 4. Grounded Cross-Verification (`adversarial_check`)

- **Pure reasoning (when direct brute-force execution is unavailable)**: Call `adversarial_check(mode="reasoning")` to compare your answer against an unanchored blind derivation and grounded proof check.
- **Multi-file code changes**: After your edits pass `verify_probe` / existing tests, call `adversarial_check(mode="code_review")`—it automatically reads your modified files from disk and runs a Specification Arbitrator so only genuine reproducible bugs (`CONFIRMED_DEFECT`) are flagged while speculative edits (`FALSE_ALARM_IGNORE`) are rejected.
- If you edit any file afterward, run one final `verify_probe` or test command to confirm clean passage.
