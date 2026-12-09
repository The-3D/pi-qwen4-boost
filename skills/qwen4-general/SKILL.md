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

## 3. Probe Negative, Rejection & Conflict Paths (`verify_probe`)

- Use `verify_probe` (`python` or `node` — which natively executes TypeScript `.ts` syntax and relative `./src/...` imports from the workspace root and auto-deletes its temporary runner file!) instead of creating untracked scratch test files inside the repository.
- **Never stop at happy-path examples.** Every code-verification probe MUST exercise adversarial & negative cases alongside positive cases:
  1. **Invalid / malformed / corrupt inputs**: verify exact expected exception classes, status codes, or error results (`try/except`, `pytest.raises`, `assert.throws`, `.rejects`).
  2. **Precedence, override & collision rules**: verify what happens when explicit user definitions, custom handlers/routes, existing fields/keys, or subclass overrides collide with implicit/default/flattened/derived behavior.
  3. **Opt-out / disabled flags**: explicitly test options set to `false`/`False`/`None`/`undefined` to verify disabled metadata/fields/headers do not leak.
  4. **Degenerate & mutation boundaries**: empty inputs (`""`, `[]`, `{}`), `null`/`None`/`undefined`, falsy `0`/`False`, multi-chunk stream splits mid-token, and deep-copy/mutation isolation.

## 4. Grounded Cross-Verification (`adversarial_check`)

- **Pure reasoning (when direct brute-force execution is unavailable)**: Call `adversarial_check(mode="reasoning")` to compare your answer against an unanchored blind derivation and grounded proof check.
- **Multi-file code changes**: After your edits pass negative + positive `verify_probe` checks and existing tests, call `adversarial_check(mode="code_review")`—it automatically reads your modified files/hunks from disk and runs parallel **Positive Completeness** and **Negative-Path & Precedence-Conflict Breaker** verifiers gated by a **Specification Arbitrator** (`CONFIRMED_DEFECT` vs `FALSE_ALARM_IGNORE`).
- Whenever `CONFIRMED_DEFECT` returns a `NEGATIVE_PROBE_CASE`, reproduce and verify it via `verify_probe` alongside existing tests before concluding.
