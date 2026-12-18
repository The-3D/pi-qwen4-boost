---
name: qwen4-general
description: Systematic accuracy and verification workflow for complex multi-step reasoning, mathematics, combinatorics, logic puzzles, algorithmic design, debugging, and multi-file software engineering. Use whenever solving non-trivial deductions, subtle specifications, edge-case-heavy algorithms, or multi-file code changes.
---

# General Reasoning & Software Engineering Accuracy Protocol

**Scope (Read First):** Apply this deep-verification protocol **ONLY** to non-trivial mathematical/logical derivations, complex algorithmic specifications, or multi-file software engineering and debugging tasks.
- For **direct operational or interactive requests** (opening a web page/URL/app, starting/stopping a dev server, running git/CLI commands, answering quick questions, inspecting status/logs, or making a small routine tweak), **execute the user's request directly and concisely** — do **NOT** call `adversarial_check`, do **NOT** substitute headless `verify_probe(runtime="browser")` when the user asked you to open a real browser/server for them, and never call `adversarial_check` more than once per user prompt.

## 1. Decompose Every Specification Clause & Parallel Touchpoint Up Front

Before writing a formula or applying your first `edit`, enumerate:
- **Clause-to-touchpoint checklist**: Break the prompt into discrete behavioral clauses and search for **all parallel codepaths** across the repository that implement or forward the same feature:
  - Synchronous **and** asynchronous counterparts (sync vs async methods, clients, streams, and context managers).
  - Entrypoint, composition & projection wrappers (delegating wrappers, nested composition/mounting helpers, metadata/type/schema projections, and public barrel/type exports).
  - Sibling backends, adapters, or code-generation paths that share the same option, hook, or base interface.
- **Exact domain & boundary values**: `0`, `1`, `-1`, empty inputs, singletons, ties/duplicates, `<` vs `<=` half-open/closed boundaries, and guaranteed loop/buffer progress on partial or malformed stream chunks.
- **Language type-system traps**:
  - Python: `isinstance(True, int)` is `True` (`True == 1`, `True > 0`, `1 in [True]` unless `bool` is explicitly separated from `int`/`float`), falsy `0`/`""`/`[]` vs `None`, mutable defaults.
  - TypeScript/JavaScript: `NaN`, `-0`, `URIError` on malformed percent-escapes, microtask/promise race ordering when state is invalidated mid-flight, AND compile-time generic/overload inference (`tsc --noEmit`).
- **Deep mutation & aliasing isolation**: Shallow copies (`dict(x)`, `list(x)`, `{ ...x }`, `arr.slice()`) share nested lists/dicts/Maps/Sets/Dates—use recursive deep cloning whenever caller inputs or cached/upstream outputs could be mutated in place.
- **Legacy backward-compatibility & pristine `HEAD` test invariant (`P2P`)**: When new options, directives, or syntax are omitted, disabled, or use legacy formats, pre-existing behavior MUST remain 100% unchanged. **NEVER weaken or rewrite pre-existing `HEAD` test assertions** to make a breaking signature/tuple/message change pass—external CI evaluates against pristine `HEAD` tests.
- **Symmetry discipline**: Never divide by `2` "by symmetry" unless you verify an explicit bijection that preserves every constraint *and* reverses the target inequality.

## 2. Outline & Batch-Slice Before Editing (`code_slice`)

In multi-file or large-file (>300-line) repositories:
- Call `code_slice(path="...", outline=true)` to map every class, method, function, and line span in a large file instead of issuing dozens of `grep`/`sed` shell commands.
- Call `code_slice(symbols=["ClassA.foo", "ClassB.bar"])` to inspect multiple symbol bodies together with their enclosing class state and cross-workspace upstream call sites in a single turn.
- Never change a helper's return shape or exception behavior without checking how callers in other files (and functional/integration tests!) handle its return value or thrown errors.

## 3. Probe Negative, Conflict, Type-Level & Differential Paths (`verify_probe`) + Full Repo Test Suite

- **Materialize on disk early & protect verified checkpoints**: Because `verify_probe` auto-deletes its temporary script, write/edit your working candidate onto target workspace file(s) early (never run >2 standalone ephemeral probes with zero workspace files materialized on disk), import and test the actual on-disk file in subsequent `verify_probe` calls, and never overwrite a verified on-disk file with a speculative rewrite before testing the rewrite in `verify_probe` first.
- Use `verify_probe` (`python` or `node` — which natively executes TypeScript `.ts`/`.tsx`, extensionless `./src/...` imports, and `tsconfig.json` `paths`, and auto-deletes its temporary runner file!) instead of creating untracked scratch test files inside the repository.
- In TypeScript repositories, pass `checkTypes: true` to `verify_probe(runtime="node", checkTypes=true, ...)` (supports `@ts-expect-error`) to verify compile-time generic inference and overload signatures alongside runtime behavior.
- **On Web, UI, Canvas & 3D WebGL Coding Tasks (`verify_probe` with `runtime="browser"`)**:
  - When **you** need automated visual/runtime self-verification while building or debugging web/UI/WebGL code, prefer `verify_probe(runtime="browser", code="...")` over writing temporary Puppeteer scripts: it builds and serves the app on an ephemeral port, launches `1920x1080` hardware-accelerated WebGL2 Chromium, exposes `{ page, context, url, capture, sampleTransect, assert }`, reports `WebGL Adapter` + live `FPS`, checks for `console.error` / `pageerror` / GLSL shader errors, and returns lossless PNG screenshots. When inspecting fine seams, material transitions, borders, or typography, pair a native-pixel zoomed crop (`await capture("zoom", { clip: "center" })` or `{ clip: { x, y, width: 320, height: 320 } }`) with `await sampleTransect(x1, y1, x2, y2)` (and consult the `qwen4-visual-debug` skill) instead of relying on downsampled full-screen screenshots. (However, if the user explicitly asks you to start a live dev server or open a web page in their browser so *they* can view it, start/open it directly for them instead of running an ephemeral headless probe.)
  - **Calibrate GPU budget to target hardware**: Headless test runners typically execute on integrated iGPUs or software adapters (`~15x–50x` slower than discrete desktop GPUs). Size geometry resolution, shadow maps, shader detail, and instanced object density for the user's stated target hardware/framerate rather than starving detail to chase 60 FPS on a headless test adapter.
- **Never stop at happy-path examples.** Every code-verification probe MUST exercise adversarial & backward-compatibility cases:
  1. **Invalid / malformed / corrupt inputs**: verify exact expected exception classes, status codes, or error results (`try/except`, `pytest.raises`, `assert.throws`, `.rejects`).
  2. **Precedence, override & collision rules**: verify what happens when explicit user definitions, custom handlers/routes, existing fields/keys, or subclass overrides collide with implicit/default/flattened/derived behavior.
  3. **Opt-out / disabled flags & legacy defaults**: explicitly test options set to `false`/`False`/`None`/`undefined` AND legacy/unconfigured inputs to guarantee zero pass-to-pass regressions.
  4. **Degenerate, streaming & algorithmic fuzzing boundaries**: empty inputs (`""`, `[]`, `{}`), `null`/`None`/`undefined`, falsy `0`/`False`, multi-chunk stream splits mid-token/mid-delimiter, and (on standalone algorithmic tasks) **randomized small-$N$ brute-force differential fuzzing** (`fast(x) == naive_oracle(x)` over 100+ random cases + max-$N$ latency check).
- **Run the FULL repository test suite**: Do not run only a single test file or `tests/unit` subdirectory—run the broad repository test suite (including `tests/functional`, `tests/integration`, and `tsc --noEmit` in TS repos) before concluding.

## 4. KV-Aligned Cross-Verification & Post-Audit Regression Check (`adversarial_check`)

- **Pure reasoning (when direct brute-force execution is unavailable)**: Call `adversarial_check(mode="reasoning")` to compare your answer against an unanchored blind derivation and grounded proof check.
- **Multi-file code changes**: After your edits pass `verify_probe` and the full project test suite, call `adversarial_check(mode="code_review")`—it inspects all modified files/hunks on disk plus cross-repo parallel touchpoints and `HEAD` test integrity across an **Unanchored Completeness & Parallel-Touchpoint Verifier** and a **Negative-Path, Precedence & Legacy-Compatibility Breaker**, gated by a **Specification Arbitrator** (`CONFIRMED_DEFECT` vs `FALSE_ALARM_IGNORE`).
- **Critical rule**: Whenever you edit any source file *after* `adversarial_check` (for example, to apply `REQUIRED_CORRECTION`), you **MUST re-run the repository's full existing test suite** (and `tsc --noEmit` in TypeScript repos) before concluding so late negative-path fixes never break existing pass-to-pass tests.
