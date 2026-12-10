# Changelog

## 0.5.0

- **Zero-Dependency TypeScript/ESM Probe Loader & Compile-Time `tsc` Checking (`src/ts-probe-loader.mjs`, `src/probe-runner.ts`)**:
  - Added native `module.registerHooks` TypeScript ESM loader for `verify_probe(runtime="node")`, resolving extensionless `.ts`/`.tsx` imports, directory `index.ts` imports, `.js -> .ts` ESM conventions, `tsconfig.json` `baseUrl`/`paths` aliases, and non-erasable TypeScript syntax (`enum`, `namespace`, constructor parameter properties) without requiring `tsx` in target repositories.
  - Added `checkTypes?: boolean` (`tsc --noEmit` verification across workspace `tsconfig.json` + ephemeral probe scripts, supporting `@ts-expect-error`) plus automatic advisory diagnostics on modified `.ts`/`.tsx` files.
  - Added automatic Python `src/`-layout `PYTHONPATH` discovery and `$VIRTUAL_ENV` interpreter resolution.
- **Runaway `bash` Timeout & Child-Worker Pool Memory Guard (`tool_call` / `sanitizeBashToolInput`)**:
  - Injects a safe per-command timeout (`90s` default, `180s` cap) when `bash` commands omit `timeout`, appending loop/stream-hang recovery guidance on timeout.
  - Caps unscoped `jest` runs to `--maxWorkers=2` so high-core hosts cannot spawn dozens of Node worker VMs alongside local inference servers.
- **Two-Tier Settlement Gate & Pass-to-Pass (`P2P`) Backward-Compatibility Invariant (`evaluateSettlementGate`, `buildCodeReviewPrompts`)**:
  - Tracks `repoTestsPassedSinceLastEdit`, `postAdversarialEditPendingRetest`, and `tsTypecheckPending`: late source edits made *after* `adversarial_check` now trigger a second-tier regression gate requiring existing project tests to re-pass before concluding.
  - Added explicit **Pass-to-Pass Legacy Backward-Compatibility** checks to `negative-path-breaker` and `spec-arbitrator` so negative validation never breaks default/legacy callers when new options or directives are omitted.
- **Fair Multi-File Snapshot Budgeting & 95% KV Prefix-Cache Sharing (`collectWorkspaceCodeSnapshot`, `buildCodeReviewPrompts`)**:
  - Emits a full `Workspace Modification Manifest` (`git diff --stat`) and allocates a fair per-file character quota across *all* modified production source files so multi-file patches never drop files #4+.
  - Unified `systemPrompt` and shared `[Problem / Specification + Workspace Snapshot + Candidate Solution]` user prefix across `completeness-verifier`, `negative-path-breaker`, and `spec-arbitrator` for ~95% KV prefix-cache reuse on local inference servers.
- **Batch & Structural-Outline `code_slice` (`outlineFile`, `sliceSymbols`)**:
  - Added `symbols: string[]` batch slicing, `outline: true` (`path`-only structural declaration/line-span maps for large files), and automatic large-file truncation hints on `read`.
- **Randomized Differential Fuzzing Detection (`analyzeProbeNegativeCoverage`)**:
  - Recognizes `@ts-expect-error` and randomized/combinatorial small-$N$ brute-force differential probes (`random` / `Math.random` / `itertools`).

## 0.4.0

- Added domain-general **Negative-Path, Rejection & Precedence-Conflict Verification** across `adversarial_check`, `verify_probe`, and `agent_before_settle`:
  - **Parallel Negative-Path & Precedence-Conflict Breaker (`adversarial_check` `code_review` mode)**: fixed the parallel wiring blind spot where `blind-solver`'s checklist could not trigger arbitration when `grounded-verifier` anchored on happy paths; `code_review` mode now runs two active parallel grounded auditors (`completeness-verifier` + dedicated `negative-path-breaker` hunting invalid/malformed inputs, explicit-vs-implicit override/collision precedence, opt-out/disabled flags, and degenerate/language-trap boundaries), both adjudicated by a high-effort `Specification Arbitrator` that emits `NEGATIVE_PROBE_CASE` alongside `REQUIRED_CORRECTION`.
  - **Negative-Test Coverage Detector (`verify_probe` / `analyzeProbeNegativeCoverage`)**: inspects comment-stripped probe scripts for real exception/rejection assertions, error-value checks, opt-out polarity toggles, and nullish/empty boundaries, emitting an inline `[Happy-Path-Only Probe Notice]` whenever code-modification probes only test positive inputs.
  - **Happy-Path-Only Settlement Gate (`agent_before_settle` / `evaluateSettlementGate`)**: blocks premature happy-path-only exits on modified source files once per run until both negative/conflict `verify_probe` coverage and `adversarial_check(mode='code_review')` have executed.

## 0.3.0

- Fixed two domain-general verification grounding bugs in `adversarial_check` (`extensions/qwen4-boost.ts`):
  - **Hunk-aware large-file workspace snapshots**: replaced the fixed `1..260` line cap in `collectWorkspaceCodeSnapshot` with git-hunk-aware line-numbered windows (`L1..L55` imports/types + `±40`-line windows around every modified hunk at any depth in the file + unified diff against `HEAD`), plus automatic discovery of files modified or created via `bash` (`git status --porcelain`).
  - **Authoritative user-request specification grounding**: captures the user's raw prompt on `before_agent_start` (`event.prompt`) and feeds it via `buildAuthoritativeSpecification` into `adversarial_check` alongside the agent's problem summary so the blind checklist, grounded verifier, and specification arbitrator audit clause-by-clause against what the user actually asked rather than only the agent's paraphrase.

## 0.2.0

- Upgraded `adversarial_check` to a grounded 2-stage parallel consensus + conditional **Specification Arbitrator** architecture:
  - Automatically attaches modified and sibling workspace source files directly from disk in `code_review` mode so verification audits real code rather than self-reported summaries.
  - Added conditional `Specification Arbitrator` (`CONFIRMED_DEFECT` vs `FALSE_ALARM_IGNORE`) with bounded per-branch `AbortSignal.timeout` to eliminate speculative red-team regressions and prevent run timeouts.
- Upgraded `verify_probe` (`node` runtime) to execute native TypeScript (`.mts`) from an auto-cleaned ephemeral workspace runner so relative ESM/TS imports (`./src/...`) work out of the box with zero repository residue.
- Added 26-task (`52`-run) head-to-head general reasoning & multi-file software-engineering benchmark suites (`benchmarks/`).

## 0.1.0

- Initial `pi` package (`extensions/qwen4-boost.ts` + `skills/qwen4-general/SKILL.md`):
  - Cache-safe `before_provider_request` reasoning output-budget guard.
  - `code_slice` language-agnostic symbol, enclosing-state, and cross-workspace caller slicer.
  - `verify_probe` ephemeral Python/Node/Bash verification runner.
  - `adversarial_check` parallel verification tool.
  - `agent_before_settle` post-edit verification guard and `/qwen-boost` command.
