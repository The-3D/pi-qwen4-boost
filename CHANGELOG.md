# Changelog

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
