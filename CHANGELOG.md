# Changelog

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
