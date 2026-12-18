# Changelog

## 0.10.2

- **Verified WebGL2 Context Probing & Cross-Platform Client Browser Launch (`src/browser-probe.ts`)**:
  - Fixed a silent WebGL failure on client machines where `chromium.launch` succeeded without throwing on an incompatible `--use-angle=gl-egl` flag (leaving `canvas.getContext("webgl2") === null` on Windows Direct3D11, macOS Metal, Linux NVIDIA X11/Wayland, or Chromium 130+ without `--enable-unsafe-swiftshader`).
  - `launchBrowser()` now orders GPU candidates per OS (`d3d11` / `d3d11on12` / `gl` on Windows, `metal` / `gl` on macOS, `gl-egl` / `--ozone-platform=headless + gl-egl` / `gl` / `egl` / `vulkan` on Linux, plus `--use-angle=swiftshader --enable-unsafe-swiftshader` fallback) and actively verifies `canvas.getContext("webgl2")` inside Chromium before accepting a backend — preferring hardware GPU renderers over software SwiftShader while guaranteeing WebGL2 availability everywhere.
  - Added cross-platform Playwright (`~/.pi/agent`, global npm, `@playwright/test`) and Chromium (`chromium.executablePath()`, Windows/macOS/Linux caches & Chrome/Edge/Chromium system binaries) discovery plus Windows `npm.cmd` & `path.delimiter` support.

## 0.10.1

- **Behavioral Trajectory-Poisoning Detection & `/tree` Branch-Rewind Sync (`evaluateContextRotStatus`, `session_tree`)**:
  - Removed raw token-count `/compact` thresholds (`96k` / `140k`) so clean `100k–262k+` long-context sessions never nag or display context-rot badges.
  - Triggers trajectory-poisoning warnings (`[LOOP+SHALLOW-THINK: /tree advised]` / `[POISONED-LOOP: /tree rewind]` + `[Trajectory-Poisoning Focus Guard]`) **strictly on actual behavioral collapse**: consecutive failed `DEBUG_AUDIT` turns on the same file (`maxDebugTurnStreak >= 1..2`) combined with collapsed `< 450`-token reasoning chains (`shallowThinkingStreak >= 2`) at any context depth, recommending `/tree` (double-`Esc`) branch rewind rather than `/compact`.
  - Added a `session_tree` listener that reloads branch-local debug streaks via `ctx.sessionManager.getBranch()` and clears poisoned-loop badges immediately when rewinding to an earlier clean branch.

## 0.10.0

- **Native-Pixel Zoomed ROI Crops & Quantitative Pixel-Transect Probes (`src/browser-probe.ts`, `verify_probe`)**:
  - Extended `capture(label, options)` in `verify_probe(runtime="browser")` to support native-pixel ROI crops (`{ clip: { x, y, width, height } }`, `"center"` `480x480`, `"center-tight"` `320x320`, or CSS `selector` bounding boxes), giving multimodal ViTs `10x–20x` higher spatial resolution on fine seams, textures, borders, and UI typography while keeping whole-scene exposure telemetry anchored to full-viewport frames.
  - Added `sampleTransect(x1, y1, x2, y2, { steps, bandRadius, label })` + pure exported `computePixelTransectMetrics(...)` (3-tap median outlier rejection + midpoint-anchored `10%..90%` sub-step crossing interpolation along arbitrary RGB color vectors, including iso-luminant transitions), returning `transitionWidthPx`, `sharpnessRatio`, `maxStepRgbDelta`, `maxStepRgbPerPx`, `p95StepRgbDelta`, `regime` (`uniform` / `smooth` / `moderate` / `sharp`), and `maxJumpAt` coordinates.
- **Cross-Turn Fix-Loop Breaker & Gated-DeltaNet Context-Rot Guard (`extensions/qwen4-boost.ts`)**:
  - Tracks consecutive `DEBUG_AUDIT` user turns modifying the same production file across multi-turn interactive and resumed sessions (`commitCompletedTurnDebugStreak`, persisted out-of-band via `pi.appendEntry("qwen4-boost-debug-streak", ...)` with zero tokens sent to the LLM and zero KV-cache impact), injecting KV-cache-safe `[Cross-Turn Root-Cause Checkpoint]` (attempt #2) and `[Multi-Turn Fix-Loop Breaker]` (attempt #3+) notices on `tool_result` to stop repetitive constant-nudging and reset automatically once the session leaves `DEBUG_AUDIT`.
  - Added `evaluateContextRotStatus` + `turn_end` reasoning-depth monitoring (`CONTEXT_ROT_ELEVATED_TOKENS = 96,000`, `CONTEXT_ROT_SEVERE_TOKENS = 140,000`, `SHALLOW_THINKING_TOKEN_THRESHOLD = 450`), surfacing live TUI footer badges (`[CTX 100k: /compact advised]` / `[CTX-ROT 148k: /compact]`), one-time TUI notifications, and a tail-only `[Long-Context Focus Guard]` when deep context + collapsed thinking occur during debugging.
- **On-Demand Visual, Shader, 3D & UI Root-Cause Skill (`skills/qwen4-visual-debug/SKILL.md`)**:
  - Added a dedicated on-demand `pi` skill (`0` prompt tokens on backend/CLI/systems tasks) covering downstream weight-crushing (`pow` / narrow height-lerp `depth`), unwarped geometric iso-contours, UV mipmap `dFdx`/`textureGrad` seams, sRGB/premultiplied-alpha banding, CSS stacking/flex overflow, false-color RGB weight isolation, and quantitative verification via zoomed `capture(..., { clip })` + `sampleTransect(...)`.

## 0.9.1

- **Visual, Shader & UI Defect-Fix Routing (`PHASE_CLASSIFIER_SYSTEM_PROMPT`)**:
  - Clarified the boundary between `CREATIVE_DESIGN` (`temp = 1.0`) and `DEBUG_AUDIT` (`temp = 0.5`) in the zero-heuristic transcript-digest router: `CREATIVE_DESIGN` is reserved for creating new visual/UI/3D features or open-ended aesthetic restyling, whereas fixing any user-reported bug, visual/rendering/texture-blending/lighting artifact, shader-math error, or layout defect routes to `DEBUG_AUDIT` (`0.5`) — even when no compiler/runtime error stack trace exists — and stays in `DEBUG_AUDIT` across diagnosing, editing shader/UI files, and verifying the fix.

## 0.9.0

- **Zero-Heuristic Multi-Turn Transcript Digest Phase & Temperature Router (`buildSessionTranscriptDigest`, `before_provider_request`, `tool_result`)**:
  - Removed all prompt keyword regexes, file-extension/directory buckets, and sticky operational escape phases (`isQuickOperationalPrompt`, `inferFallbackExecutionPhase`, `computeFileDomainBucket`, `domainBucketPhaseCache`, and `QUICK_OPS`).
  - Extracts a bounded multi-turn conversation & tool-activity digest directly from `payload.messages` (prior user prompts + assistant action/reply summaries + current-turn tool calls, outcomes, and 140-char authored code previews) and runs the out-of-band model router exclusively in `before_provider_request` on every new user turn (tracked by monotonic `userTurnFingerprint`, even across identical `"continue"` prompts) and genuine authoring transitions. Naturally resolves stateful multi-turn prompts (*"review existing work"* → *"continue building"*) across any domain.
- **100% KV-Prefix-Cache-Invariant Guidelines & Decoupled Output Token Budgets (`UNIFIED_BOOST_GUIDELINES`, `computeTargetMaxTokens`, `evaluateSettlementGate`)**:
  - Replaced phase-dependent system-prompt guideline swapping with a single constant `UNIFIED_BOOST_GUIDELINES` set so multi-turn `200K+` sessions never bust the KV prefix cache mid-session, and preserved `imagePruneWatermark` across turns within a session.
  - Unified `high` / `xhigh` output token budgets at `49,152` (clamped dynamically to remaining context-window headroom) independent of execution phase, while keeping interactive TUI sessions (`ctx.hasUI === true`) free of forced `adversarial_check` or synthetic negative-probe blocks.

## 0.6.3

- **Pre-Materialization Ephemeral-Probe Guard & Verified Checkpoint Protection (`evaluatePreMaterializationProbe`, `tool_result`, `evaluateSettlementGate`)**:
  - Tracks ephemeral execution probes (`verify_probe` and non-read-only, non-test-suite `bash` verification commands) executed while zero workspace files have been written or edited (`dirtyCodeFiles.size === 0`), appending bounded KV-cache-safe `[Workspace Materialization Checkpoint]` (at `>= 3` probes) and `[Urgent Materialization Warning]` (at `>= 6` probes) notices on `tool_result` so standalone/greenfield tasks materialize runnable checkpoints on disk early and test speculative rewrites in `verify_probe` before overwriting verified files.
- **`pi-coding-agent` v1.8+ `agent_before_settle` Boundary Fix (`shouldRunPreSettleCheck`)**:
  - Removed the broken `!event.context.canContinue` guard on `agent_before_settle` (in `pi-coding-agent` v1.8+, `event.context.canContinue` is `false` prior to appending a `custom_message` whenever `finalRole === "assistant"`, and is re-evaluated after committing `[...event.entries, draft]`) and properly chained `...event.entries`, reviving the Two-Tier Negative-Path, Broad-Suite & Post-Audit Pass-to-Pass Settlement Gate in real `pi` sessions.
- **Continuation-Safe Per-Prompt State Reset (`before_agent_start` vs `agent_start`, `resetPerRunVerificationState`)**:
  - Moved per-run verification state reset out of `agent_start` (which `pi-agent-core` emits on every `agent.continue()` after `session_compact`, auto-retry, and `agent_before_settle`) into `before_agent_start` (fired once per top-level user/idle-custom prompt), preserving `pendingPostCompactionSpecRestore`, `dirtyCodeFiles`, `adversarialCheckCount`, and `settleGuardCount` across mid-run compaction and pre-settlement continuations.

## 0.6.2

- **Duplicate & Ping-Pong Tool-Call Circuit Breaker (`evaluateDuplicateToolCallGuard`, `evaluateConsecutiveEditFailure`)**:
  - Canonicalizes tool-call arguments (normalizing relative file paths and key ordering) and intercepts 3+ consecutive identical `(toolName, args)` invocations — as well as 4+ identical read-only invocations inside an 8-call sliding window without intervening workspace edits — returning an actionable `ToolCallEventResult` block (`{ block: true }`) before thousands of duplicate turns can spin.
  - Emits an early notice on the 2nd consecutive identical call and appends `[Edit Match Recovery]` guidance when 2+ consecutive `edit` calls on the same file fail to match without an intervening `read`/`code_slice`.
- **Context-Window Headroom Clamp & Multi-Turn `xhigh` Tool-Loop Pacing (`applyProviderRequestGuards`, `computeTargetMaxTokens`, `estimatePayloadPromptTokens`)**:
  - Dynamically clamps `max_tokens` / `max_completion_tokens` against remaining context-window headroom (`contextWindow - promptTokens - 2048`, `8192` floor) so strict OpenAI-compatible engines never reject 75%-full sessions with HTTP `400` (`prompt + max_tokens > contextWindow`) and force premature mid-task context compaction while tens of thousands of KV tokens remain free.
  - Preserves full `49,152` `max_tokens` under `xhigh` on single-turn reasoning and initial Turn 0/1 architectural planning, then paces iterative tool-loop turns (`toolResultCount >= 2`) at `32,768` (keeping `reasoning_effort: "xhigh"`; overridable via `QWEN_BOOST_XHIGH_UNBOUNDED=1`) to prevent single-turn 35k-token monologues from starving multi-turn iteration.
- **Post-Compaction Specification Re-Anchoring & Clause-to-Line Completeness Checklist (`consumePostCompactionSpecAnchor`, `session_compact`, `buildCodeReviewPrompts`)**:
  - Listens for `session_compact` and re-attaches the verbatim original user specification once to the next post-compaction `tool_result` (100% KV-prefix-cache-safe on all subsequent turns) so subtle edge-case clauses are never lost to summarization.
  - Requires `completeness-verifier` in `adversarial_check(mode="code_review")` to emit a numbered specification-clause checklist (`[C1]`, `[C2]`, ...) mapped to `file:line` (or `MISSING / MISMATCH`) before deciding `VERDICT`.

## 0.6.1

- **Domain-Neutral Prompt Hygiene & `xhigh` Token-Budget Guard Fix (`extensions/qwen4-boost.ts`, `skills/qwen4-general/SKILL.md`)**:
  - Replaced parenthetical framework/API example identifiers in parallel-touchpoint prompt guidelines with 100% abstract, domain-neutral phrasing (`synchronous vs asynchronous counterparts, delegating/composition wrappers, metadata/type projections, sibling backends/adapters`).
  - Fixed `computeTargetMaxTokens` when `ctx.thinkingLevel === "xhigh"` and `pi-ai` clamped `payload.reasoning_effort` to `"high"`, ensuring `before_provider_request` raises `max_tokens` to `49152` alongside upgrading `reasoning_effort: "xhigh"`.

## 0.6.0

- **Strict-Repo TypeScript Probe Isolation & Type-Only Import Elision (`src/probe-runner.ts`, `src/ts-probe-loader.mjs`)**:
  - Overrides strict layout/emit/lint compiler options (`rootDir: "."`, `module: "ESNext"`, `moduleResolution: "bundler"`, `verbatimModuleSyntax: false`, `noUnusedLocals: false`, `noUnusedParameters: false`, `declaration: false`, `composite: false`) in ephemeral `.pi_verify_tsconfig_*.json` probe checks while preserving the project's base `tsconfig.json` strictness, eliminating spurious `TS6059` (file outside `rootDir`), `TS2835` (`node16` extensionless probe imports), `TS1484` (mixed type/value probe imports), and `TS6133` (unused probe locals) spirals.
  - Upgraded `ts-probe-loader.mjs` to elide value-unused TypeScript `interface`/`type` imports via `ts.transpileModule` (`verbatimModuleSyntax: false`) so Node v22–v26 never crashes at ESM link time when probe scripts import types without `import type`.
- **Cache-Safe Main-Agent Coding Temperature Guard (`before_provider_request` / `applyProviderRequestGuards`)**:
  - Injects a low-variance `temperature: 0.6` default (configurable via `QWEN_BOOST_TEMP` or `/qwen-boost temp-off`) on main-agent turns where `temperature` is unset, preventing `temp=1.0` multi-turn drift while preserving explicit branch temperatures (`0.0` / `0.1` / `0.15`) and 100% KV prefix-cache stability.
- **Pre-Existing `HEAD` Test-Mutation & Broad Test-Suite Guard (`inspectModifiedHeadTests`, `isBroadRepoTestCommand`, `evaluateSettlementGate`)**:
  - Detects modifications or deletions of existing lines in tracked `HEAD` test files (without false positives on appended test functions or new test files), warning immediately on `edit`/`write` and flagging `HEAD` test mutations inside `adversarial_check` snapshots so agents never mask backward-compatibility (`P2P`) regressions by rewriting existing test expectations.
  - Distinguishes narrow single-file/subdir/filtered test runs (`pytest tests/unit/...`, `pytest -k ...`, `vitest run foo.test.ts`) from broad full-suite runs (`pytest`, `stestr run`, `npm test`), requiring at least one broad suite check in Tier-1 settlement.
- **Cross-Repo Parallel Touchpoint Discovery & Unanchored Completeness Auditor (`collectWorkspaceCodeSnapshot`, `buildCodeReviewPrompts`)**:
  - Automatically scans unmodified production files via bounded `rg` (`git grep` fallback) for symbols touched in `git diff HEAD` plus derived sync/async twin names (`iter_*`/`aiter_*`, `read`/`aread`, `Sync*`/`Async*`), attaching a ranked `Cross-Repo Parallel Touchpoints` map and promoting top matching files into snapshot context.
  - Moves `Candidate Solution` out of the shared KV prefix so `completeness-verifier` audits specification clauses and untouched parallel codepaths completely unanchored to the agent's self-report while keeping ~96% KV prefix-cache sharing across all 3 verification branches.
- **Edit-Thrash Circuit Breaker (`evaluateEditThrash` / `tool_result`)**:
  - Tracks per-file and cumulative edit counts since the last structural audit, injecting bounded `[Anti-Thrash Checkpoint]` interventions when single-file (`>= 9`) or cumulative (`>= 18`) trial-and-error edit loops occur.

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
