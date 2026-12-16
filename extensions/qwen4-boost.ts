/**
 * pi-qwen4-boost (v0.8.3)
 *
 * General reasoning & software-engineering accuracy booster for Qwen4-35B-A3B
 * and compact-active MoE reasoning models in @earendil-works/pi-coding-agent.
 *
 * Capabilities:
 * 1. Model-Driven Dynamic Execution Phase & Temperature Controller (`before_agent_start` /
 *    `before_provider_request` / `tool_result`): queries the active model out-of-band at Turn 0
 *    and module-boundary shifts to select `CREATIVE_DESIGN` (`temp=1.0`, `49k` `max_tokens`,
 *    anti-thrash paused on clean state), `ARCHITECT` (`temp=0.85`), `PRECISION_CODE` (`temp=0.6`,
 *    `32k` iterative pacing), or `DEBUG_AUDIT` (`temp=0.5`, `0ms` automatic override on errors
 *    with automatic recovery on clean probes), plus KV-prefix-cache-aligned watermark pruning
 *    of older tool-result screenshots (`MAX_ACTIVE_TOOL_IMAGES = 10 -> 4`).
 * 2. Runaway `bash` Timeout & Child-Worker Memory Guard (`tool_call`): injects a
 *    safe per-command timeout (`90s` default, `180s` cap) so infinite loops cannot
 *    consume entire task budgets, and caps unscoped Jest/Vitest/thread pools (`--maxWorkers=2`)
 *    to prevent host RAM OOM alongside local inference servers.
 * 3. `code_slice`: language-agnostic single/batch symbol slicer (`symbol` / `symbols`)
 *    and large-file structural outline (`outline: true` or `path` only) with enclosing
 *    class state and cross-workspace caller windows.
 * 4. `verify_probe`: zero-residue ephemeral verification runner (`python` with `src/` +
 *    `$VIRTUAL_ENV` discovery, `node` with extensionless `.ts`/`.tsx`/`tsconfig` `paths` +
 *    strict-repo-safe `tsc --noEmit` type-checking, and `bash`) with negative-coverage
 *    and randomized differential-oracle detection.
 * 5. `adversarial_check`: KV-prefix-cache-aligned parallel verification with unanchored
 *    `Positive Completeness & Parallel-Touchpoint Verifier` + `Negative-Path, Precedence &
 *    Legacy-Compatibility Breaker` (backed by automatic cross-repo parallel touchpoint
 *    discovery and `HEAD` test-mutation auditing) gated by a `Specification Arbitrator`.
 * 6. Two-Tier Negative-Path, Broad-Suite & Pass-to-Pass Regression Gate (`agent_before_settle`)
 *    plus an Edit-Thrash Circuit Breaker (`tool_result`).
 */

import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import type { Api, AssistantMessage, Model, ThinkingLevel } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { VisualCaptureImage } from "../src/browser-probe.ts";
import { type ProbeRuntime, runEphemeralProbe, runProbeTypecheck } from "../src/probe-runner.ts";
import { outlineFile, sliceSymbol, sliceSymbols } from "../src/slice-engine.ts";

interface BoostRuntimeConfig {
	enabled: boolean;
	tokenGuard: boolean;
	tempGuard: boolean;
	codingTemperature: number;
	verifyGuard: boolean;
	bashGuard: boolean;
	forceAllModels: boolean;
}

export type ExecutionPhase =
	| "QUICK_OPS"
	| "CREATIVE_DESIGN"
	| "ARCHITECT"
	| "PRECISION_CODE"
	| "DEBUG_AUDIT";

export interface PhaseProfile {
	temperature: number;
	unboundedXHigh: boolean;
	pauseAntiThrashOnCleanState: boolean;
	lightweightTurn0Prompt: boolean;
	skipTurn0Guidelines?: boolean;
	skipSettlementGate?: boolean;
}

export interface PerRunVerificationState {
	dirtyCodeFiles: Set<string>;
	preExistingDirtyGitFiles: Set<string>;
	verifiedSinceLastEdit: boolean;
	negativeProbeVerified: boolean;
	adversarialCheckCount: number;
	totalAdversarialCalls: number;
	settleGuardCount: number;
	activeUserPrompt: string;
	repoTestRunSeen: boolean;
	repoTestsPassedSinceLastEdit: boolean;
	broadRepoTestsPassedSinceLastEdit: boolean;
	postAdversarialEditPendingRetest: boolean;
	tsTypecheckPending: boolean;
	readOutlineHintsShown: number;
	codeSliceUsed: boolean;
	editCountsByFile: Map<string, number>;
	editsSinceLastAudit: number;
	thrashWarningCount: number;
	warnedMutatedTestFiles: Set<string>;
	lastToolCallSig: string;
	consecutiveDuplicateCalls: number;
	recentReadOnlyCallSigs: string[];
	lastDuplicateNotice: string | null;
	consecutiveEditErrorsByFile: Map<string, number>;
	pendingPostCompactionSpecRestore: boolean;
	preMaterializationProbeCount: number;
	materializationWarningsShown: number;
	browserProbeVerified: boolean;
	latestVisualCaptures: VisualCaptureImage[];
	latestBrowserTelemetry: string;
	currentPhase: ExecutionPhase;
	lastModelSelectedPhase: ExecutionPhase;
	errorOverrideActive: boolean;
	lastClassifiedDomainBucket: string;
	domainBucketPhaseCache: Map<string, ExecutionPhase>;
	pendingPhaseReevalReason: string;
	phaseJudgeCallCount: number;
	imagePruneWatermark: number;
}

export interface DuplicateCallGuardState {
	lastToolCallSig: string;
	consecutiveDuplicateCalls: number;
	recentReadOnlyCallSigs: string[];
}

export interface ProbeNegativeCoverage {
	hasNegativeCoverage: boolean;
	signals: string[];
}

const LOCK_OR_GENERATED_FILE_RE =
	/(?:^|\/)(?:package-lock\.json|pnpm-lock\.yaml|yarn\.lock|bun\.lockb?|Cargo\.lock|poetry\.lock|uv\.lock|node_modules|dist|build|coverage|__pycache__|\.pytest_cache)(?:\/|$)/i;

const DOC_ONLY_FILE_RE =
	/(?:^|\/)(?:LICENSE|NOTICE|AUTHORS|CHANGELOG|README)(?:\.[A-Za-z0-9]+)?$|\.(?:md|markdown|txt|rst|adoc|png|jpe?g|gif|svg|webp|ico|pdf)$/i;

const TEST_FILE_PATH_RE =
	/(?:^|\/)(?:tests?|__tests__|specs?)(?:\/|$)|(?:\.test\.|\.spec\.|_test\.|^test_)/i;

const READONLY_BASH_CMD_RE =
	/^\s*(?:ls|pwd|cd|cat|head|tail|wc|nl|sed\s+-n|awk|find|grep|rg|fd|tree|stat|file|which|whereis|type|echo|printf|git\s+(?:status|diff|log|show|branch|rev-parse))\b/;

const REPO_TEST_SUITE_CMD_RE =
	/\b(?:pytest|py\.test|unittest|stestr\s+run|tox|jest|vitest|mocha|ava|tap|tsd|cargo\s+test|go\s+test|ctest)\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b/;

const TS_TYPECHECK_CMD_RE =
	/\btsc\b.*--noEmit\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:typecheck|type-check|check-types|build)\b/;

const TARGET_MODEL_HINT_RE =
	/\b(?:qwen|qwq|basalt|deepseek-r1|glm-4|minimax|kimi)\b|127\.0\.0\.1|localhost|0\.0\.0\.0|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|\.local\b/i;

const DEFAULT_BASH_TIMEOUT_SEC = 90;
const MAX_BASH_TIMEOUT_SEC = 180;
const DEFAULT_CODING_TEMPERATURE = 0.6;
const CONTEXT_HEADROOM_SAFETY_TOKENS = 2048;
const MIN_HEADROOM_CLAMP_TOKENS = 8192;
const READONLY_PINGPONG_WINDOW = 8;
const MAX_PHASE_JUDGE_CALLS = 12;
const MAX_ACTIVE_TOOL_IMAGES = 10;
const KEEP_RECENT_TOOL_IMAGES = 4;
const DEFAULT_MAX_ADVERSARIAL_PER_PROMPT = 1;

export const PHASE_PROFILES: Record<ExecutionPhase, PhaseProfile> = {
	QUICK_OPS: {
		temperature: DEFAULT_CODING_TEMPERATURE,
		unboundedXHigh: false,
		pauseAntiThrashOnCleanState: true,
		lightweightTurn0Prompt: true,
		skipTurn0Guidelines: true,
		skipSettlementGate: true,
	},
	CREATIVE_DESIGN: {
		temperature: 1.0,
		unboundedXHigh: true,
		pauseAntiThrashOnCleanState: true,
		lightweightTurn0Prompt: true,
	},
	ARCHITECT: {
		temperature: 0.85,
		unboundedXHigh: true,
		pauseAntiThrashOnCleanState: true,
		lightweightTurn0Prompt: true,
	},
	PRECISION_CODE: {
		temperature: DEFAULT_CODING_TEMPERATURE,
		unboundedXHigh: false,
		pauseAntiThrashOnCleanState: false,
		lightweightTurn0Prompt: false,
	},
	DEBUG_AUDIT: {
		temperature: 0.5,
		unboundedXHigh: false,
		pauseAntiThrashOnCleanState: false,
		lightweightTurn0Prompt: false,
	},
};

export const PHASE_CLASSIFIER_SYSTEM_PROMPT =
	"You are a dynamic sampling-temperature and execution-phase controller for an autonomous software & design agent.\n" +
	"Classify the agent's IMMEDIATE next work phase into EXACTLY ONE of:\n" +
	"- QUICK_OPS: ONLY trivial operational errands — opening/launching a URL or browser window, starting/stopping a local dev server, running git commit/push/status, checking ports/processes, or answering a short conversational greeting/fact (NEVER use QUICK_OPS for reviewing code/work, auditing, debugging, coding, or design).\n" +
	"- CREATIVE_DESIGN: Designing, authoring, or styling HTML pages, Frontend UI/UX, CSS/Tailwind/animations/layout, landing pages, web components, 3D modeling/procedural geometry/flora, GLSL/WGSL shaders, lighting, color palettes, Canvas/SVG/game visuals, or interactive visual polish.\n" +
	"- ARCHITECT: Initial greenfield multi-file system scaffolding & high-level software architecture when non-visual.\n" +
	"- PRECISION_CODE: Deterministic algorithms, math/combinatorics, parsers/compilers, backend APIs/databases, binary file encoders (PNG/GLB/CRC/zlib), smart contracts, CLI/systems logic, or writing unit tests.\n" +
	"- DEBUG_AUDIT: Code review, work/PR/diff/design review & critique (including reviewing or verifying work already done in the session or by another model), hunting for bugs/regressions/edge cases, resolving compile/runtime/shader/test failures, security vulnerability auditing, or edge-case hardening.\n" +
	"Reply with ONLY one line: PHASE: <QUICK_OPS|CREATIVE_DESIGN|ARCHITECT|PRECISION_CODE|DEBUG_AUDIT>";

export function parseExecutionPhase(raw: string, options: { requireTag?: boolean } = {}): ExecutionPhase | null {
	if (!raw) return null;
	const taggedRe = /\bPHASE\s*:\s*(QUICK_OPS|CREATIVE_DESIGN|ARCHITECT|PRECISION_CODE|DEBUG_AUDIT)\b/gi;
	let last: ExecutionPhase | null = null;
	let m: RegExpExecArray | null;
	while ((m = taggedRe.exec(raw)) !== null) {
		last = m[1]!.toUpperCase() as ExecutionPhase;
	}
	if (last || options.requireTag) return last;
	const bareRe = /\b(QUICK_OPS|CREATIVE_DESIGN|ARCHITECT|PRECISION_CODE|DEBUG_AUDIT)\b/gi;
	while ((m = bareRe.exec(raw)) !== null) {
		last = m[1]!.toUpperCase() as ExecutionPhase;
	}
	return last;
}

export function isQuickOperationalPrompt(prompt: string): boolean {
	const trimmed = prompt.trim();
	if (!trimmed || trimmed.length > 260 || trimmed.includes("\n```")) return false;
	if (
		/\b(?:review|audit|critique|verify|inspect|analyze|evaluate|validate|check\s+(?:the\s+|my\s+|this\s+|previous\s+)?(?:work|code|implementation|changes|diff|pr|patch|design|logic)|bug|defect|issue|broken|wrong|implement|build|create|design|redesign|style|restyle|mockup|layout|html|css|tailwind|landing\s+page|ui|ux|scaffold|refactor|fix\s+(?:the\s+)?bug|solve|prove|calculate|derive|algorithm|shader|component|endpoint|migration|regression|test\s+suite)\b/i.test(
			trimmed,
		)
	) {
		return false;
	}
	return /\b(?:open|launch|view|preview|show|start|stop|restart|kill|serve|run|browse|visit|commit|push|pull|status)\b[\s\S]{0,80}\b(?:page|webpage|website|site|browser|url|localhost|port|server|app|preview|dev|vite|git|repo|branch|changes|it)\b/i.test(
		trimmed,
	);
}

export function inferFallbackExecutionPhase(
	userPrompt: string,
	activitySummary: string,
	fallbackPhase: ExecutionPhase = "PRECISION_CODE",
): ExecutionPhase {
	const combined = `${activitySummary}\n${userPrompt}`;
	if (/\bdomain bucket:\s*test\b/i.test(activitySummary)) {
		return "PRECISION_CODE";
	}
	if (
		/\b(?:code\s+review|review\s+(?:the\s+|this\s+|some\s+|previous\s+|existing\s+|all\s+)?(?:work|code|changes|implementation|diff|pr|patch|files|design)|audit\s+(?:the\s+|this\s+|some\s+)?(?:work|code|changes|implementation|security)|stack\s*trace|traceback|segfault|typeerror|referenceerror|syntaxerror|fix\s+(?:the\s+)?bug|regression)\b/i.test(
			combined,
		)
	) {
		return "DEBUG_AUDIT";
	}
	if (
		/\bdomain bucket:\s*visual_ext\b/i.test(activitySummary) ||
		/\b(?:html\s+design|web\s*page\s+design|landing\s+page|frontend|ui\/ux|ui\s+design|visual\s+design|stylesheet|css|tailwind|glassmorphism|typography|color\s+palette|animation|hero\s+section|three\.?js|webgl|canvas|svg|glsl|wgsl|shader|3d\s+scene|3d\s+terrain)\b/i.test(
			combined,
		)
	) {
		return "CREATIVE_DESIGN";
	}
	return fallbackPhase;
}

export function extractLatestUserPromptFromPayload(payload: Record<string, unknown>): string {
	const messages = payload.messages;
	if (!Array.isArray(messages)) return "";
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i];
		if (!msg || typeof msg !== "object") continue;
		const rec = msg as Record<string, unknown>;
		if (rec.role !== "user") continue;
		if (typeof rec.content === "string") {
			const t = rec.content.trim();
			if (t && !/^Attached image\(s\) from tool result/i.test(t) && !/^\[Negative-Path|^\[Post-Audit|^\[Quick Compile/i.test(t)) {
				return t;
			}
		} else if (Array.isArray(rec.content)) {
			const texts: string[] = [];
			for (const part of rec.content) {
				if (part && typeof part === "object" && (part as Record<string, unknown>).type === "text") {
					const txt = String((part as Record<string, unknown>).text ?? "").trim();
					if (txt) texts.push(txt);
				}
			}
			const joined = texts.join("\n").trim();
			if (
				joined &&
				!/^Attached image\(s\) from tool result/i.test(joined) &&
				!/^\[Negative-Path|^\[Post-Audit|^\[Quick Compile/i.test(joined)
			) {
				return joined;
			}
		}
	}
	return "";
}

export function computeFileDomainBucket(relPath: string): string {
	const norm = relPath.replace(/\\/g, "/");
	if (TEST_FILE_PATH_RE.test(norm)) return "test";
	if (isFrontendOrGraphicsFilePath(norm)) return "visual_ext";
	const parts = norm.split("/").filter(Boolean);
	if (parts.length >= 2) {
		return `dir:${parts.slice(0, 2).join("/").toLowerCase()}`;
	}
	return `root:${path.extname(norm).toLowerCase() || "file"}`;
}

export function pruneHistoricalToolImages(
	payload: Record<string, unknown>,
	state?: { imagePruneWatermark: number },
	limits: { maxActive?: number; keepRecent?: number } = {},
): boolean {
	const messages = payload.messages;
	if (!Array.isArray(messages) || messages.length === 0) return false;

	const maxActive = limits.maxActive ?? MAX_ACTIVE_TOOL_IMAGES;
	const keepRecent = limits.keepRecent ?? KEEP_RECENT_TOOL_IMAGES;

	// Locate every message index + block index containing a TOOL-originated image (never user-uploaded prompt images)
	const toolImageSlots: Array<{ msgIdx: number }> = [];

	const isOpenAiToolImageUserMsg = (rec: Record<string, unknown>): boolean => {
		if (rec.role !== "user" || !Array.isArray(rec.content) || rec.content.length < 2) return false;
		const first = rec.content[0] as Record<string, unknown> | undefined;
		return (
			Boolean(first) &&
			first?.type === "text" &&
			typeof first.text === "string" &&
			/^Attached image\(s\) from tool result/i.test(first.text.trim())
		);
	};

	for (let mi = 0; mi < messages.length; mi++) {
		const msg = messages[mi];
		if (!msg || typeof msg !== "object") continue;
		const rec = msg as Record<string, unknown>;

		if (isOpenAiToolImageUserMsg(rec)) {
			const content = rec.content as unknown[];
			for (const blk of content) {
				if (blk && typeof blk === "object" && (blk as Record<string, unknown>).type === "image_url") {
					toolImageSlots.push({ msgIdx: mi });
				}
			}
		} else if (
			(rec.type === "function_call_output" || rec.type === "custom_tool_call_output") &&
			Array.isArray(rec.output)
		) {
			for (const blk of rec.output as unknown[]) {
				if (blk && typeof blk === "object" && (blk as Record<string, unknown>).type === "input_image") {
					toolImageSlots.push({ msgIdx: mi });
				}
			}
		} else if ((rec.role === "tool" || rec.role === "toolResult") && Array.isArray(rec.content)) {
			for (const blk of rec.content as unknown[]) {
				if (
					blk &&
					typeof blk === "object" &&
					((blk as Record<string, unknown>).type === "image" ||
						(blk as Record<string, unknown>).type === "image_url")
				) {
					toolImageSlots.push({ msgIdx: mi });
				}
			}
		} else if (rec.role === "user" && Array.isArray(rec.content)) {
			for (const blk of rec.content as unknown[]) {
				if (!blk || typeof blk !== "object") continue;
				const bRec = blk as Record<string, unknown>;
				if (bRec.type === "tool_result" && Array.isArray(bRec.content)) {
					for (const sub of bRec.content as unknown[]) {
						if (sub && typeof sub === "object" && (sub as Record<string, unknown>).type === "image") {
							toolImageSlots.push({ msgIdx: mi });
						}
					}
				}
			}
		}
	}

	let watermark = state?.imagePruneWatermark ?? 0;
	// Reset watermark if compaction shrank the message array below it
	if (watermark > messages.length) {
		watermark = 0;
	}

	const activeAfterWatermark = toolImageSlots.filter((s) => s.msgIdx >= watermark);
	if (activeAfterWatermark.length > maxActive) {
		const keepStartSlot = toolImageSlots[Math.max(0, toolImageSlots.length - keepRecent)];
		if (keepStartSlot && keepStartSlot.msgIdx > watermark) {
			watermark = keepStartSlot.msgIdx;
		}
	}
	if (state) {
		state.imagePruneWatermark = watermark;
	}
	if (watermark <= 0) return false;

	const placeholderText = "[Earlier tool screenshot omitted to preserve context focus]";
	let changed = false;
	const nextMessages = messages.map((msg, mi) => {
		if (mi >= watermark || !msg || typeof msg !== "object") return msg;
		const rec = msg as Record<string, unknown>;

		if (isOpenAiToolImageUserMsg(rec)) {
			changed = true;
			return {
				...rec,
				content: [{ type: "text", text: placeholderText }],
			};
		}
		if (
			(rec.type === "function_call_output" || rec.type === "custom_tool_call_output") &&
			Array.isArray(rec.output) &&
			(rec.output as unknown[]).some((b) => b && typeof b === "object" && (b as Record<string, unknown>).type === "input_image")
		) {
			changed = true;
			const kept = (rec.output as unknown[]).filter(
				(b) => !(b && typeof b === "object" && (b as Record<string, unknown>).type === "input_image"),
			);
			kept.push({ type: "input_text", text: placeholderText });
			return { ...rec, output: kept };
		}
		if (
			(rec.role === "tool" || rec.role === "toolResult") &&
			Array.isArray(rec.content) &&
			(rec.content as unknown[]).some(
				(b) =>
					b &&
					typeof b === "object" &&
					((b as Record<string, unknown>).type === "image" || (b as Record<string, unknown>).type === "image_url"),
			)
		) {
			changed = true;
			const kept = (rec.content as unknown[]).filter(
				(b) =>
					!(
						b &&
						typeof b === "object" &&
						((b as Record<string, unknown>).type === "image" || (b as Record<string, unknown>).type === "image_url")
					),
			);
			kept.push({ type: "text", text: placeholderText });
			return { ...rec, content: kept };
		}
		if (rec.role === "user" && Array.isArray(rec.content)) {
			let localMod = false;
			const newContent = (rec.content as unknown[]).map((blk) => {
				if (!blk || typeof blk !== "object") return blk;
				const bRec = blk as Record<string, unknown>;
				if (
					bRec.type === "tool_result" &&
					Array.isArray(bRec.content) &&
					(bRec.content as unknown[]).some((s) => s && typeof s === "object" && (s as Record<string, unknown>).type === "image")
				) {
					localMod = true;
					const kept = (bRec.content as unknown[]).filter(
						(s) => !(s && typeof s === "object" && (s as Record<string, unknown>).type === "image"),
					);
					kept.push({ type: "text", text: placeholderText });
					return { ...bRec, content: kept };
				}
				return blk;
			});
			if (localMod) {
				changed = true;
				return { ...rec, content: newContent };
			}
		}
		return msg;
	});

	if (changed) {
		payload.messages = nextMessages;
	}
	return changed;
}

export function countPayloadToolResults(payload: Record<string, unknown>): number {
	const messages = payload.messages;
	if (!Array.isArray(messages)) return 0;
	let count = 0;
	for (const msg of messages) {
		if (!msg || typeof msg !== "object") continue;
		const rec = msg as Record<string, unknown>;
		if (rec.role === "tool" || rec.role === "toolResult") {
			count += 1;
			continue;
		}
		if (Array.isArray(rec.content)) {
			for (const part of rec.content) {
				if (part && typeof part === "object") {
					const pType = (part as Record<string, unknown>).type;
					if (pType === "tool_result" || pType === "function_call_output") {
						count += 1;
					}
				}
			}
		}
	}
	return count;
}

const ESTIMATED_IMAGE_VISION_CHARS = 6800; // ~1,840 ViT tokens at 3.7 chars/token

function measureStructuredChars(val: unknown, depth = 0): number {
	if (depth > 8 || val === null || val === undefined) return 0;
	if (typeof val === "string") {
		if (val.length > 4096 && /^data:(?:image|video)\//i.test(val)) {
			return ESTIMATED_IMAGE_VISION_CHARS;
		}
		return val.length;
	}
	if (typeof val === "number" || typeof val === "boolean") return 8;
	if (Array.isArray(val)) {
		let sum = 2;
		for (const item of val) {
			sum += measureStructuredChars(item, depth + 1) + 2;
		}
		return sum;
	}
	if (typeof val === "object") {
		const rec = val as Record<string, unknown>;
		if (
			(rec.type === "image" || rec.type === "image_url") &&
			(typeof rec.data === "string" || typeof rec.image_url === "string" || typeof rec.image_url === "object")
		) {
			return ESTIMATED_IMAGE_VISION_CHARS;
		}
		let sum = 2;
		for (const [k, v] of Object.entries(rec)) {
			sum += k.length + measureStructuredChars(v, depth + 1) + 4;
		}
		return sum;
	}
	return 0;
}

export function estimatePayloadPromptTokens(payload: Record<string, unknown>): number {
	let chars = 0;
	if (payload.system !== undefined) chars += measureStructuredChars(payload.system);
	if (payload.instructions !== undefined) chars += measureStructuredChars(payload.instructions);
	if (payload.messages !== undefined) chars += measureStructuredChars(payload.messages);
	if (payload.tools !== undefined) chars += measureStructuredChars(payload.tools);
	if (chars <= 0) return 0;
	// Conservative ~3.7 chars/token estimate for code/JSON transcripts
	return Math.ceil(chars / 3.7);
}

const CORE_REASONING_GUIDELINES = [
	"Before committing to a formula, deduction, or patch, pin exact input domains, ordering/tie-break rules, type/sign/rounding semantics, deep-vs-shallow mutation isolation, and degenerate boundary cases (0, 1, -1, empty, duplicates, extremes); never assume 1/2 symmetry without verifying an explicit constraint-preserving bijection.",
	"Before your first `edit` on a repository task, decompose every specification clause and locate ALL parallel touchpoints across the codebase (synchronous + asynchronous counterparts, delegating/composition wrappers, metadata/type projections, sibling backends/adapters, and public exports) so no parallel codepath is left half-updated; NEVER weaken or rewrite pre-existing `HEAD` test assertions to mask a breaking change.",
	"Never verify only happy paths, and never break legacy callers: materialize a working candidate to target workspace file(s) early rather than running >2 standalone ephemeral probes with nothing on disk, test speculative rewrites in `verify_probe` before overwriting a verified file on disk, probe negative/rejection paths (invalid/malformed inputs and exact exception/error/status types), explicit-vs-implicit override/collision precedence, opt-out/disabled flags (`false`/`None`), boundary/chunk-split states, AND default/legacy backward-compatibility via `verify_probe` without leaving untracked scratch files, and run the full repository test suite (including functional/integration directories, not just a single test file).",
	"When self-testing web, UI, Canvas, or 3D WebGL code you are building, prefer `verify_probe(runtime='browser', ...)` instead of writing scratch Puppeteer scripts: it builds and serves the app in-process, launches 1920x1080 hardware-WebGL2 Chromium, reports WebGL adapter + live FPS, and returns lossless PNG screenshots. However, if the user explicitly asks you to start a live dev server or open a web page in their browser so they can view it interactively, start/open it directly for them.",
];

const CREATIVE_DESIGN_GUIDELINES = [
	"Decompose every user requirement and interactive behavior up front, materialize working source files onto disk early (never run >2 ephemeral probes with nothing on disk), and use `code_slice(path='...', outline=true)` before editing unfamiliar large (>300-line) files.",
	"When self-testing web, UI, Canvas, or 3D WebGL code you are building, prefer `verify_probe(runtime='browser', ...)` instead of writing scratch Puppeteer scripts: it builds and serves the app in-process, launches 1920x1080 hardware-WebGL2 Chromium, reports WebGL adapter + live FPS (headless test adapters run ~15x-50x slower than discrete desktop GPUs, so size detail for the user's stated target hardware), and returns lossless 1920x1080 PNG screenshots directly. If the user explicitly asks you to open a web page or start a server for them to view, open/start it directly.",
];

const SHARED_CODE_REVIEW_SYSTEM_PROMPT =
	"You are an authoritative software specification, contract, and regression auditor operating over grounded workspace source files and unified diffs. " +
	"Base every conclusion strictly on the Authoritative Problem / Specification and Actual Workspace Source Files provided in the shared artifact below. " +
	"Never invent extra requirements that contradict or exceed the specification and existing codebase contracts.";

const SHARED_REASONING_SYSTEM_PROMPT =
	"You are a rigorous first-principles mathematical, logical, and algorithmic reasoning auditor. " +
	"Check small cases explicitly, track exact domain/boundary/parity/sign invariants, and never assume 1/2 symmetry without exhibiting a constraint-preserving bijection that reverses the target condition.";

const CODE_SLICE_PARAMS = Type.Object({
	symbol: Type.Optional(
		Type.String({
			description:
				"Function, method, class, struct, or type name to slice (supports `symbol`, `ClassName.method`, or `Module::symbol`). Omit when passing `symbols` or inspecting a file's structural `outline` via `path`.",
		}),
	),
	symbols: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"Batch list of up to 6 symbol names (`['Router.add_route', 'Route.matches']`) to slice in a single turn.",
		}),
	),
	path: Type.Optional(
		Type.String({
			description:
				"Relative or absolute file path. Narrows symbol lookup, OR when called without `symbol`/`symbols` (or with `outline: true`), returns a compact line-numbered structural map of all classes, methods, functions, and types in that file.",
		}),
	),
	outline: Type.Optional(
		Type.Boolean({
			description:
				"When true (with `path`), return a compact structural outline of all declarations and line ranges in `path`.",
		}),
	),
	includeCallers: Type.Optional(
		Type.Boolean({
			description: "Include cross-workspace call/reference site windows outside the definition (default: true).",
		}),
	),
	maxCallerSites: Type.Optional(
		Type.Number({
			description: "Maximum upstream caller windows to include (default: 6, max: 15).",
		}),
	),
});

const VERIFY_PROBE_PARAMS = Type.Object({
	runtime: Type.Union(
		[Type.Literal("python"), Type.Literal("node"), Type.Literal("bash"), Type.Literal("browser")],
		{
			description:
				"Execution runtime (`python`, `node` — native TypeScript `.ts`/`.tsx` + `tsconfig.json` `paths` — `bash`, or `browser` — auto-builds & serves web/UI/WebGL workspaces in-process, opens 1920x1080 hardware-WebGL2 Playwright Chromium with `{ page, context, url, capture, assert }`, reports WebGL adapter + live FPS & console/shader errors, and returns screenshots directly as multimodal images).",
		},
	),
	code: Type.String({
		description:
			"Self-contained verification script (or async `{ page, url, capture, assert }` body when `runtime='browser'`; pass `await capture('label')` after UI interactions to inspect multiple visual states). Auto-cleans temporary files with zero repo residue.",
	}),
	timeoutMs: Type.Optional(
		Type.Number({
			description: "Execution timeout in milliseconds (default: 20000, max: 90000).",
		}),
	),
	checkTypes: Type.Optional(
		Type.Boolean({
			description:
				"For `node`/TypeScript probes: also run `tsc --noEmit` against the workspace `tsconfig.json` + probe script (supports `@ts-expect-error` and generic inference checks).",
		}),
	),
});

const ADVERSARIAL_CHECK_PARAMS = Type.Object({
	problem: Type.String({
		description:
			"Complete problem statement, specification, or bug report, including all constraints, types, and expected output rules.",
	}),
	candidateSolution: Type.String({
		description: "Proposed answer, closed-form derivation, algorithm, or summary/diff of your code fix.",
	}),
	context: Type.Optional(
		Type.String({
			description:
				"Optional supporting context or unmodified caller files (any files edited in this run are attached from disk automatically in `code_review` mode).",
		}),
	),
	mode: Type.Optional(
		Type.Union([Type.Literal("reasoning"), Type.Literal("code_review")], {
			description: "Verification focus: `reasoning` (math/logic/algorithms) or `code_review` (multi-file code edits).",
		}),
	),
});

export function shouldApplyTokenGuard(model: Model<Api> | undefined, forceAllModels: boolean): boolean {
	if (forceAllModels || process.env.QWEN_BOOST_FORCE === "1") return true;
	if (!model) return false;
	const descriptor = `${model.provider} ${model.id} ${model.name} ${model.baseUrl}`;
	if (TARGET_MODEL_HINT_RE.test(descriptor)) return true;
	if (model.reasoning && model.api === "openai-completions" && model.maxTokens <= 16384) return true;
	return false;
}

export function computeTargetMaxTokens(
	model: Model<Api> | undefined,
	thinkingLevel: string | undefined,
	payloadEffort: unknown,
	options: {
		toolResultCount?: number;
		unboundedXHigh?: boolean;
	} = {},
): number {
	if (payloadEffort === "off" || (payloadEffort === undefined && thinkingLevel === "off")) {
		return 16384;
	}
	const isXHigh =
		payloadEffort === "xhigh" ||
		payloadEffort === "max" ||
		thinkingLevel === "xhigh" ||
		thinkingLevel === "max";
	const effort = typeof payloadEffort === "string" ? payloadEffort : thinkingLevel;
	// Preserve full 49,152 max_tokens for single-turn reasoning and initial Turn 0/1 architectural planning,
	// then pace iterative tool-loop turns (`toolResultCount >= 2`) at 32,768 so 35k-token single-turn monologues
	// do not burn context into premature mid-task compaction or wall-clock starvation.
	const inIterativeToolLoop =
		(options.toolResultCount ?? 0) >= 2 &&
		!options.unboundedXHigh &&
		process.env.QWEN_BOOST_XHIGH_UNBOUNDED !== "1";
	const desired = isXHigh
		? inIterativeToolLoop
			? 32768
			: 49152
		: (effort === "high" || (!effort && model?.reasoning)) && options.unboundedXHigh
			? 49152
			: effort === "high" || effort === "medium" || model?.reasoning
				? 32768
				: 16384;
	const contextWindow = model?.contextWindow ?? 131072;
	const safeCeiling = Math.max(16384, Math.floor(contextWindow * 0.5));
	return Math.min(desired, safeCeiling);
}

export function resolveDefaultCodingTemperature(): number {
	const raw = process.env.QWEN_BOOST_TEMP;
	if (raw !== undefined && raw.trim() !== "") {
		const parsed = Number.parseFloat(raw);
		if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 2) {
			return parsed;
		}
	}
	return DEFAULT_CODING_TEMPERATURE;
}

export function hasExplicitCodingTemperatureEnv(): boolean {
	const raw = process.env.QWEN_BOOST_TEMP;
	if (raw !== undefined && raw.trim() !== "") {
		const parsed = Number.parseFloat(raw);
		return Number.isFinite(parsed) && parsed >= 0 && parsed <= 2;
	}
	return false;
}

export function applyProviderRequestGuards(
	payload: Record<string, unknown>,
	model: Model<Api> | undefined,
	thinkingLevel: string | undefined,
	options: {
		tokenGuard?: boolean;
		tempGuard?: boolean;
		codingTemperature?: number;
		forceAllModels?: boolean;
		contextTokens?: number | null;
		unboundedXHigh?: boolean;
		phase?: ExecutionPhase;
		pruneState?: { imagePruneWatermark: number };
	} = {},
): Record<string, unknown> | undefined {
	if (!shouldApplyTokenGuard(model, options.forceAllModels ?? false)) {
		return undefined;
	}

	let mutated = false;
	const next: Record<string, unknown> = { ...payload };
	const profile = options.phase ? PHASE_PROFILES[options.phase] : undefined;

	const prunedImages = pruneHistoricalToolImages(next, options.pruneState);
	if (prunedImages) {
		mutated = true;
	}

	if (options.tokenGuard !== false) {
		const toolResultCount = countPayloadToolResults(next);
		let targetTokens = computeTargetMaxTokens(model, thinkingLevel, payload.reasoning_effort, {
			toolResultCount,
			unboundedXHigh: options.unboundedXHigh ?? profile?.unboundedXHigh,
		});

		// Clamp output token budget to remaining context-window headroom so strict engines (e.g. Basalt/vLLM)
		// never reject 75%-full sessions with HTTP 400 (`prompt + max_tokens > contextWindow`) and force
		// premature context compaction while 20k-48k tokens of KV room still remain.
		const contextWindow = model?.contextWindow ?? 0;
		const payloadEstTokens = estimatePayloadPromptTokens(next);
		const hasActiveImagePruning = prunedImages || (options.pruneState?.imagePruneWatermark ?? 0) > 0;
		const estPromptTokens = hasActiveImagePruning
			? payloadEstTokens
			: Math.max(
					typeof options.contextTokens === "number" && options.contextTokens > 0 ? options.contextTokens : 0,
					payloadEstTokens,
				);
		let headroomCap: number | undefined;
		if (contextWindow > 0 && estPromptTokens > 0) {
			const remainingRoom = contextWindow - estPromptTokens - CONTEXT_HEADROOM_SAFETY_TOKENS;
			headroomCap = Math.max(MIN_HEADROOM_CLAMP_TOKENS, remainingRoom);
			if (targetTokens > headroomCap) {
				targetTokens = headroomCap;
			}
		}

		if (typeof next.max_tokens === "number") {
			if (next.max_tokens < targetTokens || (headroomCap !== undefined && next.max_tokens > headroomCap)) {
				next.max_tokens = targetTokens;
				mutated = true;
			}
		}
		if (typeof next.max_completion_tokens === "number") {
			if (
				next.max_completion_tokens < targetTokens ||
				(headroomCap !== undefined && next.max_completion_tokens > headroomCap)
			) {
				next.max_completion_tokens = targetTokens;
				mutated = true;
			}
		}
		if (
			thinkingLevel === "xhigh" &&
			next.reasoning_effort === "high" &&
			(model?.provider === "basalt" || process.env.QWEN_BOOST_XHIGH === "1")
		) {
			next.reasoning_effort = "xhigh";
			mutated = true;
		}
	}

	// Set phase-aware sampling temperature on main agent turns when omitted, without ever
	// overriding explicit payload temperatures (such as 0.0 / 0.1 / 0.15 in adversarial_check)
	// or an explicit user QWEN_BOOST_TEMP env pin.
	if (options.tempGuard !== false && next.temperature === undefined) {
		const targetTemp =
			profile && !hasExplicitCodingTemperatureEnv()
				? profile.temperature
				: (options.codingTemperature ?? DEFAULT_CODING_TEMPERATURE);
		next.temperature = targetTemp;
		mutated = true;
	}

	return mutated ? next : undefined;
}

export function isVerificationBashCommand(command: string): boolean {
	const trimmed = command.trim();
	if (!trimmed) return false;
	const segments = trimmed
		.split(/&&|\|\||;/)
		.map((s) => s.trim())
		.filter(Boolean);
	if (segments.length === 0) return false;
	return segments.some((seg) => !READONLY_BASH_CMD_RE.test(seg));
}

export function isRepoTestSuiteCommand(command: string): boolean {
	return REPO_TEST_SUITE_CMD_RE.test(command);
}

export function isBroadRepoTestCommand(command: string): boolean {
	if (!isRepoTestSuiteCommand(command)) return false;
	const segments = command
		.split(/&&|\|\||;/)
		.map((s) => (s.split("|")[0] ?? "").trim())
		.filter(Boolean);
	for (const seg of segments) {
		if (!REPO_TEST_SUITE_CMD_RE.test(seg)) continue;
		if (/(?:^|\s)(?:-k|-t|--testNamePattern|--grep)(?:\s|=)/.test(seg)) {
			continue;
		}
		const tokens = seg
			.replace(/\d*>&\d+/g, " ")
			.split(/\s+/)
			.filter(Boolean);
		const runnerIdx = tokens.findIndex((tok) =>
			/^(?:pytest|py\.test|unittest|stestr|tox|jest|vitest|mocha|ava|tap|tsd|cargo|go|ctest|npm|pnpm|yarn|bun)$/i.test(
				path.basename(tok),
			),
		);
		const argTokens = runnerIdx >= 0 ? tokens.slice(runnerIdx + 1) : tokens;
		const hasNarrowFileArg = argTokens.some(
			(tok) =>
				!tok.startsWith("-") &&
				!tok.includes("node_modules") &&
				/\.(?:py|ts|tsx|js|jsx|mjs|cjs|rs|go)$/i.test(tok),
		);
		const hasScopedSubdirArg = argTokens.some(
			(tok) =>
				!tok.startsWith("-") &&
				/^\.?\/?(?:tests?|__tests__|specs?)\/[A-Za-z0-9_.-]+/i.test(tok),
		);
		if (!hasNarrowFileArg && !hasScopedSubdirArg) {
			return true;
		}
	}
	return false;
}

export function evaluateEditThrash(
	relPath: string,
	fileEditCount: number,
	editsSinceLastAudit: number,
	thrashWarningCount: number,
	options: { phase?: ExecutionPhase; errorOverrideActive?: boolean } = {},
): string | null {
	if (
		options.phase &&
		PHASE_PROFILES[options.phase].pauseAntiThrashOnCleanState &&
		!options.errorOverrideActive
	) {
		return null;
	}
	if (thrashWarningCount >= 2) return null;
	const hitTier1 = thrashWarningCount === 0 && (fileEditCount >= 9 || editsSinceLastAudit >= 18);
	const hitTier2 = thrashWarningCount === 1 && (fileEditCount >= 18 || editsSinceLastAudit >= 32);
	if (!hitTier1 && !hitTier2) return null;
	return (
		`[Anti-Thrash Checkpoint] You have applied ${fileEditCount} edits to \`${relPath}\` (${editsSinceLastAudit} total edits since your last structural audit). ` +
		`Stop incremental trial-and-error patching: 1) Run \`git diff HEAD -- ${relPath}\` (or \`code_slice\`) to inspect cumulative changes against \`HEAD\`, ` +
		`2) Re-check exact specification, type, and caller contracts from first principles rather than layering workarounds, and ` +
		`3) Run \`verify_probe\` or \`adversarial_check(mode="code_review")\` before making further edits.`
	);
}

export function evaluatePreMaterializationProbe(
	dirtyFileCount: number,
	preMaterializationProbeCount: number,
	materializationWarningsShown: number,
): string | null {
	if (dirtyFileCount > 0 || materializationWarningsShown >= 2) return null;
	if (materializationWarningsShown === 0 && preMaterializationProbeCount >= 3) {
		return (
			`[Workspace Materialization Checkpoint] You have executed ${preMaterializationProbeCount} ephemeral execution probes without writing or editing any workspace files on disk yet (\`verify_probe\` auto-deletes its temporary script). ` +
			`If this task requires creating or modifying workspace source file(s), materialize your best working implementation to disk via \`write\`/\`edit\` NOW so a runnable checkpoint exists on disk, then import and test that on-disk file in subsequent \`verify_probe\` runs (and never overwrite a verified on-disk file with a speculative rewrite before testing the rewrite in \`verify_probe\` first). ` +
			`(If this is a pure Q&A or read-only analysis task requiring no file changes, disregard this checkpoint.)`
		);
	}
	if (materializationWarningsShown === 1 && preMaterializationProbeCount >= 6) {
		return (
			`[Urgent Materialization Warning] ${preMaterializationProbeCount} ephemeral probes have executed with ZERO workspace files written or edited on disk. ` +
			`Remaining turn/time budget can expire with an empty workspace if you continue probing only in memory: immediately materialize your best working candidate onto disk via \`write\`/\`edit\` before running any further probes (unless no file changes are requested).`
		);
	}
	return null;
}

export function captureGitDirtyAbsPaths(cwd: string): Set<string> {
	const out = new Set<string>();
	const isGitRepo = runGitQuiet(cwd, ["rev-parse", "--is-inside-work-tree"])?.trim() === "true";
	if (!isGitRepo) return out;
	const statusOut = runGitQuiet(cwd, ["status", "--porcelain", "-uall"]);
	if (!statusOut) return out;
	for (const rawLine of statusOut.split(/\r?\n/)) {
		if (rawLine.length < 4) continue;
		let relPath = rawLine.slice(3).trim();
		const arrowIdx = relPath.indexOf(" -> ");
		if (arrowIdx >= 0) relPath = relPath.slice(arrowIdx + 4).trim();
		if (relPath.startsWith('"') && relPath.endsWith('"')) {
			relPath = relPath.slice(1, -1);
		}
		if (!relPath) continue;
		out.add(path.resolve(cwd, relPath));
	}
	return out;
}

export function createInitialPerRunVerificationState(): PerRunVerificationState {
	return {
		dirtyCodeFiles: new Set<string>(),
		preExistingDirtyGitFiles: new Set<string>(),
		verifiedSinceLastEdit: true,
		negativeProbeVerified: false,
		adversarialCheckCount: 0,
		totalAdversarialCalls: 0,
		settleGuardCount: 0,
		activeUserPrompt: "",
		repoTestRunSeen: false,
		repoTestsPassedSinceLastEdit: true,
		broadRepoTestsPassedSinceLastEdit: true,
		postAdversarialEditPendingRetest: false,
		tsTypecheckPending: false,
		readOutlineHintsShown: 0,
		codeSliceUsed: false,
		editCountsByFile: new Map<string, number>(),
		editsSinceLastAudit: 0,
		thrashWarningCount: 0,
		warnedMutatedTestFiles: new Set<string>(),
		lastToolCallSig: "",
		consecutiveDuplicateCalls: 0,
		recentReadOnlyCallSigs: [],
		lastDuplicateNotice: null,
		consecutiveEditErrorsByFile: new Map<string, number>(),
		pendingPostCompactionSpecRestore: false,
		preMaterializationProbeCount: 0,
		materializationWarningsShown: 0,
		browserProbeVerified: false,
		latestVisualCaptures: [],
		latestBrowserTelemetry: "",
		currentPhase: "PRECISION_CODE",
		lastModelSelectedPhase: "PRECISION_CODE",
		errorOverrideActive: false,
		lastClassifiedDomainBucket: "",
		domainBucketPhaseCache: new Map<string, ExecutionPhase>(),
		pendingPhaseReevalReason: "",
		phaseJudgeCallCount: 0,
		imagePruneWatermark: 0,
	};
}

export function resetPerRunVerificationState(state: PerRunVerificationState, cwd?: string): void {
	state.dirtyCodeFiles.clear();
	state.preExistingDirtyGitFiles = cwd ? captureGitDirtyAbsPaths(cwd) : new Set<string>();
	state.verifiedSinceLastEdit = true;
	state.negativeProbeVerified = false;
	state.adversarialCheckCount = 0;
	state.totalAdversarialCalls = 0;
	state.settleGuardCount = 0;
	state.repoTestRunSeen = cwd ? workspaceHasTestSuite(cwd) : false;
	state.repoTestsPassedSinceLastEdit = true;
	state.broadRepoTestsPassedSinceLastEdit = true;
	state.postAdversarialEditPendingRetest = false;
	state.tsTypecheckPending = false;
	state.readOutlineHintsShown = 0;
	state.codeSliceUsed = false;
	state.editCountsByFile.clear();
	state.editsSinceLastAudit = 0;
	state.thrashWarningCount = 0;
	state.warnedMutatedTestFiles.clear();
	state.lastToolCallSig = "";
	state.consecutiveDuplicateCalls = 0;
	state.recentReadOnlyCallSigs.length = 0;
	state.lastDuplicateNotice = null;
	state.consecutiveEditErrorsByFile.clear();
	state.pendingPostCompactionSpecRestore = false;
	state.preMaterializationProbeCount = 0;
	state.materializationWarningsShown = 0;
	state.browserProbeVerified = false;
	state.latestVisualCaptures = [];
	state.latestBrowserTelemetry = "";
	state.currentPhase = "PRECISION_CODE";
	state.lastModelSelectedPhase = "PRECISION_CODE";
	state.errorOverrideActive = false;
	state.lastClassifiedDomainBucket = "";
	state.domainBucketPhaseCache.clear();
	state.pendingPhaseReevalReason = "";
	state.phaseJudgeCallCount = 0;
	state.imagePruneWatermark = 0;
}

export function shouldRunPreSettleCheck(event: {
	outcome: string;
	continue: boolean;
	context: { llmMessages: ReadonlyArray<{ role: string }> };
}): boolean {
	if (event.outcome !== "completed" || event.continue) return false;
	// In @earendil-works/pi-coding-agent v1.8+, `event.context.canContinue` is `false` prior to appending
	// a `custom_message` whenever the assistant just finished speaking (`finalRole === "assistant"`), and
	// becomes `true` after `entries` are committed. Only require non-empty conversation history here.
	return event.context.llmMessages.some((m) => m.role !== "system");
}

function canonicalizeValueForSignature(val: unknown, toolName: string, cwd?: string, keyName?: string): unknown {
	if (val === null || val === undefined) return null;
	if (typeof val === "string") {
		if (keyName === "path" && cwd && val.trim()) {
			return path.relative(cwd, path.resolve(cwd, val.trim())) || ".";
		}
		if (keyName === "command" && toolName === "bash") {
			return val.trim();
		}
		return val;
	}
	if (typeof val !== "object") return val;
	if (Array.isArray(val)) {
		return val.map((item) => canonicalizeValueForSignature(item, toolName, cwd));
	}
	const out: Record<string, unknown> = {};
	for (const k of Object.keys(val as Record<string, unknown>).sort()) {
		if (toolName === "bash" && k === "timeout") continue;
		const v = (val as Record<string, unknown>)[k];
		if (v === undefined) continue;
		out[k] = canonicalizeValueForSignature(v, toolName, cwd, k);
	}
	return out;
}

export function canonicalizeToolCallSignature(toolName: string, input: unknown, cwd?: string): string {
	return `${toolName}:${JSON.stringify(canonicalizeValueForSignature(input ?? {}, toolName, cwd))}`;
}

export function isReadOnlyToolCall(toolName: string, input: unknown): boolean {
	if (
		toolName === "read" ||
		toolName === "grep" ||
		toolName === "find" ||
		toolName === "ls" ||
		toolName === "code_slice"
	) {
		return true;
	}
	if (toolName === "bash" && input && typeof input === "object") {
		const cmd = (input as Record<string, unknown>).command;
		if (typeof cmd === "string" && !isVerificationBashCommand(cmd)) {
			return true;
		}
	}
	return false;
}

export function evaluateDuplicateToolCallGuard(
	state: DuplicateCallGuardState,
	toolName: string,
	input: unknown,
	cwd?: string,
): {
	block: boolean;
	reason?: string;
	warnOnSecondDuplicate?: string;
	consecutiveCount: number;
	windowReadOnlyCount: number;
} {
	const sig = canonicalizeToolCallSignature(toolName, input, cwd);
	if (sig === state.lastToolCallSig) {
		state.consecutiveDuplicateCalls += 1;
	} else {
		state.lastToolCallSig = sig;
		state.consecutiveDuplicateCalls = 1;
	}

	const readOnly = isReadOnlyToolCall(toolName, input);
	let windowReadOnlyCount = 0;
	if (readOnly) {
		state.recentReadOnlyCallSigs.push(sig);
		if (state.recentReadOnlyCallSigs.length > READONLY_PINGPONG_WINDOW) {
			state.recentReadOnlyCallSigs.splice(0, state.recentReadOnlyCallSigs.length - READONLY_PINGPONG_WINDOW);
		}
		for (const s of state.recentReadOnlyCallSigs) {
			if (s === sig) windowReadOnlyCount += 1;
		}
	} else {
		state.recentReadOnlyCallSigs.length = 0;
	}

	const hitConsecutiveLimit = state.consecutiveDuplicateCalls >= 3;
	const hitPingPongLimit = readOnly && windowReadOnlyCount >= 4;
	if (hitConsecutiveLimit || hitPingPongLimit) {
		const guidance =
			toolName === "read" || toolName === "code_slice" || toolName === "grep" || toolName === "find" || toolName === "ls"
				? `You have already read this exact target multiple times without modifying any workspace files. Stop re-reading the same lines: inspect a different \`offset\`/\`limit\` or file, run \`verify_probe\`, or apply your \`edit\`.`
				: toolName === "edit" || toolName === "write"
					? `Do not re-issue the identical \`${toolName}\` call repeatedly. Read the target lines on disk via \`read\` or \`git diff HEAD\` to confirm current file contents before constructing a fresh edit.`
					: `Workspace state has not changed since the previous identical \`${toolName}\` call. Apply an edit or run a different diagnostic command instead of repeating the same call.`;
		const countDesc = hitConsecutiveLimit
			? `${state.consecutiveDuplicateCalls} consecutive times`
			: `${windowReadOnlyCount} times within the last ${state.recentReadOnlyCallSigs.length} read-only calls`;
		return {
			block: true,
			reason: `[Duplicate Tool-Call Circuit Breaker] Blocked \`${toolName}\` invoked ${countDesc} with identical arguments and no intervening workspace change. ${guidance}`,
			consecutiveCount: state.consecutiveDuplicateCalls,
			windowReadOnlyCount,
		};
	}

	if (state.consecutiveDuplicateCalls === 2) {
		return {
			block: false,
			warnOnSecondDuplicate:
				`[Duplicate Call Notice] You just invoked \`${toolName}\` twice consecutively with identical arguments. ` +
				`A third identical call without an intervening change will be blocked — advance to a different range/file, \`verify_probe\`, or \`edit\`.`,
			consecutiveCount: 2,
			windowReadOnlyCount,
		};
	}

	return {
		block: false,
		consecutiveCount: state.consecutiveDuplicateCalls,
		windowReadOnlyCount,
	};
}

export function evaluateConsecutiveEditFailure(
	consecutiveEditErrorsByFile: Map<string, number>,
	relPath: string,
	isError: boolean,
): string | null {
	if (!relPath) return null;
	if (!isError) {
		consecutiveEditErrorsByFile.delete(relPath);
		return null;
	}
	const count = (consecutiveEditErrorsByFile.get(relPath) ?? 0) + 1;
	consecutiveEditErrorsByFile.set(relPath, count);
	if (count < 2) return null;
	return (
		`[Edit Match Recovery] ${count} consecutive \`edit\` attempts on \`${relPath}\` failed to match. ` +
		`Do NOT guess whitespace or surrounding lines from memory — call \`read(path="${relPath}", offset=..., limit=...)\` or \`code_slice\` to inspect exact current lines on disk before retrying \`edit\`.`
	);
}

export function consumePostCompactionSpecAnchor(
	state: { activeUserPrompt: string; pendingPostCompactionSpecRestore: boolean },
	maxChars = 12000,
): string | null {
	if (!state.pendingPostCompactionSpecRestore) return null;
	state.pendingPostCompactionSpecRestore = false;
	const prompt = state.activeUserPrompt.trim();
	if (!prompt) return null;
	const clipped = prompt.length > maxChars ? `${prompt.slice(0, maxChars)}\n...[truncated]` : prompt;
	return (
		`[Post-Compaction Specification Anchor] Conversation history was compacted. ` +
		`Keep the verbatim original task specification below in view so no subtle requirement clause, edge case, or backward-compatibility rule is lost:\n` +
		`${clipped}`
	);
}

export function isTsTypecheckCommand(command: string): boolean {
	return TS_TYPECHECK_CMD_RE.test(command);
}

export function sanitizeBashToolInput(
	input: { command: string; timeout?: number },
	defaultTimeoutSec = DEFAULT_BASH_TIMEOUT_SEC,
	maxTimeoutSec = MAX_BASH_TIMEOUT_SEC,
): { timeoutAdjusted: boolean; jestWorkerCapped: boolean; backgroundDaemonDetached: boolean } {
	let timeoutAdjusted = false;
	if (input.timeout === undefined || !Number.isFinite(input.timeout) || input.timeout <= 0) {
		input.timeout = defaultTimeoutSec;
		timeoutAdjusted = true;
	} else if (input.timeout > maxTimeoutSec) {
		input.timeout = maxTimeoutSec;
		timeoutAdjusted = true;
	}

	let jestWorkerCapped = false;
	if (typeof input.command === "string" && /\bjest\b/.test(input.command)) {
		// Cap unscoped Jest runs to --maxWorkers=2 so 32-core hosts don't spawn 31 Node VMs alongside local inference
		const jestCmdRe =
			/(^|&&|\|\||;)\s*((?:npx\s+(?:--no-install\s+)?|pnpm\s+(?:exec\s+)?|yarn\s+(?:run\s+)?|\.?\/node_modules\/\.bin\/)?jest)(?=\s|$)(?![^|;&\n]*(?:--maxWorkers|-w\s|--runInBand|--version|--help))/g;
		const rewritten = input.command.replace(jestCmdRe, (_full, prefix: string, runner: string) => {
			jestWorkerCapped = true;
			return `${prefix}${prefix ? " " : ""}${runner} --maxWorkers=2`;
		});
		if (jestWorkerCapped) {
			input.command = rewritten;
		}
	}

	let backgroundDaemonDetached = false;
	if (typeof input.command === "string" && /&/.test(input.command)) {
		// Prevent backgrounded dev/web servers (`npx vite preview &`, `python -m http.server &`, `npm run dev &`)
		// from inheriting open stdout/stderr pipes that block child_process completion until the 90s timeout.
		const bgServerRe =
			/(\b(?:(?:npx|pnpm|yarn|bun)\s+vite|vite\s+(?:preview|dev)|npm\s+run\s+(?:dev|preview|start)|next\s+(?:dev|start)|uvicorn|gunicorn|python3?\s+-m\s+http\.server)\b[^;&|\n>]*?)\s+&(?![&>])/g;
		const detached = input.command.replace(bgServerRe, (_full, cmdBody: string) => {
			backgroundDaemonDetached = true;
			return `${cmdBody} >/dev/null 2>&1 </dev/null &`;
		});
		if (backgroundDaemonDetached) {
			input.command = detached;
		}
	}

	return { timeoutAdjusted, jestWorkerCapped, backgroundDaemonDetached };
}

export function workspaceHasTestSuite(cwd: string): boolean {
	try {
		for (const dirName of ["tests", "test", "__tests__", "spec"]) {
			const p = path.join(cwd, dirName);
			if (fs.existsSync(p) && fs.statSync(p).isDirectory()) return true;
		}
		const pkgPath = path.join(cwd, "package.json");
		if (fs.existsSync(pkgPath)) {
			const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
			const testScript = String(pkg?.scripts?.test ?? "");
			if (testScript && !testScript.includes("no test specified")) return true;
		}
	} catch {
		// ignore
	}
	return false;
}

function stripProbeComments(code: string, runtime: ProbeRuntime): string {
	if (runtime === "node" || runtime === "browser") {
		return code
			.replace(/\/\*[\s\S]*?\*\//g, "")
			.replace(/(^|[^:])\/\/.*$/gm, "$1");
	}
	return code.replace(/#.*$/gm, "");
}

export function isFrontendOrGraphicsFilePath(filePath: string): boolean {
	const norm = filePath.replace(/\\/g, "/");
	if (/\.(?:css|scss|sass|less|html|htm|svg|glsl|vert|frag|wgsl|vue|svelte|jsx|tsx)$/i.test(norm)) {
		return true;
	}
	if (!/\.(?:ts|mts|cts|js|mjs|cjs)$/i.test(norm)) {
		return false;
	}
	return /(?:^|\/)(?:ui|components?|styles?|render|renderer|shaders?|scenes?|canvas|webgl|hud|panels?|toolbar)(?:\/|$)/i.test(
		norm,
	);
}

export function analyzeProbeNegativeCoverage(code: string, runtime: ProbeRuntime): ProbeNegativeCoverage {
	const stripped = stripProbeComments(code, runtime);
	const signals: string[] = [];

	const hasTsExpectError =
		runtime === "node" && /(?:\/\/|\/\*)\s*@ts-expect-error\b/.test(code);

	const hasExceptionAssertion =
		hasTsExpectError ||
		(runtime === "python"
			? /\bpytest\.raises\b|\bassertRaises(?:Regex)?\b|\btry\s*:[\s\S]*?\bexcept\b|\.status_code\s*(?:==|!=|in)\s*(?:\[[^\]]*)?(?:4\d\d|5\d\d)\b/.test(
					stripped,
				)
			: runtime === "node" || runtime === "browser"
				? /\bassert\.(?:throws|rejects)\b|\.(?:toThrow|toThrowError|rejects)\b|\btry\s*\{[\s\S]*?\bcatch\b|\.status(?:Code)?\s*(?:===?|!==?)\s*(?:4\d\d|5\d\d)\b/.test(
						stripped,
					)
				: /!\s+\S+|\$\?\s*(?:-ne|-gt|!=)\s*0/.test(stripped));
	if (hasExceptionAssertion) {
		signals.push("exception_or_rejection_path");
	}

	const hasErrorResultCheck =
		/\.(?:isErr|is_err|isFailure)\b|\binstanceof\s+\w*Error\b|\bisinstance\s*\([^,]+,\s*\w*(?:Error|Exception)\b|\berror\b\s*(?:!==|!=|is\s+not)\s*(?:null|undefined|None)\b/.test(
			stripped,
		);
	if (hasErrorResultCheck) {
		signals.push("error_value_inspection");
	}

	const assertionMatches =
		stripped.match(/\b(?:assert(?:\.\w+)?|expect|raise\s+AssertionError)\b/g) ?? [];
	const hasMultiAssertions = assertionMatches.length >= 2;

	if (
		hasMultiAssertions &&
		/(?:[:=]\s*(?:false|False)\b|,\s*(?:false|False)\s*[)\]}])/.test(stripped)
	) {
		signals.push("opt_out_or_disabled_flag");
	}

	if (
		hasMultiAssertions &&
		/(?:\(\s*(?:None|null|undefined|""|''|\[\s*\]|\{\s*\})\s*[,)]|,\s*(?:None|null|undefined|""|''|\[\s*\]|\{\s*\})\s*[)\]}]|(?:===?|!==?|==|!=|\bis(?:\s+not)?)\s*(?:None|null|undefined)\b|\bNumber\.isNaN\b|\bmath\.isnan\b)/.test(
			stripped,
		)
	) {
		signals.push("empty_or_nullish_boundary");
	}

	const hasDifferentialFuzzing =
		assertionMatches.length >= 1 &&
		(/\brandom\.(?:randint|randrange|choice|choices|sample|shuffle|random|seed)\b/.test(stripped) ||
			/\bMath\.random\s*\(/.test(stripped) ||
			/\bitertools\.(?:product|permutations|combinations)\b/.test(stripped));
	if (hasDifferentialFuzzing) {
		signals.push("differential_or_randomized_fuzzing");
	}

	return {
		hasNegativeCoverage: signals.length > 0,
		signals,
	};
}

export interface SettlementGateInput {
	dirtyCodeFiles: Set<string>;
	verifiedSinceLastEdit: boolean;
	negativeProbeVerified: boolean;
	browserProbeVerified?: boolean;
	adversarialCheckCount: number;
	settleGuardCount: number;
	repoTestRunSeen?: boolean;
	repoTestsPassedSinceLastEdit?: boolean;
	broadRepoTestsPassedSinceLastEdit?: boolean;
	postAdversarialEditPendingRetest?: boolean;
	tsTypecheckPending?: boolean;
	mutatedHeadTestFiles?: string[];
	interactiveSession?: boolean;
	phase?: ExecutionPhase;
}

export function evaluateSettlementGate(
	state: SettlementGateInput,
): { shouldBlock: boolean; missingReasons: string[]; promptMessage: string } {
	if (state.dirtyCodeFiles.size === 0) {
		return { shouldBlock: false, missingReasons: [], promptMessage: "" };
	}
	if (state.phase && PHASE_PROFILES[state.phase].skipSettlementGate && state.dirtyCodeFiles.size <= 1) {
		return { shouldBlock: false, missingReasons: [], promptMessage: "" };
	}

	// In interactive human TUI sessions (`ctx.hasUI === true`), NEVER trap the user behind heavy
	// mandatory adversarial_check courtrooms or synthetic negative-path probe demands; only catch
	// genuinely unverified compile/test breakage on files modified in this turn.
	if (state.interactiveSession) {
		if (state.settleGuardCount >= 1) {
			return { shouldBlock: false, missingReasons: [], promptMessage: "" };
		}
		const interactiveMissing: string[] = [];
		const interactiveSteps: string[] = [];
		if (state.tsTypecheckPending) {
			interactiveMissing.push("missing_ts_typecheck");
			interactiveSteps.push("Verify TypeScript types compile cleanly (`tsc --noEmit` or `verify_probe` with `checkTypes: true`).");
		}
		if (state.repoTestRunSeen && state.repoTestsPassedSinceLastEdit === false) {
			interactiveMissing.push("missing_repo_regression_test");
			interactiveSteps.push("Re-run the affected project tests to confirm your latest edit passes.");
		}
		if (interactiveMissing.length === 0) {
			return { shouldBlock: false, missingReasons: [], promptMessage: "" };
		}
		const modifiedList = Array.from(state.dirtyCodeFiles).slice(0, 6).join(", ");
		return {
			shouldBlock: true,
			missingReasons: interactiveMissing,
			promptMessage: `[Quick Compile/Test Check] Before concluding edits to (${modifiedList}): ${interactiveSteps.join(" ")}`,
		};
	}

	// Tier 2: only allow a second gate firing if source files were edited AFTER adversarial_check
	// without re-running existing project tests / TypeScript typecheck (prevents late P2P regressions).
	if (state.settleGuardCount >= 2) {
		return { shouldBlock: false, missingReasons: [], promptMessage: "" };
	}
	if (state.settleGuardCount === 1 && !state.postAdversarialEditPendingRetest) {
		return { shouldBlock: false, missingReasons: [], promptMessage: "" };
	}

	const modifiedList = Array.from(state.dirtyCodeFiles).slice(0, 6).join(", ");
	const mutatedTests = state.mutatedHeadTestFiles ?? [];
	const testIntegritySuffix =
		mutatedTests.length > 0
			? ` WARNING: Pre-existing tracked HEAD test file(s) (${mutatedTests.slice(0, 4).join(", ")}) have modified/removed lines — verify via \`git diff HEAD\` that no pre-existing HEAD test assertion was altered to mask a pass-to-pass regression (external CI evaluates against pristine HEAD tests).`
			: "";

	if (state.settleGuardCount === 1 && state.postAdversarialEditPendingRetest) {
		const reasons: string[] = ["post_audit_edit_untested"];
		if (state.tsTypecheckPending) reasons.push("missing_ts_typecheck");
		const tsClause = state.tsTypecheckPending
			? " and verify TypeScript types (`verify_probe` with `checkTypes: true` or `tsc --noEmit`)"
			: "";
		return {
			shouldBlock: true,
			missingReasons: reasons,
			promptMessage:
				`[Post-Audit Pass-to-Pass Regression Gate] Source file(s) (${modifiedList}) were modified AFTER \`adversarial_check\` without re-running existing project tests. ` +
				`Late negative-path edits frequently break pre-existing default/legacy behavior: re-run the project's full existing test suite${tsClause} now and fix any regression before concluding.${testIntegritySuffix}`,
		};
	}

	const nonTestDirtyFiles = Array.from(state.dirtyCodeFiles).filter((f) => !TEST_FILE_PATH_RE.test(f));
	const allDirtyAreFrontendOrGraphics =
		nonTestDirtyFiles.length > 0 && nonTestDirtyFiles.every((f) => isFrontendOrGraphicsFilePath(f));
	const negativeSatisfied =
		state.negativeProbeVerified || (Boolean(state.browserProbeVerified) && allDirtyAreFrontendOrGraphics);

	const missingReasons: string[] = [];
	if (!state.verifiedSinceLastEdit) {
		missingReasons.push("unverified_latest_edit");
	}
	if (!negativeSatisfied) {
		missingReasons.push("missing_negative_probe");
	}
	if (state.adversarialCheckCount < 1) {
		missingReasons.push("missing_adversarial_check");
	}
	if (state.repoTestRunSeen && state.repoTestsPassedSinceLastEdit === false) {
		missingReasons.push("missing_repo_regression_test");
	} else if (state.repoTestRunSeen && state.broadRepoTestsPassedSinceLastEdit === false) {
		missingReasons.push("missing_broad_repo_test");
	}
	if (state.tsTypecheckPending) {
		missingReasons.push("missing_ts_typecheck");
	}

	if (missingReasons.length === 0) {
		return { shouldBlock: false, missingReasons: [], promptMessage: "" };
	}

	const requiredSteps: string[] = [];

	if (!negativeSatisfied || !state.verifiedSinceLastEdit) {
		requiredSteps.push(
			allDirtyAreFrontendOrGraphics
				? "Run `verify_probe(runtime='browser', ...)` (testing interactive UI/Canvas/WebGL states, cancel/undo/error-free rendering, and smooth FPS) or a negative-path `verify_probe` covering edge/disabled states."
				: "Run `verify_probe` testing NEGATIVE, REJECTION & CONFLICT (plus LEGACY-DEFAULT) cases — not just happy paths: invalid/malformed inputs (exact exception/error/status types), explicit-vs-implicit override/collision precedence, opt-out/disabled flags (`false`/`None`), empty/null/chunk-boundary inputs, and unchanged legacy behavior when new options/syntax are absent.",
		);
	}
	if (state.tsTypecheckPending) {
		requiredSteps.push(
			"Verify compile-time TypeScript types via `verify_probe(runtime='node', checkTypes=true, ...)` or `tsc --noEmit` so generic inference and overload signatures compile cleanly.",
		);
	}
	if (
		state.repoTestRunSeen &&
		(state.repoTestsPassedSinceLastEdit === false || state.broadRepoTestsPassedSinceLastEdit === false)
	) {
		requiredSteps.push(
			"Run the repository's FULL existing test suite (e.g. top-level `pytest` / `stestr run` / `npm test`, including functional & integration test directories rather than only a single test file) to guarantee zero pass-to-pass (P2P) regressions.",
		);
	}
	if (state.adversarialCheckCount < 1) {
		requiredSteps.push(
			"Call `adversarial_check(mode='code_review')` to run parallel positive-completeness/twin-codepath and negative-path/backward-compatibility verification against your actual modified files on disk.",
		);
	}

	const numbered = requiredSteps.map((s, idx) => `${idx + 1}. ${s}`).join(" ");
	const promptMessage =
		`[Negative-Path & Specification Gate] Modified source file(s) (${modifiedList}) currently lack complete verification (${missingReasons.join(", ")}). ` +
		`Before concluding: ${numbered} Keep your verified on-disk implementation intact unless a concrete failing witness is reproduced first, fix any discovered failure, and confirm existing project tests pass.${testIntegritySuffix}`;

	return {
		shouldBlock: true,
		missingReasons,
		promptMessage,
	};
}

function extractAssistantText(msg: AssistantMessage): string {
	const textParts: string[] = [];
	for (const block of msg.content) {
		if (block.type === "text" && block.text.trim()) {
			textParts.push(block.text.trim());
		}
	}
	return textParts.join("\n\n");
}

function runGitQuiet(cwd: string, args: string[]): string | null {
	try {
		return execFileSync("git", args, {
			cwd,
			encoding: "utf8",
			stdio: ["ignore", "pipe", "ignore"],
			timeout: 4000,
			maxBuffer: 4 * 1024 * 1024,
		});
	} catch {
		return null;
	}
}

function parseDiffChangedWindows(diffZeroText: string, totalLines: number, pad = 40): Array<[number, number]> {
	const rawRanges: Array<[number, number]> = [];
	rawRanges.push([1, Math.min(totalLines, 55)]);

	const hunkRe = /^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@/gm;
	let m: RegExpExecArray | null;
	while ((m = hunkRe.exec(diffZeroText)) !== null) {
		const start = Math.max(1, Number.parseInt(m[1] ?? "1", 10));
		const count = m[2] !== undefined ? Math.max(1, Number.parseInt(m[2], 10)) : 1;
		const lo = Math.max(1, start - pad);
		const hi = Math.min(totalLines, start + count - 1 + pad);
		rawRanges.push([lo, hi]);
	}

	rawRanges.sort((a, b) => a[0] - b[0]);
	const merged: Array<[number, number]> = [];
	for (const [lo, hi] of rawRanges) {
		const prev = merged[merged.length - 1];
		if (prev && lo <= prev[1] + 5) {
			prev[1] = Math.max(prev[1], hi);
		} else {
			merged.push([lo, hi]);
		}
	}
	return merged;
}

export function buildAuthoritativeSpecification(
	callerProblem: string,
	activeUserPrompt: string,
	maxPromptChars = 18000,
): string {
	const summary = callerProblem.trim();
	const rawPrompt = activeUserPrompt.trim();
	if (!rawPrompt) return summary;

	const normSummary = summary.replace(/\s+/g, " ");
	const normPrompt = rawPrompt.replace(/\s+/g, " ");
	if (normSummary.includes(normPrompt)) {
		return summary;
	}

	let boundedPrompt = rawPrompt;
	if (boundedPrompt.length > maxPromptChars) {
		const headLen = Math.floor(maxPromptChars * 0.67);
		const tailLen = maxPromptChars - headLen;
		boundedPrompt =
			`${boundedPrompt.slice(0, headLen)}\n\n` +
			`[... ${boundedPrompt.length - maxPromptChars} middle chars omitted ...]\n\n` +
			`${boundedPrompt.slice(boundedPrompt.length - tailLen)}`;
	}

	if (!summary || normPrompt.includes(normSummary)) {
		return boundedPrompt;
	}

	return (
		`Authoritative Original User Request (ground truth — verify EVERY requirement, edge case, option, return shape, and error rule against this):\n` +
		`${boundedPrompt}\n\n` +
		`Agent Problem Summary / Focus:\n${summary}`
	);
}

function isIgnoredProbeFile(nameOrRel: string): boolean {
	const base = path.basename(nameOrRel);
	return base.startsWith(".pi_verify_probe_") || base.startsWith(".pi_verify_tsconfig_");
}

function truncateBlockPreservingDiff(bodyText: string, maxChars: number): string {
	if (bodyText.length <= maxChars) return bodyText;
	const diffMarker = "\n\n--- Unified Diff (";
	const diffIdx = bodyText.indexOf(diffMarker);
	if (diffIdx > 0) {
		const codePart = bodyText.slice(0, diffIdx);
		const diffPart = bodyText.slice(diffIdx);
		const diffBudget = Math.min(diffPart.length, Math.floor(maxChars * 0.45));
		const codeBudget = Math.max(600, maxChars - diffBudget - 60);
		const trimmedCode =
			codePart.length > codeBudget
				? `${codePart.slice(0, codeBudget)}\n... [${codePart.length - codeBudget} code chars omitted under multi-file budget] ...`
				: codePart;
		const trimmedDiff =
			diffPart.length > diffBudget
				? `${diffPart.slice(0, diffBudget)}\n... [${diffPart.length - diffBudget} diff chars omitted] ...`
				: diffPart;
		return `${trimmedCode}${trimmedDiff}`;
	}
	const head = Math.floor(maxChars * 0.7);
	const tail = Math.max(200, maxChars - head - 60);
	return `${bodyText.slice(0, head)}\n... [${bodyText.length - head - tail} chars omitted] ...\n${bodyText.slice(bodyText.length - tail)}`;
}

export interface HeadTestMutation {
	relPath: string;
	removedLines: string[];
	diffExcerpt: string;
}

export function inspectModifiedHeadTests(
	cwd: string,
	preExistingDirtyAbs?: ReadonlySet<string>,
	explicitlyEditedFiles?: ReadonlySet<string>,
): HeadTestMutation[] {
	const isGitRepo = runGitQuiet(cwd, ["rev-parse", "--is-inside-work-tree"])?.trim() === "true";
	if (!isGitRepo) return [];
	const changedOut = runGitQuiet(cwd, ["diff", "HEAD", "--name-only", "--diff-filter=MD"]);
	if (!changedOut) return [];

	const explicitAbs = new Set<string>();
	if (explicitlyEditedFiles) {
		for (const f of explicitlyEditedFiles) {
			explicitAbs.add(path.isAbsolute(f) ? f : path.resolve(cwd, f));
		}
	}

	const PURE_COMMENT_OR_IMPORT_RE =
		/^(?:#|\/\/|\/\*|\*|\*\/|import\s+|from\s+[A-Za-z0-9_.]+\s+import\s+|export\s+\{)/;

	const mutations: HeadTestMutation[] = [];
	for (const rawRel of changedOut.split(/\r?\n/)) {
		const relPath = rawRel.trim();
		if (
			!relPath ||
			!TEST_FILE_PATH_RE.test(relPath) ||
			DOC_ONLY_FILE_RE.test(relPath) ||
			LOCK_OR_GENERATED_FILE_RE.test(relPath) ||
			isIgnoredProbeFile(relPath)
		) {
			continue;
		}
		const absPath = path.resolve(cwd, relPath);
		if (preExistingDirtyAbs?.has(absPath) && !explicitAbs.has(absPath)) {
			continue;
		}
		const diffZero = runGitQuiet(cwd, ["diff", "HEAD", "-U0", "--", relPath]) ?? "";
		if (!diffZero.trim()) continue;

		const removedLines: string[] = [];
		for (const line of diffZero.split(/\r?\n/)) {
			if (!line.startsWith("-") || line.startsWith("---")) continue;
			const body = line.slice(1).trim();
			if (!body || PURE_COMMENT_OR_IMPORT_RE.test(body)) continue;
			if (/^[()[\]{},;]+$/.test(body)) continue;
			removedLines.push(body);
		}
		if (removedLines.length > 0) {
			const diffContext = runGitQuiet(cwd, ["diff", "HEAD", "-U2", "--", relPath])?.trim() ?? diffZero.trim();
			mutations.push({
				relPath,
				removedLines: removedLines.slice(0, 6),
				diffExcerpt: diffContext.slice(0, 2200),
			});
		}
	}
	return mutations;
}

const TOUCHPOINT_NOISE_IDENTIFIERS = new Set([
	"self",
	"this",
	"super",
	"cls",
	"args",
	"kwargs",
	"return",
	"value",
	"values",
	"result",
	"results",
	"item",
	"items",
	"data",
	"name",
	"type",
	"types",
	"true",
	"false",
	"True",
	"False",
	"None",
	"null",
	"undefined",
	"string",
	"number",
	"boolean",
	"object",
	"Record",
	"Array",
	"Promise",
	"Error",
	"ValueError",
	"TypeError",
	"KeyError",
	"RuntimeError",
	"index",
	"length",
	"count",
	"input",
	"output",
	"default",
	"init",
	"__init__",
	"constructor",
	"toString",
	"from",
	"import",
	"export",
	"const",
	"async",
	"await",
	"function",
	"class",
	"interface",
	"options",
	"config",
	"params",
]);

function deriveParallelTwinSymbols(sym: string): string[] {
	const twins: string[] = [];
	if (/^iter_[A-Za-z0-9_]+$/.test(sym)) twins.push(`a${sym}`);
	else if (/^aiter_[A-Za-z0-9_]+$/.test(sym)) twins.push(sym.slice(1));
	else if (/^(?:read|write|send|close|open|connect)(?:_[A-Za-z0-9_]+)?$/.test(sym)) twins.push(`a${sym}`);
	else if (/^a(?:read|write|send|close|open|connect)(?:_[A-Za-z0-9_]+)?$/.test(sym)) twins.push(sym.slice(1));
	else if (sym === "__iter__") twins.push("__aiter__");
	else if (sym === "__aiter__") twins.push("__iter__");
	else if (sym === "__enter__") twins.push("__aenter__");
	else if (sym === "__aenter__") twins.push("__enter__");
	else if (/^Async[A-Z]\w*$/.test(sym)) twins.push(sym.slice(5), `Sync${sym.slice(5)}`);
	else if (/^Sync[A-Z]\w*$/.test(sym)) twins.push(sym.slice(4), `Async${sym.slice(4)}`);
	else if (/^[A-Z]\w*Async$/.test(sym)) twins.push(sym.slice(0, -5), `${sym.slice(0, -5)}Sync`);
	else if (/^[A-Z]\w*Sync$/.test(sym)) twins.push(sym.slice(0, -4), `${sym.slice(0, -4)}Async`);
	return twins;
}

function discoverCrossRepoTouchpoints(
	cwd: string,
	dirtyProdFiles: string[],
	effectiveDirtyAbs: ReadonlySet<string>,
	isGitRepo: boolean,
): { formattedBlock: string; topAbsFiles: string[] } {
	if (dirtyProdFiles.length === 0) {
		return { formattedBlock: "", topAbsFiles: [] };
	}

	const candidateSyms = new Set<string>();
	const addSym = (raw: string | undefined) => {
		const s = (raw ?? "").trim();
		if (
			s.length >= 3 &&
			s.length <= 48 &&
			/^[A-Za-z_][A-Za-z0-9_]*$/.test(s) &&
			!TOUCHPOINT_NOISE_IDENTIFIERS.has(s)
		) {
			candidateSyms.add(s);
			for (const twin of deriveParallelTwinSymbols(s)) {
				if (!TOUCHPOINT_NOISE_IDENTIFIERS.has(twin)) candidateSyms.add(twin);
			}
		}
	};

	const dirtyRels = dirtyProdFiles.map((a) => path.relative(cwd, a));
	const diffZero = isGitRepo ? runGitQuiet(cwd, ["diff", "HEAD", "-U0", "--", ...dirtyRels]) ?? "" : "";

	if (diffZero) {
		const hunkHeaderRe =
			/^@@\s+[^\n]+?\s+@@\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{2,})/gm;
		const declLineRe =
			/^[+-]\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:public\s+|private\s+|protected\s+|static\s+|readonly\s+|abstract\s+)*(?:def|class|function|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{2,})/gm;
		const methodLineRe =
			/^[+-]\s*(?:async\s+|public\s+|private\s+|protected\s+|static\s+)+([A-Za-z_][A-Za-z0-9_]{2,})\s*[<(]/gm;
		const attrLineRe =
			/^\+.*?\b(?:self|this|cls|config|options|settings|params|state|context)\.([A-Za-z_][A-Za-z0-9_]{3,})\b/gm;
		const kwParamRe = /^\+\s*([a-z_][a-z0-9_]{4,})\s*(?::\s*[^=,\n]+)?\s*=/gm;

		for (const re of [hunkHeaderRe, declLineRe, methodLineRe, attrLineRe, kwParamRe]) {
			let m: RegExpExecArray | null;
			while ((m = re.exec(diffZero)) !== null) {
				addSym(m[1]);
				if (candidateSyms.size >= 12) break;
			}
			if (candidateSyms.size >= 12) break;
		}
	}

	if (candidateSyms.size < 4) {
		const fileDeclRe =
			/^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:def|class|function|interface)\s+([A-Za-z_][A-Za-z0-9_]{2,})/gm;
		for (const abs of dirtyProdFiles) {
			try {
				const text = fs.readFileSync(abs, "utf8").slice(0, 16000);
				let m: RegExpExecArray | null;
				while ((m = fileDeclRe.exec(text)) !== null) {
					addSym(m[1]);
					if (candidateSyms.size >= 10) break;
				}
			} catch {
				// ignore
			}
			if (candidateSyms.size >= 10) break;
		}
	}

	const symbols = [...candidateSyms].slice(0, 10);
	if (symbols.length === 0) {
		return { formattedBlock: "", topAbsFiles: [] };
	}

	const pattern = `\\b(?:${symbols.join("|")})\\b`;
	let searchOut: string | null = null;
	try {
		searchOut = execFileSync(
			"rg",
			[
				"-n",
				"--no-heading",
				"--color",
				"never",
				"--max-count",
				"6",
				"--max-filesize",
				"512K",
				"-g",
				"!**/{node_modules,dist,build,coverage,.git,__pycache__,.venv,venv,.tox}/**",
				"-e",
				pattern,
				".",
			],
			{
				cwd,
				encoding: "utf8",
				stdio: ["ignore", "pipe", "ignore"],
				timeout: 1800,
				maxBuffer: 2 * 1024 * 1024,
			},
		);
	} catch (err: unknown) {
		if (err && typeof err === "object" && "stdout" in err && typeof (err as { stdout?: unknown }).stdout === "string") {
			searchOut = (err as { stdout: string }).stdout;
		} else if (isGitRepo) {
			searchOut = runGitQuiet(cwd, ["grep", "-n", "-E", pattern]);
		}
	}

	if (!searchOut || !searchOut.trim()) {
		return { formattedBlock: "", topAbsFiles: [] };
	}

	const dirtyDirs = new Set(dirtyProdFiles.map((a) => path.dirname(a)));
	const byFile = new Map<
		string,
		{ abs: string; matchedSyms: Set<string>; snippets: string[]; sameDir: boolean }
	>();
	const CODE_EXT_RE = /\.(?:py|ts|tsx|js|jsx|mjs|cjs|rs|go|java|c|cpp|h|hpp)$/i;

	for (const rawLine of searchOut.split(/\r?\n/)) {
		const m = /^(.+?):(\d+):(.*)$/.exec(rawLine);
		if (!m) continue;
		const relPath = (m[1] ?? "").replace(/^\.[\\/]/, "").trim();
		const lineNo = m[2] ?? "1";
		const snippet = (m[3] ?? "").trim();
		if (
			!relPath ||
			!CODE_EXT_RE.test(relPath) ||
			TEST_FILE_PATH_RE.test(relPath) ||
			DOC_ONLY_FILE_RE.test(relPath) ||
			LOCK_OR_GENERATED_FILE_RE.test(relPath) ||
			isIgnoredProbeFile(relPath)
		) {
			continue;
		}
		const abs = path.resolve(cwd, relPath);
		if (effectiveDirtyAbs.has(abs)) continue;

		let entry = byFile.get(relPath);
		if (!entry) {
			entry = {
				abs,
				matchedSyms: new Set<string>(),
				snippets: [],
				sameDir: dirtyDirs.has(path.dirname(abs)),
			};
			byFile.set(relPath, entry);
		}
		for (const sym of symbols) {
			if (snippet.includes(sym)) entry.matchedSyms.add(sym);
		}
		if (entry.snippets.length < 3 && snippet) {
			entry.snippets.push(`    L${lineNo}: ${snippet.slice(0, 140)}`);
		}
	}

	if (byFile.size === 0) {
		return { formattedBlock: "", topAbsFiles: [] };
	}

	const ranked = [...byFile.entries()].sort((a, b) => {
		const scoreA = a[1].matchedSyms.size * 10 + (a[1].sameDir ? 3 : 0) + a[1].snippets.length;
		const scoreB = b[1].matchedSyms.size * 10 + (b[1].sameDir ? 3 : 0) + b[1].snippets.length;
		return scoreB - scoreA || a[0].localeCompare(b[0]);
	});

	const lines: string[] = [
		`=== Cross-Repo Parallel Touchpoints (${Math.min(8, ranked.length)} unmodified production file(s) referencing touched/twin symbols: ${symbols.slice(0, 8).join(", ")}) ===`,
	];
	for (const [relPath, info] of ranked.slice(0, 8)) {
		lines.push(`  [unmodified-touchpoint] ${relPath} (matches: ${[...info.matchedSyms].join(", ")})`);
		for (const snip of info.snippets) {
			lines.push(snip);
		}
	}
	const formattedBlock = lines.join("\n").slice(0, 2600);
	const topAbsFiles = ranked
		.slice(0, 4)
		.map(([, info]) => info.abs)
		.filter((abs) => fs.existsSync(abs));

	return { formattedBlock, topAbsFiles };
}

export function collectWorkspaceCodeSnapshot(
	cwd: string,
	dirtyFiles: ReadonlySet<string>,
	maxTotalChars = 36000,
	preExistingDirtyAbs?: ReadonlySet<string>,
): string {
	const isGitRepo = runGitQuiet(cwd, ["rev-parse", "--is-inside-work-tree"])?.trim() === "true";
	const effectiveDirtyAbs = new Set<string>();

	for (const f of dirtyFiles) {
		const abs = path.isAbsolute(f) ? f : path.resolve(cwd, f);
		const rel = path.relative(cwd, abs);
		if (
			!DOC_ONLY_FILE_RE.test(rel) &&
			!LOCK_OR_GENERATED_FILE_RE.test(rel) &&
			!isIgnoredProbeFile(abs) &&
			fs.existsSync(abs) &&
			fs.statSync(abs).isFile()
		) {
			effectiveDirtyAbs.add(abs);
		}
	}

	if (isGitRepo) {
		const statusOut = runGitQuiet(cwd, ["status", "--porcelain", "-uall"]);
		if (statusOut) {
			for (const rawLine of statusOut.split(/\r?\n/)) {
				if (rawLine.length < 4) continue;
				let relPath = rawLine.slice(3).trim();
				const arrowIdx = relPath.indexOf(" -> ");
				if (arrowIdx >= 0) relPath = relPath.slice(arrowIdx + 4).trim();
				if (relPath.startsWith('"') && relPath.endsWith('"')) {
					relPath = relPath.slice(1, -1);
				}
				if (
					!relPath ||
					DOC_ONLY_FILE_RE.test(relPath) ||
					LOCK_OR_GENERATED_FILE_RE.test(relPath) ||
					isIgnoredProbeFile(relPath)
				) {
					continue;
				}
				const abs = path.resolve(cwd, relPath);
				// Ignore pre-existing uncommitted user WIP files that were already dirty before this prompt started
				if (preExistingDirtyAbs?.has(abs)) {
					continue;
				}
				if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
					effectiveDirtyAbs.add(abs);
				}
			}
		}
	}

	// Prioritize modified production source files FIRST so multi-file patches never drop late source files
	const dirtyProdFiles: string[] = [];
	const dirtyTestFiles: string[] = [];
	for (const abs of [...effectiveDirtyAbs].sort()) {
		const rel = path.relative(cwd, abs);
		if (TEST_FILE_PATH_RE.test(rel)) dirtyTestFiles.push(abs);
		else dirtyProdFiles.push(abs);
	}

	const touchpoints = discoverCrossRepoTouchpoints(cwd, dirtyProdFiles, effectiveDirtyAbs, isGitRepo);
	const mutatedHeadTests = isGitRepo
		? inspectModifiedHeadTests(cwd, preExistingDirtyAbs, effectiveDirtyAbs)
		: [];

	const siblingFiles: string[] = [];
	const seen = new Set<string>([...dirtyProdFiles, ...dirtyTestFiles]);
	for (const tpAbs of touchpoints.topAbsFiles) {
		if (!seen.has(tpAbs) && !preExistingDirtyAbs?.has(tpAbs)) {
			seen.add(tpAbs);
			siblingFiles.push(tpAbs);
		}
	}
	for (const abs of dirtyProdFiles) {
		if (seen.size >= 12) break;
		const dir = path.dirname(abs);
		try {
			for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
				if (!entry.isFile() || isIgnoredProbeFile(entry.name)) continue;
				const siblingAbs = path.join(dir, entry.name);
				const siblingRel = path.relative(cwd, siblingAbs);
				if (
					seen.has(siblingAbs) ||
					preExistingDirtyAbs?.has(siblingAbs) ||
					DOC_ONLY_FILE_RE.test(entry.name) ||
					LOCK_OR_GENERATED_FILE_RE.test(siblingRel)
				) {
					continue;
				}
				if (/\.(?:py|ts|tsx|js|mjs|cjs|rs|go|java|c|cpp|h|hpp)$/i.test(entry.name)) {
					seen.add(siblingAbs);
					siblingFiles.push(siblingAbs);
				}
				if (seen.size >= 12) break;
			}
		} catch {
			// ignore
		}
	}

	const chunks: string[] = [];
	let usedChars = 0;

	if (dirtyProdFiles.length + dirtyTestFiles.length > 0) {
		const manifestLines = [
			`=== Workspace Modification Manifest (${dirtyProdFiles.length} source, ${dirtyTestFiles.length} test file(s)) ===`,
			...dirtyProdFiles.map((a) => `  [modified-source] ${path.relative(cwd, a)}`),
			...dirtyTestFiles.map((a) => `  [modified-test]   ${path.relative(cwd, a)}`),
		];
		const dirtyRelsForStat = [...effectiveDirtyAbs].map((a) => path.relative(cwd, a));
		const diffStat =
			isGitRepo && dirtyRelsForStat.length > 0
				? runGitQuiet(cwd, ["diff", "--stat", "HEAD", "--", ...dirtyRelsForStat])?.trim()
				: "";
		if (diffStat) {
			manifestLines.push("--- git diff --stat HEAD ---", diffStat.slice(0, 1800));
		}
		if (mutatedHeadTests.length > 0) {
			manifestLines.push(
				"=== WARNING: Pre-Existing Tracked HEAD Test Lines Modified/Removed ===",
				"External CI/regression suites evaluate against pristine HEAD tests. Verify whether any removed/changed HEAD assertion below is masking a backward-compatibility (P2P) regression:",
				...mutatedHeadTests.map((m) => `--- ${m.relPath} ---\n${m.diffExcerpt.slice(0, 1100)}`),
			);
		}
		if (touchpoints.formattedBlock) {
			manifestLines.push(touchpoints.formattedBlock);
		}
		const manifestBlock = manifestLines.join("\n");
		chunks.push(manifestBlock);
		usedChars += manifestBlock.length;
	}

	const FULL_FILE_LINE_THRESHOLD = 320;
	const renderFileBody = (abs: string, isModified: boolean): { header: string; body: string } | null => {
		try {
			const raw = fs.readFileSync(abs, "utf8");
			const lines = raw.split(/\r?\n/);
			const rel = path.relative(cwd, abs);
			const tag = isModified ? "modified" : "sibling";
			let bodyText = "";

			if (lines.length <= FULL_FILE_LINE_THRESHOLD) {
				bodyText = lines.map((ln, idx) => `L${idx + 1}: ${ln}`).join("\n");
				if (isGitRepo && isModified) {
					const compactDiff = runGitQuiet(cwd, ["diff", "HEAD", "-U3", "--", rel])?.trim();
					if (compactDiff) {
						bodyText += `\n\n--- Unified Diff (${rel}) ---\n${compactDiff.slice(0, 6000)}`;
					}
				}
			} else if (isGitRepo && isModified) {
				const diffZero = runGitQuiet(cwd, ["diff", "HEAD", "-U0", "--", rel]) ?? "";
				const diffCompact = runGitQuiet(cwd, ["diff", "HEAD", "-U5", "--", rel])?.trim() ?? "";
				if (diffZero.trim()) {
					const windows = parseDiffChangedWindows(diffZero, lines.length, 40);
					const renderedWindows = windows.map(([lo, hi]) => {
						const slice = lines
							.slice(lo - 1, hi)
							.map((ln, idx) => `L${lo + idx}: ${ln}`)
							.join("\n");
						return `--- Lines L${lo}..L${hi} of ${lines.length} ---\n${slice}`;
					});
					bodyText = renderedWindows.join("\n...\n");
					if (diffCompact) {
						bodyText += `\n\n--- Unified Diff (${rel}) ---\n${diffCompact.slice(0, 8000)}`;
					}
				} else {
					const head = lines
						.slice(0, 200)
						.map((ln, idx) => `L${idx + 1}: ${ln}`)
						.join("\n");
					const tailStart = Math.max(200, lines.length - 120);
					const tail = lines
						.slice(tailStart)
						.map((ln, idx) => `L${tailStart + idx + 1}: ${ln}`)
						.join("\n");
					bodyText = `${head}\n...\n${tail}`;
				}
			} else {
				bodyText = lines
					.slice(0, 180)
					.map((ln, idx) => `L${idx + 1}: ${ln}`)
					.join("\n");
			}

			return {
				header: `=== File: ${rel} (${tag}, ${lines.length} lines) ===`,
				body: bodyText,
			};
		} catch {
			return null;
		}
	};

	// Guarantee every modified production source file gets fair budget share so none are dropped!
	const prodPoolBudget = Math.max(8000, Math.floor((maxTotalChars - usedChars) * (dirtyTestFiles.length || siblingFiles.length ? 0.84 : 0.98)));
	for (let idx = 0; idx < dirtyProdFiles.length; idx++) {
		const rendered = renderFileBody(dirtyProdFiles[idx]!, true);
		if (!rendered) continue;
		const remainingProd = dirtyProdFiles.length - idx;
		const remainingPool = Math.max(2400 * remainingProd, prodPoolBudget - (usedChars - (chunks[0]?.length ?? 0)));
		const fairQuota = Math.max(2400, Math.floor(remainingPool / remainingProd));
		const boundedBody = truncateBlockPreservingDiff(rendered.body, fairQuota);
		const block = `${rendered.header}\n${boundedBody}`;
		chunks.push(block);
		usedChars += block.length;
	}

	// Append modified test files & unmodified siblings within remaining total budget
	const secondaryFiles: Array<{ abs: string; modified: boolean }> = [
		...dirtyTestFiles.map((abs) => ({ abs, modified: true })),
		...siblingFiles.map((abs) => ({ abs, modified: false })),
	];
	for (const item of secondaryFiles) {
		const remaining = maxTotalChars - usedChars;
		if (remaining < 1200) break;
		const rendered = renderFileBody(item.abs, item.modified);
		if (!rendered) continue;
		const boundedBody = truncateBlockPreservingDiff(rendered.body, Math.min(remaining - 120, 6500));
		const block = `${rendered.header}\n${boundedBody}`;
		if (usedChars + block.length > maxTotalChars && chunks.length > 1) break;
		chunks.push(block);
		usedChars += block.length;
	}

	return chunks.join("\n\n");
}

export function buildCodeReviewPrompts(
	authoritativeSpec: string,
	fullContextSection: string,
	candidateSolution: string,
	visualAuditContext?: {
		telemetrySummary?: string;
		imageCount?: number;
	},
): {
	sharedSystemPrompt: string;
	sharedArtifactPrefix: string;
	branch1User: string;
	branch2User: string;
	buildArbitratorUser: (branch1Text: string, branch2Text: string) => string;
} {
	const telemetryBlock = visualAuditContext?.telemetrySummary?.trim()
		? `\n\nBrowser & Visual Runtime Telemetry:\n${visualAuditContext.telemetrySummary.trim()}`
		: "";
	const hasVisualImages = (visualAuditContext?.imageCount ?? 0) > 0;
	const visualClauseBranch1 =
		hasVisualImages || telemetryBlock
			? `\n5. Visual & Interactive Specification Compliance: if Browser & Visual Runtime Telemetry or rendered screenshot(s) are attached, check ONLY for objective render/UI failures or missing specification features (blank/black/unrendered canvases, WebGL/shader/console/HTTP errors, geometry/water/camera clipping or polygon tearing, overlapping or inaccessible UI controls). Do NOT second-guess or override the author's subjective art direction, color palette, or aesthetic styling, and do NOT ask to reduce detail for headless test-adapter FPS when targeting discrete desktop GPU hardware.`
			: "";
	const visualClauseBranch2 =
		hasVisualImages || telemetryBlock
			? `\n6. Interactive UI, State-Reversal & Visual Lifecycle Edge Cases: verify from the code, telemetry, and any attached screenshot(s) that rapid slider/worker updates cancel stale jobs cleanly, undo/redo and mode-exit shortcuts (e.g. \`Escape\` leaving playtest/fullscreen modes) restore the full editor UI and exact prior state cleanly, ground/water/camera collision avoids clipping into surfaces, and GPU buffers/textures are disposed on regeneration.`
			: "";
	const antiHallucinationBranch1 = `STRICT ANTI-HALLUCINATION RULE: Do NOT invent style nits, subjective aesthetic preferences, or extra requirements not stated or implied by the specification and existing codebase contracts. Only output \`VERDICT: DEFECT_FOUND\` if you can cite an unimplemented specification clause, an untouched parallel codepath, an objective broken render/UI error, or construct a concrete input + line-level failure trace.`;
	const arbitratorVisualRule = "";

	// Keep `Candidate Solution` OUT of the shared prefix so Branch 1 (`completeness-verifier`)
	// remains 100% unanchored to the agent's self-summary while Branch 1, Branch 2, and
	// Arbitrator still share ~96% of prompt tokens (Problem + Workspace Files + Touchpoints) in KV cache!
	const sharedArtifactPrefix =
		`=== SHARED VERIFICATION ARTIFACT ===\n` +
		`Problem / Specification:\n${authoritativeSpec}${fullContextSection}${telemetryBlock}\n` +
		`=== END SHARED VERIFICATION ARTIFACT ===\n\n`;

	const candBlock = `Agent Candidate Summary:\n${candidateSolution.trim()}\n\n`;

	const branch1User =
		`${sharedArtifactPrefix}` +
		`=== YOUR AUDIT ROLE: UNANCHORED COMPLETENESS & PARALLEL-TOUCHPOINT VERIFIER ===\n` +
		`Audit the actual workspace source files, unified diffs, and Cross-Repo Parallel Touchpoints clause-by-clause against the Problem / Specification (without relying on any self-report):\n` +
		`1. Omitted specification clauses: verify every requirement, option/parameter combination, return field/type, formatting rule, and error contract in the specification against the actual code/diff.\n` +
		`2. Missed parallel / twin codepaths: inspect the Cross-Repo Parallel Touchpoints and sibling files for any untouched twin implementation that also needs the fix — including synchronous vs asynchronous counterparts, delegating/composition wrappers, metadata/type projections, sibling backends/adapters/implementations, and public barrel/type exports.\n` +
		`3. Shallow-vs-deep copy aliasing (\`dict(x)\` / \`{...x}\` / \`slice()\` leaving nested arrays/lists/dicts/Maps/Sets shared) and cross-file caller/callee or TypeScript generic signature mismatches.\n` +
		`4. Pre-existing HEAD test integrity: if the manifest warns that pre-existing tracked \`HEAD\` test assertions were altered/removed, verify whether production code broke an existing contract that pristine \`HEAD\` tests expect.${visualClauseBranch1}\n` +
		`Before emitting your final VERDICT, write a compact numbered specification-clause checklist (\`[C1]\`, \`[C2]\`, ...) mapping every distinct requirement, option/flag interaction, edge case, and error/fallback rule in the Problem / Specification to the exact \`file:line\` that enforces it (or \`MISSING / MISMATCH\` if absent or divergent).\n` +
		`${antiHallucinationBranch1}\n` +
		`End with EITHER:\n\`VERDICT: VERIFIED\`\nOR:\n\`VERDICT: DEFECT_FOUND\`\n\`WITNESS: <missing spec clause / untouched parallel file:symbol / concrete visual defect or input + line-level trace>\``;

	const branch2User =
		`${sharedArtifactPrefix}${candBlock}` +
		`=== YOUR AUDIT ROLE: NEGATIVE-PATH, PRECEDENCE & LEGACY-COMPATIBILITY BREAKER ===\n` +
		`Ignore happy-path examples that already work. Hunt EXCLUSIVELY for concrete bugs in negative, rejection, override, boundary, AND pass-to-pass backward-compatibility paths on the actual code on disk:\n` +
		`1. Invalid, malformed, truncated, corrupt, or unexpected-type inputs: does the code raise/return the exact required exception, status code, or fallback when required by the specification?\n` +
		`2. Precedence, override & collision rules: when explicit user definitions, custom handlers/routes, existing fields/keys, or subclass overrides collide with implicit/default/flattened/inherited behavior, does the code enforce the exact winner/error rule without clobbering or duplicating explicit entries?\n` +
		`3. Opt-out / disabled flags & polarity toggles: when boolean/config options are explicitly \`false\`/\`False\`/\`None\`/\`undefined\` or omitted, do extra fields/headers/metadata still leak into the output?\n` +
		`4. Degenerate & language-trap boundaries: empty inputs (\`''\`, \`[]\`, \`{}\`), \`null\`/\`None\`/\`undefined\`, falsy \`0\`/\`False\` confused with missing values, Python \`isinstance(True, int)\`, multi-chunk stream splits mid-token/mid-delimiter (ensuring buffer progress with zero infinite loops), and circular/non-standard objects.\n` +
		`5. Pass-to-Pass (P2P) Legacy Backward-Compatibility & Pristine HEAD Tests: when new directives/options/syntax are NOT used — or when pre-existing legacy syntax/comments/inputs appear — does behavior remain 100% backward-compatible with \`HEAD\` (including passing pristine \`HEAD\` test assertions without weakening existing tests)?${visualClauseBranch2}\n` +
		`STRICT ANTI-HALLUCINATION RULE: Do NOT invent stricter rejection rules than the specification and existing codebase contracts allow. Only output \`VERDICT: DEFECT_FOUND\` if you can cite the violated specification rule or broken legacy contract AND trace a concrete input line-by-line.\n` +
		`End with EITHER:\n\`VERDICT: VERIFIED\`\nOR:\n\`VERDICT: DEFECT_FOUND\`\n\`NEGATIVE_WITNESS: <concrete negative/conflict/legacy input -> actual code output/error vs required output/error + file:line>\``;

	const buildArbitratorUser = (branch1Text: string, branch2Text: string): string =>
		`${sharedArtifactPrefix}${candBlock}` +
		`=== PARALLEL AUDITOR FINDINGS ===\n` +
		`Branch 1 (completeness-verifier) Output:\n${branch1Text}\n\n` +
		`Branch 2 (negative-path-breaker) Output:\n${branch2Text}\n\n` +
		`=== YOUR AUDIT ROLE: IMPARTIAL SPECIFICATION & BACKWARD-COMPATIBILITY ARBITRATOR ===\n` +
		`Adjudicate the findings above strictly against the Problem / Specification and Actual Workspace Source Files:\n` +
		`1. REJECT false alarms & P2P regression traps: if the current code already handles the claimed input properly, OR if an auditor invented an extra requirement/rejection not supported by the specification, OR if tightening validation as suggested would break pre-existing legacy callers/default behavior when new options/syntax are not used, output \`ARBITRATOR_DECISION: FALSE_ALARM_IGNORE\`.\n` +
		`2. CONFIRM genuine bugs/omissions/regressions: if ANY claimed missing specification clause, untouched parallel/twin codepath (sync/async counterpart, delegating wrapper, sibling implementation), negative-path/precedence flaw, infinite-loop, broken pass-to-pass \`HEAD\` compatibility (including weakened pre-existing \`HEAD\` test assertions)${arbitratorVisualRule} is genuinely reproducible against the actual code/renders, output:\n` +
		`\`ARBITRATOR_DECISION: CONFIRMED_DEFECT\`\n` +
		`\`REQUIRED_CORRECTION: <exact minimal fix across all required files preserving 100% pass-to-pass HEAD compatibility>\`\n` +
		`\`NEGATIVE_PROBE_CASE: <concrete failing input and expected outcome/exception to verify with verify_probe>\``;

	return {
		sharedSystemPrompt: SHARED_CODE_REVIEW_SYSTEM_PROMPT,
		sharedArtifactPrefix,
		branch1User,
		branch2User,
		buildArbitratorUser,
	};
}

function extractTaggedValue(text: string, tag: string): string {
	const re = new RegExp(`${tag}\\s*:\\s*(.+)`, "gi");
	let last = "";
	let m: RegExpExecArray | null;
	while ((m = re.exec(text)) !== null) {
		last = (m[1] ?? "").trim();
	}
	return last.replace(/[`*$]/g, "").trim().replace(/\.$/, "").trim();
}

export default function qwen4BoostExtension(pi: ExtensionAPI) {
	const config: BoostRuntimeConfig = {
		enabled: process.env.QWEN_BOOST_DISABLE !== "1",
		tokenGuard: true,
		tempGuard: process.env.QWEN_BOOST_NO_TEMP_GUARD !== "1",
		codingTemperature: resolveDefaultCodingTemperature(),
		verifyGuard: process.env.QWEN_BOOST_NO_VERIFY_GUARD !== "1",
		bashGuard: process.env.QWEN_BOOST_NO_BASH_GUARD !== "1",
		forceAllModels: process.env.QWEN_BOOST_FORCE === "1",
	};

	const runState: PerRunVerificationState = createInitialPerRunVerificationState();

	pi.registerFlag("no-qwen-boost", {
		description: "Disable pi-qwen4-boost hooks for this run",
		type: "boolean",
		default: false,
	});

	const isBoostEnabled = (): boolean => {
		if (pi.getFlag("no-qwen-boost") === true) return false;
		return config.enabled;
	};

	const isPhaseJudgeEnabled = (): boolean =>
		config.tempGuard &&
		process.env.QWEN_BOOST_NO_PHASE_JUDGE !== "1" &&
		!hasExplicitCodingTemperatureEnv();

	const appendPhaseLog = (
		trigger: string,
		prevPhase: ExecutionPhase,
		nextPhase: ExecutionPhase,
		reason: string,
	): void => {
		const logPath = process.env.QWEN_BOOST_PHASE_LOG?.trim();
		if (!logPath) return;
		try {
			const line = JSON.stringify({
				ts: new Date().toISOString(),
				trigger,
				prevPhase,
				phase: nextPhase,
				temperature: PHASE_PROFILES[nextPhase].temperature,
				errorOverrideActive: runState.errorOverrideActive,
				judgeCalls: runState.phaseJudgeCallCount,
				reason,
			});
			fs.appendFileSync(logPath, `${line}\n`, "utf8");
		} catch {
			// ignore diagnostic log errors
		}
	};

	const triggerErrorOverridePhase = (trigger: string, reason: string, ctx?: ExtensionContext): void => {
		const prev = runState.currentPhase;
		runState.errorOverrideActive = true;
		runState.currentPhase = "DEBUG_AUDIT";
		if (prev !== "DEBUG_AUDIT") {
			appendPhaseLog(trigger, prev, "DEBUG_AUDIT", reason);
			if (ctx) updateFooterStatus(ctx);
		}
	};

	const clearErrorOverridePhase = (trigger: string, reason: string, ctx?: ExtensionContext): void => {
		if (!runState.errorOverrideActive) return;
		const prev = runState.currentPhase;
		runState.errorOverrideActive = false;
		runState.currentPhase = runState.lastModelSelectedPhase;
		if (prev !== runState.currentPhase) {
			appendPhaseLog(trigger, prev, runState.currentPhase, reason);
			if (ctx) updateFooterStatus(ctx);
		}
	};

	const classifyExecutionPhaseWithModel = async (
		ctx: ExtensionContext,
		userPrompt: string,
		activitySummary: string,
		fallbackPhase: ExecutionPhase,
	): Promise<ExecutionPhase> => {
		const smartFallback = inferFallbackExecutionPhase(userPrompt, activitySummary, fallbackPhase);
		const model = ctx.model;
		if (!model || !isPhaseJudgeEnabled() || !shouldApplyTokenGuard(model, config.forceAllModels)) {
			return smartFallback;
		}

		const boundedPrompt =
			userPrompt.length > 3200
				? `${userPrompt.slice(0, 2200)}\n...\n${userPrompt.slice(-900)}`
				: userPrompt;
		const userContent = activitySummary
			? `Task Specification:\n${boundedPrompt}\n\nCurrent Active Work / Module Shift:\n${activitySummary}\n\nClassify the IMMEDIATE next execution phase.`
			: `Task Specification:\n${boundedPrompt}\n\nClassify the initial execution phase for this task.`;

		if (typeof ctx.modelRegistry?.streamSimple === "function") {
			try {
				const msg = await ctx.modelRegistry
					.streamSimple(
						model,
						{
							systemPrompt: PHASE_CLASSIFIER_SYSTEM_PROMPT,
							messages: [{ role: "user", content: userContent, timestamp: Date.now() }],
						},
						{
							temperature: 0,
							maxTokens: 320,
							reasoning: model.reasoning ? "low" : undefined,
							signal: AbortSignal.timeout(6000),
						},
					)
					.result();

				const visibleText = extractAssistantText(msg);
				let parsed = parseExecutionPhase(visibleText);
				if (!parsed) {
					const thinkingText = msg.content
						.filter((b): b is { type: "thinking"; thinking: string } => b.type === "thinking")
						.map((b) => b.thinking)
						.join("\n");
					parsed = parseExecutionPhase(thinkingText, { requireTag: true });
				}
				if (msg.usage) {
					pi.appendUsage({
						kind: "qwen4-boost-phase-judge",
						provider: msg.provider,
						model: msg.model,
						usage: msg.usage,
						note: `phase=${parsed ?? smartFallback}`,
					});
				}
				if (parsed) return parsed;
			} catch {
				// Fall through to direct OpenAI-compatible HTTP check or smartFallback
			}
		}

		// Direct OpenAI-compatible HTTP fallback (covers older `pi` versions lacking `modelRegistry.streamSimple`
		// or custom local/LAN OpenAI endpoints without auth-store entries)
		if (model.api === "openai-completions" && typeof model.baseUrl === "string" && /^https?:\/\//i.test(model.baseUrl)) {
			try {
				let headers: Record<string, string> = { "Content-Type": "application/json" };
				const authRes = await ctx.modelRegistry?.getApiKeyAndHeaders?.(model).catch(() => undefined);
				if (authRes && authRes.ok) {
					if (authRes.headers) {
						for (const [hk, hv] of Object.entries(authRes.headers)) {
							if (typeof hv === "string") headers[hk] = hv;
						}
					}
					if (authRes.apiKey && !headers.Authorization) {
						headers.Authorization = `Bearer ${authRes.apiKey}`;
					}
				}
				const url = `${model.baseUrl.replace(/\/+$/, "")}/chat/completions`;
				const resp = await fetch(url, {
					method: "POST",
					headers,
					body: JSON.stringify({
						model: model.id,
						messages: [
							{ role: "system", content: PHASE_CLASSIFIER_SYSTEM_PROMPT },
							{ role: "user", content: userContent },
						],
						temperature: 0,
						max_completion_tokens: 320,
						...(model.reasoning ? { reasoning_effort: "low" } : {}),
					}),
					signal: AbortSignal.timeout(5000),
				});
				if (resp.ok) {
					const data = (await resp.json()) as {
						choices?: Array<{ message?: { content?: string; reasoning_content?: string } }>;
					};
					const msgObj = data.choices?.[0]?.message;
					const parsed =
						parseExecutionPhase(msgObj?.content ?? "") ??
						parseExecutionPhase(msgObj?.reasoning_content ?? "", { requireTag: true });
					if (parsed) return parsed;
				}
			} catch {
				// Fall through to deterministic domain heuristic
			}
		}

		return smartFallback;
	};

	// -------------------------------------------------------------------------
	// 1. Dynamic Phase Controller, KV-Aligned Visual Pruning, Output-Budget & Temp Guard
	// -------------------------------------------------------------------------
	pi.on("before_provider_request", async (event, ctx) => {
		if (!isBoostEnabled() || (!config.tokenGuard && !config.tempGuard)) return undefined;
		if (!event.payload || typeof event.payload !== "object" || Array.isArray(event.payload)) {
			return undefined;
		}
		const payloadRec = event.payload as Record<string, unknown>;

		// Catch mid-session user steering messages, `/reload` mid-session, or older `pi` versions where
		// `before_agent_start` did not populate `activeUserPrompt` before the first LLM request!
		const latestPayloadPrompt = extractLatestUserPromptFromPayload(payloadRec);
		if (
			latestPayloadPrompt &&
			isPhaseJudgeEnabled() &&
			(!runState.activeUserPrompt ||
				(latestPayloadPrompt !== runState.activeUserPrompt && !runState.errorOverrideActive))
		) {
			const isNewSteeringPrompt =
				Boolean(runState.activeUserPrompt) && latestPayloadPrompt !== runState.activeUserPrompt;
			runState.activeUserPrompt = latestPayloadPrompt;
			if (runState.phaseJudgeCallCount === 0 || isNewSteeringPrompt) {
				const prev = runState.currentPhase;
				if (isQuickOperationalPrompt(latestPayloadPrompt)) {
					runState.lastModelSelectedPhase = "QUICK_OPS";
					runState.currentPhase = "QUICK_OPS";
					appendPhaseLog("payload_fast_ops", prev, "QUICK_OPS", "Operational user message in payload");
				} else if (runState.phaseJudgeCallCount < MAX_PHASE_JUDGE_CALLS) {
					runState.phaseJudgeCallCount += 1;
					const classified = await classifyExecutionPhaseWithModel(
						ctx,
						latestPayloadPrompt,
						"",
						runState.lastModelSelectedPhase,
					);
					runState.lastModelSelectedPhase = classified;
					runState.currentPhase = classified;
					appendPhaseLog("payload_turn_judge", prev, classified, "Classified latest user prompt from payload");
				}
				updateFooterStatus(ctx);
			}
		}

		if (
			runState.pendingPhaseReevalReason &&
			!runState.errorOverrideActive &&
			runState.phaseJudgeCallCount < MAX_PHASE_JUDGE_CALLS &&
			runState.activeUserPrompt &&
			isPhaseJudgeEnabled()
		) {
			const reason = runState.pendingPhaseReevalReason;
			const targetBucket = runState.lastClassifiedDomainBucket;
			runState.pendingPhaseReevalReason = "";
			const prev = runState.currentPhase;
			runState.phaseJudgeCallCount += 1;
			const nextPhase = await classifyExecutionPhaseWithModel(
				ctx,
				runState.activeUserPrompt,
				reason,
				runState.lastModelSelectedPhase,
			);
			runState.lastModelSelectedPhase = nextPhase;
			if (targetBucket) {
				runState.domainBucketPhaseCache.set(targetBucket, nextPhase);
			}
			if (!runState.errorOverrideActive) {
				runState.currentPhase = nextPhase;
			}
			appendPhaseLog("module_shift_judge", prev, runState.currentPhase, reason);
			updateFooterStatus(ctx);
		}

		const usageTokens = ctx.getContextUsage?.()?.tokens ?? null;
		const activeThinkingLevel =
			(ctx as { thinkingLevel?: string }).thinkingLevel ?? pi.getThinkingLevel?.();
		return applyProviderRequestGuards(
			event.payload as Record<string, unknown>,
			ctx.model,
			activeThinkingLevel,
			{
				tokenGuard: config.tokenGuard,
				tempGuard: config.tempGuard,
				codingTemperature: config.codingTemperature,
				forceAllModels: config.forceAllModels,
				contextTokens: usageTokens,
				phase: runState.currentPhase,
				pruneState: runState,
			},
		);
	});

	const resolveMaxAdversarialPerPrompt = (): number => {
		const raw = process.env.QWEN_BOOST_MAX_ADVERSARIAL;
		if (raw !== undefined && raw.trim() !== "") {
			const parsed = Number.parseInt(raw, 10);
			if (Number.isFinite(parsed) && parsed >= 0) return parsed;
		}
		return DEFAULT_MAX_ADVERSARIAL_PER_PROMPT;
	};

	// -------------------------------------------------------------------------
	// 2. Duplicate Tool-Call Breaker, Adversarial-Spam Cap & Bash Timeout Guard
	// -------------------------------------------------------------------------
	pi.on("tool_call", (event, ctx) => {
		if (!isBoostEnabled()) return undefined;
		if (!event.parentToolCallId && event.toolName === "adversarial_check") {
			const maxAdv = resolveMaxAdversarialPerPrompt();
			if (
				(runState.currentPhase === "QUICK_OPS" || runState.lastModelSelectedPhase === "QUICK_OPS") &&
				runState.dirtyCodeFiles.size <= 1
			) {
				return {
					block: true,
					reason:
						"adversarial_check is disabled for direct operational/interactive requests (such as opening a web page, starting a server, CLI commands, or quick tweaks). Complete the user's request directly and reply concisely.",
				};
			}
			const reqMode =
				event.input && typeof event.input === "object"
					? (event.input as { mode?: string }).mode
					: undefined;
			if (reqMode === "code_review" && runState.dirtyCodeFiles.size === 0) {
				return {
					block: true,
					reason:
						"adversarial_check(mode='code_review') skipped: no source files have been modified in this prompt. Reply directly to the user.",
				};
			}
			if (runState.totalAdversarialCalls >= maxAdv) {
				return {
					block: true,
					reason: `adversarial_check has already executed ${runState.totalAdversarialCalls} time(s) for this user prompt (limit: ${maxAdv}). Do NOT run repeated adversarial_check loops — verify directly if needed and respond to the user.`,
				};
			}
		}
		if (!event.parentToolCallId && config.verifyGuard) {
			const dupCheck = evaluateDuplicateToolCallGuard(runState, event.toolName, event.input, ctx.cwd);
			if (dupCheck.block) {
				runState.lastDuplicateNotice = null;
				return {
					block: true,
					reason: dupCheck.reason,
				};
			}
			runState.lastDuplicateNotice = dupCheck.warnOnSecondDuplicate ?? null;
		}
		if (config.bashGuard && event.toolName === "bash" && event.input && typeof event.input === "object") {
			sanitizeBashToolInput(event.input as { command: string; timeout?: number });
		}
		return undefined;
	});

	// -------------------------------------------------------------------------
	// 3. Cache-Safe Reasoning Guidelines, Per-Prompt State Reset & Compaction Anchor
	// -------------------------------------------------------------------------
	// IMPORTANT: Reset `runState` in `before_agent_start` (fired once per top-level user/idle-custom
	// prompt), NOT in `agent_start` (which fires on every `agent.continue()` after `session_compact`,
	// auto-retry, and `agent_before_settle` continuation).
	pi.on("before_agent_start", async (event, ctx) => {
		resetPerRunVerificationState(runState, ctx.cwd);
		const evAny = event as { messageType?: string; prompt?: unknown };
		if (
			(evAny.messageType === undefined || evAny.messageType === "user") &&
			typeof evAny.prompt === "string" &&
			evAny.prompt.trim()
		) {
			runState.activeUserPrompt = evAny.prompt.trim();
		}
		if (!isBoostEnabled()) return;

		if (runState.activeUserPrompt && isQuickOperationalPrompt(runState.activeUserPrompt)) {
			runState.lastModelSelectedPhase = "QUICK_OPS";
			runState.currentPhase = "QUICK_OPS";
			appendPhaseLog("turn0_fast_ops", "PRECISION_CODE", "QUICK_OPS", "Fast operational prompt heuristic");
			updateFooterStatus(ctx);
		} else if (runState.activeUserPrompt && isPhaseJudgeEnabled()) {
			runState.phaseJudgeCallCount = 1;
			const initialPhase = await classifyExecutionPhaseWithModel(
				ctx,
				runState.activeUserPrompt,
				"",
				"PRECISION_CODE",
			);
			runState.lastModelSelectedPhase = initialPhase;
			runState.currentPhase = initialPhase;
			appendPhaseLog("turn0_judge", "PRECISION_CODE", initialPhase, "Initial user prompt classification");
			updateFooterStatus(ctx);
		}

		const profile = PHASE_PROFILES[runState.currentPhase];
		if (!profile.skipTurn0Guidelines) {
			const guidelines = event.systemPromptOptions.promptGuidelines;
			const activeGuidelines = profile.lightweightTurn0Prompt
				? CREATIVE_DESIGN_GUIDELINES
				: CORE_REASONING_GUIDELINES;
			for (const bullet of activeGuidelines) {
				if (!guidelines.includes(bullet)) {
					guidelines.push(bullet);
				}
			}
		}
	});

	pi.on("session_compact", () => {
		if (!isBoostEnabled()) return;
		if (runState.activeUserPrompt.trim()) {
			runState.pendingPostCompactionSpecRestore = true;
		}
	});

	// -------------------------------------------------------------------------
	// 4. Per-Run Post-Edit Verification State & Two-Tier Settlement Guard
	// -------------------------------------------------------------------------

	pi.on("tool_result", (event, ctx) => {
		if (!isBoostEnabled() || event.parentToolCallId) return undefined;

		const trailingNotices: string[] = [];
		if (runState.lastDuplicateNotice) {
			trailingNotices.push(runState.lastDuplicateNotice);
			runState.lastDuplicateNotice = null;
		}
		const compactionAnchor = consumePostCompactionSpecAnchor(runState);
		if (compactionAnchor) {
			trailingNotices.push(compactionAnchor);
		}

		const rawPath = typeof event.input?.path === "string" ? event.input.path.trim() : "";
		const normRel = rawPath ? path.relative(ctx.cwd, path.resolve(ctx.cwd, rawPath)) || rawPath : "";

		if (event.toolName === "code_slice" && !event.isError) {
			runState.codeSliceUsed = true;
			if (normRel) runState.consecutiveEditErrorsByFile.delete(normRel);
		}

		// Surface a lightweight outline/slice hint when `read` truncates a large source file,
		// and record any read image file so multimodal `adversarial_check` can inspect it too.
		if (event.toolName === "read" && !event.isError) {
			if (normRel) runState.consecutiveEditErrorsByFile.delete(normRel);
			const readImg = event.content?.find((b) => b.type === "image") as
				| { type: "image"; data?: string; mimeType?: string }
				| undefined;
			if (readImg && typeof readImg.data === "string" && readImg.data.length > 64) {
				runState.latestVisualCaptures = [
					...runState.latestVisualCaptures.slice(-1),
					{
						label: path.basename(rawPath || "read_image"),
						mimeType: readImg.mimeType === "image/jpeg" ? "image/jpeg" : "image/png",
						base64: readImg.data,
						width: 0,
						height: 0,
					},
				];
			}
			if (
				!runState.codeSliceUsed &&
				runState.readOutlineHintsShown < 2 &&
				rawPath &&
				/\.(?:py|ts|tsx|js|mjs|cjs|rs|go|java|c|cpp)$/i.test(rawPath)
			) {
				const firstText = event.content?.find((b) => b.type === "text");
				if (
					firstText &&
					firstText.type === "text" &&
					/(?:Use offset=|lines remaining|truncated)/i.test(firstText.text)
				) {
					runState.readOutlineHintsShown += 1;
					trailingNotices.push(
						`[Large File Tip] Use \`code_slice(path="${rawPath}", outline=true)\` for a full class/method line map, or \`code_slice(symbols=[...], path="${rawPath}")\` to extract complete method bodies + enclosing class state + callers in one turn.`,
					);
				}
			}
		}

		// Append actionable recovery diagnostic when a `bash` command hits timeout, and engage DEBUG_AUDIT only on non-readonly verification/build bash failures
		if (event.toolName === "bash" && event.isError) {
			const errBashCmd = typeof event.input?.command === "string" ? event.input.command : "";
			if (!errBashCmd || isVerificationBashCommand(errBashCmd)) {
				triggerErrorOverridePhase("bash_error", "Bash verification/build command exited with error", ctx);
			}
			const firstText = event.content?.find((b) => b.type === "text");
			if (
				firstText &&
				firstText.type === "text" &&
				/(?:timed?\s*out|timeout:\d+)/i.test(firstText.text)
			) {
				trailingNotices.push(
					`[Bash Timeout Diagnostic] Command exceeded its per-command timeout — typically caused by a non-advancing parser/stream loop, infinite generator, or blocking wait. Reproduce on a tiny input with \`verify_probe\` (20s cap) to locate and fix the non-terminating loop.`,
				);
			}
		}

		if (config.verifyGuard && event.toolName === "edit" && event.isError && normRel) {
			const editErrMsg = evaluateConsecutiveEditFailure(runState.consecutiveEditErrorsByFile, normRel, true);
			if (editErrMsg) {
				trailingNotices.push(editErrMsg);
			}
		}

		if (config.verifyGuard || isPhaseJudgeEnabled()) {
			if (!event.isError && (event.toolName === "edit" || event.toolName === "write")) {
				if (normRel) runState.consecutiveEditErrorsByFile.delete(normRel);
				if (rawPath && !DOC_ONLY_FILE_RE.test(rawPath) && !LOCK_OR_GENERATED_FILE_RE.test(rawPath)) {
					runState.dirtyCodeFiles.add(rawPath);
					runState.verifiedSinceLastEdit = false;

					const fileEditCount = (runState.editCountsByFile.get(normRel) ?? 0) + 1;
					runState.editCountsByFile.set(normRel, fileEditCount);
					runState.editsSinceLastAudit += 1;

					if (!TEST_FILE_PATH_RE.test(normRel)) {
						if (runState.repoTestRunSeen) {
							runState.repoTestsPassedSinceLastEdit = false;
							runState.broadRepoTestsPassedSinceLastEdit = false;
						}
						if (runState.adversarialCheckCount >= 1 && runState.repoTestRunSeen) {
							runState.postAdversarialEditPendingRetest = true;
						}
						if (/\.(?:ts|tsx|mts|cts)$/i.test(normRel) && fs.existsSync(path.join(ctx.cwd, "tsconfig.json"))) {
							runState.tsTypecheckPending = true;
						}
					} else if (config.verifyGuard && !runState.warnedMutatedTestFiles.has(normRel)) {
						const mutated = inspectModifiedHeadTests(
							ctx.cwd,
							runState.preExistingDirtyGitFiles,
							runState.dirtyCodeFiles,
						).find((m) => m.relPath === normRel);
						if (mutated) {
							runState.warnedMutatedTestFiles.add(normRel);
							const sample = mutated.removedLines[0]?.slice(0, 120) ?? "";
							trailingNotices.push(
								`[Pre-Existing Test Modification Warning] Your edit modified or removed existing lines in tracked HEAD test file \`${normRel}\`${sample ? ` (e.g. \`${sample}\`)` : ""}. ` +
									`External CI and regression suites evaluate against pristine \`HEAD\` tests: NEVER weaken or rewrite existing \`HEAD\` test assertions to accommodate a breaking signature/return/message change unless the user specification explicitly requires changing that existing behavior.`,
							);
						}
					}

					const domainBucket = computeFileDomainBucket(normRel || rawPath);
					if (!runState.lastClassifiedDomainBucket) {
						runState.lastClassifiedDomainBucket = domainBucket;
						if (domainBucket === "visual_ext" && runState.lastModelSelectedPhase === "PRECISION_CODE") {
							const recentDirty = Array.from(runState.dirtyCodeFiles).slice(-6).join(", ");
							runState.pendingPhaseReevalReason = `Started authoring visual/UI file \`${normRel || rawPath}\` (domain bucket: ${domainBucket}; recent modified files: ${recentDirty})`;
						} else {
							runState.domainBucketPhaseCache.set(domainBucket, runState.lastModelSelectedPhase);
						}
					} else if (domainBucket !== runState.lastClassifiedDomainBucket) {
						runState.lastClassifiedDomainBucket = domainBucket;
						const cachedBucketPhase = runState.domainBucketPhaseCache.get(domainBucket);
						if (cachedBucketPhase) {
							const prev = runState.currentPhase;
							runState.lastModelSelectedPhase = cachedBucketPhase;
							runState.pendingPhaseReevalReason = "";
							if (!runState.errorOverrideActive && prev !== cachedBucketPhase) {
								runState.currentPhase = cachedBucketPhase;
								appendPhaseLog(
									"bucket_cache_restore",
									prev,
									cachedBucketPhase,
									`Returned to previously classified domain bucket ${domainBucket} (${normRel || rawPath})`,
								);
								updateFooterStatus(ctx);
							}
						} else {
							const recentDirty = Array.from(runState.dirtyCodeFiles).slice(-6).join(", ");
							runState.pendingPhaseReevalReason = `Switched active file edits to \`${normRel || rawPath}\` (domain bucket: ${domainBucket}; recent modified files: ${recentDirty})`;
						}
					}

					if (config.verifyGuard) {
						const thrashMsg = evaluateEditThrash(
							normRel,
							fileEditCount,
							runState.editsSinceLastAudit,
							runState.thrashWarningCount,
							{
								phase: runState.currentPhase,
								errorOverrideActive: runState.errorOverrideActive,
							},
						);
						if (thrashMsg) {
							runState.thrashWarningCount += 1;
							trailingNotices.push(thrashMsg);
						}
					}
				}
			} else {
				const bashCmd =
					event.toolName === "bash" && typeof event.input?.command === "string" ? event.input.command : "";
				const isPreMaterializationExecProbe =
					config.verifyGuard &&
					runState.dirtyCodeFiles.size === 0 &&
					(event.toolName === "verify_probe" ||
						(event.toolName === "bash" &&
							isVerificationBashCommand(bashCmd) &&
							!isRepoTestSuiteCommand(bashCmd) &&
							!isTsTypecheckCommand(bashCmd)));

				if (isPreMaterializationExecProbe) {
					runState.preMaterializationProbeCount += 1;
					const matMsg = evaluatePreMaterializationProbe(
						runState.dirtyCodeFiles.size,
						runState.preMaterializationProbeCount,
						runState.materializationWarningsShown,
					);
					if (matMsg) {
						runState.materializationWarningsShown += 1;
						trailingNotices.push(matMsg);
					}
				}

				if (event.toolName === "verify_probe") {
					const details = event.details as
						| {
								runtime?: string;
								exitCode?: number | null;
								hasNegativeCoverage?: boolean;
								typecheckClean?: boolean;
								typecheckFailed?: boolean;
								browserErrorCount?: number;
								browserCaptures?: VisualCaptureImage[];
								browserTelemetry?: string;
						  }
						| undefined;
					if (Array.isArray(details?.browserCaptures) && details.browserCaptures.length > 0) {
						runState.latestVisualCaptures = details.browserCaptures.slice(-2);
					}
					if (typeof details?.browserTelemetry === "string" && details.browserTelemetry.trim()) {
						runState.latestBrowserTelemetry = details.browserTelemetry.trim();
					}
					const hasProbeFailure =
						event.isError ||
						details?.exitCode !== 0 ||
						details?.typecheckFailed === true ||
						(details?.browserErrorCount ?? 0) > 0;
					if (hasProbeFailure) {
						triggerErrorOverridePhase(
							"verify_probe_failure",
							`verify_probe(${details?.runtime ?? "unknown"}) reported failure/errors`,
							ctx,
						);
					} else if (details?.exitCode === 0) {
						runState.verifiedSinceLastEdit = true;
						if (details.runtime === "browser") {
							runState.browserProbeVerified = true;
						}
						if (details.hasNegativeCoverage) {
							runState.negativeProbeVerified = true;
						}
						if (details.typecheckClean) {
							runState.tsTypecheckPending = false;
						}
						clearErrorOverridePhase("verify_probe_clean", "Clean verify_probe passed", ctx);
					}
				} else if (event.toolName === "adversarial_check" && !event.isError) {
					const details = event.details as { mode?: string; confirmedDefect?: boolean } | undefined;
					runState.totalAdversarialCalls += 1;
					runState.adversarialCheckCount += 1;
					if (details?.mode === "code_review" || runState.dirtyCodeFiles.size > 0) {
						runState.editsSinceLastAudit = 0;
						runState.editCountsByFile.clear();
					}
					if (details?.confirmedDefect === true) {
						triggerErrorOverridePhase("adversarial_confirmed_defect", "adversarial_check confirmed a defect", ctx);
					} else if (details?.confirmedDefect === false) {
						clearErrorOverridePhase("adversarial_clean", "adversarial_check verified clean", ctx);
					}
				} else if (event.toolName === "bash" && !event.isError) {
					let ranCleanVerification = false;
					if (isVerificationBashCommand(bashCmd)) {
						runState.verifiedSinceLastEdit = true;
						ranCleanVerification = true;
					}
					if (isRepoTestSuiteCommand(bashCmd)) {
						runState.repoTestRunSeen = true;
						runState.repoTestsPassedSinceLastEdit = true;
						runState.postAdversarialEditPendingRetest = false;
						if (isBroadRepoTestCommand(bashCmd)) {
							runState.broadRepoTestsPassedSinceLastEdit = true;
						}
						ranCleanVerification = true;
					}
					if (isTsTypecheckCommand(bashCmd)) {
						runState.tsTypecheckPending = false;
						ranCleanVerification = true;
					}
					if (ranCleanVerification) {
						clearErrorOverridePhase("bash_verify_clean", "Clean bash verification/test passed", ctx);
					}
				}
			}
		}

		if (trailingNotices.length > 0) {
			const suffix = trailingNotices.join("\n\n");
			const firstText = event.content?.find((b) => b.type === "text");
			const updatedContent =
				firstText && firstText.type === "text"
					? event.content.map((blk) =>
							blk === firstText ? { ...blk, text: `${blk.text}\n\n${suffix}` } : blk,
						)
					: [...(event.content ?? []), { type: "text" as const, text: suffix }];
			return {
				content: updatedContent,
				...(event.structuredContent !== undefined ? { structuredContent: event.structuredContent } : {}),
			};
		}

		return undefined;
	});

	pi.on("agent_before_settle", (event, ctx) => {
		if (!isBoostEnabled() || !config.verifyGuard) return;
		if (!shouldRunPreSettleCheck(event)) return;

		const mutatedHeadTestFiles = inspectModifiedHeadTests(
			ctx.cwd,
			runState.preExistingDirtyGitFiles,
			runState.dirtyCodeFiles,
		).map((m) => m.relPath);
		const gate = evaluateSettlementGate({
			...runState,
			mutatedHeadTestFiles,
			interactiveSession: Boolean(ctx.hasUI) && process.env.QWEN_BOOST_STRICT_GATE !== "1",
			phase: runState.currentPhase,
		});
		if (!gate.shouldBlock) return;

		runState.settleGuardCount += 1;
		triggerErrorOverridePhase(
			"settlement_gate_block",
			`Settlement gate blocked (${gate.missingReasons.join(", ")})`,
			ctx,
		);
		return {
			continue: true,
			entries: [
				...event.entries,
				{
					type: "custom_message",
					customType: "qwen4-boost-verify-guard",
					display: false,
					content: gate.promptMessage,
				},
			],
		};
	});

	// -------------------------------------------------------------------------
	// 5. Tool: code_slice (Single, Batch `symbols`, and Structural `outline`)
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "code_slice",
		label: "Code Slice",
		description:
			"Extract focused, line-numbered symbol definitions (`symbol` or batch `symbols: [...]`) with file imports, enclosing class/struct state fields, and cross-workspace upstream caller windows — OR pass `path` with `outline: true` (or without `symbol`) for a compact structural map of all classes, methods, functions, and line ranges in a large file.",
		promptSnippet:
			"Slice one or more functions/methods/classes with enclosing state & callers, or outline all declarations in a large file",
		promptGuidelines: [
			"Prefer `code_slice` before editing unfamiliar or large (>300-line) files: use `code_slice(path='...', outline=true)` to map all classes/methods and line spans, or `code_slice(symbols=[...])` to pull exact method bodies with enclosing class state and upstream caller sites in one turn.",
		],
		annotations: {
			readOnlyHint: true,
			idempotentHint: true,
			openWorldHint: false,
		},
		executionMode: "parallel",
		parameters: CODE_SLICE_PARAMS,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const maxCallerSites = Math.min(15, Math.max(0, Math.floor(params.maxCallerSites ?? 6)));
			const batchList = Array.isArray(params.symbols)
				? params.symbols.map((s) => s.trim()).filter(Boolean)
				: [];
			const singleSym = params.symbol?.trim() ?? "";

			if ((params.outline === true || (!singleSym && batchList.length === 0)) && params.path?.trim()) {
				const out = outlineFile(ctx.cwd, params.path.trim());
				return {
					content: [{ type: "text", text: out.formatted }],
					details: {
						mode: "outline",
						found: out.found,
						primaryFile: out.relPath,
						symbolCount: out.entries.length,
					},
				};
			}

			const effectiveSymbols =
				batchList.length > 0
					? batchList
					: singleSym.includes(",")
						? singleSym
								.split(",")
								.map((s) => s.trim())
								.filter(Boolean)
						: singleSym
							? [singleSym]
							: [];

			if (effectiveSymbols.length > 1) {
				const batchRes = sliceSymbols({
					cwd: ctx.cwd,
					symbols: effectiveSymbols,
					filePath: params.path,
					includeCallers: params.includeCallers ?? true,
					maxCallerSites,
				});
				return {
					content: [{ type: "text", text: batchRes.formatted }],
					details: {
						mode: "batch",
						found: batchRes.results.some((r) => r.found),
						symbols: effectiveSymbols,
						foundCount: batchRes.results.filter((r) => r.found).length,
					},
				};
			}

			const targetSymbol = effectiveSymbols[0] ?? "";
			const res = sliceSymbol({
				cwd: ctx.cwd,
				symbol: targetSymbol,
				filePath: params.path,
				includeCallers: params.includeCallers ?? true,
				maxCallerSites,
			});
			return {
				content: [{ type: "text", text: res.formatted }],
				details: {
					mode: "single",
					found: res.found,
					symbol: res.bareSymbol,
					primaryFile: res.primary?.relPath ?? null,
					callerCount: res.callers.length,
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 6. Tool: verify_probe
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "verify_probe",
		label: "Verify Probe",
		description:
			"Execute a self-contained verification script (`python`, `node` with native TypeScript `.ts`/`.tsx` and optional `checkTypes: true`, `bash`, or `browser` — which auto-builds & serves web/UI/Canvas/WebGL apps in-process, launches 1920x1080 hardware-WebGL2 Playwright Chromium with `{ page, context, url, capture, assert }`, checks console/shader errors & live FPS, and returns lossless PNG screenshots as multimodal images) with automatic cleanup so zero untracked files remain in the repository.",
		promptSnippet:
			"Run an auto-cleaned Python, TypeScript/Node, Bash, or Headless-Browser/WebGL2 visual verification probe with zero repo residue",
		promptGuidelines: [
			"Prefer `verify_probe` (`python`, `node` for TypeScript/ESM + `checkTypes: true`, or `browser` for self-testing web/UI/Canvas/3D WebGL code you are building) over writing temporary scratch test files in the repo. However, if the user explicitly asks you to launch a browser, open a web page, or start a live dev server for them to view interactively, open/start it directly for them.",
			"When self-testing web, UI, or 3D WebGL code changes, call `verify_probe(runtime='browser', code=\"await capture('hero'); ...\")` to inspect rendered screenshots, check live FPS, and verify zero console/WebGL shader errors.",
			"When verifying non-trivial code changes with `verify_probe`, include negative, conflict & backward-compatibility assertions alongside happy paths: invalid/malformed inputs (`try/except` or `assert.throws`), opt-out/disabled options (`false`/`None`), explicit-vs-implicit override precedence, empty/null boundaries, and legacy/default caller behavior.",
		],
		annotations: {
			readOnlyHint: false,
			destructiveHint: false,
			openWorldHint: false,
		},
		parameters: VERIFY_PROBE_PARAMS,
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const runtime = params.runtime as ProbeRuntime;
			const cov = analyzeProbeNegativeCoverage(params.code, runtime);
			const explicitCheckTypes = params.checkTypes === true;

			const res = await runEphemeralProbe({
				runtime,
				code: params.code,
				cwd: ctx.cwd,
				timeoutMs: params.timeoutMs,
				checkTypes: explicitCheckTypes,
				signal,
			});

			let typecheckClean = Boolean(res.typecheck?.available && res.typecheck.passed);
			let typecheckFailed = Boolean(res.typecheck?.available && !res.typecheck.passed);
			let outputText = res.formatted;

			// Non-blocking advisory TypeScript check on modified .ts/.tsx files when checkTypes wasn't explicitly set
			if (
				runtime === "node" &&
				params.checkTypes === undefined &&
				res.exitCode === 0 &&
				runState.tsTypecheckPending
			) {
				const advTc = await runProbeTypecheck(ctx.cwd, undefined, 20_000, signal);
				if (advTc.available) {
					if (advTc.passed) {
						typecheckClean = true;
					} else if (advTc.output) {
						const dirtyRelNames = [...runState.dirtyCodeFiles].map((f) =>
							path.relative(ctx.cwd, path.resolve(ctx.cwd, f)),
						);
						const matchingLines = advTc.output
							.split(/\r?\n/)
							.filter((ln) => dirtyRelNames.some((rel) => rel && ln.includes(rel)));
						if (matchingLines.length > 0) {
							typecheckFailed = true;
							const onlyUnusedLint = matchingLines.every((ln) => /\berror TS(?:6133|6192|6196)\b/.test(ln));
							const diagHeader = onlyUnusedLint
								? `[TypeScript Unused-Identifier Notice (TS6133/TS6196)] Runtime execution passed; remove unused local/import identifier(s) so strict \`noUnusedLocals\`/\`noUnusedParameters\` checks pass:`
								: `[TypeScript Compile-Time Diagnostics in Modified Files] Runtime execution passed, but \`tsc --noEmit\` reported type errors in your modified TypeScript file(s):`;
							outputText += `\n\n${diagHeader}\n${matchingLines.slice(0, 12).join("\n")}`;
						} else {
							// Errors are only in untouched pre-existing workspace files; don't block settlement on them
							typecheckClean = true;
						}
					}
				}
			}

			const browserCaptures = res.browser?.captures ?? [];
			const browserErrorCount = res.browser
				? res.browser.pageErrors.length + res.browser.shaderErrors.length + res.browser.consoleErrors.length
				: 0;
			if (res.exitCode === 0 && runtime !== "browser" && runState.dirtyCodeFiles.size > 0 && !cov.hasNegativeCoverage) {
				const standaloneHint = !runState.repoTestRunSeen
					? " For standalone algorithmic tasks, compare against a small-N randomized brute-force oracle (`random` / `Math.random`) and verify maximum-N runtime."
					: "";
				outputText +=
					"\n\n[Happy-Path-Only Probe Notice] This probe passed (`exitCode=0`) but only exercised positive assertions — no negative/rejection, opt-out flag (`false`/`None`), empty/null boundary, or randomized differential checks were detected. " +
					"Make sure to also probe invalid/malformed inputs (expected exceptions/error codes), explicit-vs-implicit override/collision precedence, disabled options, and legacy/default backward-compatibility." +
					standaloneHint;
			}

			const contentBlocks: Array<
				{ type: "text"; text: string } | { type: "image"; mimeType: string; data: string }
			> = [{ type: "text", text: outputText }];

			if (runtime === "browser" && browserCaptures.length > 0 && ctx.model?.input?.includes("image")) {
				for (const cap of browserCaptures.slice(0, 3)) {
					contentBlocks.push({
						type: "image",
						mimeType: cap.mimeType,
						data: cap.base64,
					});
				}
			}

			const browserTelemetry = res.browser
				? `fps=${res.browser.fps}${res.browser.gpuRenderer ? ` (headless test adapter: ${res.browser.gpuRenderer})` : ""}, pageErrors=${res.browser.pageErrors.length}, shaderErrors=${res.browser.shaderErrors.length}, consoleErrors=${res.browser.consoleErrors.length}${res.browser.visualMetrics ? `, nonBlack=${res.browser.visualMetrics.nonBlackPct}%, colorBuckets=${res.browser.visualMetrics.distinctColorBuckets}, lumP50=${res.browser.visualMetrics.luminanceP50}, dynRange=${res.browser.visualMetrics.dynamicRange}` : ""}`
				: undefined;

			return {
				content: contentBlocks,
				details: {
					runtime: params.runtime,
					exitCode: res.exitCode,
					timedOut: res.timedOut,
					durationMs: res.durationMs,
					hasNegativeCoverage: cov.hasNegativeCoverage,
					negativeSignals: cov.signals,
					typecheckClean,
					typecheckFailed,
					...(res.browser
						? {
								browserFps: res.browser.fps,
								browserErrorCount,
								browserCaptures,
								browserTelemetry,
						  }
						: {}),
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 7. Tool: adversarial_check (KV-Prefix-Cache-Aligned Parallel Verification)
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "adversarial_check",
		label: "Adversarial Check",
		description:
			"Cross-verify a non-trivial deduction, mathematical/logical answer, or multi-file code fix via KV-cache-aligned parallel verification: (1) Positive Completeness / Unanchored Blind Solver and (2) Negative-Path, Precedence & Legacy-Compatibility Breaker (inspecting all modified workspace files on disk), gated by a Specification Arbitrator to prevent false alarms and pass-to-pass regressions.",
		promptSnippet:
			"Cross-verify non-trivial reasoning or multi-file code fixes via parallel completeness + negative-path/regression audit and specification arbitration",
		promptGuidelines: [
			"NEVER call `adversarial_check` for operational/interactive requests (opening a web page/URL/app, starting/stopping a dev server, git/CLI commands, answering questions, inspecting files/logs, or small routine tweaks), and NEVER call `adversarial_check` more than ONCE per user prompt.",
			"Reserve `adversarial_check` strictly for a single final check on (a) hard standalone math, combinatorics, or logic proofs where direct execution is impossible (`mode='reasoning'`), or (b) complex multi-file code implementations/bugfixes after tests pass (`mode='code_review'`).",
		],
		annotations: {
			readOnlyHint: true,
			idempotentHint: false,
			openWorldHint: false,
		},
		parameters: ADVERSARIAL_CHECK_PARAMS,
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const model = ctx.model;
			if (!model) {
				return {
					content: [{ type: "text", text: "adversarial_check unavailable: no active model in context." }],
					details: { ok: false, reason: "no_model" },
				};
			}

			const autoMode: "reasoning" | "code_review" =
				params.mode ?? (runState.dirtyCodeFiles.size > 0 ? "code_review" : "reasoning");

			const diskSnapshot =
				autoMode === "code_review" || runState.dirtyCodeFiles.size > 0
					? collectWorkspaceCodeSnapshot(
							ctx.cwd,
							runState.dirtyCodeFiles,
							36000,
							runState.preExistingDirtyGitFiles,
						)
					: "";

			onUpdate?.({
				content: [
					{
						type: "text",
						text: `Running KV-aligned grounded parallel verification (${autoMode}) on ${model.provider}/${model.id}...`,
					},
				],
				details: { status: "running", mode: autoMode },
			});

			const subMaxTokens = Math.min(
				32768,
				Math.max(24576, model.maxTokens || 24576),
				Math.max(16384, Math.floor((model.contextWindow || 131072) * 0.45)),
			);
			const reasoningLevel: ThinkingLevel | undefined = model.reasoning ? "high" : undefined;

			const contextBlocks: string[] = [];
			if (params.context?.trim()) {
				contextBlocks.push(`Caller-Provided Context:\n${params.context.trim()}`);
			}
			if (diskSnapshot) {
				contextBlocks.push(`Actual Workspace Source Files on Disk (authoritative):\n${diskSnapshot}`);
			}
			const fullContextSection = contextBlocks.length > 0 ? `\n\n${contextBlocks.join("\n\n")}` : "";

			const supportsVision = Boolean(model.input?.includes("image"));
			const attachedCaptures =
				autoMode === "code_review" && supportsVision ? runState.latestVisualCaptures.slice(-2) : [];

			const runBranch = async (
				label: string,
				systemPrompt: string,
				userPrompt: string,
				temperature: number,
				branchEffort: ThinkingLevel | undefined = reasoningLevel,
				branchTimeoutMs = 110_000,
			): Promise<{ label: string; text: string; stopReason: string }> => {
				const timeoutSig = AbortSignal.timeout(branchTimeoutMs);
				const combinedSignal = signal ? AbortSignal.any([signal, timeoutSig]) : timeoutSig;
				const userContent =
					attachedCaptures.length > 0
						? [
								{ type: "text" as const, text: userPrompt },
								...attachedCaptures.map((c) => ({
									type: "image" as const,
									mimeType: c.mimeType,
									data: c.base64,
								})),
						  ]
						: userPrompt;
				try {
					const msg = await ctx.modelRegistry
						.streamSimple(
							model,
							{
								systemPrompt,
								messages: [{ role: "user", content: userContent, timestamp: Date.now() }],
							},
							{
								temperature,
								maxTokens: subMaxTokens,
								reasoning: branchEffort,
								signal: combinedSignal,
							},
						)
						.result();

					if (msg.usage) {
						pi.appendUsage({
							kind: "qwen4-boost-adversarial",
							provider: msg.provider,
							model: msg.model,
							usage: msg.usage,
							note: label,
						});
					}
					const text = extractAssistantText(msg);
					return {
						label,
						text: text || `(empty visible text; stopReason=${msg.stopReason})`,
						stopReason: msg.stopReason,
					};
				} catch (err) {
					const errMsg = err instanceof Error ? err.message : String(err);
					return {
						label,
						text: `(branch error: ${errMsg})`,
						stopReason: "error",
					};
				}
			};

			const authoritativeSpec = buildAuthoritativeSpecification(params.problem, runState.activeUserPrompt);

			let branch1Label: string;
			let sharedSystem: string;
			let branch1User: string;
			let branch2Label: string;
			let branch2User: string;
			let buildArbUser: (b1: string, b2: string) => string;

			if (autoMode === "code_review") {
				branch1Label = "completeness-verifier";
				branch2Label = "negative-path-breaker";
				const built = buildCodeReviewPrompts(authoritativeSpec, fullContextSection, params.candidateSolution, {
					telemetrySummary: runState.latestBrowserTelemetry,
					imageCount: attachedCaptures.length,
				});
				sharedSystem = built.sharedSystemPrompt;
				branch1User = built.branch1User;
				branch2User = built.branch2User;
				buildArbUser = built.buildArbitratorUser;
			} else {
				branch1Label = "blind-solver";
				branch2Label = "grounded-verifier";
				sharedSystem = SHARED_REASONING_SYSTEM_PROMPT;
				const sharedProblemPrefix =
					`Problem / Specification:\n${authoritativeSpec}` +
					`${params.context?.trim() ? `\n\nSupporting Context:\n${params.context.trim()}` : ""}\n\n`;

				// Blind solver stays 100% unanchored (never sees Candidate Solution) while sharing system + problem prefix
				branch1User =
					`${sharedProblemPrefix}` +
					`=== YOUR ROLE: INDEPENDENT FIRST-PRINCIPLES SOLVER ===\n` +
					`Solve the problem from scratch WITHOUT seeing any candidate answer. Verify small cases, parity/sign rules, and never assume 1/2 symmetry unless you exhibit an explicit constraint-preserving bijection that reverses the target condition. End with \`INDEPENDENT_FINAL_ANSWER: <exact answer>\` on its own line.`;

				branch2User =
					`${sharedProblemPrefix}` +
					`Candidate Solution:\n${params.candidateSolution.trim()}\n\n` +
					`=== YOUR ROLE: GROUNDED MATHEMATICAL & LOGICAL VERIFIER ===\n` +
					`Check the Candidate Solution step-by-step for concrete errors:\n` +
					`1. False symmetry assumptions (e.g., dividing by 2 for \`f(a) < f(b)\` when \`a\` and \`b\` have asymmetric forbidden sets or when reversal preserves \`<\` instead of flipping it).\n` +
					`2. Permutation sign / parity slips, inclusion-exclusion overlap miscounts, off-by-one boundaries, or misread quantifiers.\n` +
					`3. Hidden assumptions in game-theory/graph constructions (verify small cases explicitly).\n` +
					`Only reject if you find a genuine mathematical/logical flaw or counterexample.\n` +
					`End with EITHER:\n\`VERDICT: VERIFIED\`\nOR:\n\`VERDICT: DEFECT_FOUND\`\n\`WITNESS: <exact flaw or counterexample>\``;

				buildArbUser = (b1: string, b2: string) =>
					`${sharedProblemPrefix}` +
					`Candidate Solution:\n${params.candidateSolution.trim()}\n\n` +
					`Branch 1 (${branch1Label}) Output:\n${b1}\n\n` +
					`Branch 2 (${branch2Label}) Output:\n${b2}\n\n` +
					`=== YOUR ROLE: IMPARTIAL SPECIFICATION ARBITRATOR ===\n` +
					`Compare the Candidate Solution and both verification branches strictly against the Problem / Specification. ` +
					`If the Candidate Solution is mathematically/logically sound, output \`ARBITRATOR_DECISION: FALSE_ALARM_IGNORE\`. ` +
					`If a genuine flaw or discrepancy is confirmed, output:\n` +
					`\`ARBITRATOR_DECISION: CONFIRMED_DEFECT\`\n` +
					`\`REQUIRED_CORRECTION: <exact corrected answer or derivation fix>\`\n` +
					`\`NEGATIVE_PROBE_CASE: <small counterexample or verification check>\``;
			}

			const [branch1Res, branch2Res] = await Promise.all([
				runBranch(branch1Label, sharedSystem, branch1User, autoMode === "code_review" ? 0.1 : 0.15),
				runBranch(branch2Label, sharedSystem, branch2User, autoMode === "code_review" ? 0.15 : 0.1),
			]);

			const branch1Defect =
				autoMode === "code_review" && /\bVERDICT:\s*DEFECT_FOUND\b/i.test(branch1Res.text);
			const branch2Defect = /\bVERDICT:\s*DEFECT_FOUND\b/i.test(branch2Res.text);
			const defectClaimed = branch1Defect || branch2Defect;
			const blindAnswer =
				autoMode === "reasoning" ? extractTaggedValue(branch1Res.text, "INDEPENDENT_FINAL_ANSWER") : "";
			const candTrimmed = params.candidateSolution.trim();
			const reasoningMismatch =
				autoMode === "reasoning" &&
				blindAnswer.length > 0 &&
				!candTrimmed.includes(blindAnswer);

			let arbitratorSection = "";
			let confirmedDefect = false;

			if (defectClaimed || reasoningMismatch) {
				const arbUser = buildArbUser(branch1Res.text, branch2Res.text);
				const arbEffort: ThinkingLevel | undefined = model.reasoning ? "high" : undefined;
				const arbRes = await runBranch("spec-arbitrator", sharedSystem, arbUser, 0.0, arbEffort, 95_000);
				confirmedDefect = /\bARBITRATOR_DECISION:\s*CONFIRMED_DEFECT\b/i.test(arbRes.text);
				arbitratorSection = `\n\n--- [3] Specification Arbitrator (${confirmedDefect ? "CONFIRMED_DEFECT" : "FALSE_ALARM_IGNORE"}) ---\n${arbRes.text}`;
			}

			const banner = confirmedDefect
				? "STATUS: CONFIRMED_DEFECT — Reproduce `NEGATIVE_PROBE_CASE` in `verify_probe`, apply minimal `REQUIRED_CORRECTION`, and RE-RUN existing project tests to guarantee zero pass-to-pass (P2P) regressions before finalizing."
				: defectClaimed || reasoningMismatch
					? "STATUS: ARBITRATOR_DISMISSED_CRITIQUE (FALSE_ALARM_IGNORE) — Keep your verified solution; do NOT introduce speculative edits that could break existing passing requirements."
					: "STATUS: VERIFIED_CLEAN — Parallel completeness and negative-path/compatibility audits agree with no defects found.";

			const header1 =
				autoMode === "code_review"
					? `--- [1] Positive Completeness & Contract Verifier (${branch1Defect ? "DEFECT_CLAIMED" : "VERIFIED"}) ---`
					: "--- [1] Independent First-Principles Derivation ---";
			const header2 =
				autoMode === "code_review"
					? `--- [2] Negative-Path, Precedence & Legacy-Compatibility Breaker (${branch2Defect ? "DEFECT_CLAIMED" : "VERIFIED"}) ---`
					: `--- [2] Grounded Verifier (${branch2Defect ? "DEFECT_CLAIMED" : "VERIFIED"}) ---`;

			const report =
				`=== Grounded Adversarial Verification (${autoMode}) ===\n\n` +
				`${banner}\n\n` +
				`${header1}\n${branch1Res.text}\n\n` +
				`${header2}\n${branch2Res.text}` +
				arbitratorSection;

			return {
				content: [{ type: "text", text: report }],
				details: {
					ok: true,
					mode: autoMode,
					attachedWorkspaceSnapshot: Boolean(diskSnapshot),
					branch1Defect,
					branch2Defect,
					defectClaimed,
					reasoningMismatch,
					confirmedDefect,
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 8. Interactive Command: /qwen-boost
	// -------------------------------------------------------------------------
	const updateFooterStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		const guardActive = shouldApplyTokenGuard(ctx.model, config.forceAllModels);
		const phaseSuffix =
			isPhaseJudgeEnabled() && guardActive
				? `:${runState.currentPhase}@${PHASE_PROFILES[runState.currentPhase].temperature}`
				: "";
		ctx.ui.setStatus("qwen4-boost", isBoostEnabled() ? `qwen4-boost:on${phaseSuffix}` : undefined);
	};

	pi.on("session_start", (_event, ctx) => {
		resetPerRunVerificationState(runState, ctx.cwd);
		runState.activeUserPrompt = "";
		updateFooterStatus(ctx);
	});

	pi.registerCommand("qwen-boost", {
		description:
			"Inspect or toggle pi-qwen4-boost: /qwen-boost [status|on|off|temp-on|temp-off|guard-on|guard-off|bash-guard-on|bash-guard-off|force-on|force-off]",
		handler: async (args, ctx) => {
			const sub = args.trim().toLowerCase() || "status";
			if (sub === "on") config.enabled = true;
			else if (sub === "off") config.enabled = false;
			else if (sub === "temp-on") config.tempGuard = true;
			else if (sub === "temp-off") config.tempGuard = false;
			else if (sub === "guard-on") config.verifyGuard = true;
			else if (sub === "guard-off") config.verifyGuard = false;
			else if (sub === "bash-guard-on") config.bashGuard = true;
			else if (sub === "bash-guard-off") config.bashGuard = false;
			else if (sub === "force-on") config.forceAllModels = true;
			else if (sub === "force-off") config.forceAllModels = false;
			else if (sub !== "status") {
				ctx.ui.notify(
					"Usage: /qwen-boost [status|on|off|temp-on|temp-off|guard-on|guard-off|bash-guard-on|bash-guard-off|force-on|force-off]",
					"warning",
				);
				return;
			}

			updateFooterStatus(ctx);
			const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "none";
			const tokenGuardActive =
				isBoostEnabled() && config.tokenGuard && shouldApplyTokenGuard(ctx.model, config.forceAllModels);
			const tempGuardActive =
				isBoostEnabled() && config.tempGuard && shouldApplyTokenGuard(ctx.model, config.forceAllModels);
			const activeTemp = isPhaseJudgeEnabled()
				? PHASE_PROFILES[runState.currentPhase].temperature
				: config.codingTemperature;
			ctx.ui.notify(
				`pi-qwen4-boost v0.8.3: enabled=${isBoostEnabled()}, phase=${runState.currentPhase}(errOverride=${runState.errorOverrideActive}, judgeCalls=${runState.phaseJudgeCallCount}), tokenGuard=${tokenGuardActive}, tempGuard=${tempGuardActive}(${activeTemp}), verifyGuard=${config.verifyGuard}, bashGuard=${config.bashGuard}, model=${modelLabel}`,
				"info",
			);
		},
	});
}
