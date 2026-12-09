/**
 * pi-qwen4-boost (v0.3)
 *
 * General reasoning & software-engineering accuracy booster for Qwen4-35B-A3B
 * and compact-active MoE reasoning models in @earendil-works/pi-coding-agent.
 *
 * Capabilities:
 * 1. Reasoning Output-Budget Guard (`before_provider_request`): prevents `<think>`
 *    starvation/truncation caused by 16k default `maxTokens` on OpenAI-compatible
 *    reasoning endpoints while keeping the prompt prefix 100% cache-stable.
 * 2. `code_slice`: language-agnostic function/method/class slicer with enclosing
 *    class state and cross-workspace caller windows.
 * 3. `verify_probe`: zero-residue ephemeral verification runner (`python`, `node`
 *    with native TypeScript `.mts` + relative workspace imports, and `bash`).
 * 4. `adversarial_check`: grounded 2-stage parallel verification (`Blind Solver` +
 *    `Grounded Defect/Aliasing Verifier` with hunk-aware workspace diff/window
 *    attachment, authoritative user-request spec grounding from `before_agent_start`,
 *    and conditional `Specification Arbitrator` that blocks false-positive regressions).
 * 5. Post-Edit Verification Guard (`agent_before_settle`): ensures modified source
 *    files receive at least one passing verification check before final settlement.
 */

import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import type { Api, AssistantMessage, Model, ThinkingLevel } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { type ProbeRuntime, runEphemeralProbe } from "../src/probe-runner.ts";
import { sliceSymbol } from "../src/slice-engine.ts";

interface BoostRuntimeConfig {
	enabled: boolean;
	tokenGuard: boolean;
	verifyGuard: boolean;
	forceAllModels: boolean;
}

interface PerRunVerificationState {
	dirtyCodeFiles: Set<string>;
	verifiedSinceLastEdit: boolean;
	settleGuardCount: number;
	activeUserPrompt: string;
}

const LOCK_OR_GENERATED_FILE_RE =
	/(?:^|\/)(?:package-lock\.json|pnpm-lock\.yaml|yarn\.lock|bun\.lockb?|Cargo\.lock|poetry\.lock|uv\.lock|node_modules|dist|build|coverage|__pycache__|\.pytest_cache)(?:\/|$)/i;

const DOC_ONLY_FILE_RE =
	/(?:^|\/)(?:LICENSE|NOTICE|AUTHORS|CHANGELOG|README)(?:\.[A-Za-z0-9]+)?$|\.(?:md|markdown|txt|rst|adoc|png|jpe?g|gif|svg|webp|ico|pdf)$/i;

const READONLY_BASH_CMD_RE =
	/^\s*(?:ls|pwd|cd|cat|head|tail|wc|nl|sed\s+-n|awk|find|grep|rg|fd|tree|stat|file|which|whereis|type|echo|printf|git\s+(?:status|diff|log|show|branch|rev-parse))\b/;

const TARGET_MODEL_HINT_RE =
	/\b(?:qwen|qwq|basalt|deepseek-r1|glm-4|minimax|kimi)\b|127\.0\.0\.1|localhost|0\.0\.0\.0/i;

const CORE_REASONING_GUIDELINES = [
	"Before committing to a formula, deduction, or patch, pin exact input domains, ordering/tie-break rules, type/sign/rounding semantics, deep-vs-shallow mutation isolation, and degenerate boundary cases (0, 1, -1, empty, duplicates, extremes); never assume 1/2 symmetry without verifying an explicit constraint-preserving bijection.",
	"When modifying source code and execution tools are active, verify behavior after your final edit using `verify_probe` (which runs Python and TypeScript/ESM imports with zero repo residue) or the project's test runner rather than leaving untracked scratch test files in the repository.",
];

const CODE_SLICE_PARAMS = Type.Object({
	symbol: Type.String({
		description:
			"Function, method, class, struct, or type name to slice (supports `symbol`, `ClassName.method`, or `Module::symbol`).",
	}),
	path: Type.Optional(
		Type.String({
			description: "Optional relative or absolute file path to narrow the search.",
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
	runtime: Type.Union([Type.Literal("python"), Type.Literal("node"), Type.Literal("bash")], {
		description:
			"Execution runtime (`python`, `node` — supports native TypeScript `.ts`/`.mts` and relative `./src/...` imports — or `bash`).",
	}),
	code: Type.String({
		description:
			"Self-contained verification script. Runs against the workspace root and auto-cleans its ephemeral script file so zero untracked files remain in the repository.",
	}),
	timeoutMs: Type.Optional(
		Type.Number({
			description: "Execution timeout in milliseconds (default: 20000, max: 90000).",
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
): number {
	const effort = typeof payloadEffort === "string" ? payloadEffort : thinkingLevel;
	if (effort === "off") return 16384;
	const desired =
		effort === "xhigh" || effort === "max"
			? 49152
			: effort === "high" || effort === "medium" || model?.reasoning
				? 32768
				: 16384;
	const contextWindow = model?.contextWindow ?? 131072;
	const safeCeiling = Math.max(16384, Math.floor(contextWindow * 0.5));
	return Math.min(desired, safeCeiling);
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
	// Include top-of-file header window (imports, constants, exported types)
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

	// If callerProblem already contains the full user prompt verbatim, avoid duplication.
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

export function collectWorkspaceCodeSnapshot(
	cwd: string,
	dirtyFiles: ReadonlySet<string>,
	maxTotalChars = 32000,
): string {
	const isGitRepo = runGitQuiet(cwd, ["rev-parse", "--is-inside-work-tree"])?.trim() === "true";
	const effectiveDirtyAbs = new Set<string>();

	for (const f of dirtyFiles) {
		const abs = path.isAbsolute(f) ? f : path.resolve(cwd, f);
		const rel = path.relative(cwd, abs);
		if (
			!DOC_ONLY_FILE_RE.test(rel) &&
			!LOCK_OR_GENERATED_FILE_RE.test(rel) &&
			!path.basename(abs).startsWith(".pi_verify_probe_") &&
			fs.existsSync(abs) &&
			fs.statSync(abs).isFile()
		) {
			effectiveDirtyAbs.add(abs);
		}
	}

	// Also discover any source files modified or created via `bash` scripts via `git status --porcelain`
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
					path.basename(relPath).startsWith(".pi_verify_probe_")
				) {
					continue;
				}
				const abs = path.resolve(cwd, relPath);
				if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
					effectiveDirtyAbs.add(abs);
				}
			}
		}
	}

	const filesToRead: string[] = [...effectiveDirtyAbs];

	// Also include small sibling source files in the same directories so cross-file caller contracts are visible
	const seen = new Set(filesToRead);
	for (const abs of [...effectiveDirtyAbs]) {
		if (filesToRead.length >= 10) break;
		const dir = path.dirname(abs);
		try {
			for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
				if (!entry.isFile()) continue;
				if (entry.name.startsWith(".pi_verify_probe_")) continue;
				const siblingAbs = path.join(dir, entry.name);
				const siblingRel = path.relative(cwd, siblingAbs);
				if (
					seen.has(siblingAbs) ||
					DOC_ONLY_FILE_RE.test(entry.name) ||
					LOCK_OR_GENERATED_FILE_RE.test(siblingRel)
				) {
					continue;
				}
				if (/\.(?:py|ts|tsx|js|mjs|cjs|rs|go|java|c|cpp|h|hpp)$/i.test(entry.name)) {
					seen.add(siblingAbs);
					filesToRead.push(siblingAbs);
				}
				if (filesToRead.length >= 10) break;
			}
		} catch {
			// ignore
		}
	}

	const chunks: string[] = [];
	let usedChars = 0;
	const FULL_FILE_LINE_THRESHOLD = 320;

	for (const abs of filesToRead) {
		try {
			const raw = fs.readFileSync(abs, "utf8");
			const lines = raw.split(/\r?\n/);
			const rel = path.relative(cwd, abs);
			const isModified = effectiveDirtyAbs.has(abs);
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
					// Newly created untracked large file: include head + tail with exact line numbers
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
				// Large unmodified sibling file: include top declarations/exports
				bodyText = lines
					.slice(0, 180)
					.map((ln, idx) => `L${idx + 1}: ${ln}`)
					.join("\n");
			}

			const block = `=== File: ${rel} (${tag}, ${lines.length} lines) ===\n${bodyText}`;
			if (usedChars + block.length > maxTotalChars && chunks.length > 0) break;
			chunks.push(block);
			usedChars += block.length;
		} catch {
			// ignore unreadable file
		}
	}
	return chunks.join("\n\n");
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
		verifyGuard: process.env.QWEN_BOOST_NO_VERIFY_GUARD !== "1",
		forceAllModels: process.env.QWEN_BOOST_FORCE === "1",
	};

	const runState: PerRunVerificationState = {
		dirtyCodeFiles: new Set<string>(),
		verifiedSinceLastEdit: true,
		settleGuardCount: 0,
		activeUserPrompt: "",
	};

	pi.registerFlag("no-qwen-boost", {
		description: "Disable pi-qwen4-boost hooks for this run",
		type: "boolean",
		default: false,
	});

	const isBoostEnabled = (): boolean => {
		if (pi.getFlag("no-qwen-boost") === true) return false;
		return config.enabled;
	};

	// -------------------------------------------------------------------------
	// 1. Reasoning Output-Budget Starvation Guard (100% prompt-cache safe)
	// -------------------------------------------------------------------------
	pi.on("before_provider_request", (event, ctx) => {
		if (!isBoostEnabled() || !config.tokenGuard) return undefined;
		if (!event.payload || typeof event.payload !== "object" || Array.isArray(event.payload)) {
			return undefined;
		}
		if (!shouldApplyTokenGuard(ctx.model, config.forceAllModels)) {
			return undefined;
		}

		const payload = event.payload as Record<string, unknown>;
		const targetMin = computeTargetMaxTokens(ctx.model, ctx.thinkingLevel, payload.reasoning_effort);
		let mutated = false;
		const next: Record<string, unknown> = { ...payload };

		if (typeof next.max_tokens === "number" && next.max_tokens < targetMin) {
			next.max_tokens = targetMin;
			mutated = true;
		}
		if (typeof next.max_completion_tokens === "number" && next.max_completion_tokens < targetMin) {
			next.max_completion_tokens = targetMin;
			mutated = true;
		}

		if (
			ctx.thinkingLevel === "xhigh" &&
			next.reasoning_effort === "high" &&
			(ctx.model?.provider === "basalt" || process.env.QWEN_BOOST_XHIGH === "1")
		) {
			next.reasoning_effort = "xhigh";
			mutated = true;
		}

		return mutated ? next : undefined;
	});

	// -------------------------------------------------------------------------
	// 2. Cache-Safe Reasoning & Verification Guidelines + User Prompt Capture
	// -------------------------------------------------------------------------
	pi.on("before_agent_start", (event) => {
		if (event.messageType === "user" && typeof event.prompt === "string" && event.prompt.trim()) {
			runState.activeUserPrompt = event.prompt.trim();
		}
		if (!isBoostEnabled()) return;
		const guidelines = event.systemPromptOptions.promptGuidelines;
		for (const bullet of CORE_REASONING_GUIDELINES) {
			if (!guidelines.includes(bullet)) {
				guidelines.push(bullet);
			}
		}
	});

	// -------------------------------------------------------------------------
	// 3. Per-Run Post-Edit Verification State & Settlement Guard
	// -------------------------------------------------------------------------
	pi.on("agent_start", () => {
		runState.dirtyCodeFiles.clear();
		runState.verifiedSinceLastEdit = true;
		runState.settleGuardCount = 0;
	});

	pi.on("tool_result", (event) => {
		if (!isBoostEnabled() || !config.verifyGuard) return;

		if (!event.isError && (event.toolName === "edit" || event.toolName === "write")) {
			const rawPath = typeof event.input?.path === "string" ? event.input.path.trim() : "";
			if (rawPath && !DOC_ONLY_FILE_RE.test(rawPath)) {
				runState.dirtyCodeFiles.add(rawPath);
				runState.verifiedSinceLastEdit = false;
			}
			return;
		}

		if (event.toolName === "verify_probe" && !event.isError) {
			const details = event.details as { exitCode?: number | null } | undefined;
			if (details?.exitCode === 0) {
				runState.verifiedSinceLastEdit = true;
			}
			return;
		}

		if (event.toolName === "bash" && !event.isError) {
			const cmd = typeof event.input?.command === "string" ? event.input.command : "";
			if (isVerificationBashCommand(cmd)) {
				runState.verifiedSinceLastEdit = true;
			}
		}
	});

	pi.on("agent_before_settle", (event) => {
		if (!isBoostEnabled() || !config.verifyGuard) return;
		if (event.outcome !== "completed" || event.continue || !event.context.canContinue) return;
		if (runState.dirtyCodeFiles.size === 0 || runState.verifiedSinceLastEdit) return;
		if (runState.settleGuardCount >= 1) return;

		runState.settleGuardCount += 1;
		const modifiedList = Array.from(runState.dirtyCodeFiles).slice(0, 6).join(", ");
		return {
			continue: true,
			entries: [
				{
					type: "custom_message",
					customType: "qwen4-boost-verify-guard",
					display: false,
					content:
						`[Verification Check] Modified code file(s) (${modifiedList}) have not been verified since your latest edit. ` +
						`Run \`verify_probe\` (covering normal, boundary, type-quirk, and deep-mutation cases) or run the project's test suite via \`bash\`, and fix any failures before concluding.`,
				},
			],
		};
	});

	// -------------------------------------------------------------------------
	// 4. Tool: code_slice
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "code_slice",
		label: "Code Slice",
		description:
			"Extract a focused, line-numbered symbol definition (function, method, class, struct, interface) together with file imports, enclosing class/struct state fields, and cross-workspace upstream caller windows.",
		promptSnippet:
			"Slice a function/method/class with its enclosing state and upstream caller sites across the workspace",
		promptGuidelines: [
			"Prefer `code_slice` before editing unfamiliar functions or methods so you inspect enclosing class state and upstream caller argument/return/exception contracts.",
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
			const res = sliceSymbol({
				cwd: ctx.cwd,
				symbol: params.symbol,
				filePath: params.path,
				includeCallers: params.includeCallers ?? true,
				maxCallerSites,
			});
			return {
				content: [{ type: "text", text: res.formatted }],
				details: {
					found: res.found,
					symbol: res.bareSymbol,
					primaryFile: res.primary?.relPath ?? null,
					callerCount: res.callers.length,
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 5. Tool: verify_probe
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "verify_probe",
		label: "Verify Probe",
		description:
			"Execute a self-contained verification script (`python`, `node` with native TypeScript `.mts` & relative `./src/...` imports, or `bash`) against the workspace root with automatic cleanup so zero untracked files remain in the repository.",
		promptSnippet:
			"Run an auto-cleaned Python, TypeScript/Node, or Bash verification script or brute-force oracle with zero repo residue",
		promptGuidelines: [
			"Prefer `verify_probe` (`python` or `node`, which natively runs TypeScript and `./src/...` imports) over writing scratch test files into the repo whenever testing hypotheses, brute-force small-N oracles, deep-copy/mutation isolation, or edge cases.",
		],
		annotations: {
			readOnlyHint: false,
			destructiveHint: false,
			openWorldHint: false,
		},
		parameters: VERIFY_PROBE_PARAMS,
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const res = await runEphemeralProbe({
				runtime: params.runtime as ProbeRuntime,
				code: params.code,
				cwd: ctx.cwd,
				timeoutMs: params.timeoutMs,
				signal,
			});
			return {
				content: [{ type: "text", text: res.formatted }],
				details: {
					runtime: params.runtime,
					exitCode: res.exitCode,
					timedOut: res.timedOut,
					durationMs: res.durationMs,
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 6. Tool: adversarial_check (Grounded 2-Stage Parallel Consensus + Arbitrator)
	// -------------------------------------------------------------------------
	pi.registerTool({
		name: "adversarial_check",
		label: "Adversarial Check",
		description:
			"Cross-verify a non-trivial deduction, mathematical/logical answer, or multi-file code fix via (1) an unanchored Blind Solver and (2) a Grounded Defect & Aliasing Verifier (which automatically inspects modified workspace files on disk), gated by a Specification Arbitrator to prevent false alarms. Always verify the full candidate in a single call rather than issuing multiple separate calls.",
		promptSnippet:
			"Cross-verify non-trivial reasoning or multi-file code fixes via blind re-derivation, grounded source-file audit, and specification arbitration",
		promptGuidelines: [
			"When solving non-trivial logic, combinatorics, game-theory, or graph/number-theory reasoning without a direct brute-force `verify_probe`, ALWAYS cross-check your candidate answer with `adversarial_check(mode='reasoning')` before answering.",
			"After implementing multi-file code fixes, call `adversarial_check(mode='code_review')` (which automatically inspects your modified files on disk) to catch missed shallow-copy/aliasing leaks, language type pitfalls, or cross-file caller contract mismatches.",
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
					? collectWorkspaceCodeSnapshot(ctx.cwd, runState.dirtyCodeFiles)
					: "";

			onUpdate?.({
				content: [
					{
						type: "text",
						text: `Running grounded parallel verification (${autoMode}) on ${model.provider}/${model.id}...`,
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
				try {
					const msg = await ctx.modelRegistry
						.streamSimple(
							model,
							{
								systemPrompt,
								messages: [{ role: "user", content: userPrompt, timestamp: Date.now() }],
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

			const blindSystem =
				autoMode === "code_review"
					? "You are an independent principal engineer deriving a complete requirement checklist and sharp edge-case invariants directly from the Authoritative Specification WITHOUT seeing the candidate implementation. Enumerate every distinct behavioral requirement, option/flag, return shape, error condition, deep-copy isolation rule, and type/boundary invariant required by the specification so nothing can be silently omitted. End with `KEY_INVARIANTS_READY`."
					: "You are an independent first-principles solver. Solve the problem from scratch WITHOUT seeing any candidate answer. Verify small cases, parity/sign rules, and never assume 1/2 symmetry unless you exhibit an explicit constraint-preserving bijection that reverses the target condition. End with `INDEPENDENT_FINAL_ANSWER: <exact answer>` on its own line.";

			const blindUser =
				autoMode === "code_review"
					? `Problem / Specification:\n${authoritativeSpec}`
					: `Problem / Specification:\n${authoritativeSpec}${params.context?.trim() ? `\n\nSupporting Context:\n${params.context.trim()}` : ""}`;

			const verifierSystem =
				autoMode === "code_review"
					? "You are a grounded software verifier auditing actual workspace source files and unified diffs clause-by-clause against the Authoritative Specification.\n" +
						"Check specifically for concrete, reproducible defects or omitted requirements in the actual code on disk:\n" +
						"1. Omitted specification clauses: check every requirement, option/parameter, return field, formatting rule, and error/exception path in the Authoritative Specification against the actual code/diff to ensure no requirement was overlooked or only partially wired.\n" +
						"2. Shallow-vs-deep copy aliasing (`dict(x)` / `{...x}` / `slice()` leaving nested arrays/lists/dicts/Maps/Sets shared so caller or task mutations leak across runs or sibling callers).\n" +
						"3. Language type-system traps (e.g., in Python `isinstance(True, int)` is True so `True == 1` and `True > 0` unless `bool` is excluded explicitly; falsy `0`/`''`/`False` treated as `None`; in JS/TS `URIError` / boundary `<=` vs `<`).\n" +
						"4. Cross-file caller/callee contract mismatches or unintended regressions in existing code paths.\n" +
						"STRICT ANTI-HALLUCINATION RULE: Do NOT invent speculative style nits or extra requirements not stated or implied by the specification. Only flag a defect if you can point to an unimplemented specification requirement or construct a concrete input + call sequence that produces the wrong result on the actual code.\n" +
						"End with EITHER:\n`VERDICT: VERIFIED`\nOR:\n`VERDICT: DEFECT_FOUND`\n`WITNESS: <missing spec clause or concrete input + line-level failure trace>`"
					: "You are a rigorous mathematical and logical verifier.\n" +
						"Check the Candidate Solution step-by-step for concrete errors:\n" +
						"1. False symmetry assumptions (e.g., dividing by 2 for `f(a) < f(b)` when `a` and `b` have asymmetric forbidden sets or when 180-degree reversal preserves `<` instead of flipping it).\n" +
						"2. Permutation sign / parity slips, inclusion-exclusion overlap miscounts, off-by-one boundaries, or misread quantifiers.\n" +
						"3. Hidden assumptions in game-theory/graph constructions (verify small cases explicitly).\n" +
						"Only reject if you find a genuine mathematical/logical flaw or counterexample.\n" +
						"End with EITHER:\n`VERDICT: VERIFIED`\nOR:\n`VERDICT: DEFECT_FOUND`\n`WITNESS: <exact flaw or counterexample>`";

			const verifierUser =
				`Problem / Specification:\n${authoritativeSpec}${fullContextSection}\n\n` +
				`Candidate Solution:\n${params.candidateSolution.trim()}`;

			const [blindRes, verifierRes] = await Promise.all([
				runBranch("blind-solver", blindSystem, blindUser, 0.15),
				runBranch("grounded-verifier", verifierSystem, verifierUser, 0.1),
			]);

			const defectClaimed = /\bVERDICT:\s*DEFECT_FOUND\b/i.test(verifierRes.text);
			const blindAnswer =
				autoMode === "reasoning" ? extractTaggedValue(blindRes.text, "INDEPENDENT_FINAL_ANSWER") : "";
			const candTrimmed = params.candidateSolution.trim();
			const reasoningMismatch =
				autoMode === "reasoning" &&
				blindAnswer.length > 0 &&
				!candTrimmed.includes(blindAnswer);

			let arbitratorSection = "";
			let confirmedDefect = false;

			if (defectClaimed || reasoningMismatch) {
				const arbSystem =
					"You are an impartial Specification Arbitrator resolving a disagreement between a Candidate Solution, an Independent Derivation, and a Grounded Verifier.\n" +
					"Rules:\n" +
					"1. Test the claimed flaw/discrepancy strictly against the original Problem / Specification (and Actual Workspace Source Files if present).\n" +
					"2. REJECT false alarms: if changing the candidate as suggested by the verifier would violate ANY requirement in the Problem / Specification or break a cross-file caller contract, output `ARBITRATOR_DECISION: FALSE_ALARM_IGNORE`.\n" +
					"3. CONFIRM genuine bugs/errors: if the witness or blind derivation exposes a real mathematical mistake or reproducible bug under the specification, output `ARBITRATOR_DECISION: CONFIRMED_DEFECT` followed by `REQUIRED_CORRECTION: <exact minimal fix or corrected value>`.";

				const arbUser =
					`Problem / Specification:\n${authoritativeSpec}${fullContextSection}\n\n` +
					`Candidate Solution:\n${params.candidateSolution.trim()}\n\n` +
					`Independent Derivation:\n${blindRes.text}\n\n` +
					`Grounded Verifier Output:\n${verifierRes.text}`;

				const arbEffort: ThinkingLevel | undefined = model.reasoning ? "medium" : undefined;
				const arbRes = await runBranch("spec-arbitrator", arbSystem, arbUser, 0.0, arbEffort, 75_000);
				confirmedDefect = /\bARBITRATOR_DECISION:\s*CONFIRMED_DEFECT\b/i.test(arbRes.text);
				arbitratorSection = `\n\n--- [3] Specification Arbitrator (${confirmedDefect ? "CONFIRMED_DEFECT" : "FALSE_ALARM_IGNORE"}) ---\n${arbRes.text}`;
			}

			const banner = confirmedDefect
				? "STATUS: CONFIRMED_DEFECT — Apply the REQUIRED_CORRECTION below (and re-verify with `verify_probe` if execution tools are active) before finalizing."
				: defectClaimed || reasoningMismatch
					? "STATUS: ARBITRATOR_DISMISSED_CRITIQUE (FALSE_ALARM_IGNORE) — Keep your verified solution; do NOT introduce speculative edits that could break existing passing requirements."
					: "STATUS: VERIFIED_CLEAN — Independent derivation and grounded audit agree with no defects found.";

			const report =
				`=== Grounded Adversarial Verification (${autoMode}) ===\n\n` +
				`${banner}\n\n` +
				`--- [1] Independent First-Principles Derivation ---\n${blindRes.text}\n\n` +
				`--- [2] Grounded Verifier (${defectClaimed ? "DEFECT_CLAIMED" : "VERIFIED"}) ---\n${verifierRes.text}` +
				arbitratorSection;

			return {
				content: [{ type: "text", text: report }],
				details: {
					ok: true,
					mode: autoMode,
					attachedWorkspaceSnapshot: Boolean(diskSnapshot),
					defectClaimed,
					reasoningMismatch,
					confirmedDefect,
				},
			};
		},
	});

	// -------------------------------------------------------------------------
	// 7. Interactive Command: /qwen-boost
	// -------------------------------------------------------------------------
	const updateFooterStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		ctx.ui.setStatus("qwen4-boost", isBoostEnabled() ? "qwen4-boost:on" : undefined);
	};

	pi.on("session_start", (_event, ctx) => {
		runState.activeUserPrompt = "";
		updateFooterStatus(ctx);
	});

	pi.registerCommand("qwen-boost", {
		description: "Inspect or toggle pi-qwen4-boost: /qwen-boost [status|on|off|guard-on|guard-off|force-on|force-off]",
		handler: async (args, ctx) => {
			const sub = args.trim().toLowerCase() || "status";
			if (sub === "on") config.enabled = true;
			else if (sub === "off") config.enabled = false;
			else if (sub === "guard-on") config.verifyGuard = true;
			else if (sub === "guard-off") config.verifyGuard = false;
			else if (sub === "force-on") config.forceAllModels = true;
			else if (sub === "force-off") config.forceAllModels = false;
			else if (sub !== "status") {
				ctx.ui.notify("Usage: /qwen-boost [status|on|off|guard-on|guard-off|force-on|force-off]", "warning");
				return;
			}

			updateFooterStatus(ctx);
			const modelLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "none";
			const tokenGuardActive =
				isBoostEnabled() && config.tokenGuard && shouldApplyTokenGuard(ctx.model, config.forceAllModels);
			ctx.ui.notify(
				`pi-qwen4-boost: enabled=${isBoostEnabled()}, tokenGuard=${tokenGuardActive}, verifyGuard=${config.verifyGuard}, model=${modelLabel}`,
				"info",
			);
		},
	});
}
