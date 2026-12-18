import { execFileSync, spawn } from "node:child_process";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import {
	PHASE_CLASSIFIER_SYSTEM_PROMPT,
	PHASE_PROFILES,
	UNIFIED_BOOST_GUIDELINES,
	analyzeProbeNegativeCoverage,
	applyProviderRequestGuards,
	buildAuthoritativeSpecification,
	buildCodeReviewPrompts,
	buildSessionTranscriptDigest,
	canonicalizeToolCallSignature,
	captureGitDirtyAbsPaths,
	collectWorkspaceCodeSnapshot,
	commitCompletedTurnDebugStreak,
	computeTargetMaxTokens,
	consumePostCompactionSpecAnchor,
	countPayloadToolResults,
	createInitialPerRunVerificationState,
	estimatePayloadPromptTokens,
	evaluateConsecutiveEditFailure,
	evaluateContextRotStatus,
	evaluateCrossTurnFixLoop,
	evaluateDuplicateToolCallGuard,
	evaluateEditThrash,
	evaluatePreMaterializationProbe,
	evaluateSettlementGate,
	extractLatestUserPromptFromPayload,
	inspectModifiedHeadTests,
	isBroadRepoTestCommand,
	isFrontendOrGraphicsFilePath,
	isRepoTestSuiteCommand,
	isTsTypecheckCommand,
	isVerificationBashCommand,
	parseExecutionPhase,
	pruneHistoricalToolImages,
	resetPerRunVerificationState,
	sanitizeBashToolInput,
	shouldApplyTokenGuard,
	shouldRunPreSettleCheck,
	type DuplicateCallGuardState,
} from "../extensions/qwen4-boost.ts";
import {
	buildWebGlLaunchArgCandidates,
	computePixelTransectMetrics,
	findChromiumExecutable,
	resolvePlaywrightModulePath,
	runBrowserVisualProbe,
} from "../src/browser-probe.ts";
import { runEphemeralProbe } from "../src/probe-runner.ts";
import { outlineFile, parseSymbolQuery, sliceSymbol, sliceSymbols } from "../src/slice-engine.ts";

describe("slice-engine", () => {
	it("parses qualified symbol queries cleanly", () => {
		assert.deepEqual(parseSymbolQuery("OrderBook.matchOrder()"), {
			containerHint: "OrderBook",
			bareSymbol: "matchOrder",
		});
		assert.deepEqual(parseSymbolQuery("engine::schedule_task"), {
			containerHint: "engine",
			bareSymbol: "schedule_task",
		});
		assert.deepEqual(parseSymbolQuery("merge_intervals"), {
			bareSymbol: "merge_intervals",
		});
	});

	it("slices Python methods with enclosing __init__ state and cross-file callers", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-slice-py-"));
		try {
			fs.mkdirSync(path.join(tmpDir, "pkg"), { recursive: true });
			fs.writeFileSync(
				path.join(tmpDir, "pkg", "cache.py"),
				[
					"from collections import OrderedDict",
					"",
					"class WindowCache:",
					"    MAX_DEFAULT = 128",
					"",
					"    def __init__(self, capacity: int, ttl: float):",
					"        self.capacity = capacity",
					"        self.ttl = ttl",
					"        self._items = OrderedDict()",
					"",
					"    def evict_expired(self, now: float) -> int:",
					"        removed = 0",
					"        for key, (ts, _) in list(self._items.items()):",
					"            if now - ts >= self.ttl:",
					"                del self._items[key]",
					"                removed += 1",
					"        return removed",
					"",
					"    def size(self) -> int:",
					"        return len(self._items)",
				].join("\n"),
				"utf8",
			);
			fs.writeFileSync(
				path.join(tmpDir, "pkg", "worker.py"),
				[
					"from pkg.cache import WindowCache",
					"",
					"def run_tick(cache: WindowCache, now: float) -> int:",
					"    dropped = cache.evict_expired(now)",
					"    return dropped",
				].join("\n"),
				"utf8",
			);

			const res = sliceSymbol({
				cwd: tmpDir,
				symbol: "WindowCache.evict_expired",
			});
			assert.equal(res.found, true);
			assert.equal(res.primary?.relPath, path.join("pkg", "cache.py"));
			assert.match(res.primary?.enclosingStateSnippet ?? "", /class WindowCache:/);
			assert.match(res.primary?.enclosingStateSnippet ?? "", /self\.ttl = ttl/);
			assert.match(res.primary?.bodySnippet ?? "", /def evict_expired/);
			assert.doesNotMatch(res.primary?.bodySnippet ?? "", /def size/);
			assert.equal(res.callers.length, 1);
			assert.equal(res.callers[0]?.relPath, path.join("pkg", "worker.py"));
			assert.match(res.callers[0]?.snippet ?? "", /cache\.evict_expired\(now\)/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("slices TypeScript class methods with constructor state and balanced braces", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-slice-ts-"));
		try {
			fs.writeFileSync(
				path.join(tmpDir, "limiter.ts"),
				[
					'import { EventEmitter } from "node:events";',
					"",
					"export class RateLimiter {",
					"  private tokens: number;",
					"  private readonly refillPerSec: number;",
					"",
					"  constructor(burst: number, refillPerSec: number) {",
					"    this.tokens = burst;",
					"    this.refillPerSec = refillPerSec;",
					"  }",
					"",
					"  /** Consume count tokens if available */",
					"  public tryAcquire(count: number): boolean {",
					'    const braceInString = "{ not a brace }";',
					"    if (count <= 0) {",
					"      return true;",
					"    }",
					"    if (this.tokens >= count) {",
					"      this.tokens -= count;",
					"      return Boolean(braceInString);",
					"    }",
					"    return false;",
					"  }",
					"}",
				].join("\n"),
				"utf8",
			);

			const res = sliceSymbol({ cwd: tmpDir, symbol: "RateLimiter.tryAcquire" });
			assert.equal(res.found, true);
			assert.match(res.primary?.enclosingStateSnippet ?? "", /private tokens: number;/);
			assert.match(res.primary?.enclosingStateSnippet ?? "", /this\.refillPerSec = refillPerSec;/);
			assert.match(res.primary?.bodySnippet ?? "", /Consume count tokens/);
			assert.match(res.primary?.bodySnippet ?? "", /return false;/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});

describe("probe-runner", () => {
	it("executes Python probes with workspace PYTHONPATH and leaves zero files in cwd", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-probe-ws-"));
		try {
			fs.writeFileSync(path.join(tmpDir, "math_util.py"), "def tri(n: int) -> int:\n    return n * (n + 1) // 2\n", "utf8");
			const beforeFiles = fs.readdirSync(tmpDir);

			const res = await runEphemeralProbe({
				runtime: "python",
				cwd: tmpDir,
				code: "import math_util\nassert math_util.tri(10) == 55\nprint('OK_55')\n",
			});

			assert.equal(res.exitCode, 0);
			assert.equal(res.timedOut, false);
			assert.match(res.stdout, /OK_55/);
			assert.deepEqual(fs.readdirSync(tmpDir), beforeFiles);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("executes TypeScript (.mts) probes with relative ./src/... imports and leaves zero files in cwd", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-probe-ts-"));
		try {
			fs.mkdirSync(path.join(tmpDir, "src"), { recursive: true });
			fs.writeFileSync(path.join(tmpDir, "package.json"), '{"type":"module"}\n', "utf8");
			fs.writeFileSync(
				path.join(tmpDir, "src", "adder.ts"),
				"export function addTyped(a: number, b: number): number { return a + b; }\n",
				"utf8",
			);
			const beforeFiles = fs.readdirSync(tmpDir).sort();

			const res = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				code: "import { addTyped } from './src/adder.ts';\nconst v: number = addTyped(19, 23);\nconsole.log('TS_OK_' + v);\n",
			});

			assert.equal(res.exitCode, 0);
			assert.match(res.stdout, /TS_OK_42/);
			assert.deepEqual(fs.readdirSync(tmpDir).sort(), beforeFiles);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("enforces timeout on runaway loops", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-probe-timeout-"));
		try {
			const res = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				timeoutMs: 1200,
				code: "while (true) {}",
			});
			assert.equal(res.timedOut, true);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});

describe("qwen4-boost helpers", () => {
	it("detects Qwen and local OpenAI-compatible reasoning models for token guard", () => {
		const basaltModel = {
			id: "qwen4-35b",
			name: "Qwen4-35B-A3B",
			api: "openai-completions",
			provider: "basalt",
			baseUrl: "http://127.0.0.1:18125/v1",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			reasoning: true,
			contextWindow: 196608,
			maxTokens: 16384,
		} as any;
		assert.equal(shouldApplyTokenGuard(basaltModel, false), true);
		assert.equal(computeTargetMaxTokens(basaltModel, "off", "off"), 16384);
		assert.equal(computeTargetMaxTokens(basaltModel, "medium", "medium"), 32768);
		assert.equal(computeTargetMaxTokens(basaltModel, "high", "high"), 49152);
		assert.equal(computeTargetMaxTokens(basaltModel, "xhigh", "xhigh"), 49152);

		const anthropicModel = {
			id: "claude-sonnet-4-5",
			name: "Claude Sonnet",
			api: "anthropic-messages",
			provider: "anthropic",
			baseUrl: "https://api.anthropic.com",
			input: ["text"],
			cost: { input: 3, output: 15, cacheRead: 0, cacheWrite: 0 },
			reasoning: true,
			contextWindow: 200000,
			maxTokens: 16384,
		} as any;
		assert.equal(shouldApplyTokenGuard(anthropicModel, false), false);
	});

	it("distinguishes read-only inspection commands from verification commands", () => {
		assert.equal(isVerificationBashCommand("git status"), false);
		assert.equal(isVerificationBashCommand("ls -la && git diff"), false);
		assert.equal(isVerificationBashCommand("rg -n foo src/"), false);
		assert.equal(isVerificationBashCommand("pytest -q"), true);
		assert.equal(isVerificationBashCommand("cd app && npm test"), true);
		assert.equal(isVerificationBashCommand("python3 -m unittest"), true);
	});

	it("captures changed hunks well past line 260 in large git files and discovers bash-modified files", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-snap-git-"));
		try {
			execFileSync("git", ["init", "-q"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.name", "Tester"], { cwd: tmpDir });

			const origLines: string[] = ["import os", "import sys", ""];
			for (let i = 4; i <= 1000; i++) {
				origLines.push(`def helper_${i}(x: int) -> int: return x + ${i}`);
			}
			const bigPath = path.join(tmpDir, "router.py");
			fs.writeFileSync(bigPath, origLines.join("\n") + "\n", "utf8");
			execFileSync("git", ["add", "router.py"], { cwd: tmpDir });
			execFileSync("git", ["commit", "-q", "-m", "initial"], { cwd: tmpDir });

			// Modify line 850 (well past old 260-line limit) without passing router.py in dirtyFiles
			origLines[849] = "def helper_850(x: int) -> int: return x * 999  # UPDATED_AT_L850";
			fs.writeFileSync(bigPath, origLines.join("\n") + "\n", "utf8");

			const snap = collectWorkspaceCodeSnapshot(tmpDir, new Set());
			assert.match(snap, /L1: import os/, "Should preserve top-of-file imports");
			assert.match(snap, /L850: def helper_850\(x: int\) -> int: return x \* 999  # UPDATED_AT_L850/);
			assert.match(snap, /--- Unified Diff \(router\.py\) ---/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("grounds adversarial specification against the authoritative user prompt when caller summary omits clauses", () => {
		const userPrompt =
			"Implement parseDirective(line):\n1. Support comma-separated rule IDs.\n2. Support trailing `-- reason` justification.\n3. Reject empty rule lists with ValueError.";
		const agentParaphrase = "Implement parseDirective(line) with comma-separated rule IDs.";
		const combined = buildAuthoritativeSpecification(agentParaphrase, userPrompt);
		assert.match(combined, /Authoritative Original User Request/);
		assert.match(combined, /Reject empty rule lists with ValueError/);
		assert.match(combined, /Agent Problem Summary/);

		// No duplication when caller already passed the full prompt
		const deduplicated = buildAuthoritativeSpecification(userPrompt, userPrompt);
		assert.equal(deduplicated, userPrompt);
	});

	it("distinguishes happy-path-only probes from negative/rejection/opt-out probes across runtimes", () => {
		// Happy-path Python probe (even with misleading comments) -> false
		const pyHappy = [
			"# test invalid error and exception edge cases",
			"import parser",
			"assert parser.parse('a,b') == ['a', 'b']",
			"print('OK')",
		].join("\n");
		assert.equal(analyzeProbeNegativeCoverage(pyHappy, "python").hasNegativeCoverage, false);

		// Python probe with real try/except negative check -> true
		const pyNeg = [
			"import parser",
			"assert parser.parse('a') == ['a']",
			"try:",
			"    parser.parse('')",
			"    raise AssertionError('expected ValueError')",
			"except ValueError:",
			"    pass",
		].join("\n");
		const pyNegCov = analyzeProbeNegativeCoverage(pyNeg, "python");
		assert.equal(pyNegCov.hasNegativeCoverage, true);
		assert.ok(pyNegCov.signals.includes("exception_or_rejection_path"));

		// Happy-path TS/Node probe -> false
		const tsHappy = "import assert from 'node:assert/strict';\nassert.equal(1 + 2, 3);\n";
		assert.equal(analyzeProbeNegativeCoverage(tsHappy, "node").hasNegativeCoverage, false);

		// TS/Node probe testing opt-out flag (`false`) + assert.throws -> true
		const tsNeg = [
			"import assert from 'node:assert/strict';",
			"const disabled = serialize(err, { includeStack: false });",
			"assert.equal(disabled.stack, undefined);",
			"assert.throws(() => serialize(null));",
		].join("\n");
		const tsNegCov = analyzeProbeNegativeCoverage(tsNeg, "node");
		assert.equal(tsNegCov.hasNegativeCoverage, true);
		assert.ok(tsNegCov.signals.includes("exception_or_rejection_path"));
		assert.ok(tsNegCov.signals.includes("opt_out_or_disabled_flag"));
	});

	it("gates happy-path-only exits in evaluateSettlementGate while allowing clean negative+adversarial exits", () => {
		// 1. Pure reasoning run (no dirty files) -> never blocks
		assert.equal(
			evaluateSettlementGate({
				dirtyCodeFiles: new Set(),
				verifiedSinceLastEdit: true,
				negativeProbeVerified: false,
				adversarialCheckCount: 0,
				settleGuardCount: 0,
			}).shouldBlock,
			false,
		);

		// 2. Modified code with only happy-path bash test -> blocks for missing negative probe + adversarial_check
		const happyOnlyGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/serializer.ts"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: false,
			adversarialCheckCount: 0,
			settleGuardCount: 0,
		});
		assert.equal(happyOnlyGate.shouldBlock, true);
		assert.deepEqual(happyOnlyGate.missingReasons, ["missing_negative_probe", "missing_adversarial_check"]);
		assert.match(happyOnlyGate.promptMessage, /NEGATIVE, REJECTION & CONFLICT/);
		assert.match(happyOnlyGate.promptMessage, /adversarial_check/);

		// 3. Modified code with negative probe + adversarial_check + verified latest edit -> settles cleanly!
		const fullGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/serializer.ts"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: true,
			adversarialCheckCount: 1,
			settleGuardCount: 0,
		});
		assert.equal(fullGate.shouldBlock, false);

		// 4. Never loops more than once when no post-adversarial edit occurred
		assert.equal(
			evaluateSettlementGate({
				dirtyCodeFiles: new Set(["src/serializer.ts"]),
				verifiedSinceLastEdit: false,
				negativeProbeVerified: false,
				adversarialCheckCount: 0,
				settleGuardCount: 1,
			}).shouldBlock,
			false,
		);

		// 5. Tier-2 post-audit regression gate: blocks ONCE at settleGuardCount=1 when code was edited after adversarial_check
		const postAuditGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/serializer.ts"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: true,
			adversarialCheckCount: 1,
			settleGuardCount: 1,
			repoTestRunSeen: true,
			repoTestsPassedSinceLastEdit: false,
			postAdversarialEditPendingRetest: true,
		});
		assert.equal(postAuditGate.shouldBlock, true);
		assert.ok(postAuditGate.missingReasons.includes("post_audit_edit_untested"));
		assert.match(postAuditGate.promptMessage, /Post-Audit Pass-to-Pass Regression Gate/);

		// Never blocks at settleGuardCount >= 2
		assert.equal(
			evaluateSettlementGate({
				dirtyCodeFiles: new Set(["src/serializer.ts"]),
				verifiedSinceLastEdit: true,
				negativeProbeVerified: true,
				adversarialCheckCount: 1,
				settleGuardCount: 2,
				postAdversarialEditPendingRetest: true,
			}).shouldBlock,
			false,
		);
	});

	it("caps bash timeouts and unscoped Jest worker pools while preserving explicit flags and non-Jest commands", () => {
		const cmd1: { command: string; timeout?: number } = {
			command: "cd /tmp/app && npx jest 2>&1 | tail -25",
		};
		const r1 = sanitizeBashToolInput(cmd1);
		assert.equal(r1.timeoutAdjusted, true);
		assert.equal(r1.jestWorkerCapped, true);
		assert.equal(cmd1.timeout, 90);
		assert.equal(cmd1.command, "cd /tmp/app && npx jest --maxWorkers=2 2>&1 | tail -25");

		// Clamps excessive 600s model timeout down to 180s and leaves --runInBand untouched
		const cmd2: { command: string; timeout?: number } = {
			command: "npx jest --runInBand tests/foo.test.ts",
			timeout: 600,
		};
		const r2 = sanitizeBashToolInput(cmd2);
		assert.equal(r2.timeoutAdjusted, true);
		assert.equal(r2.jestWorkerCapped, false);
		assert.equal(cmd2.timeout, 180);

		// Never rewrites filenames like `cat jest.config.ts`
		const cmd3: { command: string; timeout?: number } = {
			command: "cat jest.config.ts",
			timeout: 30,
		};
		const r3 = sanitizeBashToolInput(cmd3);
		assert.equal(r3.timeoutAdjusted, false);
		assert.equal(r3.jestWorkerCapped, false);
		assert.equal(cmd3.command, "cat jest.config.ts");

		assert.equal(isRepoTestSuiteCommand("pytest -q"), true);
		assert.equal(isRepoTestSuiteCommand("npm test"), true);
		assert.equal(isTsTypecheckCommand("npx tsc --noEmit"), true);
	});

	it("guarantees fair multi-file snapshot representation across 8 modified source files and aligns KV prefix across branches", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-snap-fair-"));
		try {
			execFileSync("git", ["init", "-q"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.name", "Tester"], { cwd: tmpDir });

			fs.mkdirSync(path.join(tmpDir, "src"), { recursive: true });
			fs.mkdirSync(path.join(tmpDir, "tests"), { recursive: true });

			for (let f = 1; f <= 8; f++) {
				const lines = Array.from({ length: 180 }, (_, idx) => `export const mod${f}_val${idx} = ${idx};`);
				fs.writeFileSync(path.join(tmpDir, "src", `module_${f}.ts`), lines.join("\n") + "\n", "utf8");
			}
			execFileSync("git", ["add", "."], { cwd: tmpDir });
			execFileSync("git", ["commit", "-q", "-m", "base"], { cwd: tmpDir });

			for (let f = 1; f <= 8; f++) {
				const p = path.join(tmpDir, "src", `module_${f}.ts`);
				const cur = fs.readFileSync(p, "utf8");
				fs.writeFileSync(p, `${cur}export const UPDATED_MARKER_${f} = true;\n`, "utf8");
			}
			fs.writeFileSync(
				path.join(tmpDir, "tests", "big.test.ts"),
				Array.from({ length: 250 }, (_, i) => `const t_${i} = ${i};`).join("\n"),
				"utf8",
			);

			const snap = collectWorkspaceCodeSnapshot(tmpDir, new Set(), 28000);
			assert.match(snap, /Workspace Modification Manifest \(8 source, 1 test file\(s\)\)/);
			for (let f = 1; f <= 8; f++) {
				assert.match(snap, new RegExp(`=== File: src/module_${f}\\.ts \\(modified,`), `module_${f}.ts must not be dropped`);
				assert.match(snap, new RegExp(`UPDATED_MARKER_${f}`));
			}

			// Verify KV-cache prefix alignment across Branch 1, Branch 2, and Arbitrator
			const prompts = buildCodeReviewPrompts("Spec text", `\n\n${snap}`, "Candidate summary");
			assert.ok(prompts.branch1User.startsWith(prompts.sharedArtifactPrefix));
			assert.ok(prompts.branch2User.startsWith(prompts.sharedArtifactPrefix));
			const arbUser = prompts.buildArbitratorUser("B1 OK", "B2 DEFECT");
			assert.ok(arbUser.startsWith(prompts.sharedArtifactPrefix));
			assert.match(prompts.branch2User, /Pass-to-Pass \(P2P\) Legacy Backward-Compatibility/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("detects differential randomized fuzzing and @ts-expect-error negative coverage", () => {
		const fuzzPy = [
			"import random",
			"for _ in range(200):",
			"    n = random.randint(1, 8)",
			"    assert fast_solve(n) == brute_solve(n)",
		].join("\n");
		const cov = analyzeProbeNegativeCoverage(fuzzPy, "python");
		assert.equal(cov.hasNegativeCoverage, true);
		assert.ok(cov.signals.includes("differential_or_randomized_fuzzing"));

		const tsTypeNeg = "const ok: number = fn(1);\n// @ts-expect-error invalid string arg\nfn('bad');\n";
		const tsCov = analyzeProbeNegativeCoverage(tsTypeNeg, "node");
		assert.equal(tsCov.hasNegativeCoverage, true);
		assert.ok(tsCov.signals.includes("exception_or_rejection_path"));
	});
});

describe("v0.5 probe-runner TypeScript/Python & slice-engine batch/outline upgrades", () => {
	it("resolves extensionless TS imports, directory index.ts, tsconfig paths aliases, enums, and checkTypes tsc diagnostics with zero residue", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-probe-ts-v05-"));
		try {
			fs.mkdirSync(path.join(tmpDir, "src", "nested"), { recursive: true });
			fs.writeFileSync(
				path.join(tmpDir, "tsconfig.json"),
				[
					"{",
					"  // JSONC comment in tsconfig",
					'  "compilerOptions": {',
					'    "target": "ES2022",',
					'    "module": "ESNext",',
					'    "moduleResolution": "bundler",',
					'    "strict": true,',
					'    "baseUrl": ".",',
					'    "paths": { "~/*": ["src/*"] }',
					"  },",
					'  "include": ["src"]',
					"}",
				].join("\n"),
				"utf8",
			);
			fs.writeFileSync(
				path.join(tmpDir, "src", "nested", "index.ts"),
				[
					"export enum Mode { Fast = 2, Safe = 5 }",
					"export class Box<T> {",
					"  constructor(public readonly value: T, public readonly mode: Mode) {}",
					"}",
				].join("\n"),
				"utf8",
			);
			fs.writeFileSync(
				path.join(tmpDir, "src", "service.ts"),
				[
					"import { Box, Mode } from './nested';",
					"export function wrapFast<T>(val: T): Box<T> {",
					"  return new Box(val, Mode.Fast);",
					"}",
				].join("\n"),
				"utf8",
			);

			const beforeFiles = fs.readdirSync(tmpDir).sort();

			// 1. Valid runtime + checkTypes=true + @ts-expect-error + ~/service alias
			const okRes = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				checkTypes: true,
				code: [
					"import { wrapFast } from '~/service';",
					"const b = wrapFast<number>(21);",
					"// @ts-expect-error number is not assignable to string",
					"const bad: string = b.value;",
					"void bad;",
					"console.log('OUT=' + (b.value * b.mode));",
				].join("\n"),
			});
			assert.equal(okRes.exitCode, 0, okRes.formatted);
			assert.match(okRes.stdout, /OUT=42/);
			assert.equal(okRes.typecheck?.passed, true);

			// 2. Runtime would pass if stripped, but checkTypes=true catches generic type error!
			const badTypeRes = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				checkTypes: true,
				code: [
					"import { wrapFast } from './src/service';",
					"const wrong: string = wrapFast(99).value;",
					"console.log('RUNTIME_RAN=' + wrong);",
				].join("\n"),
			});
			assert.equal(badTypeRes.exitCode, 1);
			assert.equal(badTypeRes.typecheck?.passed, false);
			assert.match(badTypeRes.formatted, /tsc --noEmit/);

			// Zero untracked files left behind in cwd
			assert.deepEqual(fs.readdirSync(tmpDir).sort(), beforeFiles);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("discovers Python src/ layout packages automatically and supports file outline + batch symbol slicing", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-src-py-v05-"));
		try {
			fs.mkdirSync(path.join(tmpDir, "src", "mypkg"), { recursive: true });
			fs.writeFileSync(path.join(tmpDir, "src", "mypkg", "__init__.py"), "", "utf8");
			fs.writeFileSync(
				path.join(tmpDir, "src", "mypkg", "engine.py"),
				[
					"class StreamParser:",
					"    def __init__(self, strict: bool = True):",
					"        self.strict = strict",
					"",
					"    def feed(self, chunk: str) -> list[str]:",
					"        return [x for x in chunk.split(',') if x]",
					"",
					"    def close(self) -> bool:",
					"        return self.strict",
				].join("\n"),
				"utf8",
			);

			const pyRes = await runEphemeralProbe({
				runtime: "python",
				cwd: tmpDir,
				code: "from mypkg.engine import StreamParser\nassert StreamParser().feed('a,,b') == ['a', 'b']\nprint('SRC_LAYOUT_OK')\n",
			});
			assert.equal(pyRes.exitCode, 0, pyRes.formatted);
			assert.match(pyRes.stdout, /SRC_LAYOUT_OK/);

			const outline = outlineFile(tmpDir, "src/mypkg/engine.py");
			assert.equal(outline.found, true);
			assert.ok(outline.entries.length >= 3);
			assert.match(outline.formatted, /class StreamParser:/);
			assert.match(outline.formatted, /def feed/);

			const batch = sliceSymbols({
				cwd: tmpDir,
				symbols: ["StreamParser.feed", "StreamParser.close"],
			});
			assert.equal(batch.results.length, 2);
			assert.equal(batch.results[0]?.found, true);
			assert.equal(batch.results[1]?.found, true);
			assert.match(batch.formatted, /def feed/);
			assert.match(batch.formatted, /def close/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});

describe("v0.6 strict-tsconfig probe isolation, temperature guard, HEAD test-tampering guard & cross-repo touchpoints", () => {
	it("avoids TS6059/TS2835/TS6133/TS1484 probe false alarms on strict rootDir+node16+noUnusedLocals repos while catching real type errors", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-probe-strict-v06-"));
		try {
			fs.mkdirSync(path.join(tmpDir, "src"), { recursive: true });
			fs.writeFileSync(
				path.join(tmpDir, "tsconfig.json"),
				JSON.stringify(
					{
						compilerOptions: {
							target: "ES2022",
							module: "node16",
							moduleResolution: "node16",
							rootDir: "./src",
							outDir: "./dist",
							declaration: true,
							strict: true,
							noUnusedLocals: true,
							noUnusedParameters: true,
							verbatimModuleSyntax: true,
						},
						include: ["src"],
					},
					null,
					2,
				),
				"utf8",
			);
			fs.writeFileSync(
				path.join(tmpDir, "src", "types.ts"),
				"export interface Payload<T> { readonly data: T; readonly version: number; }\n",
				"utf8",
			);
			fs.writeFileSync(
				path.join(tmpDir, "src", "codec.ts"),
				[
					"import type { Payload } from './types.js';",
					"export function encodePayload<T>(data: T): Payload<T> {",
					"  return { data, version: 1 };",
					"}",
				].join("\n"),
				"utf8",
			);

			const beforeFiles = fs.readdirSync(tmpDir).sort();

			// Ephemeral probe at workspace root uses extensionless import, mixed type/value import, and unused local
			const cleanProbe = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				checkTypes: true,
				code: [
					"import { encodePayload } from './src/codec';",
					"import { Payload } from './src/types';",
					"const unusedScratch = 42;",
					"const p: Payload<string> = encodePayload('hello');",
					"// @ts-expect-error number not assignable to Payload<string>",
					"const badP: Payload<string> = encodePayload(123);",
					"console.log('STRICT_OK=' + p.data + ':' + p.version);",
				].join("\n"),
			});
			assert.equal(cleanProbe.exitCode, 0, cleanProbe.formatted);
			assert.equal(cleanProbe.typecheck?.passed, true, cleanProbe.typecheck?.output);
			assert.match(cleanProbe.stdout, /STRICT_OK=hello:1/);

			// Real generic type mismatch MUST still fail checkTypes!
			const brokenProbe = await runEphemeralProbe({
				runtime: "node",
				cwd: tmpDir,
				checkTypes: true,
				code: [
					"import { encodePayload } from './src/codec';",
					"const wrong: number = encodePayload('oops').data;",
					"console.log(wrong);",
				].join("\n"),
			});
			assert.equal(brokenProbe.exitCode, 1);
			assert.equal(brokenProbe.typecheck?.passed, false);
			assert.match(brokenProbe.formatted, /TS2322/);

			assert.deepEqual(fs.readdirSync(tmpDir).sort(), beforeFiles);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("injects coding temperature 0.6 when unset while preserving explicit adversarial/user temperatures", () => {
		const basaltModel = {
			id: "qwen4-35b",
			name: "Qwen4-35B-A3B",
			api: "openai-completions",
			provider: "basalt",
			baseUrl: "http://127.0.0.1:18125/v1",
			reasoning: true,
			contextWindow: 196608,
			maxTokens: 16384,
		} as any;

		// Unset temperature on main agent turn -> sets temperature: 0.6 and raises max_tokens: 49152
		const guardedMain = applyProviderRequestGuards(
			{ max_tokens: 16384, reasoning_effort: "high" },
			basaltModel,
			"high",
		);
		assert.ok(guardedMain);
		assert.equal(guardedMain.temperature, 0.6);
		assert.equal(guardedMain.max_tokens, 49152);

		// xhigh thinkingLevel when pi-ai clamped payload.reasoning_effort to "high" -> upgrades BOTH to "xhigh" & 49152!
		const guardedXHigh = applyProviderRequestGuards(
			{ max_tokens: 16384, reasoning_effort: "high" },
			basaltModel,
			"xhigh",
		);
		assert.ok(guardedXHigh);
		assert.equal(guardedXHigh.reasoning_effort, "xhigh");
		assert.equal(guardedXHigh.max_tokens, 49152);
		assert.equal(guardedXHigh.temperature, 0.6);

		// Explicit temperature (e.g. 0.0 or 0.15 from adversarial_check) -> NEVER overwritten
		const guardedExplicit = applyProviderRequestGuards(
			{ max_tokens: 49152, temperature: 0.15, reasoning_effort: "high" },
			basaltModel,
			"high",
		);
		assert.equal(guardedExplicit, undefined);

		const guardedZero = applyProviderRequestGuards(
			{ max_tokens: 16384, temperature: 0.0, reasoning_effort: "high" },
			basaltModel,
			"high",
		);
		assert.ok(guardedZero);
		assert.equal(guardedZero.temperature, 0.0);
		assert.equal(guardedZero.max_tokens, 49152);
	});

	it("detects mutated pre-existing HEAD test assertions without false positives on appended or new tests", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-head-tests-v06-"));
		try {
			execFileSync("git", ["init", "-q"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.name", "Tester"], { cwd: tmpDir });

			fs.mkdirSync(path.join(tmpDir, "tests"), { recursive: true });
			const testPath = path.join(tmpDir, "tests", "test_core.py");
			fs.writeFileSync(
				testPath,
				[
					"from pkg import evaluate",
					"",
					"def test_legacy_tuple():",
					"    assert evaluate('x') == ('LOW', 'HIGH')",
				].join("\n") + "\n",
				"utf8",
			);
			execFileSync("git", ["add", "."], { cwd: tmpDir });
			execFileSync("git", ["commit", "-q", "-m", "head"], { cwd: tmpDir });

			// 1. Appending a new test + updating import + adding a new untracked test file -> 0 mutations!
			fs.writeFileSync(
				testPath,
				[
					"from pkg import evaluate, EvalError",
					"",
					"def test_legacy_tuple():",
					"    assert evaluate('x') == ('LOW', 'HIGH')",
					"",
					"def test_new_directive():",
					"    assert evaluate('x -- ok') == ('LOW', 'HIGH')",
				].join("\n") + "\n",
				"utf8",
			);
			fs.writeFileSync(path.join(tmpDir, "tests", "test_extra.py"), "def test_extra(): assert True\n", "utf8");
			assert.deepEqual(inspectModifiedHeadTests(tmpDir), []);

			// 2. Rewriting the existing HEAD assertion -> flagged immediately!
			fs.writeFileSync(
				testPath,
				[
					"from pkg import evaluate",
					"",
					"def test_legacy_tuple():",
					"    assert evaluate('x') == ('LOW', 'HIGH', None)",
				].join("\n") + "\n",
				"utf8",
			);
			const mutated = inspectModifiedHeadTests(tmpDir);
			assert.equal(mutated.length, 1);
			assert.equal(mutated[0]?.relPath, "tests/test_core.py");
			assert.match(mutated[0]?.removedLines[0] ?? "", /assert evaluate\('x'\) == \('LOW', 'HIGH'\)/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("distinguishes broad full-suite test runs from narrow file/subdir/filter test runs and gates accordingly", () => {
		// Broad test commands
		assert.equal(isBroadRepoTestCommand("pytest -q"), true);
		assert.equal(isBroadRepoTestCommand("python3 -m pytest tests/"), true);
		assert.equal(isBroadRepoTestCommand("stestr run"), true);
		assert.equal(isBroadRepoTestCommand("cd /tmp/app && npx jest --maxWorkers=2 2>&1 | tail -25"), true);
		assert.equal(isBroadRepoTestCommand("npm test"), true);
		assert.equal(isBroadRepoTestCommand("npx vitest run"), true);
		assert.equal(isBroadRepoTestCommand("go test ./..."), true);

		// Narrow single-file, subdir, or name-filtered test commands
		assert.equal(isBroadRepoTestCommand("pytest tests/unit/core/test_meta_ast.py"), false);
		assert.equal(isBroadRepoTestCommand("pytest tests/unit"), false);
		assert.equal(isBroadRepoTestCommand("pytest -k test_custom_directive"), false);
		assert.equal(isBroadRepoTestCommand("npx vitest run src/entity.unit.test.ts"), false);
		assert.equal(isBroadRepoTestCommand("npm test -- tests/match.test.ts"), false);

		// Settlement gate requires broad test run once in Tier 1 when only narrow tests were executed
		const narrowOnlyGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["bandit/core/node_visitor.py"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: true,
			adversarialCheckCount: 1,
			settleGuardCount: 0,
			repoTestRunSeen: true,
			repoTestsPassedSinceLastEdit: true,
			broadRepoTestsPassedSinceLastEdit: false,
			mutatedHeadTestFiles: ["tests/unit/core/test_node_visitor.py"],
		});
		assert.equal(narrowOnlyGate.shouldBlock, true);
		assert.deepEqual(narrowOnlyGate.missingReasons, ["missing_broad_repo_test"]);
		assert.match(narrowOnlyGate.promptMessage, /FULL existing test suite/);
		assert.match(narrowOnlyGate.promptMessage, /WARNING: Pre-existing tracked HEAD test file/);
	});

	it("discovers cross-repo async/parallel touchpoints and keeps Branch 1 unanchored while sharing 96% KV prefix", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-touchpoints-v06-"));
		try {
			execFileSync("git", ["init", "-q"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.name", "Tester"], { cwd: tmpDir });

			fs.mkdirSync(path.join(tmpDir, "pkg", "sync_io"), { recursive: true });
			fs.mkdirSync(path.join(tmpDir, "pkg", "async_io"), { recursive: true });

			const syncFile = path.join(tmpDir, "pkg", "sync_io", "reader.py");
			const asyncFile = path.join(tmpDir, "pkg", "async_io", "async_reader.py");
			fs.writeFileSync(
				syncFile,
				"class StreamReader:\n    def iter_lines(self, chunk_size: int = 64):\n        return []\n",
				"utf8",
			);
			fs.writeFileSync(
				asyncFile,
				"class AsyncStreamReader:\n    async def aiter_lines(self, chunk_size: int = 64):\n        return []\n",
				"utf8",
			);
			execFileSync("git", ["add", "."], { cwd: tmpDir });
			execFileSync("git", ["commit", "-q", "-m", "init"], { cwd: tmpDir });

			// Agent modifies ONLY sync iter_lines in pkg/sync_io/reader.py
			fs.writeFileSync(
				syncFile,
				"class StreamReader:\n    def iter_lines(self, chunk_size: int = 64, max_line_bytes: int | None = None):\n        return []\n",
				"utf8",
			);

			const snap = collectWorkspaceCodeSnapshot(tmpDir, new Set([syncFile]));
			assert.match(snap, /Cross-Repo Parallel Touchpoints/);
			assert.match(snap, /pkg\/async_io\/async_reader\.py/);
			assert.match(snap, /aiter_lines/);
			// Top touchpoint in different directory is promoted into attached sibling file bodies!
			assert.match(snap, /=== File: pkg\/async_io\/async_reader\.py \(sibling,/);

			// Unanchored Branch 1 + 100% shared KV prefix across all 3 branches
			const prompts = buildCodeReviewPrompts("Support max_line_bytes on sync and async readers.", `\n\n${snap}`, "SECRET_SELF_REPORT_TEXT");
			assert.ok(prompts.branch1User.startsWith(prompts.sharedArtifactPrefix));
			assert.ok(prompts.branch2User.startsWith(prompts.sharedArtifactPrefix));
			const arb = prompts.buildArbitratorUser("B1", "B2");
			assert.ok(arb.startsWith(prompts.sharedArtifactPrefix));
			assert.equal(prompts.branch1User.includes("SECRET_SELF_REPORT_TEXT"), false);
			assert.equal(prompts.branch2User.includes("SECRET_SELF_REPORT_TEXT"), true);
			assert.equal(arb.includes("SECRET_SELF_REPORT_TEXT"), true);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("fires anti-thrash circuit breaker checkpoints at single-file and total-edit thresholds", () => {
		assert.equal(evaluateEditThrash("src/index.ts", 8, 12, 0), null);
		const msg1 = evaluateEditThrash("src/index.ts", 9, 9, 0);
		assert.ok(msg1);
		assert.match(msg1, /\[Anti-Thrash Checkpoint\]/);
		assert.equal(evaluateEditThrash("src/index.ts", 10, 10, 1), null);
		const msg2 = evaluateEditThrash("src/index.ts", 18, 20, 1);
		assert.ok(msg2);
		assert.equal(evaluateEditThrash("src/index.ts", 30, 50, 2), null);
	});

	it("blocks 3-strike consecutive duplicate tool calls and read-only ping-pong loops while resetting after workspace mutations", () => {
		const cwd = "/tmp/workspace";
		// Canonical signature normalizes relative `./` paths, key order, and bash timeout fields
		assert.equal(
			canonicalizeToolCallSignature("read", { limit: 100, offset: 1, path: "./src/stream.ts" }, cwd),
			canonicalizeToolCallSignature("read", { path: "src/stream.ts", offset: 1, limit: 100 }, cwd),
		);
		assert.equal(
			canonicalizeToolCallSignature("bash", { command: "git status ", timeout: 90 }, cwd),
			canonicalizeToolCallSignature("bash", { command: "git status" }, cwd),
		);

		const state: DuplicateCallGuardState = {
			lastToolCallSig: "",
			consecutiveDuplicateCalls: 0,
			recentReadOnlyCallSigs: [],
		};

		// Strike 1: allowed silently
		const s1 = evaluateDuplicateToolCallGuard(state, "read", { path: "./src/stream.ts", offset: 1, limit: 80 }, cwd);
		assert.equal(s1.block, false);
		assert.equal(s1.warnOnSecondDuplicate, undefined);

		// Strike 2: allowed with early duplicate warning
		const s2 = evaluateDuplicateToolCallGuard(state, "read", { limit: 80, offset: 1, path: "src/stream.ts" }, cwd);
		assert.equal(s2.block, false);
		assert.match(s2.warnOnSecondDuplicate ?? "", /\[Duplicate Call Notice\]/);

		// Strike 3: blocked immediately before thousands of identical turns can spin!
		const s3 = evaluateDuplicateToolCallGuard(state, "read", { path: "src/stream.ts", offset: 1, limit: 80 }, cwd);
		assert.equal(s3.block, true);
		assert.match(s3.reason ?? "", /\[Duplicate Tool-Call Circuit Breaker\]/);

		// An intervening `edit` resets the read-only ping-pong window so re-reading after an edit is completely allowed
		const afterEdit = evaluateDuplicateToolCallGuard(
			state,
			"edit",
			{ path: "src/stream.ts", oldText: "a", newText: "b" },
			cwd,
		);
		assert.equal(afterEdit.block, false);
		assert.equal(state.recentReadOnlyCallSigs.length, 0);

		const postEditRead = evaluateDuplicateToolCallGuard(
			state,
			"read",
			{ path: "src/stream.ts", offset: 1, limit: 80 },
			cwd,
		);
		assert.equal(postEditRead.block, false);

		// Alternating A -> B -> A -> B -> A -> B -> A read-only ping-pong loop without any edits gets blocked on 4th A!
		for (let round = 0; round < 2; round++) {
			assert.equal(
				evaluateDuplicateToolCallGuard(state, "read", { path: "src/other.ts", offset: 1, limit: 50 }, cwd).block,
				false,
			);
			assert.equal(
				evaluateDuplicateToolCallGuard(state, "read", { path: "src/stream.ts", offset: 1, limit: 80 }, cwd).block,
				false,
			);
		}
		assert.equal(
			evaluateDuplicateToolCallGuard(state, "read", { path: "src/other.ts", offset: 1, limit: 50 }, cwd).block,
			false,
		);
		const fourthPingPong = evaluateDuplicateToolCallGuard(
			state,
			"read",
			{ path: "src/stream.ts", offset: 1, limit: 80 },
			cwd,
		);
		assert.equal(fourthPingPong.block, true);
		assert.match(fourthPingPong.reason ?? "", /read-only calls/);
	});

	it("emits consecutive failed-edit recovery hints and clears on clean edit", () => {
		const errMap = new Map<string, number>();
		assert.equal(evaluateConsecutiveEditFailure(errMap, "src/parser.ts", true), null);
		const secondFail = evaluateConsecutiveEditFailure(errMap, "src/parser.ts", true);
		assert.ok(secondFail);
		assert.match(secondFail, /\[Edit Match Recovery\]/);
		// Successful edit clears error streak
		assert.equal(evaluateConsecutiveEditFailure(errMap, "src/parser.ts", false), null);
		assert.equal(errMap.has("src/parser.ts"), false);
	});

	it("provides uniform 49k output budget across single-turn and multi-turn high/xhigh runs while clamping context-window headroom", () => {
		const basaltModel = {
			id: "qwen4-35b",
			name: "Qwen4-35B-A3B",
			api: "openai-completions",
			provider: "basalt",
			baseUrl: "http://127.0.0.1:18125/v1",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			reasoning: true,
			contextWindow: 196608,
			maxTokens: 16384,
		} as any;

		const turn0Payload = {
			max_tokens: 16384,
			reasoning_effort: "high",
			messages: [{ role: "user", content: "Prove this combinatorial identity." }],
		};
		assert.equal(countPayloadToolResults(turn0Payload), 0);
		const g0 = applyProviderRequestGuards(turn0Payload, basaltModel, "xhigh");
		assert.ok(g0);
		assert.equal(g0.max_tokens, 49152);
		assert.equal(g0.reasoning_effort, "xhigh");

		// Multi-turn tool loop keeps uniform 49,152 max_tokens (decoupled from phase/toolResultCount)
		const turn3Payload = {
			max_tokens: 16384,
			reasoning_effort: "high",
			messages: [
				{ role: "user", content: "Fix bug" },
				{ role: "assistant", content: "" },
				{ role: "tool", content: "file A" },
				{ role: "assistant", content: "" },
				{ role: "tool", content: "file B" },
			],
		};
		assert.equal(countPayloadToolResults(turn3Payload), 2);
		const g3 = applyProviderRequestGuards(turn3Payload, basaltModel, "xhigh");
		assert.ok(g3);
		assert.equal(g3.max_tokens, 49152);
		assert.equal(g3.reasoning_effort, "xhigh");

		// Context-window headroom clamp: at 148,196 prompt tokens on 196,608 window, 49,152 would overflow HTTP 400!
		// Clamps cleanly to 196,608 - 148,196 - 2,048 = 46,364 instead of crashing at 75% context.
		const highContextPayload = {
			max_tokens: 49152,
			reasoning_effort: "xhigh",
			messages: [{ role: "user", content: "Long session" }],
		};
		const gHeadroom = applyProviderRequestGuards(highContextPayload, basaltModel, "xhigh", {
			contextTokens: 148196,
		});
		assert.ok(gHeadroom);
		assert.equal(gHeadroom.max_tokens, 196608 - 148196 - 2048);

		// Respects 8,192 floor when prompt approaches >95% of context window
		const nearFull = applyProviderRequestGuards(highContextPayload, basaltModel, "xhigh", {
			contextTokens: 192000,
		});
		assert.ok(nearFull);
		assert.equal(nearFull.max_tokens, 8192);
		assert.ok(estimatePayloadPromptTokens(turn3Payload) > 0);
	});

	it("restores verbatim specification once after session compaction and enforces numbered clause checklist in Branch 1", () => {
		const state = {
			activeUserPrompt: "1. Support option alpha.\n2. Preserve legacy beta default when alpha is omitted.",
			pendingPostCompactionSpecRestore: true,
		};
		const anchor1 = consumePostCompactionSpecAnchor(state);
		assert.ok(anchor1);
		assert.match(anchor1, /\[Post-Compaction Specification Anchor\]/);
		assert.match(anchor1, /Preserve legacy beta default/);
		assert.equal(state.pendingPostCompactionSpecRestore, false);
		// Fires only once per compaction so subsequent turns enjoy 100% KV cache hits
		assert.equal(consumePostCompactionSpecAnchor(state), null);

		const prompts = buildCodeReviewPrompts(state.activeUserPrompt, "", "Candidate fix");
		assert.match(prompts.branch1User, /numbered specification-clause checklist \(`\[C1\]`, `\[C2\]`/);
	});
});

describe("v0.6.3 materialization guard, continuation-safe state reset, and real pi agent_before_settle integration", () => {
	it("emits Tier-1 and Tier-2 workspace materialization checkpoints only when dirtyCodeFiles is empty", () => {
		assert.equal(evaluatePreMaterializationProbe(0, 1, 0), null);
		assert.equal(evaluatePreMaterializationProbe(0, 2, 0), null);

		const tier1 = evaluatePreMaterializationProbe(0, 3, 0);
		assert.ok(tier1);
		assert.match(tier1, /\[Workspace Materialization Checkpoint\]/);
		assert.match(tier1, /3 ephemeral execution probes/);

		// Suppressed between Tier 1 and Tier 2
		assert.equal(evaluatePreMaterializationProbe(0, 4, 1), null);
		assert.equal(evaluatePreMaterializationProbe(0, 5, 1), null);

		const tier2 = evaluatePreMaterializationProbe(0, 6, 1);
		assert.ok(tier2);
		assert.match(tier2, /\[Urgent Materialization Warning\]/);

		// Max 2 warnings per run, and completely silent once any workspace file is written/edited
		assert.equal(evaluatePreMaterializationProbe(0, 8, 2), null);
		assert.equal(evaluatePreMaterializationProbe(1, 3, 0), null);
	});

	it("evaluates shouldRunPreSettleCheck cleanly even when finalRole is assistant (canContinue=false before draft append)", () => {
		assert.equal(
			shouldRunPreSettleCheck({
				outcome: "completed",
				continue: false,
				context: {
					llmMessages: [
						{ role: "system" },
						{ role: "user" },
						{ role: "assistant" },
					],
				},
			}),
			true,
		);
		assert.equal(
			shouldRunPreSettleCheck({
				outcome: "aborted",
				continue: false,
				context: { llmMessages: [{ role: "user" }, { role: "assistant" }] },
			}),
			false,
		);
		assert.equal(
			shouldRunPreSettleCheck({
				outcome: "completed",
				continue: true,
				context: { llmMessages: [{ role: "user" }, { role: "assistant" }] },
			}),
			false,
		);

		const st = createInitialPerRunVerificationState();
		st.activeUserPrompt = "Implement feature X";
		st.dirtyCodeFiles.add("src/x.ts");
		st.pendingPostCompactionSpecRestore = true;
		st.settleGuardCount = 1;
		// Top-level prompt reset clears per-run state cleanly
		resetPerRunVerificationState(st);
		assert.equal(st.dirtyCodeFiles.size, 0);
		assert.equal(st.settleGuardCount, 0);
		assert.equal(st.pendingPostCompactionSpecRestore, false);
	});

	it("fires Workspace Materialization Checkpoint and agent_before_settle end-to-end inside a real pi CLI run", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-ws-v063-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-ag-v063-"));

		const observedPayloads: Array<Record<string, unknown>> = [];
		let callIdx = 0;

		const buildSseToolCall = (callId: string, toolName: string, argsObj: Record<string, unknown>) => {
			const chunks = [
				{
					id: `chatcmpl-${callId}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [
						{
							index: 0,
							delta: {
								role: "assistant",
								tool_calls: [
									{
										index: 0,
										id: callId,
										type: "function",
										function: { name: toolName, arguments: JSON.stringify(argsObj) },
									},
								],
							},
							finish_reason: null,
						},
					],
				},
				{
					id: `chatcmpl-${callId}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
					usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 120, completion_tokens: 15, total_tokens: 135 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (chunk) => {
				body += chunk;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const firstMsgStr = JSON.stringify((parsed.messages as unknown[] | undefined)?.[0] ?? "");
				if (firstMsgStr.includes("execution-phase controller")) {
					res.writeHead(200, { "Content-Type": "text/event-stream" });
					res.end(buildSseText("phase_judge", "PHASE: PRECISION_CODE"));
					return;
				}
				observedPayloads.push(parsed);
				const step = callIdx++;
				res.writeHead(200, { "Content-Type": "text/event-stream" });
				if (step === 0) {
					res.end(buildSseToolCall("tc_p1", "verify_probe", { runtime: "python", code: "print('p1')" }));
				} else if (step === 1) {
					res.end(buildSseToolCall("tc_p2", "verify_probe", { runtime: "python", code: "print('p2')" }));
				} else if (step === 2) {
					res.end(buildSseToolCall("tc_p3", "verify_probe", { runtime: "python", code: "print('p3')" }));
				} else if (step === 3) {
					res.end(
						buildSseToolCall("tc_w1", "write", {
							path: "mod.py",
							content: "def add(a, b):\n    return a + b\n",
						}),
					);
				} else if (step === 4) {
					// Attempt to settle prematurely right after writing mod.py with zero post-edit verification!
					res.end(buildSseText("premature_stop", "Implemented mod.py."));
				} else {
					// Continuation turn triggered by agent_before_settle!
					res.end(buildSseText("settled_stop", "Acknowledged verification gate and finalized."));
				}
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			const port = addr.port;

			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify(
					{
						providers: {
							basalt: {
								baseUrl: `http://127.0.0.1:${port}/v1`,
								api: "openai-completions",
								apiKey: "local",
								models: [
									{
										id: "qwen4-35b",
										name: "Qwen4-35B-A3B-Test",
										reasoning: true,
										input: ["text"],
										contextWindow: 196608,
										maxTokens: 16384,
									},
								],
							},
						},
					},
					null,
					2,
				),
				"utf8",
			);
			fs.writeFileSync(
				path.join(agDir, "settings.json"),
				JSON.stringify({ packages: [pkgRoot] }, null, 2),
				"utf8",
			);

			const exitCode = await new Promise<number | null>((resolve, reject) => {
				const child = spawn(
					piBin,
					[
						"--agent-dir",
						agDir,
						"--no-session",
						"--provider",
						"basalt",
						"--model",
						"qwen4-35b",
						"--thinking",
						"high",
						"--mode",
						"json",
						"-p",
						"Create mod.py with add(a, b).",
					],
					{ cwd: wsDir, stdio: ["ignore", "pipe", "pipe"] },
				);
				child.on("error", reject);
				child.on("close", (code) => resolve(code));
			});

			assert.equal(exitCode, 0);
			// Step 0,1,2 (3 probes) -> Step 3 (write) -> Step 4 (premature stop) -> agent_before_settle continues -> Step 5 (final stop; settleGuardCount=1 prevents loop!)
			assert.equal(
				observedPayloads.length,
				6,
				`Expected 6 LLM turns (including 1 agent_before_settle continuation), got ${observedPayloads.length}`,
			);

			// Payload #3 (right after 3rd pre-materialization verify_probe) MUST contain [Workspace Materialization Checkpoint]!
			const step3Serialized = JSON.stringify(observedPayloads[3]);
			assert.match(step3Serialized, /\[Workspace Materialization Checkpoint\]/);

			// Payload #5 (the continuation turn triggered by agent_before_settle!) MUST contain [Negative-Path & Specification Gate]!
			const step5Serialized = JSON.stringify(observedPayloads[5]);
			assert.match(step5Serialized, /\[Negative-Path & Specification Gate\]/);
			assert.match(step5Serialized, /unverified_latest_edit/);
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});
});

describe("v0.7.0 browser visual probe, multimodal token guard, UI settlement gate & daemon detachment", () => {
	it("caps base64 image_url payloads in estimatePayloadPromptTokens so screenshots do not starve max_tokens", () => {
		const fakeBase64 = "A".repeat(1_600_000); // ~1.2 MB image
		const payload = {
			messages: [
				{
					role: "user",
					content: [
						{ type: "text", text: "Inspect this rendered screenshot:" },
						{ type: "image_url", image_url: { url: `data:image/jpeg;base64,${fakeBase64}` } },
					],
				},
			],
		};
		const est = estimatePayloadPromptTokens(payload);
		assert.ok(est < 5000, `Expected bounded vision token estimate (<5000), got ${est}`);
	});

	it("detaches background dev-server stdio pipes in sanitizeBashToolInput without touching already-redirected commands", () => {
		const cmd1 = { command: "npx vite preview --port 4173 & sleep 2 && curl http://127.0.0.1:4173" };
		const r1 = sanitizeBashToolInput(cmd1);
		assert.equal(r1.backgroundDaemonDetached, true);
		assert.match(cmd1.command, /npx vite preview --port 4173 >\/dev\/null 2>&1 <\/dev\/null &\s+sleep 2/);

		const cmd2 = { command: "npx vite preview --port 4173 > /tmp/vite.log 2>&1 & sleep 1" };
		const r2 = sanitizeBashToolInput(cmd2);
		assert.equal(r2.backgroundDaemonDetached, false);
		assert.equal(cmd2.command, "npx vite preview --port 4173 > /tmp/vite.log 2>&1 & sleep 1");
	});

	it("allows passing browser probes to satisfy UI/graphics-only dirty files while strictly preserving negative unit probe enforcement on backend/MVC/exporter modules", () => {
		assert.equal(isFrontendOrGraphicsFilePath("src/ui/toolbar.ts"), true);
		assert.equal(isFrontendOrGraphicsFilePath("src/world/shaders.glsl"), true);
		assert.equal(isFrontendOrGraphicsFilePath("src/style.css"), true);
		assert.equal(isFrontendOrGraphicsFilePath("src/export/png.ts"), false);
		assert.equal(isFrontendOrGraphicsFilePath("src/worker/erosion.ts"), false);
		// Backend MVC / Python / Rust / Go / Solidity paths must NEVER be misclassified as frontend
		assert.equal(isFrontendOrGraphicsFilePath("django/views/generic/base.py"), false);
		assert.equal(isFrontendOrGraphicsFilePath("myapp/ui/cli.py"), false);
		assert.equal(isFrontendOrGraphicsFilePath("src/views/orders.ts"), false);
		assert.equal(isFrontendOrGraphicsFilePath("src/controls/rbac.ts"), false);
		assert.equal(isFrontendOrGraphicsFilePath("contracts/ui/Vault.sol"), false);

		// A browser capture probe without exception/nullish/opt-out assertions must NOT mark negativeProbeVerified=true for backend modules
		const browserCaptureCov = analyzeProbeNegativeCoverage("await capture('hero'); await capture('zoom');", "browser");
		assert.equal(browserCaptureCov.hasNegativeCoverage, false);

		const uiOnlyGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/ui/toolbar.ts", "src/style.css", "src/shaders/sky.glsl"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: false,
			browserProbeVerified: true,
			adversarialCheckCount: 1,
			settleGuardCount: 0,
		});
		assert.equal(uiOnlyGate.shouldBlock, false);

		const mixedGate = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/ui/toolbar.ts", "src/export/png.ts"]),
			verifiedSinceLastEdit: true,
			negativeProbeVerified: false,
			browserProbeVerified: true,
			adversarialCheckCount: 1,
			settleGuardCount: 0,
		});
		assert.equal(mixedGate.shouldBlock, true);
		assert.ok(mixedGate.missingReasons.includes("missing_negative_probe"));
	});

	it("checks objective render failures in buildCodeReviewPrompts without injecting opinionated aesthetic styling bias", () => {
		const built = buildCodeReviewPrompts("Build interactive 3D canvas app", "\n\nFiles:\nsrc/app.ts", "Implemented WebGL loop", {
			telemetrySummary: "fps=14 (headless test adapter: ANGLE AMD Radeon Graphics), pageErrors=0, shaderErrors=0, nonBlack=99.2%",
			imageCount: 2,
		});
		assert.ok(built.branch1User.startsWith(built.sharedArtifactPrefix));
		assert.ok(built.branch2User.startsWith(built.sharedArtifactPrefix));
		assert.match(built.sharedArtifactPrefix, /Browser & Visual Runtime Telemetry:\nfps=14/);
		assert.match(built.branch1User, /Visual & Interactive Specification Compliance/);
		assert.match(built.branch1User, /Do NOT second-guess or override the author's subjective art direction/);
		assert.doesNotMatch(built.branch1User, /Visual Craft, Aesthetic Richness/);
		const arbText = built.buildArbitratorUser("B1", "B2");
		assert.doesNotMatch(arbText, /blobby\/monotone lost contrast/);

		// Pure backend/SWE mode (0 images, no telemetry) omits visual clauses completely
		const pureSwe = buildCodeReviewPrompts("Fix parser off-by-one", "\n\nFiles:\nsrc/parser.ts", "Fixed index");
		assert.doesNotMatch(pureSwe.branch1User, /Visual & Interactive Specification Compliance/);
		assert.match(pureSwe.branch1User, /Do NOT invent style nits, subjective aesthetic preferences, or extra requirements/);
	});

	it("executes verify_probe(runtime='browser') end-to-end at 1920x1080 with hardware WebGL2, reports WebGL Adapter, captures JPEG screenshots, and leaves zero file residue", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-browser-probe-"));
		try {
			fs.writeFileSync(
				path.join(tmpDir, "index.html"),
				[
					"<!doctype html><html><body style='margin:0;background:#102030;color:#fff'>",
					"<canvas id='cv' width='800' height='500' style='width:100vw;height:85vh;display:block'></canvas>",
					"<button id='btn'>Mode: Orbit</button>",
					"<script>",
					"const c = document.getElementById('cv');",
					"const ctx = c.getContext('2d');",
					"let hue = 195;",
					"function draw() {",
					"  const g = ctx.createLinearGradient(0, 0, 800, 500);",
					"  g.addColorStop(0, `hsl(${hue}, 70%, 55%)`);",
					"  g.addColorStop(1, '#1a3a2a');",
					"  ctx.fillStyle = g; ctx.fillRect(0, 0, 800, 500);",
					"  requestAnimationFrame(draw);",
					"}",
					"requestAnimationFrame(draw);",
					"document.getElementById('btn').onclick = () => { hue = 35; document.getElementById('btn').textContent = 'Mode: Sculpt'; };",
					"</script></body></html>",
				].join("\n"),
				"utf8",
			);
			const beforeFiles = fs.readdirSync(tmpDir).sort();

			const res = await runEphemeralProbe({
				runtime: "browser",
				cwd: tmpDir,
				code: [
					"await capture('before_click');",
					"await page.click('#btn');",
					"const txt = await page.textContent('#btn');",
					"assert.equal(txt, 'Mode: Sculpt');",
					"await capture('after_click');",
					"console.log('BROWSER_OK');",
				].join("\n"),
			});

			assert.equal(res.exitCode, 0, res.formatted);
			assert.ok((res.browser?.captures.length ?? 0) === 2, "Expected 2 lossless PNG captures");
			assert.equal(res.browser?.captures[0]?.mimeType, "image/png");
			assert.equal(res.browser?.captures[0]?.width, 1920);
			assert.equal(res.browser?.captures[0]?.height, 1080);
			assert.ok((res.browser?.gpuRenderer?.length ?? 0) > 0, "Expected non-empty WebGL Adapter string");
			assert.match(res.formatted, /WebGL Adapter:/);
			assert.doesNotMatch(res.formatted, /Browser Performance Warning/);
			assert.ok((res.browser?.fps ?? 0) >= 10, `Expected live rAF FPS >= 10, got ${res.browser?.fps}`);
			assert.match(res.stdout, /BROWSER_OK/);
			assert.deepEqual(fs.readdirSync(tmpDir).sort(), beforeFiles, "Expected zero leftover files in workspace");
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});

describe("v0.8.0 model-driven dynamic execution phase controller & KV-aligned visual watermark pruning", () => {
	const basaltModel = {
		id: "qwen4-35b",
		name: "Qwen4-35B-A3B",
		api: "openai-completions",
		provider: "basalt",
		baseUrl: "http://127.0.0.1:18125/v1",
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		reasoning: true,
		contextWindow: 196608,
		maxTokens: 16384,
	} as any;

	it("parses execution phases accurately and maps phase profiles to temperature, uniform 49k token budget, and anti-thrash rules", () => {
		assert.equal(parseExecutionPhase("PHASE: CREATIVE_DESIGN"), "CREATIVE_DESIGN");
		assert.equal(
			parseExecutionPhase("Considering PRECISION_CODE vs CREATIVE_DESIGN...\nPHASE: ARCHITECT"),
			"ARCHITECT",
		);
		assert.equal(
			parseExecutionPhase("Considering CREATIVE_DESIGN vs PRECISION_CODE...", { requireTag: true }),
			null,
		);
		assert.equal(parseExecutionPhase("DEBUG_AUDIT"), "DEBUG_AUDIT");
		assert.equal(parseExecutionPhase("PHASE: QUICK_OPS"), null);

		const iterPayload = {
			max_tokens: 16384,
			reasoning_effort: "xhigh",
			messages: [
				{ role: "user", content: "Build 3D scene" },
				{ role: "tool", content: "ok1" },
				{ role: "tool", content: "ok2" },
				{ role: "tool", content: "ok3" },
			],
		};

		// All phases keep uniform 49,152 max_tokens (headroom-clamped) while varying temperature cleanly
		const creativeOut = applyProviderRequestGuards(iterPayload, basaltModel, "xhigh", {
			phase: "CREATIVE_DESIGN",
		});
		assert.equal(creativeOut?.temperature, 1.0);
		assert.equal(creativeOut?.max_tokens, 49152);

		const precisionOut = applyProviderRequestGuards(iterPayload, basaltModel, "xhigh", {
			phase: "PRECISION_CODE",
		});
		assert.equal(precisionOut?.temperature, 0.6);
		assert.equal(precisionOut?.max_tokens, 49152);

		const debugOut = applyProviderRequestGuards(iterPayload, basaltModel, "xhigh", {
			phase: "DEBUG_AUDIT",
		});
		assert.equal(debugOut?.temperature, 0.5);
		assert.equal(debugOut?.max_tokens, 49152);

		// Anti-thrash is paused during clean CREATIVE_DESIGN polish, but re-engages immediately on errorOverrideActive or PRECISION_CODE
		assert.equal(
			evaluateEditThrash("src/shaders/sky.glsl", 12, 20, 0, {
				phase: "CREATIVE_DESIGN",
				errorOverrideActive: false,
			}),
			null,
		);
		assert.match(
			evaluateEditThrash("src/shaders/sky.glsl", 12, 20, 0, {
				phase: "CREATIVE_DESIGN",
				errorOverrideActive: true,
			}) ?? "",
			/\[Anti-Thrash Checkpoint\]/,
		);
		assert.match(
			evaluateEditThrash("src/export/png.ts", 12, 20, 0, {
				phase: "PRECISION_CODE",
				errorOverrideActive: false,
			}) ?? "",
			/\[Anti-Thrash Checkpoint\]/,
		);
		assert.equal(PHASE_PROFILES.ARCHITECT.temperature, 0.85);
		assert.equal(UNIFIED_BOOST_GUIDELINES.length, 3);
	});

	it("prunes historical tool screenshots in KV-cache-aligned blocks while preserving genuine user images", () => {
		const fakePng = `data:image/png;base64,${"B".repeat(20_000)}`;
		const state = { imagePruneWatermark: 0 };
		const messages: Array<Record<string, unknown>> = [
			{
				role: "user",
				content: [
					{ type: "text", text: "Match this user-uploaded reference art:" },
					{ type: "image_url", image_url: { url: fakePng } },
				],
			},
		];

		// Append 6 tool screenshots (<= maxActive=6): zero mutation, watermark stays 0
		for (let i = 1; i <= 6; i++) {
			messages.push({ role: "tool", tool_call_id: `tc_${i}`, content: `probe ${i}` });
			messages.push({
				role: "user",
				content: [
					{ type: "text", text: "Attached image(s) from tool result:" },
					{ type: "image_url", image_url: { url: fakePng } },
				],
			});
		}
		const payload1: Record<string, unknown> = { messages: [...messages] };
		assert.equal(pruneHistoricalToolImages(payload1, state, { maxActive: 6, keepRecent: 2 }), false);
		assert.equal(state.imagePruneWatermark, 0);

		// Append 7th tool screenshot (> maxActive=6): advances watermark once so only latest 2 tool screenshots remain,
		// while message[0] (genuine user-uploaded reference image!) remains 100% intact!
		messages.push({ role: "tool", tool_call_id: "tc_7", content: "probe 7" });
		messages.push({
			role: "user",
			content: [
				{ type: "text", text: "Attached image(s) from tool result:" },
				{ type: "image_url", image_url: { url: fakePng } },
			],
		});
		const payload2: Record<string, unknown> = { messages: [...messages] };
		assert.equal(pruneHistoricalToolImages(payload2, state, { maxActive: 6, keepRecent: 2 }), true);
		const savedWatermark = state.imagePruneWatermark;
		assert.ok(savedWatermark > 0);

		const prunedMsgs = payload2.messages as Array<Record<string, unknown>>;
		// User-uploaded image at index 0 is untouched
		assert.match(JSON.stringify(prunedMsgs[0]), /data:image\/png;base64/);
		// Count remaining tool image_url blocks across entire payload: 1 user + 2 kept tool = 3 total
		const remainingImgs = JSON.stringify(prunedMsgs).match(/data:image\/png;base64/g) ?? [];
		assert.equal(remainingImgs.length, 3);

		// Appending 1 more tool screenshot (now 3 active after watermark <= maxActive=6) keeps the exact same watermark (prefix KV cache stays stable!)
		messages.push({ role: "tool", tool_call_id: "tc_8", content: "probe 8" });
		messages.push({
			role: "user",
			content: [
				{ type: "text", text: "Attached image(s) from tool result:" },
				{ type: "image_url", image_url: { url: fakePng } },
			],
		});
		const payload3: Record<string, unknown> = { messages: [...messages] };
		assert.equal(pruneHistoricalToolImages(payload3, state, { maxActive: 6, keepRecent: 2 }), true);
		assert.equal(state.imagePruneWatermark, savedWatermark, "Watermark should remain stable until > maxActive again");
	});

	it("dynamically shifts temperature in a live pi process across CREATIVE_DESIGN -> 0ms DEBUG_AUDIT error override -> recovery -> PRECISION_CODE module shift", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-phase-ws-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-phase-ag-"));
		const phaseLogPath = path.join(agDir, "phase.jsonl");

		const mainTurnPayloads: Array<Record<string, unknown>> = [];
		const judgePrompts: string[] = [];
		let mainStep = 0;

		const buildSseToolCall = (id: string, name: string, argsObj: Record<string, unknown>) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [
						{
							index: 0,
							delta: {
								role: "assistant",
								content: null,
								tool_calls: [
									{
										index: 0,
										id,
										type: "function",
										function: { name, arguments: JSON.stringify(argsObj) },
									},
								],
							},
							finish_reason: null,
						},
					],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
					usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 80, completion_tokens: 10, total_tokens: 90 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (c) => {
				body += c;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const msgsJson = JSON.stringify(parsed.messages ?? []);
				res.writeHead(200, { "Content-Type": "text/event-stream" });

				// Out-of-band model phase judge calls
				if (msgsJson.includes("execution-phase controller")) {
					judgePrompts.push(msgsJson);
					const chosenPhase = msgsJson.includes("src/export/glb.ts")
						? "PHASE: PRECISION_CODE"
						: "PHASE: CREATIVE_DESIGN";
					res.end(buildSseText(`judge_${judgePrompts.length}`, chosenPhase));
					return;
				}

				mainTurnPayloads.push(parsed);
				const step = mainStep++;
				if (step === 0) {
					// Turn 0 (CREATIVE_DESIGN -> temp=1.0): write shader
					res.end(
						buildSseToolCall("tc_1", "write", {
							path: "src/shaders/sky.glsl",
							content: "void main() { gl_FragColor = vec4(1.0); }\n",
						}),
					);
				} else if (step === 1) {
					// Turn 1 (still CREATIVE_DESIGN -> temp=1.0): run failing bash command -> triggers 0ms DEBUG_AUDIT!
					res.end(buildSseToolCall("tc_2", "bash", { command: "exit 1" }));
				} else if (step === 2) {
					// Turn 2 (0ms error override active -> DEBUG_AUDIT -> temp=0.5): run passing verify_probe -> recovers CREATIVE_DESIGN!
					res.end(
						buildSseToolCall("tc_3", "verify_probe", {
							runtime: "node",
							code: "import assert from 'node:assert/strict'; assert.throws(() => { throw new Error('neg'); }); console.log('ok');",
						}),
					);
				} else if (step === 3) {
					// Turn 3 (recovered CREATIVE_DESIGN -> temp=1.0): switch domain bucket to binary exporter `src/export/glb.ts` -> triggers module-shift judge!
					res.end(
						buildSseToolCall("tc_4", "write", {
							path: "src/export/glb.ts",
							content: "export const MAGIC = 0x46546c67;\n",
						}),
					);
				} else {
					// Turn 4 (module-shift judge selected PRECISION_CODE -> temp=0.6): finish (with verifyGuard off so we settle cleanly)
					res.end(buildSseText("done", "Completed shader and GLB exporter."));
				}
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify({
					providers: {
						basalt: {
							baseUrl: `http://127.0.0.1:${addr.port}/v1`,
							api: "openai-completions",
							apiKey: "local",
							models: [
								{
									id: "qwen4-35b",
									name: "Qwen4-35B-A3B-Test",
									reasoning: true,
									input: ["text", "image"],
									contextWindow: 196608,
									maxTokens: 16384,
								},
							],
						},
					},
				}),
				"utf8",
			);
			fs.writeFileSync(path.join(agDir, "settings.json"), JSON.stringify({ packages: [pkgRoot] }), "utf8");

			const exitCode = await new Promise<number | null>((resolve, reject) => {
				const child = spawn(
					piBin,
					[
						"--agent-dir",
						agDir,
						"--no-session",
						"--provider",
						"basalt",
						"--model",
						"qwen4-35b",
						"--thinking",
						"xhigh",
						"--mode",
						"json",
						"-p",
						"Build a visually striking 3D WebGL wilderness terrain studio with atmospheric sky shaders and GLB export.",
					],
					{
						cwd: wsDir,
						stdio: ["ignore", "pipe", "pipe"],
						env: {
							...process.env,
							QWEN_BOOST_NO_VERIFY_GUARD: "1",
							QWEN_BOOST_PHASE_LOG: phaseLogPath,
						},
					},
				);
				child.on("error", reject);
				child.on("close", (code) => resolve(code));
			});
			assert.equal(exitCode, 0);
			assert.equal(judgePrompts.length, 2, `Expected 2 phase judge calls (Turn 0 + activity shift), got ${judgePrompts.length}`);
			assert.equal(mainTurnPayloads.length, 5, `Expected 5 main agent turns, got ${mainTurnPayloads.length}`);

			// Turn 0 & Turn 1: CREATIVE_DESIGN -> temperature=1.0
			assert.equal(mainTurnPayloads[0]?.temperature, 1.0);
			assert.equal(mainTurnPayloads[1]?.temperature, 1.0);

			// Turn 2: right after failing `bash` (`exit 1`) -> 0ms DEBUG_AUDIT override -> temperature=0.5!
			assert.equal(mainTurnPayloads[2]?.temperature, 0.5);

			// Turn 3: right after passing `verify_probe` -> automatic recovery to CREATIVE_DESIGN -> temperature=1.0 & uniform 49,152 output budget!
			assert.equal(mainTurnPayloads[3]?.temperature, 1.0);
			assert.equal(mainTurnPayloads[3]?.max_completion_tokens ?? mainTurnPayloads[3]?.max_tokens, 49152);

			// Turn 4: right after writing `src/export/glb.ts` -> activity-shift judge saw digest + code preview and chose PRECISION_CODE -> temperature=0.6 & uniform 49,152 output budget!
			assert.equal(mainTurnPayloads[4]?.temperature, 0.6);
			assert.equal(mainTurnPayloads[4]?.max_completion_tokens ?? mainTurnPayloads[4]?.max_tokens, 49152);

			const loggedLines = fs
				.readFileSync(phaseLogPath, "utf8")
				.trim()
				.split("\n")
				.map((l) => JSON.parse(l) as { trigger: string; phase: string; temperature: number });
			assert.deepEqual(
				loggedLines.map((l) => `${l.trigger}:${l.phase}@${l.temperature}`),
				[
					"turn0_judge:CREATIVE_DESIGN@1",
					"bash_error:DEBUG_AUDIT@0.5",
					"verify_probe_clean:CREATIVE_DESIGN@1",
					"activity_shift_judge:PRECISION_CODE@0.6",
				],
			);
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});
});

describe("v0.8.1 interactive settlement UX, pre-existing WIP git baseline exclusion, and adversarial_check spam breaker", () => {
	it("skips mandatory adversarial_check and synthetic negative probes in interactive TUI sessions while catching pending TS errors", () => {
		// Interactive TUI session (ctx.hasUI = true) with clean build does NOT demand adversarial_check or negative probe
		const interactiveClean = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/App.tsx", "src/header.tsx"]),
			verifiedSinceLastEdit: false,
			negativeProbeVerified: false,
			adversarialCheckCount: 0,
			settleGuardCount: 0,
			interactiveSession: true,
		});
		assert.equal(interactiveClean.shouldBlock, false);

		// Interactive TUI session still catches pending TS typecheck once without demanding adversarial_check
		const interactivePendingTs = evaluateSettlementGate({
			dirtyCodeFiles: new Set(["src/App.tsx"]),
			verifiedSinceLastEdit: false,
			negativeProbeVerified: false,
			adversarialCheckCount: 0,
			settleGuardCount: 0,
			tsTypecheckPending: true,
			interactiveSession: true,
		});
		assert.equal(interactivePendingTs.shouldBlock, true);
		assert.deepEqual(interactivePendingTs.missingReasons, ["missing_ts_typecheck"]);
		assert.doesNotMatch(interactivePendingTs.promptMessage, /adversarial_check/);
	});

	it("excludes pre-existing uncommitted user WIP files from collectWorkspaceCodeSnapshot and inspectModifiedHeadTests", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-wip-base-"));
		try {
			execFileSync("git", ["init", "-q"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.email", "t@e.com"], { cwd: tmpDir });
			execFileSync("git", ["config", "user.name", "T"], { cwd: tmpDir });

			fs.writeFileSync(path.join(tmpDir, "legacy_wip.ts"), "export const OLD = 1;\n", "utf8");
			fs.writeFileSync(path.join(tmpDir, "current_task.ts"), "export const CUR = 1;\n", "utf8");
			execFileSync("git", ["add", "."], { cwd: tmpDir });
			execFileSync("git", ["commit", "-q", "-m", "init"], { cwd: tmpDir });

			// User already had uncommitted WIP changes in `legacy_wip.ts` and `untracked_wip.ts` BEFORE starting the prompt!
			fs.writeFileSync(path.join(tmpDir, "legacy_wip.ts"), "export const OLD = 2; // user WIP\n", "utf8");
			fs.writeFileSync(path.join(tmpDir, "untracked_wip.ts"), "export const SECRET_WIP = 99;\n", "utf8");

			const preExisting = captureGitDirtyAbsPaths(tmpDir);
			assert.equal(preExisting.size, 2);

			// During this prompt, the agent only edits `current_task.ts`
			fs.writeFileSync(path.join(tmpDir, "current_task.ts"), "export const CUR = 42;\n", "utf8");
			const snap = collectWorkspaceCodeSnapshot(tmpDir, new Set(["current_task.ts"]), 36000, preExisting);

			assert.match(snap, /current_task\.ts/);
			assert.doesNotMatch(snap, /SECRET_WIP/, "Must not scoop up pre-existing untracked user WIP files");
			assert.doesNotMatch(snap, /=== File: legacy_wip\.ts \(modified/, "Must not treat pre-existing dirty user WIP as agent-modified");
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("blocks adversarial_check(mode='code_review') when zero files were modified and enforces the 1-call-per-prompt cap", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-ops-ws-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-ops-ag-"));

		const mainRequests: Array<Record<string, unknown>> = [];
		let step = 0;

		const buildSseToolCall = (id: string, name: string, argsObj: Record<string, unknown>) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [
						{
							index: 0,
							delta: {
								role: "assistant",
								content: null,
								tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(argsObj) } }],
							},
							finish_reason: null,
						},
					],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
					usage: { prompt_tokens: 60, completion_tokens: 15, total_tokens: 75 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 60, completion_tokens: 10, total_tokens: 70 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (c) => {
				body += c;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const msgsJson = JSON.stringify(parsed.messages ?? []);
				res.writeHead(200, { "Content-Type": "text/event-stream" });
				if (msgsJson.includes("execution-phase controller")) {
					res.end(buildSseText("judge_ops", "PHASE: PRECISION_CODE"));
					return;
				}
				mainRequests.push(parsed);
				const cur = step++;
				if (cur === 0) {
					// Simulate model mistakenly calling adversarial_check(mode='code_review') with 0 dirty files
					res.end(
						buildSseToolCall("tc_adv", "adversarial_check", {
							mode: "code_review",
							problem: "open the web page we were building",
							candidateSolution: "xdg-open http://localhost:5173",
						}),
					);
				} else {
					res.end(buildSseText("done", "Opened http://localhost:5173 directly."));
				}
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify({
					providers: {
						basalt: {
							baseUrl: `http://127.0.0.1:${addr.port}/v1`,
							api: "openai-completions",
							apiKey: "local",
							models: [
								{
									id: "qwen4-35b",
									name: "Qwen4-35B-A3B-Test",
									reasoning: true,
									input: ["text"],
									contextWindow: 196608,
									maxTokens: 16384,
								},
							],
						},
					},
				}),
				"utf8",
			);
			fs.writeFileSync(path.join(agDir, "settings.json"), JSON.stringify({ packages: [pkgRoot] }), "utf8");

			const exitCode = await new Promise<number | null>((resolve, reject) => {
				const child = spawn(
					piBin,
					[
						"--agent-dir",
						agDir,
						"--no-session",
						"--provider",
						"basalt",
						"--model",
						"qwen4-35b",
						"--thinking",
						"high",
						"--mode",
						"json",
						"-p",
						"open the web page we were building",
					],
					{ cwd: wsDir, stdio: ["ignore", "pipe", "pipe"] },
				);
				child.on("error", reject);
				child.on("close", (code) => resolve(code));
			});

			assert.equal(exitCode, 0);
			assert.equal(mainRequests.length, 2, `Expected strictly 2 main requests (0 adversarial sub-calls), got ${mainRequests.length}`);
			assert.match(
				JSON.stringify(mainRequests[1]),
				/adversarial_check\(mode='code_review'\) skipped: no source files have been modified/,
			);
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});
});

describe("v0.8.2 LAN IP matching and read-only bash exit-code immunity", () => {
	it("matches LAN Basalt endpoints and extracts latest user prompts ignoring synthetic tool-image messages", () => {
		const lanCustomModel = {
			id: "strata",
			name: "Local LAN Server",
			api: "openai-completions",
			provider: "lan-server",
			baseUrl: "http://192.168.1.73:8080/v1",
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			reasoning: true,
			contextWindow: 262144,
			maxTokens: 49152,
		} as any;
		assert.equal(shouldApplyTokenGuard(lanCustomModel, false), true);
		assert.equal(
			extractLatestUserPromptFromPayload({
				messages: [
					{ role: "user", content: "create an html design for our dashboard" },
					{
						role: "user",
						content: [{ type: "text", text: "Attached image(s) from tool result:" }],
					},
				],
			}),
			"create an html design for our dashboard",
		);
	});

	it("keeps CREATIVE_DESIGN (temp=1.0) on HTML design tasks even when read-only grep/ls bash commands exit non-zero", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-html-ws-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-html-ag-"));

		const mainPayloads: Array<Record<string, unknown>> = [];
		let mainStep = 0;

		const buildSseToolCall = (id: string, name: string, argsObj: Record<string, unknown>) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "strata",
					choices: [
						{
							index: 0,
							delta: {
								role: "assistant",
								content: null,
								tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(argsObj) } }],
							},
							finish_reason: null,
						},
					],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "strata",
					choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
					usage: { prompt_tokens: 70, completion_tokens: 15, total_tokens: 85 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "strata",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "strata",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 70, completion_tokens: 10, total_tokens: 80 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (c) => {
				body += c;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const msgsJson = JSON.stringify(parsed.messages ?? []);
				res.writeHead(200, { "Content-Type": "text/event-stream" });
				if (msgsJson.includes("execution-phase controller")) {
					res.end(buildSseText("judge_html", "PHASE: CREATIVE_DESIGN"));
					return;
				}
				mainPayloads.push(parsed);
				const step = mainStep++;
				if (step === 0) {
					// Read-only grep that exits with code 1 (no matches yet!) -> MUST NOT drop out of CREATIVE_DESIGN!
					res.end(buildSseToolCall("tc_grep", "bash", { command: "grep -q nonexistent_class index.html" }));
				} else if (step === 1) {
					res.end(
						buildSseToolCall("tc_html", "write", {
							path: "index.html",
							content: "<!doctype html><html><body><h1>Design</h1></body></html>\n",
						}),
					);
				} else {
					res.end(buildSseText("done", "Created HTML design."));
				}
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify({
					providers: {
						lan: {
							baseUrl: `http://127.0.0.1:${addr.port}/v1`,
							api: "openai-completions",
							apiKey: "local",
							models: [
								{
									id: "strata",
									name: "Custom LAN Model",
									reasoning: true,
									input: ["text"],
									contextWindow: 163840,
									maxTokens: 49152,
								},
							],
						},
					},
				}),
				"utf8",
			);
			fs.writeFileSync(path.join(agDir, "settings.json"), JSON.stringify({ packages: [pkgRoot] }), "utf8");

			const exitCode = await new Promise<number | null>((resolve, reject) => {
				const child = spawn(
					piBin,
					[
						"--agent-dir",
						agDir,
						"--no-session",
						"--provider",
						"lan",
						"--model",
						"strata",
						"--thinking",
						"high",
						"--mode",
						"json",
						"-p",
						"Create an HTML design for a modern dark-mode portfolio page.",
					],
					{
						cwd: wsDir,
						stdio: ["ignore", "pipe", "pipe"],
						env: { ...process.env, QWEN_BOOST_NO_VERIFY_GUARD: "1" },
					},
				);
				child.on("error", reject);
				child.on("close", (code) => resolve(code));
			});

			assert.equal(exitCode, 0);
			assert.equal(mainPayloads.length, 3);
			// Every turn stays in CREATIVE_DESIGN (temperature = 1.0), even after read-only `grep` exited 1!
			assert.equal(mainPayloads[0]?.temperature, 1.0);
			assert.equal(mainPayloads[1]?.temperature, 1.0);
			assert.equal(mainPayloads[2]?.temperature, 1.0);
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});
});

describe("v0.9.0 zero-heuristic multi-turn transcript digest router & persistent multi-turn session routing", () => {
	it("builds compact multi-turn session digests with prior user/assistant turns, authored code previews, and monotonic fingerprints even on identical 'continue' prompts", () => {
		const messages: Array<Record<string, unknown>> = [
			{ role: "system", content: "System prompt" },
			{ role: "user", content: "open the web page we were building" },
			{
				role: "assistant",
				content: "Opened http://localhost:5173.",
				tool_calls: [
					{
						id: "call_1",
						type: "function",
						function: { name: "bash", arguments: JSON.stringify({ command: "xdg-open http://localhost:5173" }) },
					},
				],
			},
			{ role: "tool", tool_call_id: "call_1", content: "exit 0" },
			{ role: "user", content: "create an html design for a futuristic synth dashboard" },
			{
				role: "assistant",
				content: "Built hero and dark glassmorphism cards.",
				tool_calls: [
					{
						id: "call_2",
						type: "function",
						function: {
							name: "write",
							arguments: JSON.stringify({
								path: "index.html",
								content: "<!doctype html><html class='dark'><body class='bg-slate-950 text-cyan-200'>...</body></html>",
							}),
						},
					},
				],
			},
			{ role: "tool", tool_call_id: "call_2", content: "Wrote index.html" },
			// Synthetic tool-result image wrapper MUST NOT be mistaken for a human user turn!
			{
				role: "user",
				content: [{ type: "text", text: "Attached image(s) from tool result:" }],
			},
			{ role: "user", content: "review some work that was already done in the session by another model" },
			{
				role: "assistant",
				content: "Reviewed index.html: contrast on secondary labels is low and mobile sidebar collapses early.",
				tool_calls: [
					{
						id: "call_3",
						type: "function",
						function: { name: "read", arguments: JSON.stringify({ path: "index.html" }) },
					},
				],
			},
			{ role: "tool", tool_call_id: "call_3", content: "1: <!doctype html>..." },
			{ role: "user", content: "continue" },
		];

		const d4 = buildSessionTranscriptDigest({ messages });
		assert.equal(d4.userTurnCount, 4);
		assert.equal(d4.latestUserPrompt, "continue");
		assert.match(d4.formattedDigest, /RECENT CONVERSATION HISTORY \(3 prior turn\(s\)\)/);
		assert.match(d4.formattedDigest, /\[Turn 2\] User: create an html design for a futuristic synth dashboard/);
		assert.match(d4.formattedDigest, /\[Turn 2\] Assistant: authored \[index\.html\]/);
		assert.match(d4.formattedDigest, /\[Turn 3\] User: review some work that was already done in the session/);
		assert.match(d4.formattedDigest, /User \[LATEST\]: continue/);

		// A second consecutive identical "continue" prompt increments userTurnCount -> distinct userTurnFingerprint!
		messages.push({ role: "assistant", content: "Updated mobile sidebar." });
		messages.push({ role: "user", content: "continue" });
		const d5 = buildSessionTranscriptDigest({ messages });
		assert.equal(d5.userTurnCount, 5);
		assert.notEqual(d5.userTurnFingerprint, d4.userTurnFingerprint);
		assert.match(PHASE_CLASSIFIER_SYSTEM_PROMPT, /resolve what is being built from the preceding turns in the digest/);
		assert.doesNotMatch(PHASE_CLASSIFIER_SYSTEM_PROMPT, /QUICK_OPS/);
	});

	it("routes a real 4-turn persistent pi session cleanly across open page (0.6) -> HTML design (1.0) -> review existing work (0.5) -> continue building (1.0) with 100% invariant system prompt", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-v090-ws-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-v090-ag-"));
		const sessDir = path.join(agDir, "sessions");
		fs.mkdirSync(sessDir, { recursive: true });

		const judgeDigests: string[] = [];
		const mainPayloadsByTurn: Array<{ promptCount: number; temperature: unknown; systemText: string }> = [];

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 120, completion_tokens: 12, total_tokens: 132 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (c) => {
				body += c;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const msgs = (parsed.messages as Array<Record<string, unknown>> | undefined) ?? [];
				const msgsJson = JSON.stringify(msgs);
				res.writeHead(200, { "Content-Type": "text/event-stream" });

				if (msgsJson.includes("execution-phase controller")) {
					const userDigestMsg = String(msgs[1]?.content ?? "");
					judgeDigests.push(userDigestMsg);
					// Context-aware judge inspects User [LATEST] together with RECENT CONVERSATION HISTORY!
					let phase = "PHASE: PRECISION_CODE";
					if (userDigestMsg.includes("User [LATEST]: review some work")) {
						phase = "PHASE: DEBUG_AUDIT";
					} else if (userDigestMsg.includes("User [LATEST]: create an html design")) {
						phase = "PHASE: CREATIVE_DESIGN";
					} else if (
						userDigestMsg.includes("User [LATEST]: ok continue building") &&
						userDigestMsg.includes("create an html design")
					) {
						phase = "PHASE: CREATIVE_DESIGN";
					}
					res.end(buildSseText(`judge_${judgeDigests.length}`, phase));
					return;
				}

				const sysMsg = String(msgs[0]?.content ?? "");
				const userMsgs = msgs.filter((m) => m.role === "user");
				mainPayloadsByTurn.push({
					promptCount: userMsgs.length,
					temperature: parsed.temperature,
					systemText: sysMsg,
				});
				res.end(buildSseText(`turn_${mainPayloadsByTurn.length}`, `Completed turn ${mainPayloadsByTurn.length}.`));
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify({
					providers: {
						basalt: {
							baseUrl: `http://127.0.0.1:${addr.port}/v1`,
							api: "openai-completions",
							apiKey: "local",
							models: [
								{
									id: "qwen4-35b",
									name: "Qwen4-35B-A3B-Test",
									reasoning: true,
									input: ["text", "image"],
									contextWindow: 262144,
									maxTokens: 49152,
								},
							],
						},
					},
				}),
				"utf8",
			);
			fs.writeFileSync(path.join(agDir, "settings.json"), JSON.stringify({ packages: [pkgRoot] }), "utf8");

			const runSessionPrompt = (promptText: string) =>
				new Promise<number | null>((resolve, reject) => {
					const child = spawn(
						piBin,
						[
							"--agent-dir",
							agDir,
							"--session-dir",
							sessDir,
							"--session-id",
							"dogfood-flow",
							"--provider",
							"basalt",
							"--model",
							"qwen4-35b",
							"--thinking",
							"high",
							"--mode",
							"json",
							"-p",
							promptText,
						],
						{ cwd: wsDir, stdio: ["ignore", "pipe", "pipe"] },
					);
					child.on("error", reject);
					child.on("close", (code) => resolve(code));
				});

			assert.equal(await runSessionPrompt("open the web page we were building"), 0);
			assert.equal(await runSessionPrompt("create an html design for our SaaS analytics dashboard"), 0);
			assert.equal(await runSessionPrompt("review some work that was already done in the session by another model"), 0);
			assert.equal(await runSessionPrompt("ok continue building"), 0);

			assert.equal(judgeDigests.length, 4);
			assert.equal(mainPayloadsByTurn.length, 4);

			// Turn 1 ("open the web page") -> 0.6; Turn 2 ("create html design") -> 1.0; Turn 3 ("review existing work") -> 0.5; Turn 4 ("ok continue building" with full multi-turn context!) -> 1.0!
			assert.deepEqual(
				mainPayloadsByTurn.map((t) => t.temperature),
				[0.6, 1.0, 0.5, 1.0],
			);

			// Verify Turn 4's judge actually received the multi-turn history from Turns 1-3!
			assert.match(judgeDigests[3]!, /RECENT CONVERSATION HISTORY \(3 prior turn\(s\)\)/);
			assert.match(judgeDigests[3]!, /create an html design for our SaaS analytics dashboard/);
			assert.match(judgeDigests[3]!, /review some work that was already done in the session/);
			assert.match(judgeDigests[3]!, /User \[LATEST\]: ok continue building/);

			// System prompt must stay 100% byte-identical across all 4 phases/turns so KV prefix cache is NEVER invalidated!
			const sys0 = mainPayloadsByTurn[0]!.systemText;
			assert.ok(sys0.length > 100);
			for (const turn of mainPayloadsByTurn) {
				assert.equal(turn.systemText, sys0, "System prompt must never mutate across phase transitions");
			}
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});

	it("instructs the phase controller in v0.9.1 to route visual/shader/UI defect fixes to DEBUG_AUDIT rather than CREATIVE_DESIGN", () => {
		assert.match(
			PHASE_CLASSIFIER_SYSTEM_PROMPT,
			/Do NOT select CREATIVE_DESIGN when the user is asking to FIX a bug, broken visual behavior, rendering\/blending\/lighting artifact/,
		);
		assert.match(
			PHASE_CLASSIFIER_SYSTEM_PROMPT,
			/DEBUG_AUDIT:.*visual\/rendering\/texture-blending\/shadow\/camera artifact, shader-math error/,
		);
		assert.match(
			PHASE_CLASSIFIER_SYSTEM_PROMPT,
			/keep DEBUG_AUDIT throughout diagnosing, editing, and verifying that fix/,
		);
	});
});

describe("v0.10.0 zoomed ROI crops, pixel-gradient transects, cross-turn fix-loop breaker & context-rot guard", () => {
	it("distinguishes sharp seams (even with distant texture grain spikes), smooth iso-luminant ramps, and uniform regions in computePixelTransectMetrics", () => {
		// 1. Hard 1-step seam at x=100 across a 200px transect (51 samples, 4px pitch), with a synthetic grain spike at x=16
		const sharpPts = Array.from({ length: 51 }, (_, i) => {
			const x = i * 4;
			if (i === 4) {
				// Isolated bright grass-blade outlier far from the seam
				return { x, y: 100, r: 95, g: 135, b: 85 };
			}
			const isRock = x >= 100;
			return isRock
				? { x, y: 100, r: 150, g: 146, b: 142 }
				: { x, y: 100, r: 48, g: 112, b: 44 };
		});
		const sharpRes = computePixelTransectMetrics(sharpPts, { label: "hard_seam" });
		assert.equal(sharpRes.regime, "sharp");
		assert.ok(sharpRes.sharpnessRatio > 0.85, `expected high sharpnessRatio, got ${sharpRes.sharpnessRatio}`);
		assert.ok(
			sharpRes.transitionWidthPx < 6,
			`expected narrow transitionWidthPx immune to x=16 outlier, got ${sharpRes.transitionWidthPx}`,
		);
		assert.equal(sharpRes.maxJumpAt.x, 100);

		// 2. Smooth 100px iso-luminant blend from green grass [40, 130, 50] (lum~105) to brown soil [155, 102, 55] (lum~110)
		const smoothPts = Array.from({ length: 81 }, (_, i) => {
			const x = i * 2.5; // 0..200px
			const blend = Math.max(0, Math.min(1, (x - 50) / 100)); // 100px ramp from x=50..150 -> 10%..90% = 80px
			return {
				x,
				y: 200,
				r: 40 + (155 - 40) * blend,
				g: 130 + (102 - 130) * blend,
				b: 50 + (55 - 50) * blend,
			};
		});
		const smoothRes = computePixelTransectMetrics(smoothPts, { label: "iso_lum_blend" });
		assert.equal(smoothRes.regime, "smooth");
		assert.ok(smoothRes.sharpnessRatio < 0.08, `expected low sharpnessRatio, got ${smoothRes.sharpnessRatio}`);
		assert.ok(
			smoothRes.transitionWidthPx >= 75 && smoothRes.transitionWidthPx <= 85,
			`expected ~80px 10..90 transition width on 100px iso-luminant ramp, got ${smoothRes.transitionWidthPx}`,
		);

		// 3. Flat uniform region
		const uniformPts = Array.from({ length: 32 }, (_, i) => ({
			x: i * 4,
			y: 50,
			r: 80 + (i % 2),
			g: 90,
			b: 75,
		}));
		const uniformRes = computePixelTransectMetrics(uniformPts, { label: "flat_patch" });
		assert.equal(uniformRes.regime, "uniform");
		assert.equal(uniformRes.transitionWidthPx, 0);
		assert.equal(uniformRes.sharpnessRatio, 0);
	});

	it("captures native-pixel zoomed ROI crops and measures live canvas sharp vs smooth seams in runBrowserVisualProbe", async (t) => {
		if (!findChromiumExecutable() || !resolvePlaywrightModulePath(process.cwd())) {
			t.skip("Playwright/Chromium not installed on host");
			return;
		}
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-browser-transect-"));
		try {
			fs.writeFileSync(
				path.join(wsDir, "index.html"),
				`<!doctype html>
<html>
<body style="margin:0;overflow:hidden;background:#111">
<canvas id="c" width="1920" height="1080" style="display:block;width:1920px;height:1080px"></canvas>
<script>
const c = document.getElementById("c");
const ctx = c.getContext("2d");
// Top half (y=0..540): hard step seam at x=960
ctx.fillStyle = "rgb(45, 120, 45)";
ctx.fillRect(0, 0, 960, 540);
ctx.fillStyle = "rgb(155, 148, 140)";
ctx.fillRect(960, 0, 960, 540);
// Bottom half (y=540..1080): smooth 160px gradient transition centered at x=960 (x=880..1040)
const grad = ctx.createLinearGradient(880, 0, 1040, 0);
grad.addColorStop(0, "rgb(45, 120, 45)");
grad.addColorStop(1, "rgb(155, 148, 140)");
ctx.fillStyle = grad;
ctx.fillRect(0, 540, 1920, 540);
</script>
</body>
</html>`,
				"utf8",
			);

			const res = await runBrowserVisualProbe({
				cwd: wsDir,
				code: `
const topSeam = await sampleTransect(820, 260, 1100, 260, { steps: 71, label: "top_hard_seam" });
const botBlend = await sampleTransect(820, 800, 1100, 800, { steps: 71, label: "bottom_smooth_blend" });
assert.equal(topSeam.regime, "sharp");
assert.equal(botBlend.regime, "smooth");
assert.ok(botBlend.transitionWidthPx > topSeam.transitionWidthPx * 6);
const full = await capture("overview");
const tight = await capture("seam_center", { clip: "center-tight" });
const custom = await capture("seam_box", { clip: { x: topSeam.maxJumpAt.x - 120, y: 140, width: 240, height: 180 } });
assert.equal(full.width, 1920);
assert.equal(full.height, 1080);
assert.equal(tight.width, 320);
assert.equal(tight.height, 320);
assert.equal(custom.width, 240);
assert.equal(custom.height, 180);
`,
			});

			assert.equal(res.exitCode, 0, res.formatted);
			assert.equal(res.captures.length, 3);
			assert.equal(res.captures[0]?.width, 1920);
			assert.equal(res.captures[1]?.width, 320);
			assert.equal(res.captures[2]?.width, 240);
			assert.equal(res.transects.length, 2);
			assert.equal(res.transects[0]?.regime, "sharp");
			assert.equal(res.transects[1]?.regime, "smooth");
			assert.match(res.formatted, /Pixel Transects \(2\):/);
			assert.match(res.formatted, /top_hard_seam.*\[sharp\]/);
			assert.match(res.formatted, /bottom_smooth_blend.*\[smooth\]/);
			assert.match(res.formatted, /seam_center \(320x320 crop@800,380\)/);
		} finally {
			fs.rmSync(wsDir, { recursive: true, force: true });
		}
	});

	it("tracks cross-turn DEBUG_AUDIT streaks without false positives after CREATIVE_DESIGN feature turns, and evaluates context-rot tiers", () => {
		const st = createInitialPerRunVerificationState();

		// 3 CREATIVE_DESIGN turns editing src/terrain.glsl should keep consecutiveDebugTurnsByFile at 0
		for (let turn = 1; turn <= 3; turn++) {
			st.lastModelSelectedPhase = "CREATIVE_DESIGN";
			st.currentPhase = "CREATIVE_DESIGN";
			resetPerRunVerificationState(st);
			st.activeTurnWasDebug = false;
			st.currentTurnEditedFiles.add("src/terrain.glsl");
			st.turnStreakCommitted = false;
			commitCompletedTurnDebugStreak(st);
			assert.equal(st.consecutiveDebugTurnsByFile.size, 0);
		}

		// Turn 4: First DEBUG_AUDIT attempt on src/terrain.glsl -> 0 prior debug turns -> NO warning
		st.lastModelSelectedPhase = "DEBUG_AUDIT";
		st.currentPhase = "DEBUG_AUDIT";
		resetPerRunVerificationState(st);
		st.activeTurnWasDebug = true;
		assert.equal(
			evaluateCrossTurnFixLoop(
				"src/terrain.glsl",
				st.consecutiveDebugTurnsByFile.get("src/terrain.glsl") ?? 0,
				st.crossTurnResetWarnedFiles,
				{ phase: "DEBUG_AUDIT" },
			),
			null,
		);
		st.currentTurnEditedFiles.add("src/terrain.glsl");
		st.turnStreakCommitted = false;
		commitCompletedTurnDebugStreak(st);
		assert.equal(st.consecutiveDebugTurnsByFile.get("src/terrain.glsl"), 1);

		// Turn 5: Second consecutive DEBUG_AUDIT attempt -> Tier 1 Cross-Turn Root-Cause Checkpoint (once per turn)
		resetPerRunVerificationState(st);
		st.activeTurnWasDebug = true;
		const warnAttempt2 = evaluateCrossTurnFixLoop(
			"src/terrain.glsl",
			st.consecutiveDebugTurnsByFile.get("src/terrain.glsl") ?? 0,
			st.crossTurnResetWarnedFiles,
			{ phase: "DEBUG_AUDIT" },
		);
		assert.ok(warnAttempt2);
		assert.match(warnAttempt2, /\[Cross-Turn Root-Cause Checkpoint — Attempt #2 on `src\/terrain\.glsl`\]/);
		assert.match(warnAttempt2, /sampleTransect/);
		// Second touch in the same turn does not spam
		assert.equal(
			evaluateCrossTurnFixLoop(
				"src/terrain.glsl",
				st.consecutiveDebugTurnsByFile.get("src/terrain.glsl") ?? 0,
				st.crossTurnResetWarnedFiles,
				{ phase: "DEBUG_AUDIT" },
			),
			null,
		);
		st.currentTurnEditedFiles.add("src/terrain.glsl");
		st.turnStreakCommitted = false;
		commitCompletedTurnDebugStreak(st);
		assert.equal(st.consecutiveDebugTurnsByFile.get("src/terrain.glsl"), 2);

		// Turn 6: Third consecutive DEBUG_AUDIT attempt with collapsed reasoning -> Tier 2 Multi-Turn Fix-Loop Breaker + /tree note
		resetPerRunVerificationState(st);
		st.activeTurnWasDebug = true;
		const warnAttempt3 = evaluateCrossTurnFixLoop(
			"src/terrain.glsl",
			st.consecutiveDebugTurnsByFile.get("src/terrain.glsl") ?? 0,
			st.crossTurnResetWarnedFiles,
			{ phase: "DEBUG_AUDIT", contextTokens: 152_000, shallowThinkingStreak: 3 },
		);
		assert.ok(warnAttempt3);
		assert.match(warnAttempt3, /\[Multi-Turn Fix-Loop Breaker — Attempt #3 on `src\/terrain\.glsl`/);
		assert.match(warnAttempt3, /\/tree/);

		// v0.10.1 behavioral trajectory-poisoning rules:
		// 1) Clean 240k-token session or healthy deep-thinking debug loop MUST NEVER nag!
		assert.equal(
			evaluateContextRotStatus({
				contextTokens: 240_000,
				maxDebugTurnStreak: 0,
				shallowThinkingStreak: 0,
				phase: "PRECISION_CODE",
			}).tier,
			0,
		);
		assert.equal(
			evaluateContextRotStatus({
				contextTokens: 240_000,
				maxDebugTurnStreak: 3,
				shallowThinkingStreak: 0,
				phase: "DEBUG_AUDIT",
			}).tier,
			0,
		);
		assert.equal(
			evaluateContextRotStatus({
				contextTokens: 180_000,
				maxDebugTurnStreak: 0,
				shallowThinkingStreak: 3,
				phase: "DEBUG_AUDIT",
			}).tier,
			0,
		);

		// 2) Actual behavioral collapse (repeated same-file DEBUG_AUDIT streak + shallow <450-token thinking) triggers at ANY context size (even 38k) and recommends /tree!
		const tier1 = evaluateContextRotStatus({
			contextTokens: 38_000,
			maxDebugTurnStreak: 1,
			shallowThinkingStreak: 2,
			lastReasoningTokens: 210,
			phase: "DEBUG_AUDIT",
		});
		assert.equal(tier1.tier, 1);
		assert.match(tier1.footerBadge, /LOOP\+SHALLOW-THINK: \/tree advised/);

		const tier2Collapsed = evaluateContextRotStatus({
			contextTokens: 38_000,
			maxDebugTurnStreak: 2,
			shallowThinkingStreak: 2,
			lastReasoningTokens: 195,
			phase: "DEBUG_AUDIT",
		});
		assert.equal(tier2Collapsed.tier, 2);
		assert.match(tier2Collapsed.footerBadge, /POISONED-LOOP: \/tree rewind/);
		assert.match(tier2Collapsed.modelFocusNotice ?? "", /~195 thinking tokens/);
		assert.match(tier2Collapsed.modelFocusNotice ?? "", /\/tree/);

		// 3) Leaving DEBUG_AUDIT (e.g. CREATIVE_DESIGN) immediately silences the badge
		assert.equal(
			evaluateContextRotStatus({
				contextTokens: 180_000,
				maxDebugTurnStreak: 2,
				shallowThinkingStreak: 3,
				phase: "CREATIVE_DESIGN",
			}).tier,
			0,
		);
	});

	it("persists cross-turn DEBUG_AUDIT streaks across multi-process pi --session-id runs via appendEntry with 0 KV-prefix mutation, and resets on CREATIVE_DESIGN", async () => {
		const pkgRoot = path.resolve(import.meta.dirname, "..");
		const piBin = path.join(pkgRoot, "node_modules", ".bin", "pi");
		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-v010-ws-"));
		const agDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e2e-v010-ag-"));
		const sessDir = path.join(agDir, "sessions");
		fs.mkdirSync(sessDir, { recursive: true });
		fs.writeFileSync(path.join(wsDir, "blend.ts"), "export const k = 0.2;\n", "utf8");

		const systemPrompts: string[] = [];
		const toolOutputsSeenByModel: string[] = [];
		let mainStepInRun = 0;

		const buildSseText = (id: string, text: string) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 200, completion_tokens: 16, total_tokens: 216 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		const buildSseToolCall = (id: string, name: string, argsObj: Record<string, unknown>) => {
			const chunks = [
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [
						{
							index: 0,
							delta: {
								role: "assistant",
								tool_calls: [
									{
										index: 0,
										id: `call_${id}`,
										type: "function",
										function: { name, arguments: JSON.stringify(argsObj) },
									},
								],
							},
							finish_reason: null,
						},
					],
				},
				{
					id: `chatcmpl-${id}`,
					object: "chat.completion.chunk",
					created: 1700000000,
					model: "qwen4-35b",
					choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
					usage: { prompt_tokens: 200, completion_tokens: 24, total_tokens: 224 },
				},
			];
			return `${chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("")}data: [DONE]\n\n`;
		};

		let activeRunNo = 0;
		const server = http.createServer((req, res) => {
			let body = "";
			req.on("data", (c) => {
				body += c;
			});
			req.on("end", () => {
				const parsed = JSON.parse(body) as Record<string, unknown>;
				const msgs = (parsed.messages as Array<Record<string, unknown>> | undefined) ?? [];
				const msgsJson = JSON.stringify(msgs);
				res.writeHead(200, { "Content-Type": "text/event-stream" });

				if (msgsJson.includes("execution-phase controller")) {
					const digest = String(msgs[1]?.content ?? "");
					const phase = digest.includes("User [LATEST]: add a sunrise sky")
						? "PHASE: CREATIVE_DESIGN"
						: "PHASE: DEBUG_AUDIT";
					res.end(buildSseText(`judge_${activeRunNo}`, phase));
					return;
				}

				systemPrompts.push(String(msgs[0]?.content ?? ""));
				const lastMsg = msgs[msgs.length - 1];
				if (lastMsg && (lastMsg.role === "tool" || lastMsg.role === "toolResult")) {
					toolOutputsSeenByModel.push(`run${activeRunNo}:${JSON.stringify(lastMsg.content)}`);
				}

				mainStepInRun += 1;
				if (mainStepInRun === 1 && activeRunNo !== 3) {
					res.end(
						buildSseToolCall(`w_${activeRunNo}`, "write", {
							path: "blend.ts",
							content: `export const k = 0.${activeRunNo};\n`,
						}),
					);
					return;
				}
				res.end(buildSseText(`done_${activeRunNo}`, `Done run ${activeRunNo}.`));
			});
		});

		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = server.address();
			assert.ok(addr && typeof addr === "object");
			fs.writeFileSync(
				path.join(agDir, "models.json"),
				JSON.stringify({
					providers: {
						basalt: {
							baseUrl: `http://127.0.0.1:${addr.port}/v1`,
							api: "openai-completions",
							apiKey: "local",
							models: [
								{
									id: "qwen4-35b",
									name: "Qwen4-35B-A3B-Test",
									reasoning: true,
									input: ["text", "image"],
									contextWindow: 262144,
									maxTokens: 49152,
								},
							],
						},
					},
				}),
				"utf8",
			);
			fs.writeFileSync(path.join(agDir, "settings.json"), JSON.stringify({ packages: [pkgRoot] }), "utf8");

			const runTurn = (runNo: number, promptText: string) =>
				new Promise<number | null>((resolve, reject) => {
					activeRunNo = runNo;
					mainStepInRun = 0;
					const child = spawn(
						piBin,
						[
							"--agent-dir",
							agDir,
							"--session-dir",
							sessDir,
							"--session-id",
							"fix-loop-persist",
							"--provider",
							"basalt",
							"--model",
							"qwen4-35b",
							"--thinking",
							"high",
							"--mode",
							"json",
							"-p",
							promptText,
						],
						{
							cwd: wsDir,
							stdio: ["ignore", "pipe", "pipe"],
							// Keep verifyGuard ON (interactive/settlement bypassed only via no test suite + 1 tool write; disable settle block via env not needed if we inspect tool_result on step 2!)
						},
					);
					child.on("error", reject);
					child.on("close", (code) => resolve(code));
				});

			// Run 1: First DEBUG_AUDIT fix on blend.ts -> NO cross-turn loop warning
			await runTurn(1, "fix sharp material transition in blend.ts");
			// Run 2: Second consecutive DEBUG_AUDIT fix on blend.ts -> MUST emit Attempt #2 Cross-Turn Root-Cause Checkpoint!
			await runTurn(2, "still sharp, fix blend.ts smoother");
			// Run 3: User moves on to CREATIVE_DESIGN -> clears streak!
			await runTurn(3, "add a sunrise sky");
			// Run 4: Fresh DEBUG_AUDIT turn on blend.ts after CREATIVE_DESIGN reset -> Attempt #1 again (NO cross-turn warning!)
			await runTurn(4, "fix minor shadow offset in blend.ts");

			const run1Tools = toolOutputsSeenByModel.filter((s) => s.startsWith("run1:")).join("\n");
			const run2Tools = toolOutputsSeenByModel.filter((s) => s.startsWith("run2:")).join("\n");
			const run4Tools = toolOutputsSeenByModel.filter((s) => s.startsWith("run4:")).join("\n");

			assert.doesNotMatch(run1Tools, /Cross-Turn Root-Cause Checkpoint/);
			assert.match(run2Tools, /Cross-Turn Root-Cause Checkpoint — Attempt #2 on `blend\.ts`/);
			assert.doesNotMatch(run4Tools, /Cross-Turn Root-Cause Checkpoint/);

			// System prompt remains 100% invariant across all turns
			const baseSys = systemPrompts[0]!;
			for (const sp of systemPrompts) {
				assert.equal(sp, baseSys);
			}

			// Verify qwen4-visual-debug skill exists and contains signal-chain & sampleTransect guidance
			const skillText = fs.readFileSync(
				path.join(pkgRoot, "skills", "qwen4-visual-debug", "SKILL.md"),
				"utf8",
			);
			assert.match(skillText, /^---\nname: qwen4-visual-debug/m);
			assert.match(skillText, /Downstream Weight-Crushing/);
			assert.match(skillText, /sampleTransect/);
		} finally {
			server.close();
			fs.rmSync(wsDir, { recursive: true, force: true });
			fs.rmSync(agDir, { recursive: true, force: true });
		}
	});

	it("orders OS-appropriate WebGL2 backends and automatically recovers when a candidate launches Chromium with null WebGL2 context (v0.10.2)", async (t) => {
		const winCands = buildWebGlLaunchArgCandidates("win32");
		assert.ok(winCands[0]?.includes("--use-angle=d3d11"), "Windows should prioritize Direct3D11 over Linux gl-egl");
		assert.ok(!winCands[0]?.includes("--use-angle=gl-egl"));
		assert.ok(winCands.some((c) => c.includes("--enable-unsafe-swiftshader")));

		const macCands = buildWebGlLaunchArgCandidates("darwin");
		assert.ok(macCands[0]?.includes("--use-angle=metal"));

		const linuxCands = buildWebGlLaunchArgCandidates("linux");
		assert.ok(linuxCands[0]?.includes("--use-angle=gl-egl"));
		assert.ok(linuxCands.some((c) => c.includes("--ozone-platform=headless")));
		assert.ok(linuxCands.some((c) => c.includes("--use-angle=gl")));
		assert.ok(linuxCands.some((c) => c.includes("--enable-unsafe-swiftshader")));

		const pwPath = resolvePlaywrightModulePath(process.cwd());
		const chromeBin = findChromiumExecutable(pwPath);
		if (!chromeBin || !pwPath) {
			t.skip("Playwright/Chromium not installed on host");
			return;
		}

		const wsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-webgl-fallback-"));
		try {
			fs.writeFileSync(
				path.join(wsDir, "index.html"),
				`<!doctype html><html><body><canvas id="c" width="320" height="240"></canvas></body></html>`,
				"utf8",
			);

			// Force Candidate #1 to an incompatible/disabled GL backend (`--disable-3d-apis`), which launches Chromium
			// WITHOUT throwing while `getContext("webgl2")` returns `null` — simulating the exact client-machine bug!
			const res = await runBrowserVisualProbe({
				cwd: wsDir,
				glArgCandidates: [
					["--disable-3d-apis"],
					...buildWebGlLaunchArgCandidates(process.platform),
				],
				code: `
const hasGl2 = await page.evaluate(() => {
  const c = document.getElementById("c");
  const gl = c.getContext("webgl2");
  if (!gl) return false;
  gl.clearColor(0.2, 0.7, 0.3, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  return true;
});
assert.equal(hasGl2, true, "Expected launchBrowser() to skip broken Candidate #1 and provide a working WebGL2 context");
`,
			});

			assert.equal(res.exitCode, 0, res.formatted);
			assert.ok(res.gpuRenderer.length > 0, `Expected detected WebGL renderer, got "${res.gpuRenderer}"`);
		} finally {
			fs.rmSync(wsDir, { recursive: true, force: true });
		}
	});
});
