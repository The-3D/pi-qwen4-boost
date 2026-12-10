import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import {
	analyzeProbeNegativeCoverage,
	buildAuthoritativeSpecification,
	buildCodeReviewPrompts,
	collectWorkspaceCodeSnapshot,
	computeTargetMaxTokens,
	evaluateSettlementGate,
	isRepoTestSuiteCommand,
	isTsTypecheckCommand,
	isVerificationBashCommand,
	sanitizeBashToolInput,
	shouldApplyTokenGuard,
} from "../extensions/qwen4-boost.ts";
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
		assert.equal(computeTargetMaxTokens(basaltModel, "high", "high"), 32768);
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
