import { spawn } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { type BrowserProbeResult, runBrowserVisualProbe } from "./browser-probe.ts";

export type ProbeRuntime = "python" | "node" | "bash" | "browser";

export interface ProbeOptions {
	runtime: ProbeRuntime;
	code: string;
	cwd: string;
	timeoutMs?: number;
	checkTypes?: boolean;
	signal?: AbortSignal;
}

export interface TypecheckResult {
	available: boolean;
	passed: boolean;
	exitCode: number | null;
	durationMs: number;
	output: string;
}

export interface ProbeResult {
	exitCode: number | null;
	timedOut: boolean;
	aborted: boolean;
	durationMs: number;
	stdout: string;
	stderr: string;
	typecheck?: TypecheckResult;
	browser?: BrowserProbeResult;
	formatted: string;
}

const MAX_OUTPUT_CHARS = 12000;
const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const PKG_ROOT = path.resolve(THIS_DIR, "..");
const TS_PROBE_LOADER_URL = pathToFileURL(path.join(THIS_DIR, "ts-probe-loader.mjs")).href;

function truncateMiddle(text: string, maxChars = MAX_OUTPUT_CHARS): string {
	if (text.length <= maxChars) return text;
	const head = Math.floor(maxChars * 0.6);
	const tail = maxChars - head;
	const omitted = text.length - head - tail;
	return `${text.slice(0, head)}\n... [${omitted} chars truncated] ...\n${text.slice(text.length - tail)}`;
}

function canWriteDirectory(dir: string): boolean {
	try {
		fs.accessSync(dir, fs.constants.W_OK);
		return fs.statSync(dir).isDirectory();
	} catch {
		return false;
	}
}

function stripJsonComments(raw: string): string {
	let out = "";
	let inStr = false;
	let quote = "";
	let i = 0;
	while (i < raw.length) {
		const ch = raw[i]!;
		const next = raw[i + 1];
		if (inStr) {
			out += ch;
			if (ch === "\\" && i + 1 < raw.length) {
				out += raw[i + 1]!;
				i += 2;
				continue;
			}
			if (ch === quote) inStr = false;
			i += 1;
			continue;
		}
		if (ch === '"' || ch === "'") {
			inStr = true;
			quote = ch;
			out += ch;
			i += 1;
			continue;
		}
		if (ch === "/" && next === "/") {
			while (i < raw.length && raw[i] !== "\n") i += 1;
			continue;
		}
		if (ch === "/" && next === "*") {
			i += 2;
			while (i + 1 < raw.length && !(raw[i] === "*" && raw[i + 1] === "/")) i += 1;
			i += 2;
			continue;
		}
		out += ch;
		i += 1;
	}
	return out.replace(/,\s*([}\]])/g, "$1");
}

function buildSafeSubprocessEnv(cwd: string): NodeJS.ProcessEnv {
	return {
		...process.env,
		PI_PROBE_CWD: cwd,
		CI: process.env.CI || "true",
		RAYON_NUM_THREADS: process.env.RAYON_NUM_THREADS || "4",
		OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || "4",
		UV_THREADPOOL_SIZE: process.env.UV_THREADPOOL_SIZE || "4",
	};
}

export function resolvePythonExecutable(cwd: string): string {
	const candidates: string[] = [];
	if (process.env.VIRTUAL_ENV) {
		candidates.push(path.join(process.env.VIRTUAL_ENV, "bin", "python"));
		candidates.push(path.join(process.env.VIRTUAL_ENV, "bin", "python3"));
	}
	candidates.push(path.join(cwd, ".venv", "bin", "python"));
	candidates.push(path.join(cwd, "venv", "bin", "python"));
	for (const cand of candidates) {
		if (fs.existsSync(cand)) return cand;
	}
	return "python3";
}

export function buildPythonPath(cwd: string, existingPyPath?: string): string {
	const parts: string[] = [];
	const srcDir = path.join(cwd, "src");
	try {
		if (fs.existsSync(srcDir) && fs.statSync(srcDir).isDirectory()) {
			parts.push(srcDir);
		}
	} catch {
		// ignore
	}
	parts.push(cwd);
	if (existingPyPath) {
		for (const p of existingPyPath.split(path.delimiter)) {
			if (p && !parts.includes(p)) parts.push(p);
		}
	}
	return parts.join(path.delimiter);
}

export function resolveTscExecutable(cwd: string): string | null {
	const candidates = [
		path.join(cwd, "node_modules", ".bin", "tsc"),
		path.join(PKG_ROOT, "node_modules", ".bin", "tsc"),
	];
	for (const cand of candidates) {
		if (fs.existsSync(cand)) return cand;
	}
	return null;
}

function resolveCommand(
	runtime: ProbeRuntime,
	scriptPath: string,
	cwd: string,
): { cmd: string; args: string[]; env: NodeJS.ProcessEnv } {
	const env = buildSafeSubprocessEnv(cwd);

	if (runtime === "python") {
		env.PYTHONPATH = buildPythonPath(cwd, process.env.PYTHONPATH);
		env.PYTHONDONTWRITEBYTECODE = "1";
		const cmd = resolvePythonExecutable(cwd);
		return { cmd, args: ["-u", scriptPath], env };
	}

	if (runtime === "node") {
		const nodeModules = path.join(cwd, "node_modules");
		if (fs.existsSync(nodeModules)) {
			const existingNodePath = process.env.NODE_PATH;
			env.NODE_PATH = existingNodePath ? `${nodeModules}${path.delimiter}${existingNodePath}` : nodeModules;
		}
		const localTsx = path.join(cwd, "node_modules", ".bin", "tsx");
		if (fs.existsSync(localTsx)) {
			return { cmd: localTsx, args: [scriptPath], env };
		}
		const pkgTsx = path.join(PKG_ROOT, "node_modules", ".bin", "tsx");
		if (fs.existsSync(pkgTsx)) {
			return { cmd: pkgTsx, args: [scriptPath], env };
		}
		return {
			cmd: process.execPath,
			args: ["--no-warnings", "--import", TS_PROBE_LOADER_URL, scriptPath],
			env,
		};
	}

	return { cmd: "bash", args: [scriptPath], env };
}

function spawnBoundedProcess(
	cmd: string,
	args: string[],
	cwd: string,
	env: NodeJS.ProcessEnv,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<{ exitCode: number | null; timedOut: boolean; aborted: boolean; durationMs: number; stdout: string; stderr: string }> {
	const startedAt = Date.now();
	return new Promise((resolve) => {
		let stdout = "";
		let stderr = "";
		let timedOut = false;
		let aborted = false;
		let settled = false;

		const child = spawn(cmd, args, {
			cwd,
			env,
			stdio: ["ignore", "pipe", "pipe"],
			detached: process.platform !== "win32",
		});

		const killGroup = (sig: NodeJS.Signals) => {
			try {
				if (process.platform !== "win32" && child.pid) {
					process.kill(-child.pid, sig);
				} else {
					child.kill(sig);
				}
			} catch {
				try {
					child.kill(sig);
				} catch {
					// already exited
				}
			}
		};

		const timer = setTimeout(() => {
			timedOut = true;
			killGroup("SIGTERM");
			setTimeout(() => killGroup("SIGKILL"), 1000).unref();
		}, timeoutMs);

		const onAbort = () => {
			aborted = true;
			killGroup("SIGTERM");
			setTimeout(() => killGroup("SIGKILL"), 500).unref();
		};
		if (signal) {
			if (signal.aborted) onAbort();
			else signal.addEventListener("abort", onAbort, { once: true });
		}

		child.stdout?.setEncoding("utf8");
		child.stdout?.on("data", (chunk: string) => {
			if (stdout.length < MAX_OUTPUT_CHARS * 2) stdout += chunk;
		});

		child.stderr?.setEncoding("utf8");
		child.stderr?.on("data", (chunk: string) => {
			if (stderr.length < MAX_OUTPUT_CHARS * 2) stderr += chunk;
		});

		const finish = (exitCode: number | null, errText?: string) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			if (signal) signal.removeEventListener("abort", onAbort);
			if (errText) stderr = stderr ? `${stderr}\n${errText}` : errText;
			resolve({
				exitCode,
				timedOut,
				aborted,
				durationMs: Date.now() - startedAt,
				stdout,
				stderr,
			});
		};

		child.on("error", (err) => finish(null, `Failed to start ${cmd}: ${err.message}`));
		child.on("close", (exitCode) => finish(exitCode));
	});
}

export async function runProbeTypecheck(
	cwd: string,
	probeScriptPath?: string,
	timeoutMs = 25_000,
	signal?: AbortSignal,
): Promise<TypecheckResult> {
	const tscBin = resolveTscExecutable(cwd);
	if (!tscBin) {
		return {
			available: false,
			passed: true,
			exitCode: null,
			durationMs: 0,
			output: "",
		};
	}

	const env = buildSafeSubprocessEnv(cwd);
	const tsconfigPath = path.join(cwd, "tsconfig.json");
	let ephemeralTsconfig: string | null = null;
	let tscArgs: string[];

	try {
		if (fs.existsSync(tsconfigPath)) {
			if (probeScriptPath && path.dirname(probeScriptPath) === cwd && canWriteDirectory(cwd)) {
				const nonce = crypto.randomBytes(5).toString("hex");
				ephemeralTsconfig = path.join(cwd, `.pi_verify_tsconfig_${process.pid}_${nonce}.json`);
				let baseInclude: string[] | undefined;
				let baseFiles: string[] | undefined;
				try {
					const parsed = JSON.parse(stripJsonComments(fs.readFileSync(tsconfigPath, "utf8")));
					if (Array.isArray(parsed?.include)) baseInclude = parsed.include.map(String);
					if (Array.isArray(parsed?.files)) baseFiles = parsed.files.map(String);
					if (
						!baseInclude &&
						!baseFiles &&
						typeof parsed?.extends === "string" &&
						parsed.extends.startsWith(".")
					) {
						const extPath = path.resolve(
							cwd,
							parsed.extends.endsWith(".json") ? parsed.extends : `${parsed.extends}.json`,
						);
						if (fs.existsSync(extPath)) {
							const extParsed = JSON.parse(stripJsonComments(fs.readFileSync(extPath, "utf8")));
							if (Array.isArray(extParsed?.include)) baseInclude = extParsed.include.map(String);
							if (Array.isArray(extParsed?.files)) baseFiles = extParsed.files.map(String);
						}
					}
				} catch {
					// fall back to default include
				}
				// Override strict layout/lint/emit flags that otherwise reject root-level ephemeral
				// `.pi_verify_probe_*.mts` scripts on repos with `rootDir: "./src"`, `moduleResolution: "node16"`,
				// `composite: true`, `verbatimModuleSyntax: true`, or `noUnusedLocals: true` (TS6059/TS2835/TS6133).
				const derivedCfg: Record<string, unknown> = {
					extends: "./tsconfig.json",
					compilerOptions: {
						noEmit: true,
						declaration: false,
						declarationMap: false,
						emitDeclarationOnly: false,
						composite: false,
						incremental: false,
						allowImportingTsExtensions: true,
						rootDir: ".",
						module: "ESNext",
						moduleResolution: "bundler",
						verbatimModuleSyntax: false,
						noUnusedLocals: false,
						noUnusedParameters: false,
					},
				};
				const relProbe = path.basename(probeScriptPath);
				if (baseInclude) {
					derivedCfg.include = [...baseInclude, relProbe];
				} else if (baseFiles) {
					derivedCfg.files = [...baseFiles, relProbe];
				} else {
					// Default tsc `**/*` skips hidden dotfiles, so always list relProbe explicitly
					derivedCfg.include = ["**/*", relProbe];
				}
				fs.writeFileSync(ephemeralTsconfig, JSON.stringify(derivedCfg, null, 2), "utf8");
				tscArgs = ["--noEmit", "--pretty", "false", "-p", ephemeralTsconfig];
			} else {
				tscArgs = ["--noEmit", "--pretty", "false", "-p", tsconfigPath];
			}
		} else if (probeScriptPath) {
			tscArgs = [
				"--noEmit",
				"--pretty",
				"false",
				"--target",
				"ES2022",
				"--module",
				"ESNext",
				"--moduleResolution",
				"bundler",
				"--allowImportingTsExtensions",
				"--strict",
				"--skipLibCheck",
				probeScriptPath,
			];
		} else {
			return {
				available: false,
				passed: true,
				exitCode: null,
				durationMs: 0,
				output: "",
			};
		}

		const res = await spawnBoundedProcess(tscBin, tscArgs, cwd, env, timeoutMs, signal);
		const combined = truncateMiddle([res.stdout.trim(), res.stderr.trim()].filter(Boolean).join("\n"), 6000);
		return {
			available: true,
			passed: !res.timedOut && !res.aborted && res.exitCode === 0,
			exitCode: res.exitCode,
			durationMs: res.durationMs,
			output: res.timedOut ? `tsc timed out after ${timeoutMs}ms\n${combined}`.trim() : combined,
		};
	} finally {
		if (ephemeralTsconfig) {
			try {
				if (fs.existsSync(ephemeralTsconfig)) fs.unlinkSync(ephemeralTsconfig);
			} catch {
				// ignore
			}
		}
	}
}

export async function runEphemeralProbe(options: ProbeOptions): Promise<ProbeResult> {
	const { runtime, code, cwd, checkTypes = false, signal } = options;
	if (runtime === "browser") {
		const bRes = await runBrowserVisualProbe({
			cwd,
			code,
			timeoutMs: options.timeoutMs ?? 45_000,
			signal,
		});
		const tcRes = checkTypes ? await runProbeTypecheck(cwd, undefined, 20_000, signal) : undefined;
		const tcFailed = Boolean(tcRes?.available && !tcRes.passed);
		const effectiveExit = bRes.exitCode === 0 && tcFailed ? 1 : bRes.exitCode;
		let formatted = bRes.formatted;
		if (tcRes?.available && !tcRes.passed && tcRes.output) {
			formatted += `\n--- tsc --noEmit diagnostics ---\n${tcRes.output}`;
		}
		return {
			exitCode: effectiveExit,
			timedOut: bRes.timedOut,
			aborted: bRes.aborted,
			durationMs: bRes.durationMs,
			stdout: bRes.stdout,
			stderr: bRes.stderr,
			typecheck: tcRes,
			browser: bRes,
			formatted,
		};
	}
	const timeoutMs = Math.min(90_000, Math.max(1_000, options.timeoutMs ?? 20_000));

	// For Node/TypeScript (.mts), placing the ephemeral file inside `cwd` when writable
	// enables native relative ESM imports (`import { X } from './src/foo'`) and TypeScript
	// execution, while unconditional cleanup in `finally` guarantees zero residue in `cwd`.
	let tmpDir: string | null = null;
	let scriptPath: string;
	const nonce = crypto.randomBytes(6).toString("hex");

	if (runtime === "node" && canWriteDirectory(cwd)) {
		scriptPath = path.join(cwd, `.pi_verify_probe_${process.pid}_${nonce}.mts`);
	} else {
		tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-qwen4-probe-"));
		const ext = runtime === "python" ? ".py" : runtime === "node" ? ".mts" : ".sh";
		scriptPath = path.join(tmpDir, `probe${ext}`);
	}

	const cleanup = () => {
		try {
			if (fs.existsSync(scriptPath)) fs.unlinkSync(scriptPath);
		} catch {
			// ignore
		}
		if (tmpDir) {
			try {
				fs.rmSync(tmpDir, { recursive: true, force: true });
			} catch {
				// ignore
			}
		}
	};

	const startedAt = Date.now();
	process.on("exit", cleanup);
	try {
		fs.writeFileSync(scriptPath, code, { encoding: "utf8", mode: 0o700 });
		const { cmd, args, env } = resolveCommand(runtime, scriptPath, cwd);

		const execPromise = spawnBoundedProcess(cmd, args, cwd, env, timeoutMs, signal);
		const tcPromise =
			runtime === "node" && checkTypes
				? runProbeTypecheck(cwd, scriptPath, Math.min(30_000, Math.max(15_000, timeoutMs)), signal)
				: Promise.resolve(undefined);

		const [execRes, tcRes] = await Promise.all([execPromise, tcPromise]);
		const totalDurationMs = Date.now() - startedAt;

		const cleanOut = truncateMiddle(execRes.stdout.trimEnd());
		const cleanErr = truncateMiddle(execRes.stderr.trimEnd());
		const tcFailed = Boolean(tcRes?.available && !tcRes.passed);
		const effectiveExitCode =
			execRes.exitCode === 0 && tcFailed ? 1 : execRes.exitCode;

		const statusLabel = execRes.aborted
			? "ABORTED"
			: execRes.timedOut
				? `TIMEOUT (${timeoutMs}ms)`
				: effectiveExitCode === 0
					? tcRes?.available
						? "PASS (exit 0, tsc --noEmit clean)"
						: "PASS (exit 0)"
					: tcFailed && execRes.exitCode === 0
						? "FAIL (runtime exit 0, but TypeScript tsc --noEmit failed)"
						: `FAIL (exit ${effectiveExitCode ?? "null"})`;

		const parts = [`[verify_probe ${runtime}] ${statusLabel} in ${totalDurationMs}ms`];
		if (cleanOut) parts.push(`--- stdout ---\n${cleanOut}`);
		if (cleanErr) parts.push(`--- stderr ---\n${cleanErr}`);
		if (tcRes?.available && !tcRes.passed && tcRes.output) {
			parts.push(`--- tsc --noEmit diagnostics ---\n${tcRes.output}`);
		}
		if (!cleanOut && !cleanErr && !(tcRes && !tcRes.passed)) {
			parts.push("(no stdout or stderr produced)");
		}

		return {
			exitCode: effectiveExitCode,
			timedOut: execRes.timedOut,
			aborted: execRes.aborted,
			durationMs: totalDurationMs,
			stdout: cleanOut,
			stderr: cleanErr,
			typecheck: tcRes,
			formatted: parts.join("\n"),
		};
	} finally {
		process.off("exit", cleanup);
		cleanup();
	}
}
