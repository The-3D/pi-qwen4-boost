import { spawn } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

export type ProbeRuntime = "python" | "node" | "bash";

export interface ProbeOptions {
	runtime: ProbeRuntime;
	code: string;
	cwd: string;
	timeoutMs?: number;
	signal?: AbortSignal;
}

export interface ProbeResult {
	exitCode: number | null;
	timedOut: boolean;
	aborted: boolean;
	durationMs: number;
	stdout: string;
	stderr: string;
	formatted: string;
}

const MAX_OUTPUT_CHARS = 12000;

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

function resolveCommand(
	runtime: ProbeRuntime,
	scriptPath: string,
	cwd: string,
): { cmd: string; args: string[]; env: NodeJS.ProcessEnv } {
	const env: NodeJS.ProcessEnv = {
		...process.env,
		PI_PROBE_CWD: cwd,
	};

	if (runtime === "python") {
		const existingPyPath = process.env.PYTHONPATH;
		env.PYTHONPATH = existingPyPath ? `${cwd}${path.delimiter}${existingPyPath}` : cwd;
		env.PYTHONDONTWRITEBYTECODE = "1";
		const venvPy = path.join(cwd, ".venv", "bin", "python");
		const cmd = fs.existsSync(venvPy) ? venvPy : "python3";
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
		return { cmd: process.execPath, args: [scriptPath], env };
	}

	return { cmd: "bash", args: [scriptPath], env };
}

export async function runEphemeralProbe(options: ProbeOptions): Promise<ProbeResult> {
	const { runtime, code, cwd, signal } = options;
	const timeoutMs = Math.min(90_000, Math.max(1_000, options.timeoutMs ?? 20_000));

	// For Node/TypeScript (.mts), placing the ephemeral file inside `cwd` when writable
	// enables native relative ESM imports (`import { X } from './src/foo.ts'`) and TypeScript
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

		return await new Promise<ProbeResult>((resolve) => {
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

				const durationMs = Date.now() - startedAt;
				const cleanOut = truncateMiddle(stdout.trimEnd());
				const cleanErr = truncateMiddle(stderr.trimEnd());
				const statusLabel = aborted
					? "ABORTED"
					: timedOut
						? `TIMEOUT (${timeoutMs}ms)`
						: exitCode === 0
							? "PASS (exit 0)"
							: `FAIL (exit ${exitCode ?? "null"})`;

				const parts = [`[verify_probe ${runtime}] ${statusLabel} in ${durationMs}ms`];
				if (cleanOut) parts.push(`--- stdout ---\n${cleanOut}`);
				if (cleanErr) parts.push(`--- stderr ---\n${cleanErr}`);
				if (!cleanOut && !cleanErr) parts.push("(no stdout or stderr produced)");

				resolve({
					exitCode,
					timedOut,
					aborted,
					durationMs,
					stdout: cleanOut,
					stderr: cleanErr,
					formatted: parts.join("\n"),
				});
			};

			child.on("error", (err) => finish(null, `Failed to start ${cmd}: ${err.message}`));
			child.on("close", (exitCode) => finish(exitCode));
		});
	} finally {
		process.off("exit", cleanup);
		cleanup();
	}
}
