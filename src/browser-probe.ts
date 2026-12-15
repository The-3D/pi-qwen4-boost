/**
 * Zero-residue headless browser & WebGL2 visual verification runner for `pi-qwen4-boost` (v0.8.0).
 *
 * Capabilities:
 * - Automatically builds (when `package.json` has `"build"` and `dist/` is missing or stale)
 *   and serves web workspaces via an in-process static HTTP server (zero zombie `vite` daemons!).
 * - Auto-discovers Playwright or Puppeteer + cached Chromium/Chrome binaries and enables
 *   hardware EGL/ANGLE WebGL2 rendering so 3D/Canvas apps run at real GPU frame rates
 *   instead of 1-2 FPS CPU SwiftShader.
 * - Captures uncaught `pageerror`s, `console.error`s, WebGL shader compile failures, HTTP >=400
 *   asset 404s, live `requestAnimationFrame` FPS, and pixel luminance/contrast diagnostics.
 * - Executes user interaction/assertion code (`page`, `url`, `assert`, `capture(label?)`)
 *   and returns lossless 1920x1080 PNG screenshots for multimodal visual inspection.
 */

import { spawn, spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as http from "node:http";
import { createRequire } from "node:module";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const PKG_ROOT = path.resolve(THIS_DIR, "..");

export interface VisualCaptureImage {
	label: string;
	mimeType: "image/jpeg" | "image/png";
	base64: string;
	width: number;
	height: number;
}

export interface BrowserVisualMetrics {
	nonBlackPct: number;
	distinctColorBuckets: number;
	luminanceP05: number;
	luminanceP50: number;
	luminanceP95: number;
	dynamicRange: number;
}

export interface BrowserProbeResult {
	exitCode: number | null;
	timedOut: boolean;
	aborted: boolean;
	durationMs: number;
	stdout: string;
	stderr: string;
	fps: number;
	gpuRenderer: string;
	consoleErrors: string[];
	pageErrors: string[];
	shaderErrors: string[];
	httpErrors: string[];
	visualMetrics: BrowserVisualMetrics | null;
	captures: VisualCaptureImage[];
	formatted: string;
}

const MIME_TYPES: Record<string, string> = {
	".html": "text/html; charset=utf-8",
	".js": "application/javascript; charset=utf-8",
	".mjs": "application/javascript; charset=utf-8",
	".css": "text/css; charset=utf-8",
	".json": "application/json; charset=utf-8",
	".wasm": "application/wasm",
	".png": "image/png",
	".jpg": "image/jpeg",
	".jpeg": "image/jpeg",
	".webp": "image/webp",
	".svg": "image/svg+xml",
	".ico": "image/x-icon",
	".woff": "font/woff",
	".woff2": "font/woff2",
	".glb": "model/gltf-binary",
	".gltf": "model/gltf+json",
};

export function findChromiumExecutable(): string | null {
	const envCand = process.env.CHROME_BIN || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
	if (envCand && fs.existsSync(envCand)) return envCand;

	const home = os.homedir();
	const searchRoots = [
		path.join(home, ".cache", "ms-playwright"),
		path.join(home, ".cache", "puppeteer", "chrome"),
	];

	for (const root of searchRoots) {
		if (!fs.existsSync(root)) continue;
		try {
			const entries = fs.readdirSync(root).sort().reverse();
			for (const entry of entries) {
				if (!entry.startsWith("chromium-") && !entry.startsWith("linux-")) continue;
				const candidates = [
					path.join(root, entry, "chrome-linux64", "chrome"),
					path.join(root, entry, "chrome-linux", "chrome"),
				];
				for (const c of candidates) {
					if (fs.existsSync(c)) return c;
				}
			}
		} catch {
			// ignore
		}
	}

	for (const sysBin of ["/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable"]) {
		if (fs.existsSync(sysBin)) return sysBin;
	}
	return null;
}

export function resolvePlaywrightModulePath(cwd: string): string | null {
	const home = os.homedir();
	const bases = [
		cwd,
		PKG_ROOT,
		path.join(home, ".hermes", "hermes-agent"),
	];
	for (const base of bases) {
		const pkgJson = path.join(base, "package.json");
		if (!fs.existsSync(pkgJson)) continue;
		try {
			const req = createRequire(pkgJson);
			for (const modName of ["playwright", "playwright-core"]) {
				try {
					return req.resolve(modName);
				} catch {
					// try next
				}
			}
		} catch {
			// ignore
		}
	}
	return null;
}

function newestMtimeMs(dir: string, depth = 0): number {
	if (depth > 4 || !fs.existsSync(dir)) return 0;
	let newest = 0;
	try {
		for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
			if (ent.name === "node_modules" || ent.name === "dist" || ent.name === ".git") continue;
			const full = path.join(dir, ent.name);
			if (ent.isDirectory()) {
				newest = Math.max(newest, newestMtimeMs(full, depth + 1));
			} else if (ent.isFile()) {
				newest = Math.max(newest, fs.statSync(full).mtimeMs);
			}
		}
	} catch {
		// ignore
	}
	return newest;
}

function resolveStaticRootAndBuildIfNeeded(cwd: string): {
	ok: boolean;
	staticDir: string | null;
	createdTemporaryDist: boolean;
	buildError?: string;
} {
	const pkgPath = path.join(cwd, "package.json");
	const distDir = path.join(cwd, "dist");
	const distIndex = path.join(distDir, "index.html");
	const hadDistBefore = fs.existsSync(distDir);

	if (fs.existsSync(pkgPath)) {
		try {
			const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
			if (pkg?.scripts?.build) {
				const distMtime = fs.existsSync(distIndex) ? fs.statSync(distIndex).mtimeMs : 0;
				const srcNewest = Math.max(
					newestMtimeMs(path.join(cwd, "src")),
					fs.existsSync(path.join(cwd, "index.html")) ? fs.statSync(path.join(cwd, "index.html")).mtimeMs : 0,
				);
				if (!fs.existsSync(distIndex) || srcNewest > distMtime) {
					const env = {
						...process.env,
						CI: "true",
						PATH: `${path.join(os.homedir(), ".local", "bin")}:${process.env.PATH || ""}`,
					};
					const buildRes = spawnSync("npm", ["run", "build"], {
						cwd,
						env,
						encoding: "utf8",
						timeout: 90_000,
					});
					if (buildRes.status !== 0) {
						const out = `${buildRes.stdout || ""}\n${buildRes.stderr || ""}`.trim();
						return {
							ok: false,
							staticDir: null,
							createdTemporaryDist: !hadDistBefore && fs.existsSync(distDir),
							buildError: `npm run build failed (exit ${buildRes.status}):\n${out.slice(-2000)}`,
						};
					}
				}
			}
		} catch {
			// fall through to static directory search
		}
	}

	for (const candidate of [distDir, path.join(cwd, "build"), path.join(cwd, "public"), cwd]) {
		if (fs.existsSync(path.join(candidate, "index.html"))) {
			return {
				ok: true,
				staticDir: candidate,
				createdTemporaryDist: !hadDistBefore && candidate === distDir,
			};
		}
	}

	return { ok: true, staticDir: null, createdTemporaryDist: false };
}

function startInProcessStaticServer(rootDir: string): Promise<{ server: http.Server; port: number }> {
	const resolvedRoot = path.resolve(rootDir);
	return new Promise((resolve, reject) => {
		const server = http.createServer((req, res) => {
			try {
				const rawUrl = (req.url || "/").split("?")[0]!.split("#")[0]!;
				const safeRel = decodeURIComponent(rawUrl).replace(/^\/+/, "");
				let target = path.resolve(resolvedRoot, safeRel || "index.html");
				if (!target.startsWith(resolvedRoot)) {
					res.writeHead(403);
					res.end("Forbidden");
					return;
				}
				if (fs.existsSync(target) && fs.statSync(target).isDirectory()) {
					target = path.join(target, "index.html");
				}
				if (!fs.existsSync(target)) {
					if (!path.extname(target)) {
						target = path.join(resolvedRoot, "index.html");
					} else {
						res.writeHead(404);
						res.end("Not Found");
						return;
					}
				}
				const ext = path.extname(target).toLowerCase();
				res.writeHead(200, {
					"Content-Type": MIME_TYPES[ext] || "application/octet-stream",
					"Cache-Control": "no-store",
				});
				fs.createReadStream(target).pipe(res);
			} catch (err) {
				res.writeHead(500);
				res.end(String(err));
			}
		});
		server.listen(0, "127.0.0.1", () => {
			const addr = server.address();
			const port = typeof addr === "object" && addr ? addr.port : 0;
			resolve({ server, port });
		});
		server.on("error", reject);
	});
}

export async function runBrowserVisualProbe(options: {
	cwd: string;
	code: string;
	timeoutMs?: number;
	signal?: AbortSignal;
}): Promise<BrowserProbeResult> {
	const startedAt = Date.now();
	const timeoutMs = Math.min(Math.max(options.timeoutMs ?? 45_000, 5_000), 90_000);
	const pwPath = resolvePlaywrightModulePath(options.cwd);
	const chromeBin = findChromiumExecutable();

	if (!pwPath || !chromeBin) {
		const msg = `Browser probe unavailable: playwright=${pwPath ?? "missing"}, chromium=${chromeBin ?? "missing"}`;
		return {
			exitCode: 1,
			timedOut: false,
			aborted: false,
			durationMs: Date.now() - startedAt,
			stdout: "",
			stderr: msg,
			fps: 0,
			gpuRenderer: "",
			consoleErrors: [],
			pageErrors: [],
			shaderErrors: [],
			httpErrors: [],
			visualMetrics: null,
			captures: [],
			formatted: `[verify_probe runtime=browser exit=1]\n--- stderr ---\n${msg}`,
		};
	}

	const buildInfo = resolveStaticRootAndBuildIfNeeded(options.cwd);
	if (!buildInfo.ok) {
		if (buildInfo.createdTemporaryDist) {
			fs.rmSync(path.join(options.cwd, "dist"), { recursive: true, force: true });
		}
		return {
			exitCode: 1,
			timedOut: false,
			aborted: false,
			durationMs: Date.now() - startedAt,
			stdout: "",
			stderr: buildInfo.buildError || "Build failed",
			fps: 0,
			gpuRenderer: "",
			consoleErrors: [],
			pageErrors: [],
			shaderErrors: [],
			httpErrors: [],
			visualMetrics: null,
			captures: [],
			formatted: `[verify_probe runtime=browser exit=1 (build failed)]\n--- stderr ---\n${buildInfo.buildError}`,
		};
	}

	let staticSrv: { server: http.Server; port: number } | null = null;
	const tmpScript = path.join(
		os.tmpdir(),
		`.pi_browser_probe_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}.mjs`,
	);
	const tmpOutJson = `${tmpScript}.out.json`;

	try {
		let defaultUrl = "about:blank";
		if (buildInfo.staticDir) {
			staticSrv = await startInProcessStaticServer(buildInfo.staticDir);
			defaultUrl = `http://127.0.0.1:${staticSrv.port}/`;
		}

		// Write self-contained ESM runner executing inside a clean child process so timeouts/signals kill Chromium cleanly
		const runnerSource = `
import assert from "node:assert/strict";
import * as fs from "node:fs";
import { createRequire } from "node:module";

const req = createRequire(${JSON.stringify(pwPath)});
const { chromium } = req(${JSON.stringify(pwPath)});

const DEFAULT_URL = ${JSON.stringify(defaultUrl)};
const CHROME_BIN = ${JSON.stringify(chromeBin)};
const OUT_JSON = ${JSON.stringify(tmpOutJson)};

const consoleErrors = [];
const pageErrors = [];
const shaderErrors = [];
const httpErrors = [];
const captures = [];

async function launchBrowser() {
  for (const glArgs of [
    ["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=gl-egl"],
    ["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle"],
  ]) {
    try {
      return await chromium.launch({
        executablePath: CHROME_BIN,
        headless: true,
        args: [...glArgs, "--window-size=1920,1080"],
      });
    } catch {
      // fallback
    }
  }
  return await chromium.launch({ executablePath: CHROME_BIN, headless: true });
}

const browser = await launchBrowser();
let exitCode = 0;
let userError = "";
let fps = 0;
let gpuRenderer = "";
let visualMetrics = null;
let domSummary = null;

try {
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    acceptDownloads: true,
  });
  const page = await context.newPage();

  page.on("console", (msg) => {
    if (msg.type() === "error") {
      const txt = msg.text().slice(0, 400);
      consoleErrors.push(txt);
      if (/shader error|webglprogram|gl_invalid|compile_status/i.test(txt)) {
        shaderErrors.push(txt);
      }
    }
  });
  page.on("pageerror", (err) => {
    pageErrors.push(String(err?.stack || err?.message || err).slice(0, 500));
  });
  page.on("response", (res) => {
    if (res.status() >= 400 && !res.url().includes("favicon.ico")) {
      httpErrors.push(\`\${res.status()} \${res.url()}\`);
    }
  });

  async function capture(label = \`shot_\${captures.length + 1}\`) {
    if (captures.length >= 3) return captures[captures.length - 1];
    const buf = await page.screenshot({ type: "png" });
    const item = {
      label: String(label),
      mimeType: "image/png",
      base64: buf.toString("base64"),
      width: 1920,
      height: 1080,
    };
    captures.push(item);
    return item;
  }

  if (DEFAULT_URL !== "about:blank") {
    await page.goto(DEFAULT_URL, { waitUntil: "domcontentloaded", timeout: 20000 });
    await page.waitForTimeout(1400);
  }

  const url = DEFAULT_URL;
  // Execute user browser probe body
  const userFn = async ({ page, context, url, capture, assert }) => {
${options.code}
  };
  await userFn({ page, context, url, capture, assert });

  if (captures.length === 0 && page.url() !== "about:blank") {
    await capture("initial_view");
  }

  // Measure live requestAnimationFrame FPS & visual luminance stats if page is open
  if (page.url() !== "about:blank") {
    const diag = await page.evaluate(async (lastShot) => {
      const fpsVal = await new Promise((resolve) => {
        let frames = 0;
        const t0 = performance.now();
        const timer = setTimeout(() => resolve(frames), 900);
        function tick() {
          frames++;
          const dt = performance.now() - t0;
          if (dt >= 650) {
            clearTimeout(timer);
            resolve(Math.round((frames * 1000) / dt));
          } else {
            requestAnimationFrame(tick);
          }
        }
        requestAnimationFrame(tick);
      });

      const canvas = document.querySelector("canvas");
      const rect = canvas ? canvas.getBoundingClientRect() : null;
      let detectedGpu = "";
      try {
        const probeCanvas = document.createElement("canvas");
        const gl = probeCanvas.getContext("webgl2") || probeCanvas.getContext("webgl");
        if (gl) {
          const dbg = gl.getExtension("WEBGL_debug_renderer_info");
          detectedGpu = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "") : String(gl.getParameter(gl.RENDERER) || "");
          const lose = gl.getExtension("WEBGL_lose_context");
          if (lose) lose.loseContext();
        }
      } catch {}
      let metrics = null;
      if (lastShot && lastShot.base64) {
        const img = new Image();
        img.src = "data:" + (lastShot.mimeType || "image/png") + ";base64," + lastShot.base64;
        await img.decode();
        const w = 320, h = 180;
        const c = document.createElement("canvas");
        c.width = w; c.height = h;
        const ctx = c.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(img, 0, 0, w, h);
        const data = ctx.getImageData(0, 0, w, h).data;
        const total = w * h;
        const lums = new Float32Array(total);
        const buckets = new Set();
        let nonBlack = 0;
        for (let i = 0; i < total; i++) {
          const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          lums[i] = lum;
          if (lum > 12) nonBlack++;
          buckets.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3));
        }
        const sorted = Array.from(lums).sort((a, b) => a - b);
        const p05 = sorted[Math.floor(total * 0.05)];
        const p50 = sorted[Math.floor(total * 0.50)];
        const p95 = sorted[Math.floor(total * 0.95)];
        metrics = {
          nonBlackPct: Math.round((nonBlack / total) * 1000) / 10,
          distinctColorBuckets: buckets.size,
          luminanceP05: Math.round(p05 * 10) / 10,
          luminanceP50: Math.round(p50 * 10) / 10,
          luminanceP95: Math.round(p95 * 10) / 10,
          dynamicRange: Math.round((p95 - p05) * 10) / 10,
        };
      }
      return {
        fps: fpsVal,
        gpuRenderer: detectedGpu,
        canvas: rect ? { width: Math.round(rect.width), height: Math.round(rect.height) } : null,
        buttons: document.querySelectorAll("button").length,
        inputs: document.querySelectorAll("input, select, textarea").length,
        metrics,
      };
    }, captures[captures.length - 1] || null);

    fps = diag.fps || 0;
    gpuRenderer = diag.gpuRenderer || "";
    visualMetrics = diag.metrics;
    domSummary = { canvas: diag.canvas, buttons: diag.buttons, inputs: diag.inputs };
  }
} catch (err) {
  exitCode = 1;
  userError = String(err?.stack || err?.message || err);
} finally {
  await browser.close().catch(() => {});
}

fs.writeFileSync(
  OUT_JSON,
  JSON.stringify({
    exitCode,
    userError,
    fps,
    gpuRenderer,
    domSummary,
    consoleErrors,
    pageErrors,
    shaderErrors,
    httpErrors,
    visualMetrics,
    captures,
  }),
  "utf8",
);
process.exit(exitCode);
`;
		fs.writeFileSync(tmpScript, runnerSource, "utf8");

		const childRes = await new Promise<{
			exitCode: number | null;
			timedOut: boolean;
			aborted: boolean;
			stdout: string;
			stderr: string;
		}>((resolve) => {
			let stdout = "";
			let stderr = "";
			let timedOut = false;
			let aborted = false;

			const child = spawn(process.execPath, ["--no-warnings", tmpScript], {
				cwd: options.cwd,
				env: {
					...process.env,
					CI: "true",
					PATH: `${path.join(os.homedir(), ".local", "bin")}:${process.env.PATH || ""}`,
				},
				stdio: ["ignore", "pipe", "pipe"],
				detached: true,
			});

			const killGroup = (sig: NodeJS.Signals) => {
				try {
					if (child.pid) process.kill(-child.pid, sig);
				} catch {
					try {
						child.kill(sig);
					} catch {
						// ignore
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
			if (options.signal) {
				if (options.signal.aborted) onAbort();
				else options.signal.addEventListener("abort", onAbort, { once: true });
			}

			child.stdout?.setEncoding("utf8");
			child.stderr?.setEncoding("utf8");
			child.stdout?.on("data", (c: string) => {
				if (stdout.length < 24_000) stdout += c;
			});
			child.stderr?.on("data", (c: string) => {
				if (stderr.length < 24_000) stderr += c;
			});
			child.on("close", (code) => {
				clearTimeout(timer);
				if (options.signal) options.signal.removeEventListener("abort", onAbort);
				resolve({ exitCode: code, timedOut, aborted, stdout, stderr });
			});
		});

		const durationMs = Date.now() - startedAt;
		let parsed: {
			exitCode: number;
			userError: string;
			fps: number;
			gpuRenderer?: string;
			domSummary: { canvas: { width: number; height: number } | null; buttons: number; inputs: number } | null;
			consoleErrors: string[];
			pageErrors: string[];
			shaderErrors: string[];
			httpErrors: string[];
			visualMetrics: BrowserVisualMetrics | null;
			captures: VisualCaptureImage[];
		} | null = null;

		if (fs.existsSync(tmpOutJson)) {
			try {
				parsed = JSON.parse(fs.readFileSync(tmpOutJson, "utf8"));
			} catch {
				parsed = null;
			}
		}

		const fps = parsed?.fps ?? 0;
		const gpuRenderer = parsed?.gpuRenderer ?? "";
		const consoleErrors = parsed?.consoleErrors ?? [];
		const pageErrors = parsed?.pageErrors ?? [];
		const shaderErrors = parsed?.shaderErrors ?? [];
		const httpErrors = parsed?.httpErrors ?? [];
		const visualMetrics = parsed?.visualMetrics ?? null;
		const captures = parsed?.captures ?? [];
		const effectiveExit =
			childRes.timedOut || childRes.aborted
				? 1
				: parsed
					? parsed.exitCode || (pageErrors.length > 0 || shaderErrors.length > 0 ? 1 : 0)
					: childRes.exitCode;

		const lines: string[] = [];
		lines.push(
			`[verify_probe runtime=browser exit=${effectiveExit} duration=${durationMs}ms fps=${fps} captures=${captures.length}]`,
		);
		if (parsed?.domSummary) {
			lines.push(
				`DOM/Viewport: canvas=${parsed.domSummary.canvas ? `${parsed.domSummary.canvas.width}x${parsed.domSummary.canvas.height}` : "none"}, buttons=${parsed.domSummary.buttons}, inputs=${parsed.domSummary.inputs}`,
			);
		}
		if (gpuRenderer) {
			const isHeadlessOrIntegratedAdapter = /swiftshader|llvmpipe|amd radeon graphics|uhd graphics|iris|mesa/i.test(gpuRenderer);
			const hwNote = isHeadlessOrIntegratedAdapter
				? " (headless integrated/software test adapter — runs ~15x-50x slower than discrete desktop GPUs; size geometry, shaders, shadows & instanced prop density for the specification's target hardware rather than starving visual richness to chase 60 FPS on this test adapter)"
				: "";
			lines.push(`WebGL Adapter: ${gpuRenderer}${hwNote}`);
		}
		if (visualMetrics) {
			lines.push(
				`Visual Telemetry: nonBlack=${visualMetrics.nonBlackPct}%, colorBuckets=${visualMetrics.distinctColorBuckets}, luminance(p05=${visualMetrics.luminanceP05}, p50=${visualMetrics.luminanceP50}, p95=${visualMetrics.luminanceP95})`,
			);
		}
		if (fps > 0 && fps < 2) {
			lines.push(
				`[Browser Stall Warning] Render loop measured < 2 FPS (${fps} FPS). Check for synchronous main-thread blocking inside requestAnimationFrame.`,
			);
		}
		if (visualMetrics && visualMetrics.luminanceP50 < 22 && visualMetrics.nonBlackPct < 45) {
			lines.push(
				`[Visual Exposure Warning] Scene median luminance is very dark (p50=${visualMetrics.luminanceP50}, nonBlack=${visualMetrics.nonBlackPct}%). Check ambient/hemisphere fill lighting, camera framing, or uninitialized shaders.`,
			);
		}
		if (pageErrors.length > 0 || shaderErrors.length > 0 || consoleErrors.length > 0 || httpErrors.length > 0) {
			lines.push(
				`Runtime Errors: pageErrors=${pageErrors.length}, shaderErrors=${shaderErrors.length}, consoleErrors=${consoleErrors.length}, httpErrors=${httpErrors.length}`,
			);
			for (const e of [...shaderErrors, ...pageErrors, ...consoleErrors, ...httpErrors].slice(0, 8)) {
				lines.push(`  - ${e}`);
			}
		}
		if (childRes.stdout.trim()) {
			lines.push(`--- stdout ---\n${childRes.stdout.trim().slice(0, 8000)}`);
		}
		const combinedErr = [parsed?.userError || "", childRes.stderr.trim()].filter(Boolean).join("\n");
		if (combinedErr) {
			lines.push(`--- stderr ---\n${combinedErr.slice(0, 6000)}`);
		}
		if (captures.length > 0) {
			lines.push(`Captured Screenshots: ${captures.map((c) => c.label).join(", ")} (attached as image block(s) when model supports vision)`);
		}

		return {
			exitCode: effectiveExit,
			timedOut: childRes.timedOut,
			aborted: childRes.aborted,
			durationMs,
			stdout: childRes.stdout,
			stderr: combinedErr,
			fps,
			gpuRenderer,
			consoleErrors,
			pageErrors,
			shaderErrors,
			httpErrors,
			visualMetrics,
			captures,
			formatted: lines.join("\n"),
		};
	} finally {
		if (staticSrv) {
			await new Promise<void>((r) => staticSrv!.server.close(() => r()));
		}
		try {
			fs.rmSync(tmpScript, { force: true });
			fs.rmSync(tmpOutJson, { force: true });
		} catch {
			// ignore
		}
		// Clean up dist/ ONLY if we created it temporarily AND .gitignore does not ignore dist
		if (buildInfo.createdTemporaryDist) {
			const giPath = path.join(options.cwd, ".gitignore");
			const giText = fs.existsSync(giPath) ? fs.readFileSync(giPath, "utf8") : "";
			if (!/\bdist\/?\b/.test(giText)) {
				fs.rmSync(path.join(options.cwd, "dist"), { recursive: true, force: true });
			}
		}
	}
}
