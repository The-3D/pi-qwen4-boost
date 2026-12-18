/**
 * Zero-residue headless browser & WebGL2 visual verification runner for `pi-qwen4-boost` (v0.10.0).
 *
 * Capabilities:
 * - Automatically builds (when `package.json` has `"build"` and `dist/` is missing or stale)
 *   and serves web workspaces via an in-process static HTTP server (zero zombie `vite` daemons!).
 * - Auto-discovers Playwright or Puppeteer + cached Chromium/Chrome binaries and enables
 *   hardware EGL/ANGLE WebGL2 rendering so 3D/Canvas apps run at real GPU frame rates
 *   instead of 1-2 FPS CPU SwiftShader.
 * - Captures uncaught `pageerror`s, `console.error`s, WebGL shader compile failures, HTTP >=400
 *   asset 404s, live `requestAnimationFrame` FPS, and pixel luminance/contrast diagnostics.
 * - Executes user interaction/assertion code (`page`, `url`, `assert`, `capture(label?, opts?)`,
 *   `sampleTransect(x1, y1, x2, y2, opts?)`) with native-pixel zoomed ROI crops (`clip` / `selector`)
 *   and quantitative pixel-gradient / seam-sharpness measurements.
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

export interface VisualCaptureClip {
	x: number;
	y: number;
	width: number;
	height: number;
}

export interface VisualCaptureImage {
	label: string;
	mimeType: "image/jpeg" | "image/png";
	base64: string;
	width: number;
	height: number;
	clip?: VisualCaptureClip;
}

export interface BrowserPixelTransectSample {
	index: number;
	t: number;
	x: number;
	y: number;
	r: number;
	g: number;
	b: number;
	luminance: number;
	stepRgbDelta: number;
	progress: number;
}

export interface BrowserPixelTransectResult {
	label: string;
	from: { x: number; y: number };
	to: { x: number; y: number };
	lengthPx: number;
	steps: number;
	stepPitchPx: number;
	bandRadius: number;
	startRgb: [number, number, number];
	endRgb: [number, number, number];
	endpointRgbDistance: number;
	maxRgbSpan: number;
	maxStepRgbDelta: number;
	maxStepRgbPerPx: number;
	meanStepRgbDelta: number;
	p95StepRgbDelta: number;
	sharpnessRatio: number;
	transitionWidthPx: number;
	regime: "uniform" | "smooth" | "moderate" | "sharp";
	maxJumpAt: { x: number; y: number; t: number };
	samples: BrowserPixelTransectSample[];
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
	transects: BrowserPixelTransectResult[];
	formatted: string;
}

const COMPUTE_PIXEL_TRANSECT_JS = String.raw`function computePixelTransectCore(rawPoints, meta = {}) {
	const n = Array.isArray(rawPoints) ? rawPoints.length : 0;
	const label = (meta && meta.label) || "transect";
	const bandRadius = Math.max(0, Math.round((meta && meta.bandRadius) ?? 1));
	if (n === 0) {
		return {
			label,
			from: (meta && meta.from) || { x: 0, y: 0 },
			to: (meta && meta.to) || { x: 0, y: 0 },
			lengthPx: 0,
			steps: 0,
			stepPitchPx: 0,
			bandRadius,
			startRgb: [0, 0, 0],
			endRgb: [0, 0, 0],
			endpointRgbDistance: 0,
			maxRgbSpan: 0,
			maxStepRgbDelta: 0,
			maxStepRgbPerPx: 0,
			meanStepRgbDelta: 0,
			p95StepRgbDelta: 0,
			sharpnessRatio: 0,
			transitionWidthPx: 0,
			regime: "uniform",
			maxJumpAt: { x: 0, y: 0, t: 0 },
			samples: [],
		};
	}

	const first = rawPoints[0];
	const last = rawPoints[n - 1];
	const from = (meta && meta.from) || { x: Math.round(first.x * 10) / 10, y: Math.round(first.y * 10) / 10 };
	const to = (meta && meta.to) || { x: Math.round(last.x * 10) / 10, y: Math.round(last.y * 10) / 10 };
	const totalLen = Math.hypot(to.x - from.x, to.y - from.y);
	const stepPitchPx = n > 1 ? totalLen / (n - 1) : 0;

	const startRgb = [
		Math.round(first.r * 10) / 10,
		Math.round(first.g * 10) / 10,
		Math.round(first.b * 10) / 10,
	];
	const endRgb = [
		Math.round(last.r * 10) / 10,
		Math.round(last.g * 10) / 10,
		Math.round(last.b * 10) / 10,
	];
	const endpointDist = Math.hypot(last.r - first.r, last.g - first.g, last.b - first.b);

	let peakIdx = n - 1;
	let maxSpanFromStart = 0;
	for (let i = 0; i < n; i++) {
		const p = rawPoints[i];
		const d = Math.hypot(p.r - first.r, p.g - first.g, p.b - first.b);
		if (d > maxSpanFromStart) {
			maxSpanFromStart = d;
			peakIdx = i;
		}
	}
	let maxPairwiseSpan = maxSpanFromStart;
	const peakPt = rawPoints[peakIdx];
	for (let i = 0; i < n; i++) {
		const p = rawPoints[i];
		const d = Math.hypot(p.r - peakPt.r, p.g - peakPt.g, p.b - peakPt.b);
		if (d > maxPairwiseSpan) maxPairwiseSpan = d;
	}

	const usePeakRef = endpointDist < Math.max(12, 0.35 * maxSpanFromStart) && maxSpanFromStart >= 10 && peakIdx > 0;
	const targetPt = usePeakRef ? peakPt : last;
	const evalEndIdx = usePeakRef ? peakIdx : n - 1;
	const refDx = targetPt.r - first.r;
	const refDy = targetPt.g - first.g;
	const refDz = targetPt.b - first.b;
	const refLenSq = refDx * refDx + refDy * refDy + refDz * refDz;
	const referenceSpan = Math.max(endpointDist, maxPairwiseSpan);

	const stepDeltas = [];
	let maxStepRgbDelta = 0;
	let maxJumpIdx = 0;
	const rawProgress = new Array(n).fill(0);
	const samples = [];

	for (let i = 0; i < n; i++) {
		const p = rawPoints[i];
		const t = n > 1 ? i / (n - 1) : 0;
		const lum = 0.2126 * p.r + 0.7152 * p.g + 0.0722 * p.b;
		let stepDelta = 0;
		if (i > 0) {
			const prev = rawPoints[i - 1];
			stepDelta = Math.hypot(p.r - prev.r, p.g - prev.g, p.b - prev.b);
			stepDeltas.push(stepDelta);
			if (stepDelta > maxStepRgbDelta) {
				maxStepRgbDelta = stepDelta;
				maxJumpIdx = i;
			}
		}
		const prog =
			refLenSq > 1e-6
				? Math.max(0, Math.min(1, ((p.r - first.r) * refDx + (p.g - first.g) * refDy + (p.b - first.b) * refDz) / refLenSq))
				: 0;
		rawProgress[i] = prog;
		samples.push({
			index: i,
			t: Math.round(t * 1000) / 1000,
			x: Math.round(p.x * 10) / 10,
			y: Math.round(p.y * 10) / 10,
			r: Math.round(p.r * 10) / 10,
			g: Math.round(p.g * 10) / 10,
			b: Math.round(p.b * 10) / 10,
			luminance: Math.round(lum * 10) / 10,
			stepRgbDelta: Math.round(stepDelta * 100) / 100,
			progress: Math.round(prog * 1000) / 1000,
		});
	}

	// 3-tap median filter rejects isolated 1-sample texture grain spikes while preserving 1-step Heaviside edges
	const medProg = new Array(n).fill(0);
	for (let i = 0; i < n; i++) {
		const a = rawProgress[Math.max(0, i - 1)];
		const b = rawProgress[i];
		const c = rawProgress[Math.min(n - 1, i + 1)];
		medProg[i] = a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
	}

	let transitionWidthPx = 0;
	if (referenceSpan >= 10 && evalEndIdx >= 1 && stepPitchPx > 0) {
		let midIdx = -1;
		for (let i = 1; i <= evalEndIdx; i++) {
			if ((medProg[i - 1] <= 0.5 && medProg[i] >= 0.5) || (medProg[i - 1] >= 0.5 && medProg[i] <= 0.5)) {
				if (midIdx < 0 || samples[i].stepRgbDelta > samples[midIdx].stepRgbDelta) {
					midIdx = i;
				}
			}
		}
		if (midIdx < 0) {
			let bestDist = Infinity;
			for (let i = 0; i <= evalEndIdx; i++) {
				const d = Math.abs(medProg[i] - 0.5);
				if (d < bestDist) {
					bestDist = d;
					midIdx = i;
				}
			}
		}

		let pos10 = 0;
		let found10 = false;
		for (let i = midIdx; i >= 1; i--) {
			const pPrev = medProg[i - 1];
			const pCur = medProg[i];
			if (pPrev <= 0.1) {
				const frac = pCur > pPrev ? Math.max(0, Math.min(1, (0.1 - pPrev) / (pCur - pPrev))) : 0;
				pos10 = i - 1 + frac;
				found10 = true;
				break;
			}
		}
		if (!found10) pos10 = 0;

		let pos90 = evalEndIdx;
		let found90 = false;
		for (let i = Math.max(1, midIdx); i <= evalEndIdx; i++) {
			const pPrev = medProg[i - 1];
			const pCur = medProg[i];
			if (pCur >= 0.9) {
				const frac = pCur > pPrev ? Math.max(0, Math.min(1, (0.9 - pPrev) / (pCur - pPrev))) : 1;
				pos90 = i - 1 + frac;
				found90 = true;
				break;
			}
		}
		if (!found90) pos90 = evalEndIdx;

		transitionWidthPx = Math.max(0, (pos90 - pos10) * stepPitchPx);
	}

	const meanStep =
		stepDeltas.length > 0 ? stepDeltas.reduce((acc, v) => acc + v, 0) / stepDeltas.length : 0;
	const sortedSteps = [...stepDeltas].sort((a, b) => a - b);
	const p95Step =
		sortedSteps.length > 0
			? sortedSteps[Math.min(sortedSteps.length - 1, Math.floor(sortedSteps.length * 0.95))]
			: 0;
	const sharpnessRatio =
		referenceSpan >= 10 ? Math.min(1, maxStepRgbDelta / Math.max(1, referenceSpan)) : 0;
	const maxStepRgbPerPx = stepPitchPx > 1e-6 ? maxStepRgbDelta / stepPitchPx : maxStepRgbDelta;

	let regime;
	if (referenceSpan < 10) {
		regime = "uniform";
	} else if (sharpnessRatio >= 0.35 || transitionWidthPx < Math.max(6, stepPitchPx * 1.6)) {
		regime = "sharp";
	} else if (sharpnessRatio >= 0.16 || transitionWidthPx < 22) {
		regime = "moderate";
	} else {
		regime = "smooth";
	}

	const jumpSample = samples[maxJumpIdx] || samples[0];
	return {
		label,
		from,
		to,
		lengthPx: Math.round(totalLen * 10) / 10,
		steps: n,
		stepPitchPx: Math.round(stepPitchPx * 100) / 100,
		bandRadius,
		startRgb,
		endRgb,
		endpointRgbDistance: Math.round(endpointDist * 10) / 10,
		maxRgbSpan: Math.round(referenceSpan * 10) / 10,
		maxStepRgbDelta: Math.round(maxStepRgbDelta * 10) / 10,
		maxStepRgbPerPx: Math.round(maxStepRgbPerPx * 100) / 100,
		meanStepRgbDelta: Math.round(meanStep * 10) / 10,
		p95StepRgbDelta: Math.round(p95Step * 10) / 10,
		sharpnessRatio: Math.round(sharpnessRatio * 1000) / 1000,
		transitionWidthPx: Math.round(transitionWidthPx * 10) / 10,
		regime,
		maxJumpAt: { x: jumpSample.x, y: jumpSample.y, t: jumpSample.t },
		samples,
	};
}`;

const computePixelTransectCoreFn = new Function(`return (${COMPUTE_PIXEL_TRANSECT_JS});`)() as (
	rawPoints: ReadonlyArray<{ x: number; y: number; r: number; g: number; b: number }>,
	meta?: {
		label?: string;
		from?: { x: number; y: number };
		to?: { x: number; y: number };
		bandRadius?: number;
	},
) => BrowserPixelTransectResult;

export function computePixelTransectMetrics(
	rawPoints: ReadonlyArray<{ x: number; y: number; r: number; g: number; b: number }>,
	meta: {
		label?: string;
		from?: { x: number; y: number };
		to?: { x: number; y: number };
		bandRadius?: number;
	} = {},
): BrowserPixelTransectResult {
	return computePixelTransectCoreFn(rawPoints, meta);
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

export function buildWebGlLaunchArgCandidates(platform: NodeJS.Platform = process.platform): string[][] {
	if (platform === "win32") {
		return [
			["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=d3d11"],
			["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=d3d11on12"],
			["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=gl"],
			[
				"--enable-webgl",
				"--ignore-gpu-blocklist",
				"--use-gl=angle",
				"--use-angle=swiftshader",
				"--enable-unsafe-swiftshader",
			],
			["--enable-webgl", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"],
		];
	}
	if (platform === "darwin") {
		return [
			["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=metal"],
			["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=gl"],
			[
				"--enable-webgl",
				"--ignore-gpu-blocklist",
				"--use-gl=angle",
				"--use-angle=swiftshader",
				"--enable-unsafe-swiftshader",
			],
			["--enable-webgl", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"],
		];
	}
	return [
		["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=gl-egl"],
		[
			"--enable-webgl",
			"--ignore-gpu-blocklist",
			"--ozone-platform=headless",
			"--use-gl=angle",
			"--use-angle=gl-egl",
		],
		["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=gl"],
		["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=egl"],
		[
			"--enable-webgl",
			"--ignore-gpu-blocklist",
			"--use-gl=angle",
			"--use-angle=vulkan",
			"--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE",
		],
		[
			"--enable-webgl",
			"--ignore-gpu-blocklist",
			"--use-gl=angle",
			"--use-angle=swiftshader",
			"--enable-unsafe-swiftshader",
		],
		["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"],
	];
}

export function findChromiumExecutable(pwPath?: string | null): string | null {
	const envCand = process.env.CHROME_BIN || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
	if (envCand && fs.existsSync(envCand)) return envCand;

	if (pwPath) {
		try {
			const req = createRequire(pwPath);
			const pwMod = req(pwPath) as { chromium?: { executablePath?: () => string } };
			const pwExe = pwMod?.chromium?.executablePath?.();
			if (typeof pwExe === "string" && pwExe && fs.existsSync(pwExe)) {
				return pwExe;
			}
		} catch {
			// fall through to cache & system binary discovery
		}
	}

	const home = os.homedir();
	const localAppData = process.env.LOCALAPPDATA || path.join(home, "AppData", "Local");
	const searchRoots = [
		process.env.PLAYWRIGHT_BROWSERS_PATH || "",
		path.join(home, ".cache", "ms-playwright"),
		path.join(home, "Library", "Caches", "ms-playwright"),
		path.join(localAppData, "ms-playwright"),
		path.join(home, ".cache", "puppeteer", "chrome"),
	].filter(Boolean);

	for (const root of searchRoots) {
		if (!fs.existsSync(root)) continue;
		try {
			const entries = fs.readdirSync(root).sort().reverse();
			for (const entry of entries) {
				if (
					!entry.startsWith("chromium-") &&
					!entry.startsWith("chromium_headless_shell-") &&
					!entry.startsWith("linux-") &&
					!entry.startsWith("win64-") &&
					!entry.startsWith("mac")
				) {
					continue;
				}
				const candidates = [
					path.join(root, entry, "chrome-linux64", "chrome"),
					path.join(root, entry, "chrome-linux", "chrome"),
					path.join(root, entry, "chrome-headless-shell-linux64", "chrome-headless-shell"),
					path.join(root, entry, "chrome-win64", "chrome.exe"),
					path.join(root, entry, "chrome-win", "chrome.exe"),
					path.join(root, entry, "chrome-headless-shell-win64", "chrome-headless-shell.exe"),
					path.join(
						root,
						entry,
						"chrome-mac-arm64",
						"Google Chrome for Testing.app",
						"Contents",
						"MacOS",
						"Google Chrome for Testing",
					),
					path.join(
						root,
						entry,
						"chrome-mac",
						"Google Chrome for Testing.app",
						"Contents",
						"MacOS",
						"Google Chrome for Testing",
					),
					path.join(root, entry, "chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium"),
				];
				for (const c of candidates) {
					if (fs.existsSync(c)) return c;
				}
			}
		} catch {
			// ignore
		}
	}

	const progFiles = process.env.PROGRAMFILES || "C:\\Program Files";
	const progFilesX86 = process.env["PROGRAMFILES(X86)"] || "C:\\Program Files (x86)";
	const sysBins = [
		"/usr/bin/chromium",
		"/usr/bin/chromium-browser",
		"/usr/bin/google-chrome",
		"/usr/bin/google-chrome-stable",
		"/snap/bin/chromium",
		"/usr/bin/microsoft-edge",
		"/usr/bin/brave-browser",
		"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
		"/Applications/Chromium.app/Contents/MacOS/Chromium",
		"/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
		path.join(progFiles, "Google", "Chrome", "Application", "chrome.exe"),
		path.join(progFilesX86, "Google", "Chrome", "Application", "chrome.exe"),
		path.join(localAppData, "Google", "Chrome", "Application", "chrome.exe"),
		path.join(progFilesX86, "Microsoft", "Edge", "Application", "msedge.exe"),
		path.join(progFiles, "Microsoft", "Edge", "Application", "msedge.exe"),
	];
	for (const sysBin of sysBins) {
		if (fs.existsSync(sysBin)) return sysBin;
	}
	return null;
}

export function resolvePlaywrightModulePath(cwd: string): string | null {
	const home = os.homedir();
	const execDir = path.dirname(process.execPath);
	const appData = process.env.APPDATA || path.join(home, "AppData", "Roaming");
	const bases = [
		cwd,
		PKG_ROOT,
		path.join(home, ".pi", "agent"),
		path.join(home, ".pi"),
		path.join(home, ".hermes", "hermes-agent"),
	];
	for (const base of bases) {
		const pkgJson = path.join(base, "package.json");
		if (!fs.existsSync(pkgJson)) continue;
		try {
			const req = createRequire(pkgJson);
			for (const modName of ["playwright", "playwright-core", "@playwright/test"]) {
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

	// Also check global node_modules installations (nvm / system / Windows npm global)
	const globalNodeModules = [
		...(process.env.NODE_PATH ? process.env.NODE_PATH.split(path.delimiter) : []),
		path.resolve(execDir, "..", "lib", "node_modules"),
		path.resolve(execDir, "node_modules"),
		path.join(appData, "npm", "node_modules"),
		"/usr/local/lib/node_modules",
		"/usr/lib/node_modules",
	].filter(Boolean);
	for (const nmDir of globalNodeModules) {
		for (const modName of ["playwright", "playwright-core"]) {
			const candDir = path.join(nmDir, modName);
			const candPkg = path.join(candDir, "package.json");
			if (fs.existsSync(candPkg)) {
				try {
					const req = createRequire(candPkg);
					return req.resolve(candDir);
				} catch {
					// try next
				}
			}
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
						PATH: `${path.join(os.homedir(), ".local", "bin")}${path.delimiter}${process.env.PATH || ""}`,
					};
					const buildRes = spawnSync(process.platform === "win32" ? "npm.cmd" : "npm", ["run", "build"], {
						cwd,
						env,
						encoding: "utf8",
						timeout: 90_000,
						shell: process.platform === "win32",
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
	glArgCandidates?: string[][];
}): Promise<BrowserProbeResult> {
	const startedAt = Date.now();
	const timeoutMs = Math.min(Math.max(options.timeoutMs ?? 45_000, 5_000), 90_000);
	const pwPath = resolvePlaywrightModulePath(options.cwd);
	const chromeBin = findChromiumExecutable(pwPath);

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
			transects: [],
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
			transects: [],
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

		const glCandidates =
			Array.isArray(options.glArgCandidates) && options.glArgCandidates.length > 0
				? options.glArgCandidates
				: buildWebGlLaunchArgCandidates(process.platform);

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
const GL_ARG_CANDIDATES = ${JSON.stringify(glCandidates)};

const consoleErrors = [];
const pageErrors = [];
const shaderErrors = [];
const httpErrors = [];
const captures = [];
const rawTransects = [];

function readPngDimensions(buf, fallbackW, fallbackH) {
  if (buf && buf.length >= 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
  }
  return { width: fallbackW, height: fallbackH };
}

function clampViewportClip(rawClip, vpW = 1920, vpH = 1080) {
  if (!rawClip || typeof rawClip !== "object") return undefined;
  const x = Math.max(0, Math.min(vpW - 16, Math.round(Number(rawClip.x) || 0)));
  const y = Math.max(0, Math.min(vpH - 16, Math.round(Number(rawClip.y) || 0)));
  const width = Math.max(16, Math.min(vpW - x, Math.round(Number(rawClip.width) || vpW - x)));
  const height = Math.max(16, Math.min(vpH - y, Math.round(Number(rawClip.height) || vpH - y)));
  return { x, y, width, height };
}

async function probeWebGlInBrowser(browserInstance) {
  let ctx = null;
  try {
    ctx = await browserInstance.newContext({ viewport: { width: 64, height: 64 } });
    const p = await ctx.newPage();
    const res = await p.evaluate(() => {
      const c = document.createElement("canvas");
      const gl2 = c.getContext("webgl2");
      const gl = gl2 || c.getContext("webgl");
      if (!gl) return { ok: false, webgl2: false, renderer: "", isSoftware: false };
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      const renderer = dbg
        ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "")
        : String(gl.getParameter(gl.RENDERER) || "");
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
      const isSoftware = /swiftshader|llvmpipe|softpipe|software/i.test(renderer);
      return { ok: true, webgl2: Boolean(gl2), renderer, isSoftware };
    });
    await ctx.close().catch(() => {});
    return res;
  } catch {
    if (ctx) await ctx.close().catch(() => {});
    return { ok: false, webgl2: false, renderer: "", isSoftware: false };
  }
}

async function launchBrowser() {
  let softwareFallbackBrowser = null;
  let softwareFallbackRenderer = "";
  for (const glArgs of GL_ARG_CANDIDATES) {
    let candBrowser = null;
    try {
      candBrowser = await chromium.launch({
        executablePath: CHROME_BIN,
        headless: true,
        args: [...glArgs, "--window-size=1920,1080"],
      });
      // Verify WebGL context creation actually works (chromium.launch does NOT throw when an ANGLE backend fails!)
      const check = await probeWebGlInBrowser(candBrowser);
      if (check.ok && !check.isSoftware) {
        if (softwareFallbackBrowser) {
          await softwareFallbackBrowser.close().catch(() => {});
          softwareFallbackBrowser = null;
        }
        return { browser: candBrowser, initialRenderer: check.renderer };
      }
      if (check.ok && check.isSoftware) {
        if (!softwareFallbackBrowser) {
          softwareFallbackBrowser = candBrowser;
          softwareFallbackRenderer = check.renderer;
          candBrowser = null;
        } else {
          await candBrowser.close().catch(() => {});
        }
        continue;
      }
      await candBrowser.close().catch(() => {});
    } catch {
      if (candBrowser) await candBrowser.close().catch(() => {});
    }
  }
  if (softwareFallbackBrowser) {
    return { browser: softwareFallbackBrowser, initialRenderer: softwareFallbackRenderer };
  }
  const plain = await chromium.launch({ executablePath: CHROME_BIN, headless: true });
  return { browser: plain, initialRenderer: "" };
}

const launched = await launchBrowser();
const browser = launched.browser;
let exitCode = 0;
let userError = "";
let fps = 0;
let gpuRenderer = launched.initialRenderer || "";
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

  async function resolveCaptureClip(options) {
    if (!options) return undefined;
    if (typeof options === "string") {
      if (options === "center") return { x: 720, y: 300, width: 480, height: 480 };
      if (options === "center-tight") return { x: 800, y: 380, width: 320, height: 320 };
      const box = await page.locator(options).first().boundingBox().catch(() => null);
      return box ? clampViewportClip(box) : undefined;
    }
    if (typeof options === "object") {
      if (options.clip === "center") return { x: 720, y: 300, width: 480, height: 480 };
      if (options.clip === "center-tight") return { x: 800, y: 380, width: 320, height: 320 };
      if (typeof options.clip === "string") {
        const box = await page.locator(options.clip).first().boundingBox().catch(() => null);
        return box ? clampViewportClip(box) : undefined;
      }
      if (options.clip && typeof options.clip === "object") {
        return clampViewportClip(options.clip);
      }
      if (typeof options.selector === "string" && options.selector.trim()) {
        const box = await page.locator(options.selector.trim()).first().boundingBox().catch(() => null);
        return box ? clampViewportClip(box) : undefined;
      }
      if (typeof options.x === "number" && typeof options.y === "number" && typeof options.width === "number" && typeof options.height === "number") {
        return clampViewportClip(options);
      }
    }
    return undefined;
  }

  async function capture(label = \`shot_\${captures.length + 1}\`, options = undefined) {
    if (captures.length >= 4) return captures[captures.length - 1];
    const clip = await resolveCaptureClip(options);
    const buf = await page.screenshot(clip ? { type: "png", clip } : { type: "png" });
    const dims = readPngDimensions(buf, clip ? clip.width : 1920, clip ? clip.height : 1080);
    const item = {
      label: String(label),
      mimeType: "image/png",
      base64: buf.toString("base64"),
      width: dims.width,
      height: dims.height,
      ...(clip ? { clip } : {}),
    };
    captures.push(item);
    return item;
  }

  const computeTransectFn = ${COMPUTE_PIXEL_TRANSECT_JS};

  async function sampleTransect(x1, y1, x2, y2, options = {}) {
    const steps = Math.max(8, Math.min(512, Math.round(Number(options?.steps) || 64)));
    const bandRadius = Math.max(0, Math.min(16, Math.round(options?.bandRadius ?? 1)));
    const label = String(options?.label || \`transect_\${rawTransects.length + 1}\`);
    const shotBuf = await page.screenshot({ type: "png" });
    const b64 = shotBuf.toString("base64");
    const rawPoints = await page.evaluate(
      async ({ b64, x1, y1, x2, y2, steps, bandRadius }) => {
        const img = new Image();
        img.src = "data:image/png;base64," + b64;
        await img.decode();
        const w = img.naturalWidth || 1920;
        const h = img.naturalHeight || 1080;
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        const ctx = c.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(img, 0, 0, w, h);
        const data = ctx.getImageData(0, 0, w, h).data;

        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        const nx = len > 1e-6 ? -dy / len : 0;
        const ny = len > 1e-6 ? dx / len : 1;

        const pts = [];
        for (let i = 0; i < steps; i++) {
          const t = steps > 1 ? i / (steps - 1) : 0;
          const px = x1 + dx * t;
          const py = y1 + dy * t;
          let rSum = 0, gSum = 0, bSum = 0, cnt = 0;
          for (let b = -bandRadius; b <= bandRadius; b++) {
            const sx = Math.max(0, Math.min(w - 1, Math.round(px + nx * b)));
            const sy = Math.max(0, Math.min(h - 1, Math.round(py + ny * b)));
            const off = (sy * w + sx) * 4;
            rSum += data[off];
            gSum += data[off + 1];
            bSum += data[off + 2];
            cnt++;
          }
          pts.push({
            x: Math.max(0, Math.min(w - 1, px)),
            y: Math.max(0, Math.min(h - 1, py)),
            r: rSum / Math.max(1, cnt),
            g: gSum / Math.max(1, cnt),
            b: bSum / Math.max(1, cnt),
          });
        }
        return pts;
      },
      { b64, x1: Number(x1) || 0, y1: Number(y1) || 0, x2: Number(x2) || 0, y2: Number(y2) || 0, steps, bandRadius },
    );
    const result = computeTransectFn(rawPoints, {
      label,
      from: { x: Number(x1) || 0, y: Number(y1) || 0 },
      to: { x: Number(x2) || 0, y: Number(y2) || 0 },
      bandRadius,
    });
    if (rawTransects.length < 8) {
      rawTransects.push(result);
    }
    return result;
  }

  if (DEFAULT_URL !== "about:blank") {
    await page.goto(DEFAULT_URL, { waitUntil: "domcontentloaded", timeout: 20000 });
    await page.waitForTimeout(1400);
  }

  const url = DEFAULT_URL;
  // Execute user browser probe body
  const userFn = async ({ page, context, url, capture, sampleTransect, assert }) => {
${options.code}
  };
  await userFn({ page, context, url, capture, sampleTransect, assert });

  if (captures.length === 0 && page.url() !== "about:blank") {
    await capture("initial_view");
  }

  // Prefer an unclipped full-viewport screenshot for whole-scene exposure telemetry so dark zoomed crops don't trigger false scene warnings
  let fullFrameShot = [...captures].reverse().find((c) => !c.clip) || null;
  if (!fullFrameShot && page.url() !== "about:blank") {
    const fullBuf = await page.screenshot({ type: "png" }).catch(() => null);
    if (fullBuf) {
      fullFrameShot = { mimeType: "image/png", base64: fullBuf.toString("base64") };
    }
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
    }, fullFrameShot || captures[captures.length - 1] || null);

    fps = diag.fps || 0;
    gpuRenderer = diag.gpuRenderer || gpuRenderer || "";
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
    transects: rawTransects,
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
					PATH: `${path.join(os.homedir(), ".local", "bin")}${path.delimiter}${process.env.PATH || ""}`,
				},
				stdio: ["ignore", "pipe", "pipe"],
				detached: process.platform !== "win32",
			});

			const killGroup = (sig: NodeJS.Signals) => {
				try {
					if (process.platform !== "win32" && child.pid) {
						process.kill(-child.pid, sig);
						return;
					}
					child.kill(sig);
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
			transects?: BrowserPixelTransectResult[];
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
		const transects = parsed?.transects ?? [];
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
		if (transects.length > 0) {
			lines.push(`Pixel Transects (${transects.length}):`);
			for (const tr of transects.slice(0, 6)) {
				lines.push(
					`  - ${tr.label} (${tr.from.x},${tr.from.y})->(${tr.to.x},${tr.to.y}) len=${tr.lengthPx}px [${tr.regime}]: span=${tr.maxRgbSpan}, maxStepRgb=${tr.maxStepRgbDelta} (${tr.maxStepRgbPerPx}/px @${tr.maxJumpAt.x},${tr.maxJumpAt.y}), p95Step=${tr.p95StepRgbDelta}, sharpnessRatio=${tr.sharpnessRatio}, transitionWidth10_90=${tr.transitionWidthPx}px`,
				);
			}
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
			const capDesc = captures
				.map((c) =>
					c.clip
						? `${c.label} (${c.width}x${c.height} crop@${c.clip.x},${c.clip.y})`
						: `${c.label} (${c.width}x${c.height})`,
				)
				.join(", ");
			lines.push(`Captured Screenshots: ${capDesc} (attached as image block(s) when model supports vision)`);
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
			transects,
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
