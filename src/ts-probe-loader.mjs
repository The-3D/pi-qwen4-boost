import * as fs from "node:fs";
import * as moduleApi from "node:module";
import * as path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const PROBE_CWD = process.env.PI_PROBE_CWD || process.cwd();
const CANDIDATE_EXTS = [".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".cjs", ".json"];
const INDEX_CANDIDATES = CANDIDATE_EXTS.map((ext) => `index${ext}`);

function stripJsonComments(raw) {
	let out = "";
	let inStr = false;
	let quote = "";
	let i = 0;
	while (i < raw.length) {
		const ch = raw[i];
		const next = raw[i + 1];
		if (inStr) {
			out += ch;
			if (ch === "\\" && i + 1 < raw.length) {
				out += raw[i + 1];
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

function loadTsConfigPaths(cwd) {
	const cfgPath = path.join(cwd, "tsconfig.json");
	if (!fs.existsSync(cfgPath)) return { baseDir: cwd, mappings: [] };
	try {
		const parsed = JSON.parse(stripJsonComments(fs.readFileSync(cfgPath, "utf8")));
		const co = parsed?.compilerOptions ?? {};
		const baseDir = co.baseUrl ? path.resolve(cwd, co.baseUrl) : cwd;
		const pathsObj = co.paths ?? {};
		const mappings = [];
		for (const [pattern, targets] of Object.entries(pathsObj)) {
			if (!Array.isArray(targets) || targets.length === 0) continue;
			const starIdx = pattern.indexOf("*");
			if (starIdx >= 0) {
				mappings.push({
					prefix: pattern.slice(0, starIdx),
					suffix: pattern.slice(starIdx + 1),
					wildcard: true,
					targets: targets.map(String),
				});
			} else {
				mappings.push({
					exact: pattern,
					wildcard: false,
					targets: targets.map(String),
				});
			}
		}
		return { baseDir, mappings };
	} catch {
		return { baseDir: cwd, mappings: [] };
	}
}

const TS_PATHS = loadTsConfigPaths(PROBE_CWD);

function isFile(p) {
	try {
		return fs.statSync(p).isFile();
	} catch {
		return false;
	}
}

function isDir(p) {
	try {
		return fs.statSync(p).isDirectory();
	} catch {
		return false;
	}
}

function resolveFileCandidate(absBase) {
	if (isFile(absBase)) return absBase;

	// Handle TypeScript ESM convention (`import './foo.js'` -> `./foo.ts` / `./foo.tsx`)
	const ext = path.extname(absBase);
	if (ext === ".js" || ext === ".mjs" || ext === ".cjs") {
		const stem = absBase.slice(0, -ext.length);
		const swapMap =
			ext === ".mjs"
				? [".mts", ".ts"]
				: ext === ".cjs"
					? [".cts", ".ts"]
					: [".ts", ".tsx", ".mts", ".cts"];
		for (const tsExt of swapMap) {
			if (isFile(stem + tsExt)) return stem + tsExt;
		}
	}

	for (const cExt of CANDIDATE_EXTS) {
		if (isFile(absBase + cExt)) return absBase + cExt;
	}

	if (isDir(absBase)) {
		// Check directory package.json exports/main if present
		const pkgJsonPath = path.join(absBase, "package.json");
		if (isFile(pkgJsonPath)) {
			try {
				const pkg = JSON.parse(fs.readFileSync(pkgJsonPath, "utf8"));
				const entry = pkg.module || pkg.main;
				if (typeof entry === "string") {
					const resolvedEntry = resolveFileCandidate(path.resolve(absBase, entry));
					if (resolvedEntry) return resolvedEntry;
				}
			} catch {
				// ignore
			}
		}
		for (const idxName of INDEX_CANDIDATES) {
			const candidate = path.join(absBase, idxName);
			if (isFile(candidate)) return candidate;
		}
	}

	return null;
}

function resolveTsPathAlias(specifier) {
	for (const m of TS_PATHS.mappings) {
		if (!m.wildcard && specifier === m.exact) {
			for (const t of m.targets) {
				const hit = resolveFileCandidate(path.resolve(TS_PATHS.baseDir, t));
				if (hit) return hit;
			}
		} else if (
			m.wildcard &&
			specifier.startsWith(m.prefix) &&
			specifier.endsWith(m.suffix) &&
			specifier.length >= m.prefix.length + m.suffix.length
		) {
			const matched = specifier.slice(m.prefix.length, specifier.length - m.suffix.length);
			for (const t of m.targets) {
				const replaced = t.replace("*", matched);
				const hit = resolveFileCandidate(path.resolve(TS_PATHS.baseDir, replaced));
				if (hit) return hit;
			}
		}
	}
	return null;
}

let cachedTs = undefined;
function getTypeScriptCompiler() {
	if (cachedTs !== undefined) return cachedTs;
	const req = moduleApi.createRequire(import.meta.url);
	const searchBases = [path.join(PROBE_CWD, "package.json"), import.meta.url];
	for (const base of searchBases) {
		try {
			const localReq = typeof base === "string" && base.endsWith(".json") && fs.existsSync(base)
				? moduleApi.createRequire(base)
				: req;
			cachedTs = localReq("typescript");
			if (cachedTs) return cachedTs;
		} catch {
			// try next
		}
	}
	cachedTs = null;
	return null;
}

function needsFullTsTranspile(source, filePath) {
	if (filePath.endsWith(".tsx")) return true;
	// Non-erasable TypeScript constructs that Node's strip-only parser rejects
	return (
		/\b(?:const\s+)?enum\s+[A-Za-z_$][\w$]*/.test(source) ||
		/\bnamespace\s+[A-Za-z_$][\w$]*/.test(source) ||
		/\bconstructor\s*\([^)]*\b(?:public|private|protected|readonly)\s+[A-Za-z_$]/.test(source) ||
		/^\s*export\s*=/m.test(source) ||
		/\bimport\s+[A-Za-z_$][\w$]*\s*=\s*require\s*\(/.test(source)
	);
}

if (typeof moduleApi.registerHooks === "function") {
	moduleApi.registerHooks({
		resolve(specifier, context, nextResolve) {
			if (!specifier.startsWith("node:") && !specifier.startsWith("data:")) {
				const aliasHit = resolveTsPathAlias(specifier);
				if (aliasHit) {
					return {
						url: pathToFileURL(aliasHit).href,
						shortCircuit: true,
					};
				}
			}

			try {
				return nextResolve(specifier, context);
			} catch (err) {
				const code = err && typeof err === "object" ? err.code : "";
				if (
					code !== "ERR_MODULE_NOT_FOUND" &&
					code !== "ERR_UNSUPPORTED_DIR_IMPORT" &&
					!specifier.startsWith(".") &&
					!specifier.startsWith("/") &&
					!specifier.startsWith("file://")
				) {
					throw err;
				}

				let baseDir = PROBE_CWD;
				if (context.parentURL && context.parentURL.startsWith("file://")) {
					baseDir = path.dirname(fileURLToPath(context.parentURL));
				}

				let candidateAbs = null;
				if (specifier.startsWith("file://")) {
					candidateAbs = resolveFileCandidate(fileURLToPath(specifier));
				} else if (specifier.startsWith(".") || specifier.startsWith("/")) {
					candidateAbs = resolveFileCandidate(path.resolve(baseDir, specifier));
				} else if (TS_PATHS.baseDir) {
					const fromBase = path.resolve(TS_PATHS.baseDir, specifier);
					if (!fromBase.includes(`${path.sep}node_modules${path.sep}`)) {
						candidateAbs = resolveFileCandidate(fromBase);
					}
				}

				if (candidateAbs) {
					return {
						url: pathToFileURL(candidateAbs).href,
						shortCircuit: true,
					};
				}
				throw err;
			}
		},

		load(url, context, nextLoad) {
			if (url.startsWith("file://")) {
				const filePath = fileURLToPath(url);
				if (
					/\.(?:ts|tsx|mts|cts)$/.test(filePath) &&
					!filePath.includes(`${path.sep}node_modules${path.sep}`)
				) {
					try {
						const raw = fs.readFileSync(filePath, "utf8");
						if (needsFullTsTranspile(raw, filePath)) {
							const ts = getTypeScriptCompiler();
							if (ts) {
								const out = ts.transpileModule(raw, {
									fileName: filePath,
									compilerOptions: {
										module: ts.ModuleKind.ESNext,
										target: ts.ScriptTarget.ES2022,
										jsx: ts.JsxEmit.ReactJSX,
										esModuleInterop: true,
										allowSyntheticDefaultImports: true,
										experimentalDecorators: true,
									},
								});
								return {
									format: "module",
									source: out.outputText,
									shortCircuit: true,
								};
							}
						}
					} catch {
						// Fall through to default loader
					}
				}
			}
			return nextLoad(url, context);
		},
	});
}
