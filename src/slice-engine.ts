import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";

export interface SliceOptions {
	cwd: string;
	symbol: string;
	filePath?: string;
	includeCallers?: boolean;
	maxCallerSites?: number;
	maxSymbolLines?: number;
}

export interface SliceMatch {
	relPath: string;
	absPath: string;
	defLine: number; // 1-based
	startLine: number; // 1-based
	endLine: number; // 1-based
	score: number;
}

export interface CallerWindow {
	relPath: string;
	line: number;
	snippet: string;
}

export interface SliceResult {
	found: boolean;
	query: string;
	bareSymbol: string;
	containerHint?: string;
	primary?: {
		relPath: string;
		startLine: number;
		endLine: number;
		importsSnippet: string;
		enclosingStateSnippet: string;
		bodySnippet: string;
	};
	otherDefinitions: Array<{ relPath: string; line: number }>;
	callers: CallerWindow[];
	formatted: string;
}

const IGNORED_DIRS = new Set([
	".git",
	"node_modules",
	".venv",
	"venv",
	"__pycache__",
	"dist",
	"build",
	"out",
	"target",
	"coverage",
	".pi",
	".next",
	".turbo",
	".mypy_cache",
	".pytest_cache",
	".ruff_cache",
]);

const CODE_EXTENSIONS = new Set([
	".py",
	".pyi",
	".ts",
	".tsx",
	".js",
	".jsx",
	".mjs",
	".cjs",
	".rs",
	".go",
	".c",
	".cc",
	".cpp",
	".cxx",
	".h",
	".hpp",
	".java",
	".kt",
	".kts",
	".cs",
	".rb",
	".php",
	".swift",
	".scala",
	".zig",
	".lua",
	".sh",
]);

const INDENT_LANG_EXTS = new Set([".py", ".pyi"]);

function escapeRegex(raw: string): string {
	return raw.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function parseSymbolQuery(raw: string): { containerHint?: string; bareSymbol: string } {
	const cleaned = raw.trim().replace(/\(\s*\)$/, "");
	for (const sep of ["::", ".", "#"]) {
		const idx = cleaned.lastIndexOf(sep);
		if (idx > 0 && idx < cleaned.length - sep.length) {
			return {
				containerHint: cleaned.slice(0, idx).trim(),
				bareSymbol: cleaned.slice(idx + sep.length).trim(),
			};
		}
	}
	return { bareSymbol: cleaned };
}

function getIndentWidth(line: string): number {
	let width = 0;
	for (let i = 0; i < line.length; i++) {
		const ch = line[i];
		if (ch === " ") width += 1;
		else if (ch === "\t") width += 4;
		else break;
	}
	return width;
}

function formatNumberedLines(lines: string[], startLine1Based: number, maxLines?: number): string {
	const total = lines.length;
	if (maxLines && total > maxLines) {
		const headCount = Math.floor(maxLines * 0.65);
		const tailCount = Math.max(10, maxLines - headCount);
		const head = lines
			.slice(0, headCount)
			.map((ln, idx) => `L${startLine1Based + idx}: ${ln}`)
			.join("\n");
		const omitted = total - headCount - tailCount;
		const tailStartIdx = total - tailCount;
		const tail = lines
			.slice(tailStartIdx)
			.map((ln, idx) => `L${startLine1Based + tailStartIdx + idx}: ${ln}`)
			.join("\n");
		return `${head}\n... [${omitted} lines omitted inside large block] ...\n${tail}`;
	}
	return lines.map((ln, idx) => `L${startLine1Based + idx}: ${ln}`).join("\n");
}

function buildDefinitionMatchers(bareSymbol: string): Array<{ re: RegExp; weight: number }> {
	const esc = escapeRegex(bareSymbol);
	return [
		// Python / Ruby def & class
		{ re: new RegExp(`^\\s*(?:async\\s+)?def\\s+${esc}\\s*(?:\\(|:|$)`), weight: 100 },
		{ re: new RegExp(`^\\s*class\\s+${esc}\\b`), weight: 100 },
		// TypeScript / JavaScript functions, classes, types, interfaces, enums
		{ re: new RegExp(`^\\s*(?:export\\s+)?(?:default\\s+)?(?:async\\s+)?function\\s*\\*?\\s*${esc}\\b`), weight: 100 },
		{ re: new RegExp(`^\\s*(?:export\\s+)?(?:default\\s+)?(?:abstract\\s+)?(?:class|interface|type|enum)\\s+${esc}\\b`), weight: 100 },
		{
			re: new RegExp(
				`^\\s*(?:export\\s+)?(?:const|let|var)\\s+${esc}\\s*(?::[^=]+)?=\\s*(?:async\\s*)?(?:\\(|function\\b|<[^>]+>\\s*\\(|[A-Za-z0-9_]+\\s*=>)`,
			),
			weight: 95,
		},
		// Rust / Go / Swift / Zig
		{
			re: new RegExp(
				`^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?(?:async\\s+|unsafe\\s+|const\\s+)*(?:fn|struct|enum|trait|type|mod)\\s+${esc}\\b`,
			),
			weight: 100,
		},
		{ re: new RegExp(`^\\s*func\\s+(?:\\([^)]+\\)\\s*)?${esc}\\b`), weight: 100 },
		{ re: new RegExp(`^\\s*type\\s+${esc}\\s+(?:struct|interface)\\b`), weight: 100 },
		// Class methods in TS/JS/Java/C++/C#/Kotlin/PHP
		{
			re: new RegExp(
				`^\\s*(?:(?:public|private|protected|internal|static|final|abstract|virtual|override|readonly|async|get|set|inline|constexpr)\\s+)*${esc}\\s*(?:<[^>]+>)?\\s*\\([^;]*$`,
			),
			weight: 80,
		},
		// Typed C/C++/Java/C# top-level or member function definitions
		{
			re: new RegExp(`^\\s*(?:[\\w:<>\\[\\],*&]+\\s+)+\\*?${esc}\\s*\\([^;]*$`),
			weight: 75,
		},
		// Exported constant / object assignment
		{ re: new RegExp(`^\\s*(?:export\\s+)?(?:const|let|var)\\s+${esc}\\b`), weight: 60 },
		{ re: new RegExp(`^${esc}\\s*=\\s*`), weight: 55 },
	];
}

const CONTROL_FLOW_KEYWORDS = new Set([
	"if",
	"for",
	"while",
	"switch",
	"catch",
	"return",
	"throw",
	"new",
	"typeof",
	"sizeof",
	"delete",
	"await",
	"yield",
	"elif",
	"except",
	"assert",
]);

function extractPythonBlock(lines: string[], defIdx: number): { startIdx: number; endIdx: number } {
	const defIndent = getIndentWidth(lines[defIdx] ?? "");
	let startIdx = defIdx;
	while (startIdx > 0) {
		const prev = (lines[startIdx - 1] ?? "").trim();
		if (prev.startsWith("@") || prev.startsWith("#")) {
			if (getIndentWidth(lines[startIdx - 1] ?? "") === defIndent) {
				startIdx -= 1;
				continue;
			}
		}
		break;
	}

	// Advance past multi-line signature parens/brackets first
	let sigDepth = 0;
	let cursor = defIdx;
	let inTriple: string | null = null;

	const updateDelimiters = (ln: string) => {
		for (let i = 0; i < ln.length; i++) {
			const tri = ln.slice(i, i + 3);
			if (inTriple) {
				if (tri === inTriple) {
					inTriple = null;
					i += 2;
				}
				continue;
			}
			if (tri === '"""' || tri === "'''") {
				inTriple = tri;
				i += 2;
				continue;
			}
			const ch = ln[i];
			if (ch === "#") break;
			if (ch === "'" || ch === '"') {
				const q = ch;
				i += 1;
				while (i < ln.length && ln[i] !== q) {
					if (ln[i] === "\\") i += 1;
					i += 1;
				}
				continue;
			}
			if (ch === "(" || ch === "[" || ch === "{") sigDepth += 1;
			else if (ch === ")" || ch === "]" || ch === "}") sigDepth = Math.max(0, sigDepth - 1);
		}
	};

	updateDelimiters(lines[cursor] ?? "");
	while (cursor + 1 < lines.length && sigDepth > 0) {
		cursor += 1;
		updateDelimiters(lines[cursor] ?? "");
	}

	let endIdx = cursor;
	for (let i = cursor + 1; i < lines.length; i++) {
		const raw = lines[i] ?? "";
		const trimmed = raw.trim();
		if (inTriple) {
			updateDelimiters(raw);
			endIdx = i;
			continue;
		}
		if (!trimmed) {
			continue;
		}
		const indent = getIndentWidth(raw);
		if (trimmed.startsWith("#")) {
			if (indent > defIndent) {
				endIdx = i;
			}
			continue;
		}
		if (indent <= defIndent && sigDepth === 0) {
			break;
		}
		updateDelimiters(raw);
		endIdx = i;
	}

	return { startIdx, endIdx };
}

function extractBraceBlock(lines: string[], defIdx: number): { startIdx: number; endIdx: number } {
	let startIdx = defIdx;
	let docGuard = 0;
	while (startIdx > 0 && docGuard < 14) {
		const prev = (lines[startIdx - 1] ?? "").trim();
		if (
			prev.startsWith("//") ||
			prev.startsWith("/*") ||
			prev.startsWith("*") ||
			prev.startsWith("*/") ||
			prev.startsWith("#[") ||
			prev.startsWith("@")
		) {
			startIdx -= 1;
			docGuard += 1;
			continue;
		}
		break;
	}

	let braceDepth = 0;
	let parenDepth = 0;
	let sawOpenBrace = false;
	let inBlockComment = false;
	let endIdx = defIdx;

	for (let i = defIdx; i < lines.length; i++) {
		const ln = lines[i] ?? "";
		endIdx = i;
		for (let j = 0; j < ln.length; j++) {
			const two = ln.slice(j, j + 2);
			if (inBlockComment) {
				if (two === "*/") {
					inBlockComment = false;
					j += 1;
				}
				continue;
			}
			if (two === "//") break;
			if (two === "/*") {
				inBlockComment = true;
				j += 1;
				continue;
			}
			const ch = ln[j];
			if (ch === "'" || ch === '"' || ch === "`") {
				const q = ch;
				j += 1;
				while (j < ln.length && ln[j] !== q) {
					if (ln[j] === "\\") j += 1;
					j += 1;
				}
				continue;
			}
			if (ch === "(") parenDepth += 1;
			else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
			else if (ch === "{") {
				braceDepth += 1;
				sawOpenBrace = true;
			} else if (ch === "}") {
				braceDepth -= 1;
				if (sawOpenBrace && braceDepth <= 0) {
					return { startIdx, endIdx: i };
				}
			} else if (ch === ";" && !sawOpenBrace && parenDepth === 0) {
				return { startIdx, endIdx: i };
			}
		}
		// Single-line arrow or type alias without semicolon
		if (!sawOpenBrace && i > defIdx + 12 && parenDepth === 0) {
			break;
		}
	}

	return { startIdx, endIdx };
}

function extractImportsSnippet(lines: string[], ext: string): string {
	const collected: string[] = [];
	const limit = Math.min(lines.length, 90);
	for (let i = 0; i < limit; i++) {
		const trimmed = (lines[i] ?? "").trim();
		if (
			trimmed.startsWith("import ") ||
			trimmed.startsWith("from ") ||
			trimmed.startsWith("use ") ||
			trimmed.startsWith("#include") ||
			trimmed.startsWith("require(") ||
			(ext === ".go" && trimmed.startsWith('"'))
		) {
			collected.push(`L${i + 1}: ${lines[i]}`);
			if (collected.length >= 20) break;
		}
	}
	return collected.join("\n");
}

function extractEnclosingStateSnippet(lines: string[], defIdx: number, ext: string): string {
	const defIndent = getIndentWidth(lines[defIdx] ?? "");
	if (defIndent === 0) return "";

	// Walk upwards to find enclosing class / struct / impl
	let containerIdx = -1;
	for (let i = defIdx - 1; i >= 0; i--) {
		const ln = lines[i] ?? "";
		const trimmed = ln.trim();
		if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith("//")) continue;
		const indent = getIndentWidth(ln);
		if (
			indent < defIndent &&
			/^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:class|struct|impl|interface)\s+[A-Za-z0-9_]+/.test(
				trimmed,
			)
		) {
			containerIdx = i;
			break;
		}
	}
	if (containerIdx < 0) return "";

	const out: string[] = [`L${containerIdx + 1}: ${lines[containerIdx]}`];
	const containerIndent = getIndentWidth(lines[containerIdx] ?? "");
	const scanEnd = Math.min(lines.length, containerIdx + 140);

	if (INDENT_LANG_EXTS.has(ext)) {
		let inInit = false;
		let initIndent = 0;
		for (let i = containerIdx + 1; i < scanEnd; i++) {
			if (i >= defIdx && i <= defIdx + 2) continue;
			const ln = lines[i] ?? "";
			const trimmed = ln.trim();
			if (!trimmed) continue;
			const indent = getIndentWidth(ln);
			if (indent <= containerIndent) break;

			if (/^def\s+__init__\s*\(/.test(trimmed)) {
				inInit = true;
				initIndent = indent;
				out.push(`L${i + 1}: ${ln}`);
				continue;
			}
			if (inInit) {
				if (indent <= initIndent && !trimmed.startsWith("#") && !trimmed.startsWith(")")) {
					inInit = false;
				} else if (/self\.[A-Za-z0-9_]+\s*[:=]/.test(trimmed) || trimmed.endsWith("):") || trimmed.endsWith(") -> None:")) {
					out.push(`L${i + 1}: ${ln}`);
				}
			} else if (
				indent > containerIndent &&
				indent <= defIndent &&
				!trimmed.startsWith("def ") &&
				!trimmed.startsWith("async def ") &&
				!trimmed.startsWith("@") &&
				/^[A-Za-z0-9_]+\s*[:=]/.test(trimmed)
			) {
				out.push(`L${i + 1}: ${ln}`);
			}
			if (out.length >= 26) break;
		}
	} else {
		let inCtor = false;
		let ctorDepth = 0;
		for (let i = containerIdx + 1; i < scanEnd; i++) {
			const ln = lines[i] ?? "";
			const trimmed = ln.trim();
			if (!trimmed) continue;
			const indent = getIndentWidth(ln);
			if (indent <= containerIndent && trimmed.startsWith("}")) break;

			if (/^(?:public\s+|private\s+|protected\s+)?constructor\s*\(/.test(trimmed)) {
				inCtor = true;
				ctorDepth = (ln.match(/\{/g) ?? []).length - (ln.match(/\}/g) ?? []).length;
				out.push(`L${i + 1}: ${ln}`);
				continue;
			}
			if (inCtor) {
				ctorDepth += (ln.match(/\{/g) ?? []).length - (ln.match(/\}/g) ?? []).length;
				if (/this\.[A-Za-z0-9_]+\s*=/.test(trimmed)) {
					out.push(`L${i + 1}: ${ln}`);
				}
				if (ctorDepth <= 0) inCtor = false;
			} else if (
				indent > containerIndent &&
				indent <= defIndent + 2 &&
				!/\([^)]*\)\s*(?::\s*[^{]+)?\{/.test(trimmed) &&
				/^(?:(?:public|private|protected|readonly|static|declare|pub)\s+)*[A-Za-z0-9_?#]+\s*[:=;]/.test(trimmed)
			) {
				out.push(`L${i + 1}: ${ln}`);
			}
			if (out.length >= 26) break;
		}
	}

	return out.length > 1 ? out.join("\n") : out[0] ?? "";
}

function walkWorkspaceFiles(rootDir: string, maxFiles = 1500): string[] {
	const results: string[] = [];
	const stack = [rootDir];
	while (stack.length > 0 && results.length < maxFiles) {
		const dir = stack.pop()!;
		let entries: fs.Dirent[];
		try {
			entries = fs.readdirSync(dir, { withFileTypes: true });
		} catch {
			continue;
		}
		for (const entry of entries) {
			if (entry.name.startsWith(".") && entry.name !== ".github") {
				if (IGNORED_DIRS.has(entry.name) || entry.isDirectory()) continue;
			}
			if (IGNORED_DIRS.has(entry.name)) continue;
			const full = path.join(dir, entry.name);
			if (entry.isDirectory()) {
				stack.push(full);
			} else if (entry.isFile()) {
				const ext = path.extname(entry.name).toLowerCase();
				if (CODE_EXTENSIONS.has(ext)) {
					results.push(full);
					if (results.length >= maxFiles) break;
				}
			}
		}
	}
	return results;
}

function findCandidateFiles(cwd: string, bareSymbol: string, explicitFilePath?: string): string[] {
	if (explicitFilePath) {
		const abs = path.isAbsolute(explicitFilePath) ? explicitFilePath : path.resolve(cwd, explicitFilePath);
		if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
			return [abs];
		}
	}

	// Fast path via ripgrep when available
	const rg = spawnSync("rg", ["--files-with-matches", "--no-messages", "-w", bareSymbol, cwd], {
		encoding: "utf8",
		timeout: 5000,
		maxBuffer: 4 * 1024 * 1024,
	});
	if (!rg.error && (rg.status === 0 || rg.status === 1)) {
		const files = (rg.stdout ?? "")
			.split(/\r?\n/)
			.map((s) => s.trim())
			.filter((s) => s.length > 0 && fs.existsSync(s));
		if (files.length > 0) {
			return files;
		}
	}

	// Fallback pure-Node scan
	return walkWorkspaceFiles(cwd);
}

function findSymbolOccurrences(
	cwd: string,
	bareSymbol: string,
): Array<{ absPath: string; relPath: string; line: number; text: string }> {
	const hits: Array<{ absPath: string; relPath: string; line: number; text: string }> = [];
	const rg = spawnSync(
		"rg",
		[
			"--line-number",
			"--no-heading",
			"--color=never",
			"--no-messages",
			"-w",
			bareSymbol,
			cwd,
		],
		{
			encoding: "utf8",
			timeout: 5000,
			maxBuffer: 8 * 1024 * 1024,
		},
	);

	if (!rg.error && (rg.status === 0 || rg.status === 1) && rg.stdout) {
		for (const rawLine of rg.stdout.split(/\r?\n/)) {
			if (!rawLine) continue;
			const m = /^(.+?):(\d+):(.*)$/.exec(rawLine);
			if (!m) continue;
			const absPath = path.isAbsolute(m[1]!) ? m[1]! : path.resolve(cwd, m[1]!);
			const relPath = path.relative(cwd, absPath);
			if (relPath.split(path.sep).some((part) => IGNORED_DIRS.has(part))) continue;
			hits.push({
				absPath,
				relPath,
				line: Number.parseInt(m[2]!, 10),
				text: m[3] ?? "",
			});
			if (hits.length >= 250) break;
		}
		return hits;
	}

	// Pure-Node fallback
	const wordRe = new RegExp(`\\b${escapeRegex(bareSymbol)}\\b`);
	for (const absPath of walkWorkspaceFiles(cwd)) {
		let content: string;
		try {
			content = fs.readFileSync(absPath, "utf8");
		} catch {
			continue;
		}
		if (!content.includes(bareSymbol)) continue;
		const relPath = path.relative(cwd, absPath);
		const lines = content.split(/\r?\n/);
		for (let i = 0; i < lines.length; i++) {
			if (wordRe.test(lines[i] ?? "")) {
				hits.push({ absPath, relPath, line: i + 1, text: lines[i] ?? "" });
				if (hits.length >= 250) return hits;
			}
		}
	}
	return hits;
}

export function sliceSymbol(options: SliceOptions): SliceResult {
	const {
		cwd,
		symbol,
		filePath,
		includeCallers = true,
		maxCallerSites = 6,
		maxSymbolLines = 180,
	} = options;
	const { containerHint, bareSymbol } = parseSymbolQuery(symbol);

	if (!bareSymbol || CONTROL_FLOW_KEYWORDS.has(bareSymbol)) {
		return {
			found: false,
			query: symbol,
			bareSymbol,
			containerHint,
			otherDefinitions: [],
			callers: [],
			formatted: `Invalid or empty symbol query: "${symbol}". Provide a function, method, class, or type name.`,
		};
	}

	const candidateFiles = findCandidateFiles(cwd, bareSymbol, filePath);
	const matchers = buildDefinitionMatchers(bareSymbol);
	const matches: SliceMatch[] = [];
	const fileLinesCache = new Map<string, string[]>();

	const readLines = (absPath: string): string[] | null => {
		const cached = fileLinesCache.get(absPath);
		if (cached) return cached;
		try {
			const stat = fs.statSync(absPath);
			if (!stat.isFile() || stat.size > 2 * 1024 * 1024) return null;
			const lines = fs.readFileSync(absPath, "utf8").split(/\r?\n/);
			fileLinesCache.set(absPath, lines);
			return lines;
		} catch {
			return null;
		}
	};

	for (const absPath of candidateFiles) {
		const relPath = path.relative(cwd, absPath);
		if (!filePath && relPath.split(path.sep).some((part) => IGNORED_DIRS.has(part))) continue;
		const lines = readLines(absPath);
		if (!lines) continue;
		const ext = path.extname(absPath).toLowerCase();

		for (let i = 0; i < lines.length; i++) {
			const ln = lines[i] ?? "";
			if (!ln.includes(bareSymbol)) continue;
			const trimmed = ln.trim();
			if (trimmed.startsWith("//") || trimmed.startsWith("#") || trimmed.startsWith("*")) continue;

			let bestWeight = 0;
			for (const { re, weight } of matchers) {
				if (re.test(ln)) {
					bestWeight = Math.max(bestWeight, weight);
				}
			}
			if (bestWeight === 0) continue;

			// Deprioritize test files slightly unless explicitly requested via filePath
			let score = bestWeight;
			if (!filePath && /(?:^|\/)(?:tests?|__tests__|spec)(?:\/|$)|(?:\.test\.|\.spec\.|test_)/i.test(relPath)) {
				score -= 15;
			}
			if (filePath) {
				const normTarget = path.resolve(cwd, filePath);
				if (absPath === normTarget) score += 50;
			}
			if (containerHint) {
				// Boost if enclosing lines mention containerHint
				const windowStart = Math.max(0, i - 120);
				const enclosingText = lines.slice(windowStart, i + 1).join("\n");
				if (new RegExp(`\\b${escapeRegex(containerHint)}\\b`).test(enclosingText)) {
					score += 40;
				}
			}

			const span = INDENT_LANG_EXTS.has(ext) ? extractPythonBlock(lines, i) : extractBraceBlock(lines, i);
			matches.push({
				relPath,
				absPath,
				defLine: i + 1,
				startLine: span.startIdx + 1,
				endLine: span.endIdx + 1,
				score,
			});
		}
	}

	matches.sort((a, b) => b.score - a.score || a.relPath.localeCompare(b.relPath) || a.defLine - b.defLine);

	if (matches.length === 0) {
		// Still return occurrences so the agent immediately finds where the symbol lives
		const occurrences = findSymbolOccurrences(cwd, bareSymbol).slice(0, 10);
		const occFmt =
			occurrences.length > 0
				? occurrences.map((o) => `  - ${o.relPath}:${o.line}: ${o.text.trim()}`).join("\n")
				: "  (no word-boundary occurrences found in workspace)";
		return {
			found: false,
			query: symbol,
			bareSymbol,
			containerHint,
			otherDefinitions: [],
			callers: [],
			formatted: `No definition block matched "${symbol}" (symbol: "${bareSymbol}").\nOccurrences in workspace:\n${occFmt}`,
		};
	}

	const primaryMatch = matches[0]!;
	const primaryLines = readLines(primaryMatch.absPath) ?? [];
	const primaryExt = path.extname(primaryMatch.absPath).toLowerCase();

	const importsSnippet = extractImportsSnippet(primaryLines, primaryExt);
	const enclosingStateSnippet = extractEnclosingStateSnippet(
		primaryLines,
		primaryMatch.defLine - 1,
		primaryExt,
	);
	const sliceLines = primaryLines.slice(primaryMatch.startLine - 1, primaryMatch.endLine);
	const bodySnippet = formatNumberedLines(sliceLines, primaryMatch.startLine, maxSymbolLines);

	const otherDefinitions = matches
		.slice(1, 7)
		.filter((m) => !(m.absPath === primaryMatch.absPath && m.startLine === primaryMatch.startLine))
		.map((m) => ({ relPath: m.relPath, line: m.defLine }));

	const callers: CallerWindow[] = [];
	if (includeCallers && maxCallerSites > 0) {
		const occurrences = findSymbolOccurrences(cwd, bareSymbol);
		// Prefer non-test production call sites first, then test call sites
		occurrences.sort((a, b) => {
			const aTest = /test|spec/i.test(a.relPath) ? 1 : 0;
			const bTest = /test|spec/i.test(b.relPath) ? 1 : 0;
			return aTest - bTest || a.relPath.localeCompare(b.relPath) || a.line - b.line;
		});

		const seenWindows = new Set<string>();
		for (const occ of occurrences) {
			if (
				occ.absPath === primaryMatch.absPath &&
				occ.line >= primaryMatch.startLine &&
				occ.line <= primaryMatch.endLine
			) {
				continue;
			}
			const trimmed = occ.text.trim();
			if (
				trimmed.startsWith("import ") ||
				trimmed.startsWith("from ") ||
				trimmed.startsWith("export {") ||
				trimmed.startsWith("//") ||
				trimmed.startsWith("#")
			) {
				continue;
			}
			const bucketKey = `${occ.relPath}:${Math.floor(occ.line / 5)}`;
			if (seenWindows.has(bucketKey)) continue;
			seenWindows.add(bucketKey);

			const fileLines = readLines(occ.absPath);
			if (!fileLines) continue;
			const wStart = Math.max(0, occ.line - 4);
			const wEnd = Math.min(fileLines.length, occ.line + 3);
			const snippet = formatNumberedLines(fileLines.slice(wStart, wEnd), wStart + 1);
			callers.push({
				relPath: occ.relPath,
				line: occ.line,
				snippet,
			});
			if (callers.length >= maxCallerSites) break;
		}
	}

	const sections: string[] = [];
	sections.push(
		`=== Symbol Slice: ${symbol} (${primaryMatch.relPath}:L${primaryMatch.startLine}-L${primaryMatch.endLine}) ===`,
	);
	if (importsSnippet) {
		sections.push(`--- File Imports (${primaryMatch.relPath}) ---\n${importsSnippet}`);
	}
	if (enclosingStateSnippet) {
		sections.push(`--- Enclosing Class / Type State (${primaryMatch.relPath}) ---\n${enclosingStateSnippet}`);
	}
	sections.push(`--- Definition Body (${primaryMatch.relPath}) ---\n${bodySnippet}`);
	if (otherDefinitions.length > 0) {
		sections.push(
			`--- Other Matching Definitions ---\n` +
				otherDefinitions.map((d) => `  - ${d.relPath}:L${d.line}`).join("\n"),
		);
	}
	if (includeCallers) {
		if (callers.length > 0) {
			sections.push(
				`--- Upstream Call / Reference Sites (${callers.length}) ---\n` +
					callers
						.map((c) => `[${c.relPath}:L${c.line}]\n${c.snippet}`)
						.join("\n\n"),
			);
		} else {
			sections.push(`--- Upstream Call / Reference Sites ---\n  (none found outside definition span)`);
		}
	}

	return {
		found: true,
		query: symbol,
		bareSymbol,
		containerHint,
		primary: {
			relPath: primaryMatch.relPath,
			startLine: primaryMatch.startLine,
			endLine: primaryMatch.endLine,
			importsSnippet,
			enclosingStateSnippet,
			bodySnippet,
		},
		otherDefinitions,
		callers,
		formatted: sections.join("\n\n"),
	};
}

export interface OutlineEntry {
	kind: string;
	name: string;
	startLine: number;
	endLine: number;
	indent: number;
	signature: string;
}

export interface FileOutlineResult {
	found: boolean;
	relPath: string;
	totalLines: number;
	entries: OutlineEntry[];
	formatted: string;
}

const OUTLINE_DECL_PATTERNS: Array<{ kind: string; re: RegExp }> = [
	{ kind: "class", re: /^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)/ },
	{ kind: "interface", re: /^\s*(?:export\s+)?(?:default\s+)?interface\s+([A-Za-z_$][\w$]*)/ },
	{ kind: "type", re: /^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\b/ },
	{ kind: "enum", re: /^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)/ },
	{ kind: "def", re: /^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/ },
	{ kind: "fn", re: /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\b/ },
	{
		kind: "const-fn",
		re: /^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)\s*=>|function\b|<[^>]+>\s*\()/,
	},
	{
		kind: "rust-item",
		re: /^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*(?:fn|struct|enum|trait|impl)\s+([A-Za-z_]\w*)/,
	},
	{ kind: "go-fn", re: /^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\b/ },
	{
		kind: "method",
		re: /^\s*(?:(?:public|private|protected|internal|static|final|abstract|virtual|override|readonly|async|get|set)\s+)+([A-Za-z_$][\w$]*)\s*(?:<[^>]+>)?\s*\(/,
	},
	{
		kind: "method",
		re: /^ {2,6}(?:async\s+)?([A-Za-z_$][\w$]*)\s*(?:<[^>]+>)?\s*\([^;]*\{\s*$/,
	},
];

export function outlineFile(cwd: string, filePath: string, maxEntries = 140): FileOutlineResult {
	const absPath = path.isAbsolute(filePath) ? filePath : path.resolve(cwd, filePath);
	const relPath = path.relative(cwd, absPath);
	if (!fs.existsSync(absPath) || !fs.statSync(absPath).isFile()) {
		return {
			found: false,
			relPath,
			totalLines: 0,
			entries: [],
			formatted: `File not found: "${filePath}"`,
		};
	}

	const raw = fs.readFileSync(absPath, "utf8");
	const lines = raw.split(/\r?\n/);
	const ext = path.extname(absPath).toLowerCase();
	const importsSnippet = extractImportsSnippet(lines, ext);
	const entries: OutlineEntry[] = [];

	for (let i = 0; i < lines.length && entries.length < maxEntries; i++) {
		const ln = lines[i] ?? "";
		const trimmed = ln.trim();
		if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("#") || trimmed.startsWith("*")) {
			continue;
		}
		const indent = getIndentWidth(ln);
		// Skip deeply nested local closures beyond 1-2 container levels
		if (indent > 12) continue;

		let matchedKind = "";
		let matchedName = "";
		for (const { kind, re } of OUTLINE_DECL_PATTERNS) {
			const m = re.exec(ln);
			if (m && m[1] && !CONTROL_FLOW_KEYWORDS.has(m[1])) {
				matchedKind = kind;
				matchedName = m[1];
				break;
			}
		}
		if (!matchedName) continue;

		const span = INDENT_LANG_EXTS.has(ext) ? extractPythonBlock(lines, i) : extractBraceBlock(lines, i);
		const sigClean = trimmed.replace(/\s+/g, " ").slice(0, 120);
		entries.push({
			kind: matchedKind,
			name: matchedName,
			startLine: i + 1,
			endLine: span.endIdx + 1,
			indent,
			signature: sigClean,
		});
	}

	const sections: string[] = [
		`=== File Structural Outline: ${relPath} (${lines.length} lines, ${entries.length} symbols) ===`,
	];
	if (importsSnippet) {
		sections.push(`--- File Imports ---\n${importsSnippet}`);
	}
	if (entries.length > 0) {
		const body = entries
			.map((e) => {
				const pad = e.indent >= 2 ? "  " : "";
				return `${pad}L${e.startLine}-L${e.endLine}: ${e.signature}`;
			})
			.join("\n");
		sections.push(`--- Declarations (pass symbol/symbols to code_slice for full bodies + callers) ---\n${body}`);
	} else {
		sections.push("--- Declarations ---\n  (no top-level or class declarations detected)");
	}

	return {
		found: true,
		relPath,
		totalLines: lines.length,
		entries,
		formatted: sections.join("\n\n"),
	};
}

export interface BatchSliceOptions {
	cwd: string;
	symbols: string[];
	filePath?: string;
	includeCallers?: boolean;
	maxCallerSites?: number;
}

export function sliceSymbols(options: BatchSliceOptions): {
	results: SliceResult[];
	formatted: string;
} {
	const cleaned = options.symbols
		.map((s) => s.trim())
		.filter(Boolean)
		.slice(0, 6);
	const perSymbolCallers = cleaned.length > 2 ? Math.min(options.maxCallerSites ?? 4, 4) : (options.maxCallerSites ?? 6);
	const perSymbolLines = cleaned.length > 2 ? 140 : 180;

	const results = cleaned.map((sym) =>
		sliceSymbol({
			cwd: options.cwd,
			symbol: sym,
			filePath: options.filePath,
			includeCallers: options.includeCallers,
			maxCallerSites: perSymbolCallers,
			maxSymbolLines: perSymbolLines,
		}),
	);

	return {
		results,
		formatted: results.map((r) => r.formatted).join("\n\n" + "=".repeat(64) + "\n\n"),
	};
}
