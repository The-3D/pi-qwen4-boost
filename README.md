# `pi-qwen4-boost`

General reasoning and multi-file software-engineering accuracy package for [`@earendil-works/pi-coding-agent`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent), purpose-built for compact-active Mixture-of-Experts reasoning models such as **`Qwen4-35B-A3B`** (`35B` total / `3B` active parameters), **`Qwen3-30B-A3B`**, and local OpenAI-compatible reasoning servers (**Basalt**, **vLLM**, **SGLang**, **llama.cpp**).

100% domain-general and language-agnostic: improves mathematical/logical/combinatorial reasoning, algorithmic design, and multi-file software engineering across Python, TypeScript/JavaScript, Rust, Go, C/C++, and Java.

---

## Benchmark Results (`Qwen4-35B-A3B` on `pi` v1.8.0)

### 1. Public Industry Benchmarks vs. Official Published Reference Numbers

Evaluated on official public datasets (`datacurve-ai/deep-swe` v1.1, `princeton-nlp/SWE-bench_Verified`, and `livecodebench/code_generation_lite` `test6.jsonl` / `v6`) using deterministic fixed-seed stratified sampling, running local `Qwen4-35B-A3B` (`MXFP8` / `NVFP4`) on Basalt with `pi + pi-qwen4-boost`:

| Public Benchmark | `Qwen4-35B-A3B` BF16 Official Ref | `Qwen3.5-35B-A3B` Official Ref | `Qwen3.6-35B-A3B` Official Ref | Claude Opus 4.8 Ref | **`Qwen4-35B-A3B` + `pi-qwen4-boost`** |
|---|---:|---:|---:|---:|---:|
| **DeepSWE v1.1** ([`seed=0`](./benchmarks/DEEPSWE_V062_SEED0_XHIGH_FP16KV_RESULTS.md), [blind `seed=1`](./benchmarks/DEEPSWE_V062_SEED1_XHIGH_FP16KV_RESULTS.md)) | 61.8% | — | — | 59.0% | **70.8% (17/24, MXFP8 fp16 KV + v0.6.2)** *(seed=0 8/12 [66.7%], disjoint seed=1 9/12 [75.0%]; 98.59% F2P, 99.996% P2P)* |
| **SWE-bench Verified** ([`benchmarks/SWEBENCH_RESULTS.md`](./benchmarks/SWEBENCH_RESULTS.md)) | — | 70.0% | 73.4% | 88.6% | **85.0% (17/20, NVFP4 + v0.2)** |
| **LiveCodeBench v6** ([`benchmarks/LIVECODEBENCH_V063_RESULTS.md`](./benchmarks/LIVECODEBENCH_V063_RESULTS.md)) | 70.9% *(124/175)* | 74.6% | 80.4% | ~71.2% *(v5)* | **90.0% (36/40, MXFP8 fp16 KV + v0.6.3)** *(Easy 100.0%, Med 91.7%, Hard 83.3%)* |

### 2. Head-to-Head Controlled Ablation: Stock `pi` vs. `pi + pi-qwen4-boost`

Evaluated head-to-head against stock `pi` (`--no-extensions --no-skills`) using identical `models.json`, `--thinking high`, and prompts on local `Qwen4-35B-A3B-NVFP4` (Basalt v0.7.0 + `DFlash2`). All coding tasks are graded by external hidden test suites that never exist inside the workspace during agent execution.

### Frontier Suite (`12` Non-Spoon-Fed Hard Reasoning & Realistic Multi-File Coding Tasks)

| Track | Tasks | Stock `pi` | **`pi + pi-qwen4-boost (v0.2)`** | Delta |
|---|---:|---:|---:|---:|
| Hard Pure Reasoning (`--no-tools` vs `--tools adversarial_check`, **zero code execution**) | 6 | `5/6` (`83.3%`) | **`6/6` (`100.0%`)** | **`+16.7 pp`** |
| Realistic Multi-File Software Engineering (`3` Python + `3` TypeScript repos, hidden test suites) | 6 | `3/6` (`50.0%`) | **`6/6` (`100.0%`)** | **`+50.0 pp`** |
| **Frontier Suite Total** | **12** | `8/12` (`66.7%`) | **`12/12` (`100.0%`)** | **`+33.3 pp`** |

- **Zero regressions** across all `26` tasks (`12/12` Frontier + `12/14` Standard Suite vs `8/12` + `12/14` Stock `pi` = **`24/26` [`92.3%`]** vs **`20/26` [`76.9%`]**, **`+15.4 pp`** overall).
- **Zero workspace pollution:** `0` untracked scratch test files left behind across all Frontier multi-file repositories (vs stray files left behind in `33%` of repos by stock `pi`).

See [`benchmarks/FRONTIER_RESULTS.md`](./benchmarks/FRONTIER_RESULTS.md) and [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md) for per-task breakdowns.

---

## Why Compact-Active MoEs Underperform in Stock Harnesses (and How `pi-qwen4-boost` Fixes It)

Models with `~3B` active parameters per token have strong reasoning priors and fast parallel throughput, but exhibit five predictable failure modes in stock coding-agent harnesses:

1. **`16k` Output-Token Starvation & Fixed-Temperature Rigidity (`before_provider_request` Zero-Heuristic Multi-Turn Transcript Digest Router)**
   - Stock `pi` defaults OpenAI-compatible models to `maxTokens: 16384` (truncating deep `<think>` chains mid-JSON), while pinning a single static coding temperature across all workloads either hurts creative UI/shader/design synthesis (`0.6` too rigid) or increases algorithmic/debugging variance (`1.0` too noisy).
   - **Fix (`v0.9.0`):** Extracts a compact **multi-turn conversation & live tool-activity digest** directly from `payload.messages` (last 3 user/assistant turns + current-turn tool calls, outcomes, and authored code previews — **zero regexes, zero file-extension buckets**) and queries the active model out-of-band (`reasoning: "low"`, `temp: 0`) on new user turns and genuine authoring transitions while keeping system guidelines 100% constant for `200K+` KV prefix-cache stability and `max_tokens = 49,152` headroom-clamped across all phases:
     - `CREATIVE_DESIGN` (`temp = 1.0`, anti-thrash paused on clean state)
     - `ARCHITECT` (`temp = 0.85`, anti-thrash paused on clean state)
     - `PRECISION_CODE` (`temp = 0.60`)
     - `DEBUG_AUDIT` (`temp = 0.50`, `0 ms` automatic override on compile, typecheck, runtime, shader, or test errors with automatic recovery once a clean probe passes)
   - Also performs **KV-prefix-cache-aligned block-watermark pruning** of historical tool-result screenshots (`> 10` active tool images -> keep latest `4`) while leaving user-uploaded prompt images untouched.
2. **Attention Dilution on Large File Reads (`code_slice` Tool)**
   - Reading 800+ line files causes `3B`-active attention heads to miss enclosing class state or upstream caller contracts.
   - **Fix:** `code_slice` extracts the exact numbered symbol body (`Class.method`, `Module::fn`, or `symbol`), top file imports, enclosing class/struct fields & constructor state, and cross-workspace upstream caller windows.
3. **Parametric Overconfidence & Scratch-File Pollution (`verify_probe` Tool)**
   - Mental simulation frequently slips on parity, boundary `<` vs `<=`, or language type quirks (`isinstance(True, int)` in Python, `URIError` / microtask ordering in JS/TS), while ad-hoc `write` calls pollute git repos with untracked test scripts.
   - **Fix:** `verify_probe` executes self-contained `python`, `node` (with native TypeScript `.ts`/`.tsx`, `tsconfig` `paths`, and `checkTypes: true`), `bash`, or **`browser`** (`1920x1080` hardware-WebGL2 Playwright Chromium with in-process static serving, native-pixel zoomed ROI crops via `capture(label, { clip })`, quantitative pixel-gradient smoothness checks via `sampleTransect(x1, y1, x2, y2)`, console/shader error & live FPS telemetry, and lossless PNG multimodal captures) against the workspace root and unconditionally cleans up ephemeral files.
4. **Anchoring Bias vs. Uncalibrated Red-Team Hallucinations (`adversarial_check` Tool)**
   - Single-sample variance causes anchoring on plausible errors (such as assuming `1/2` symmetry without a constraint-preserving involution, or using shallow `dict(ctx)` instead of `deepcopy`), while naive red-team prompts (*"assume a fatal flaw"*) invent speculative nits that break working code.
   - **Fix:** `adversarial_check` captures the authoritative raw user prompt on `before_agent_start` (so agent paraphrases cannot drop edge-case clauses) and fires parallel requests via `ctx.modelRegistry.streamSimple`:
     1. **Unanchored Blind Solver / Requirement Checklist** (solves or extracts every clause from scratch without seeing the candidate patch), and
     2. **Git-Hunk-Aware Grounded Verifier** (attaches file header imports/types plus `±40`-line numbered windows around every `git diff` hunk at any depth in modified files, alongside `git status --porcelain` discovery and unified diffs),
     gated by a conditional **Specification Arbitrator** (`CONFIRMED_DEFECT` vs `FALSE_ALARM_IGNORE`) that blocks false alarms before they can cause regressions.
5. **Unverified Final Edits & Multi-Turn Trajectory-Poisoning Protection (`agent_before_settle` Guard, Cross-Turn Fix-Loop Breaker, `qwen4-general` & `qwen4-visual-debug` Skills)**
   - Tracks code modifications (`edit` / `write`) per run and triggers a one-shot verification reminder before final settlement if source files were modified without a subsequent passing `verify_probe` or test command.
   - Breaks multi-turn constant-nudging loops (`v0.10.1`) by tracking consecutive `DEBUG_AUDIT` turns modifying the same file across user prompts (persisted out-of-band via `pi.appendEntry` with zero KV impact), flags trajectory poisoning strictly on actual behavioral collapse (repeated same-file debug turns + `< 450`-token collapsed reasoning, recommending `/tree` branch rewind and syncing automatically on `session_tree` without nagging clean `100k–262k+` long-context sessions), and provides an on-demand `qwen4-visual-debug` skill for 3D/shader/Canvas/CSS root-cause analysis.

---

## Installation

### Via `pi install`

```bash
pi install git:github.com/The-3D/pi-qwen4-boost
```

### Or in `~/.pi/agent/settings.json` (or `.pi/settings.json`)

```json
{
  "packages": [
    "git:github.com/The-3D/pi-qwen4-boost"
  ]
}
```

For a local checkout:

```bash
pi -e /path/to/pi-qwen4-boost/extensions/qwen4-boost.ts --skill /path/to/pi-qwen4-boost/skills
```

---

## Local Reasoning Server Configuration (`models.json`)

Copy [`examples/models.basalt.json`](./examples/models.basalt.json) to `~/.pi/agent/models.json` (works with Basalt, vLLM, SGLang, or llama.cpp OpenAI-compatible endpoints; adjust `baseUrl` and `id` as needed):

```json
{
  "providers": {
    "basalt": {
      "baseUrl": "http://127.0.0.1:18125/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "qwen4-35b",
          "name": "Qwen4-35B-A3B-NVFP4 (Basalt)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 196608,
          "maxTokens": 49152,
          "thinkingLevelMap": {
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh"
          },
          "compat": {
            "supportsDeveloperRole": false,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "supportsReasoningEffort": true
          }
        }
      ]
    }
  }
}
```

> **Tip:** Run your local inference server with at least `--max-running 4` (parallel slot concurrency `>= 3`) so `adversarial_check`'s parallel blind-solver + grounded-verifier branches share the prompt prefix cache concurrently.

---

## Interactive Controls & Environment Flags

- `/qwen-boost status` — show current boost, active execution phase & dynamic temperature, token-guard, and verification-guard status in `pi` TUI.
- `/qwen-boost on` | `/qwen-boost off` — enable or disable hooks dynamically.
- `/qwen-boost temp-on` | `/qwen-boost temp-off` — toggle dynamic phase/temperature management (or pin a fixed override via `QWEN_BOOST_TEMP=0.6`).
- `/qwen-boost guard-on` | `/qwen-boost guard-off` — toggle the post-edit `agent_before_settle` verification guard.
- `/qwen-boost force-on` — apply the output-token and phase guards to any model/provider.
- `--no-qwen-boost` CLI flag or `QWEN_BOOST_DISABLE=1` — disable hooks for a single invocation.

---

## Development & Reproducing Benchmarks

```bash
npm install
npm run typecheck
npm test

# With an OpenAI-compatible Qwen server running on 127.0.0.1:18125:
python3 benchmarks/run_deepswe.py --sample-size 12 --seed 0 --port 18125 --thinking high
python3 benchmarks/run_frontier_benchmark.py --port 18125 --thinking high
python3 benchmarks/run_benchmark.py --port 18125 --thinking high
```

## License

MIT
