# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8` + `pi-qwen4-boost (v0.5)` vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; stratified `seed=0` dual-oracle-validated sample of `N=12` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking high`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.5.0
- **Aggregate Sub-Test Pass Rate:** `700/729` (`96.0%`) fail-to-pass behavioral assertions; `44798/44799` (`100.00%`) pass-to-pass regression assertions

## Comparison Against Published DeepSWE v1.1 Leaderboard Scores

| Model / Harness | DeepSWE v1.1 (% Resolved) | Notes |
|---|---:|---|
| Qwen4-35B-A3B-MXFP8 + Stock `pi` (no boost) | 41.7% (5/12) | Stock `pi` baseline (85.9% F2P, 1 broken P2P test) |
| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost (v0.2)` | 50.0% (6/12) | Prior v0.2 run (260-line snapshot cap + 600s timeout; 96.8% F2P) |
| Claude Opus 4.7 (Max Effort, `mini-swe-agent`) | 54.0% | Official DeepSWE leaderboard reference (10,800s timeout) |
| GPT-5.4 (XHigh Effort, `mini-swe-agent`) | 56.0% | Official DeepSWE leaderboard reference (10,800s timeout) |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.3)` | 58.3% (7/12) | `pi-qwen4-boost` v0.3.0 (95.2% F2P, 100.00% P2P) |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.4)` | 58.3% (7/12) | `pi-qwen4-boost` v0.4.0 (97.7% F2P, 99.99% P2P) |
| Qwen3.8-Flash-Next (Official Reference) | 58.7% | Published open-weights reference (10,800s timeout) |
| Claude Opus 4.8 (`mini-swe-agent`) | 59.0% | Published DeepSWE v1.1 reference (10,800s timeout) |
| Qwen4-35B-A3B (Official Model Card Reference) | 61.8% | Official Qwen4-35B-A3B BF16 DeepSWE v1.1 baseline |
| GPT-5.5 (XHigh Effort, `mini-swe-agent`) | 70.0% | Frontier proprietary reference (10,800s timeout) |
| Claude Opus 5 / 5.1 (Max Effort, `mini-swe-agent`) | 73.6% | Frontier proprietary reference (10,800s timeout) |
| **Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.5)`** | **58.3% (7/12)** | **TS loader/typecheck + bash/Jest guard + 2-tier P2P gate + KV-aligned multi-file audit (96.0% F2P, 100.00% P2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `bandit-structured-nosec-directives` | python | feature_request | UNRESOLVED (f2p=69/69,p2p=281/282) | 69/69 | 281/282 | 689.03s | 52 | adversarial_check,bash,edit,read,verify_probe,write |
| 2 | `ts-pattern-match-each` | typescript | feature_request | **RESOLVED** | 85/85 | 6/6 | 513.77s | 67 | adversarial_check,bash,edit,read,verify_probe,write |
| 3 | `yjs-map-conflict-detection` | javascript | feature_request | **RESOLVED** | 9/9 | 231/231 | 881.51s | 68 | adversarial_check,bash,edit,read,verify_probe,write |
| 4 | `httpx-streaming-json-iteration` | python | feature_request | UNRESOLVED (f2p=103/108,p2p=1404/1404) | 103/108 | 1404/1404 | 530.14s | 58 | adversarial_check,bash,edit,read,verify_probe,write |
| 5 | `true-myth-iterable-collection-combinators` | typescript | feature_request | **RESOLVED** | 96/96 | 561/561 | 540.98s | 37 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 6 | `mobly-grouped-test-barriers` | python | feature_request | **RESOLVED** | 79/79 | 808/808 | 526.89s | 52 | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 7 | `dynamodb-toolbox-conditional-attribute-requirements` | typescript | feature_request | **RESOLVED** | 31/31 | 1267/1267 | 835.45s | 140 | adversarial_check,bash,edit,read,verify_probe,write |
| 8 | `mashumaro-flattened-dataclass-fields` | python | feature_request | UNRESOLVED (f2p=63/66,p2p=30014/30014) | 63/66 | 30014/30014 | 883.71s | 83 | adversarial_check,bash,edit,read,verify_probe |
| 9 | `sql-formatter-bigquery-pipe-formatting` | typescript | feature_request | **RESOLVED** | 26/26 | 5709/5709 | 608.79s | 67 | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 10 | `fastapi-implicit-head-options` | python | feature_request | UNRESOLVED (f2p=38/43,p2p=3134/3134) | 38/43 | 3134/3134 | 981.87s | 67 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 11 | `superjson-error-stack-serialization` | typescript | feature_request | UNRESOLVED (f2p=64/80,p2p=116/116) | 64/80 | 116/116 | 1238.38s | 300 | adversarial_check,bash,edit,read,verify_probe,write |
| 12 | `dynamodb-toolbox-lazy-recursive-schemas` | typescript | feature_request | **RESOLVED** | 37/37 | 1267/1267 | 1280.81s | 180 | adversarial_check,bash,edit,read,verify_probe,write |
