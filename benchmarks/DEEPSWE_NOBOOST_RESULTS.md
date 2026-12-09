# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8` + Stock `pi` (no boost) vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; stratified `seed=0` dual-oracle-validated sample of `N=12` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking high`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 (`--no-extensions --no-skills`)
- **Aggregate Sub-Test Pass Rate:** `626/729` (`85.9%`) fail-to-pass behavioral assertions; `44798/44799` (`100.00%`) pass-to-pass regression assertions

## Comparison Against Published DeepSWE v1.1 Leaderboard Scores

| Model / Harness | DeepSWE v1.1 (% Resolved) | Notes |
|---|---:|---|
| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost (v0.2)` | 50.0% (6/12) | Prior v0.2 run (260-line snapshot cap + 600s timeout; 96.8% F2P sub-tests) |
| Claude Opus 4.7 (Max Effort, `mini-swe-agent`) | 54.0% | Official DeepSWE leaderboard reference |
| GPT-5.4 (XHigh Effort, `mini-swe-agent`) | 56.0% | Official DeepSWE leaderboard reference |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.3)` | 58.3% (7/12) | `pi-qwen4-boost` v0.3.0 (95.2% F2P, 100.00% P2P) |
| Qwen3.8-Flash-Next (Official Reference) | 58.7% | Published open-weights reference |
| Claude Opus 4.8 (`mini-swe-agent`) | 59.0% | Published DeepSWE v1.1 reference |
| Qwen4-35B-A3B (Official Model Card Reference) | 61.8% | Official Qwen4-35B-A3B BF16 DeepSWE v1.1 baseline |
| GPT-5.5 (XHigh Effort, `mini-swe-agent`) | 70.0% | Frontier proprietary reference |
| Claude Opus 5 / 5.1 (Max Effort, `mini-swe-agent`) | 73.6% | Frontier proprietary reference |
| **Qwen4-35B-A3B-MXFP8 + Stock `pi` (no boost)** | **41.7% (5/12)** | **Stock `pi` baseline without `pi-qwen4-boost` (85.9% F2P, 100.00% P2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `bandit-structured-nosec-directives` | python | feature_request | UNRESOLVED (f2p=68/69,p2p=281/282) | 68/69 | 281/282 | 617.43s | 77 | bash,edit,read,write |
| 2 | `ts-pattern-match-each` | typescript | feature_request | UNRESOLVED (f2p=0/85,p2p=6/6) | 0/85 | 6/6 | 154.95s | 30 | bash,edit,read,write |
| 3 | `yjs-map-conflict-detection` | javascript | feature_request | **RESOLVED** | 9/9 | 231/231 | 434.01s | 76 | bash,edit,read,write |
| 4 | `httpx-streaming-json-iteration` | python | feature_request | UNRESOLVED (f2p=105/108,p2p=1404/1404) | 105/108 | 1404/1404 | 863.53s | 180 | bash,edit,read,write |
| 5 | `true-myth-iterable-collection-combinators` | typescript | feature_request | UNRESOLVED (f2p=92/96,p2p=561/561) | 92/96 | 561/561 | 290.06s | 34 | bash,edit,read,write |
| 6 | `mobly-grouped-test-barriers` | python | feature_request | UNRESOLVED (f2p=75/79,p2p=808/808) | 75/79 | 808/808 | 326.85s | 48 | bash,edit,read,write |
| 7 | `dynamodb-toolbox-conditional-attribute-requirements` | typescript | feature_request | **RESOLVED** | 31/31 | 1267/1267 | 885.66s | 151 | bash,edit,read,write |
| 8 | `mashumaro-flattened-dataclass-fields` | python | feature_request | UNRESOLVED (f2p=63/66,p2p=30014/30014) | 63/66 | 30014/30014 | 520.69s | 76 | bash,edit,read,write |
| 9 | `sql-formatter-bigquery-pipe-formatting` | typescript | feature_request | **RESOLVED** | 26/26 | 5709/5709 | 531.1s | 72 | bash,edit,read |
| 10 | `fastapi-implicit-head-options` | python | feature_request | **RESOLVED** | 43/43 | 3134/3134 | 588.59s | 80 | bash,edit,read,write |
| 11 | `superjson-error-stack-serialization` | typescript | feature_request | UNRESOLVED (f2p=77/80,p2p=116/116) | 77/80 | 116/116 | 191.11s | 38 | bash,edit,read,write |
| 12 | `dynamodb-toolbox-lazy-recursive-schemas` | typescript | feature_request | **RESOLVED** | 37/37 | 1267/1267 | 748.84s | 194 | bash,edit,read,write |
