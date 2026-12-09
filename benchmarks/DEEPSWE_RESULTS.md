# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8 + pi-qwen4-boost (v0.3)` vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; stratified `seed=0` dual-oracle-validated sample of `N=12` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking high`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.3.0
- **Aggregate Sub-Test Pass Rate:** `694/729` (`95.2%`) fail-to-pass behavioral assertions; `44,799/44,799` (`100.00%`) pass-to-pass regression assertions (zero broken existing tests across all 12 repositories)

## Comparison Against Published DeepSWE v1.1 Leaderboard Scores

| Model / Harness | DeepSWE v1.1 (% Resolved) | Notes |
|---|---:|---|
| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost (v0.2)` | 50.0% (6/12) | Prior v0.2 run (260-line snapshot cap + 600s timeout; 96.8% F2P sub-tests) |
| Claude Opus 4.7 (Max Effort, `mini-swe-agent`) | 54.0% | Official DeepSWE leaderboard reference |
| GPT-5.4 (XHigh Effort, `mini-swe-agent`) | 56.0% | Official DeepSWE leaderboard reference |
| Qwen3.8-Flash-Next (Official Reference) | 58.7% | Published open-weights reference |
| Claude Opus 4.8 (`mini-swe-agent`) | 59.0% | Published DeepSWE v1.1 reference |
| Qwen4-35B-A3B (Official Model Card Reference) | 61.8% | Official Qwen4-35B-A3B BF16 DeepSWE v1.1 baseline |
| GPT-5.5 (XHigh Effort, `mini-swe-agent`) | 70.0% | Frontier proprietary reference |
| Claude Opus 5 / 5.1 (Max Effort, `mini-swe-agent`) | 73.6% | Frontier proprietary reference |
| **Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.3)`** | **58.3% (7/12)** | **Hunk-aware snapshots + authoritative spec grounding (95.2% F2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `bandit-structured-nosec-directives` | python | feature_request | **RESOLVED** | 69/69 | 282/282 | 656.09s | 43 | adversarial_check,bash,edit,read,verify_probe,write |
| 2 | `ts-pattern-match-each` | typescript | feature_request | **RESOLVED** | 85/85 | 6/6 | 356.89s | 44 | adversarial_check,bash,edit,read,verify_probe,write |
| 3 | `yjs-map-conflict-detection` | javascript | feature_request | **RESOLVED** | 9/9 | 231/231 | 781.73s | 66 | adversarial_check,bash,edit,read,verify_probe,write |
| 4 | `httpx-streaming-json-iteration` | python | feature_request | UNRESOLVED (f2p=96/108,p2p=1404/1404) | 96/108 | 1404/1404 | 461.45s | 58 | adversarial_check,bash,edit,read,verify_probe |
| 5 | `true-myth-iterable-collection-combinators` | typescript | feature_request | **RESOLVED** | 96/96 | 561/561 | 475.45s | 46 | adversarial_check,bash,edit,read,verify_probe,write |
| 6 | `mobly-grouped-test-barriers` | python | feature_request | **RESOLVED** | 79/79 | 808/808 | 892.73s | 45 | adversarial_check,bash,edit,read,verify_probe |
| 7 | `dynamodb-toolbox-conditional-attribute-requirements` | typescript | feature_request | UNRESOLVED (f2p=20/31,p2p=1267/1267) | 20/31 | 1267/1267 | 1200.11s | 121 | bash,edit,read,write |
| 8 | `mashumaro-flattened-dataclass-fields` | python | feature_request | UNRESOLVED (f2p=62/66,p2p=30014/30014) | 62/66 | 30014/30014 | 945.76s | 106 | adversarial_check,bash,edit,read,verify_probe,write |
| 9 | `sql-formatter-bigquery-pipe-formatting` | typescript | feature_request | **RESOLVED** | 26/26 | 5709/5709 | 425.92s | 46 | adversarial_check,bash,edit,read,verify_probe,write |
| 10 | `fastapi-implicit-head-options` | python | feature_request | UNRESOLVED (f2p=38/43,p2p=3134/3134) | 38/43 | 3134/3134 | 859.59s | 60 | adversarial_check,bash,edit,read,verify_probe,write |
| 11 | `superjson-error-stack-serialization` | typescript | feature_request | UNRESOLVED (f2p=77/80,p2p=116/116) | 77/80 | 116/116 | 461.72s | 39 | adversarial_check,bash,edit,read,verify_probe,write |
| 12 | `dynamodb-toolbox-lazy-recursive-schemas` | typescript | feature_request | **RESOLVED** | 37/37 | 1267/1267 | 1200.08s | 164 | adversarial_check,bash,edit,read,verify_probe,write |
