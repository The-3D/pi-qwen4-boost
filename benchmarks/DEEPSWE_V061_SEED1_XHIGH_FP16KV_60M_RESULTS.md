# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8 (fp16 KV, 60m)` + `pi-qwen4-boost (v0.6.1)` vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; blind held-out `seed=1` (100% disjoint from `seed=0`) dual-oracle-validated sample of `N=12` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8 (fp16 KV, 60m)` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking xhigh`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.6.1 (`--thinking xhigh`)
- **Aggregate Sub-Test Pass Rate:** `948/974` (`97.3%`) fail-to-pass behavioral assertions; `56768/56769` (`100.00%`) pass-to-pass regression assertions

## Comparison Against Published DeepSWE v1.1 Leaderboard Scores

| Model / Harness | DeepSWE v1.1 (% Resolved) | Notes |
|---|---:|---|
| Qwen4-35B-A3B-MXFP8 + Stock `pi` (no boost) | 41.7% (5/12) | Stock `pi` baseline (85.9% F2P, 1 broken P2P test) |
| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost (v0.2)` | 50.0% (6/12) | Prior v0.2 run (260-line snapshot cap + 600s timeout; 96.8% F2P) |
| Qwen4-35B-A3B-MXFP8 + `Qwen Code (v1.0.0-preview.2)` | 50.0% (6/12) | Official Qwen Code CLI harness (98.4% F2P, 1 broken P2P, 2 timeouts @ 1800s) |
| Claude Opus 4.7 (Max Effort, `mini-swe-agent`) | 54.0% | Official DeepSWE leaderboard reference (10,800s timeout) |
| GPT-5.4 (XHigh Effort, `mini-swe-agent`) | 56.0% | Official DeepSWE leaderboard reference (10,800s timeout) |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.3)` | 58.3% (7/12) | `pi-qwen4-boost` v0.3.0 (95.2% F2P, 100.00% P2P) |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.4)` | 58.3% (7/12) | `pi-qwen4-boost` v0.4.0 (97.7% F2P, 99.99% P2P) |
| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.5)` | 58.3% (7/12) | `pi-qwen4-boost` v0.5.0 (96.0% F2P, 100.00% P2P, 0 timeouts) |
| Qwen3.8-Flash-Next (Official Reference) | 58.7% | Published open-weights reference (10,800s timeout) |
| Claude Opus 4.8 (`mini-swe-agent`) | 59.0% | Published DeepSWE v1.1 reference (10,800s timeout) |
| Qwen4-35B-A3B (Official Model Card Reference) | 61.8% | Official Qwen4-35B-A3B BF16 DeepSWE v1.1 baseline |
| GPT-5.5 (XHigh Effort, `mini-swe-agent`) | 70.0% | Frontier proprietary reference (10,800s timeout) |
| Claude Opus 5 / 5.1 (Max Effort, `mini-swe-agent`) | 73.6% | Frontier proprietary reference (10,800s timeout) |
| **Qwen4-35B-A3B-MXFP8 (fp16 KV, 60m) + `pi-qwen4-boost (v0.6.1)`** | **33.3% (4/12)** | **Frozen domain-neutral v0.6.1 (`--thinking xhigh`, 97.3% F2P, 100.00% P2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `kombu-virtual-queue-dead-lettering` | python | feature_request | UNRESOLVED (f2p=75/76,p2p=1412/1412) | 75/76 | 1412/1412 | 1426.56s | 115 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 2 | `kombu-single-active-consumer-priority` | python | feature_request | UNRESOLVED (f2p=84/85,p2p=1421/1421) | 84/85 | 1421/1421 | 3600.28s | 144 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 3 | `bandit-incremental-cache-control` | python | feature_request | UNRESOLVED (f2p=87/88,p2p=275/275) | 87/88 | 275/275 | 1286.08s | 59 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 4 | `returns-validated-error-accumulation` | python | feature_request | **RESOLVED** | 159/159 | 61/61 | 1895.8s | 151 | adversarial_check,bash,code_slice,edit,read,write |
| 5 | `pwntools-tube-multiplexing` | python | feature_request | UNRESOLVED (f2p=72/73,p2p=1/1) | 72/73 | 1/1 | 3600.3s | 80 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 6 | `awilix-async-container-initialization` | typescript | feature_request | UNRESOLVED (f2p=23/24,p2p=162/162) | 23/24 | 162/162 | 1732.54s | 78 | adversarial_check,bash,edit,read,verify_probe,write |
| 7 | `kysely-window-grouping-helpers` | typescript | feature_request | **RESOLVED** | 254/254 | 22/22 | 850.38s | 78 | adversarial_check,bash,edit,read,verify_probe,write |
| 8 | `happy-dom-abort-pending-body-reads` | typescript | bugfix | UNRESOLVED (f2p=0/14,p2p=165/165) | 0/14 | 165/165 | 3600.29s | 4055 | bash,read |
| 9 | `ink-grid-box-layout` | typescript | feature_request | UNRESOLVED (f2p=24/25,p2p=49/49) | 24/25 | 49/49 | 3600.18s | 140 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 10 | `obsidian-linter-scoped-ignore-markers` | typescript | feature_request | **RESOLVED** | 33/33 | 1133/1133 | 1514.86s | 107 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 11 | `meriyah-explicit-resource-declarations` | typescript | feature_request | UNRESOLVED (f2p=43/49,p2p=51468/51469) | 43/49 | 51468/51469 | 3600.24s | 139 | bash,code_slice,edit,read,verify_probe |
| 12 | `katex-multicolumn-array-spans` | javascript | feature_request | **RESOLVED** | 94/94 | 599/599 | 2046.01s | 148 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
