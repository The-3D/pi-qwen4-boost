# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8` + `pi-qwen4-boost (v0.6.1)` vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; blind held-out `seed=1` (100% disjoint from `seed=0`) dual-oracle-validated sample of `N=12` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking xhigh`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.6.1 (`--thinking xhigh`)
- **Aggregate Sub-Test Pass Rate:** `700/974` (`71.9%`) fail-to-pass behavioral assertions; `56746/56769` (`99.96%`) pass-to-pass regression assertions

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
| **Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.6.1)`** | **41.7% (5/12)** | **Frozen domain-neutral v0.6.1 (`--thinking xhigh`, 71.9% F2P, 99.96% P2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `kombu-virtual-queue-dead-lettering` | python | feature_request | **RESOLVED** | 76/76 | 1412/1412 | 1476.33s | 127 | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 2 | `kombu-single-active-consumer-priority` | python | feature_request | UNRESOLVED (f2p=84/85,p2p=1421/1421) | 84/85 | 1421/1421 | 1030.06s | 95 | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 3 | `bandit-incremental-cache-control` | python | feature_request | UNRESOLVED (f2p=86/88,p2p=275/275) | 86/88 | 275/275 | 1197.92s | 104 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 4 | `returns-validated-error-accumulation` | python | feature_request | **RESOLVED** | 159/159 | 61/61 | 1482.32s | 115 | adversarial_check,bash,edit,read,verify_probe,write |
| 5 | `pwntools-tube-multiplexing` | python | feature_request | UNRESOLVED (f2p=72/73,p2p=1/1) | 72/73 | 1/1 | 1423.35s | 90 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 6 | `awilix-async-container-initialization` | typescript | feature_request | UNRESOLVED (f2p=23/24,p2p=162/162) | 23/24 | 162/162 | 1397.0s | 70 | adversarial_check,bash,code_slice,edit,read,verify_probe,write |
| 7 | `kysely-window-grouping-helpers` | typescript | feature_request | UNRESOLVED (f2p=0/254,p2p=0/22) | 0/254 | 0/22 | 1800.13s | 133 | bash,code_slice,edit,read,verify_probe,write |
| 8 | `happy-dom-abort-pending-body-reads` | typescript | bugfix | **RESOLVED** | 14/14 | 165/165 | 1800.16s | 126 | bash,code_slice,edit,read,write |
| 9 | `ink-grid-box-layout` | typescript | feature_request | UNRESOLVED (f2p=23/25,p2p=49/49) | 23/25 | 49/49 | 1800.15s | 72 | bash,code_slice,edit,read,verify_probe,write |
| 10 | `obsidian-linter-scoped-ignore-markers` | typescript | feature_request | **RESOLVED** | 33/33 | 1133/1133 | 1800.15s | 72 | bash,code_slice,edit,read,verify_probe,write |
| 11 | `meriyah-explicit-resource-declarations` | typescript | feature_request | UNRESOLVED (f2p=36/49,p2p=51468/51469) | 36/49 | 51468/51469 | 1800.13s | 177 | bash,code_slice,edit,read |
| 12 | `katex-multicolumn-array-spans` | javascript | feature_request | **RESOLVED** | 94/94 | 599/599 | 1245.81s | 144 | adversarial_check,bash,edit,read,verify_probe,write |
