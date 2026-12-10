# DeepSWE v1.1 Evaluation — `Qwen4-35B-A3B-MXFP8` + Stock `pi` (no boost) vs Official Leaderboard Reference Numbers

- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; blind held-out `seed=1` (100% disjoint from `seed=0`) dual-oracle-validated sample of `N=8` across Python, TypeScript, and JavaScript)
- **Model:** `Qwen4-35B-A3B-MXFP8` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking xhigh`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 (`--no-extensions --no-skills --thinking xhigh`)
- **Aggregate Sub-Test Pass Rate:** `495/773` (`64.0%`) fail-to-pass behavioral assertions; `3519/3519` (`100.00%`) pass-to-pass regression assertions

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
| **Qwen4-35B-A3B-MXFP8 + Stock `pi` (no boost)** | **37.5% (3/8)** | **Stock `pi` baseline without `pi-qwen4-boost` (`--thinking xhigh`, 64.0% F2P, 100.00% P2P)** |

## Per-Task Results

| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `kombu-virtual-queue-dead-lettering` | python | feature_request | **RESOLVED** | 76/76 | 1412/1412 | 805.8s | 130 | bash,edit,read |
| 2 | `kombu-single-active-consumer-priority` | python | feature_request | **RESOLVED** | 85/85 | 1421/1421 | 772.52s | 133 | bash,edit,read |
| 3 | `bandit-incremental-cache-control` | python | feature_request | UNRESOLVED (f2p=87/88,p2p=275/275) | 87/88 | 275/275 | 1045.79s | 197 | bash,edit,read,write |
| 4 | `returns-validated-error-accumulation` | python | feature_request | **RESOLVED** | 159/159 | 61/61 | 1214.06s | 93 | bash,edit,read,write |
| 5 | `pwntools-tube-multiplexing` | python | feature_request | UNRESOLVED (f2p=65/73,p2p=1/1) | 65/73 | 1/1 | 1800.1s | 337 | bash,edit,read,write |
| 6 | `awilix-async-container-initialization` | typescript | feature_request | UNRESOLVED (f2p=23/24,p2p=162/162) | 23/24 | 162/162 | 650.46s | 113 | bash,edit,read,write |
| 7 | `kysely-window-grouping-helpers` | typescript | feature_request | UNRESOLVED (f2p=0/254,p2p=22/22) | 0/254 | 22/22 | 1082.07s | 149 | bash,edit,read,write |
| 8 | `happy-dom-abort-pending-body-reads` | typescript | bugfix | UNRESOLVED (f2p=0/14,p2p=165/165) | 0/14 | 165/165 | 233.6s | 52 | bash,read,write |
