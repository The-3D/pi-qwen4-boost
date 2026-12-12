# LiveCodeBench v6 Evaluation — `Qwen4-35B-A3B-MXFP8 (fp16 KV)` + `pi-qwen4-boost (v0.6.3)` vs Official Reference Numbers

- **Dataset:** Official `livecodebench/code_generation_lite` (`test6.jsonl` / `v6`, stratified fixed-seed `seed=42` sample of `N=40` out of `175` matching exact Easy/Medium/Hard proportions)
- **Model:** `Qwen4-35B-A3B-MXFP8 (fp16 KV)` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking xhigh`, `900s` timeout)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.6.3 (`--thinking xhigh`)

## Comparison Against Published Qwen 35B-A3B Reference Scores

| Model / Harness | LiveCodeBench v6 Pass@1 | Easy | Medium | Hard | Notes |
|---|---:|---:|---:|---:|---|
| Qwen4-35B-A3B (BF16 Single-Pass Community Reference) | 70.9% | — | — | — | Single-pass (124/175 on `test6.jsonl`) |
| Qwen3.5-35B-A3B (Official Alibaba Model Card Reference) | 74.6% | — | — | — | Published official reference |
| Qwen3.6-35B-A3B (Official Alibaba Model Card Reference) | 80.4% | — | — | — | Published official reference |
| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost` (v0.2.0) | 85.0% (34/40) | 10/10 (100.0%) | 11/12 (91.7%) | 13/18 (72.2%) | Prior v0.2 run (`--thinking high`, `270s` cap) |
| Qwen4-35B-A3B-MXFP8 (fp16 KV) + `pi-qwen4-boost` (v0.6.2) | 87.5% (35/40) | 10/10 (100.0%) | 10/12 (83.3%) | 15/18 (83.3%) | Prior v0.6.2 run (`--thinking xhigh`, `900s` cap) |
| **`Qwen4-35B-A3B-MXFP8 (fp16 KV)` + `pi-qwen4-boost` (v0.6.3)** | **90.0% (36/40)** | **10/10 (100.0%)** | **11/12 (91.7%)** | **15/18 (83.3%)** | **Agentic `verify_probe` + `adversarial_check` (`--thinking xhigh`)** |

## Per-Problem Results

| # | ID | Platform | Difficulty | Result | Official Tests | Time | Turns | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | `3768` | leetcode | easy | **PASS** | 33/33 | 44.8s | 7 | adversarial_check,read,verify_probe,write |
| 2 | `3709` | leetcode | easy | **PASS** | 33/33 | 26.53s | 5 | adversarial_check,verify_probe,write |
| 3 | `3773` | leetcode | easy | **PASS** | 33/33 | 65.58s | 6 | adversarial_check,bash,verify_probe,write |
| 4 | `abc391_b` | atcoder | easy | **PASS** | 42/42 | 75.78s | 7 | adversarial_check,bash,verify_probe,write |
| 5 | `abc398_a` | atcoder | easy | **PASS** | 42/42 | 73.98s | 7 | adversarial_check,read,verify_probe,write |
| 6 | `abc387_b` | atcoder | easy | **PASS** | 43/43 | 43.42s | 8 | adversarial_check,read,verify_probe,write |
| 7 | `abc400_b` | atcoder | easy | **PASS** | 44/44 | 47.86s | 7 | adversarial_check,read,verify_probe,write |
| 8 | `abc391_a` | atcoder | easy | **PASS** | 42/42 | 57.32s | 7 | adversarial_check,bash,verify_probe,write |
| 9 | `3723` | leetcode | easy | **PASS** | 33/33 | 77.03s | 9 | adversarial_check,bash,verify_probe,write |
| 10 | `abc395_a` | atcoder | easy | **PASS** | 43/43 | 30.36s | 6 | adversarial_check,bash,verify_probe,write |
| 11 | `3751` | leetcode | medium | **PASS** | 42/42 | 215.54s | 8 | adversarial_check,bash,verify_probe,write |
| 12 | `3754` | leetcode | medium | **PASS** | 42/42 | 410.83s | 10 | adversarial_check,bash,read,verify_probe,write |
| 13 | `abc398_b` | atcoder | medium | **PASS** | 44/44 | 147.96s | 7 | adversarial_check,read,verify_probe,write |
| 14 | `3714` | leetcode | medium | **PASS** | 43/43 | 116.81s | 8 | adversarial_check,bash,read,verify_probe,write |
| 15 | `3677` | leetcode | medium | **PASS** | 42/42 | 322.69s | 22 | adversarial_check,bash,edit,read,verify_probe,write |
| 16 | `3763` | leetcode | medium | **PASS** | 42/42 | 326.18s | 6 | adversarial_check,bash,verify_probe,write |
| 17 | `3771` | leetcode | medium | **PASS** | 43/43 | 900.14s | 6 | bash,verify_probe,write |
| 18 | `abc387_c` | atcoder | medium | **PASS** | 43/43 | 128.24s | 9 | adversarial_check,bash,verify_probe,write |
| 19 | `abc397_b` | atcoder | medium | **PASS** | 43/43 | 70.37s | 7 | adversarial_check,bash,verify_probe,write |
| 20 | `abc391_d` | atcoder | medium | FAIL (WA on test #1) | 0/42 | 900.08s | 14 | adversarial_check,bash,verify_probe,write |
| 21 | `abc399_d` | atcoder | medium | **PASS** | 2/2 | 407.57s | 13 | adversarial_check,bash,verify_probe,write |
| 22 | `arc191_a` | atcoder | medium | **PASS** | 43/43 | 900.09s | 6 | bash,verify_probe,write |
| 23 | `3687` | leetcode | hard | **PASS** | 42/42 | 276.69s | 10 | adversarial_check,edit,read,verify_probe,write |
| 24 | `abc393_e` | atcoder | hard | FAIL (WA on test #6) | 5/43 | 900.06s | 7 | bash,verify_probe,write |
| 25 | `3781` | leetcode | hard | **PASS** | 43/43 | 900.07s | 9 | adversarial_check,bash,read,verify_probe,write |
| 26 | `arc190_d` | atcoder | hard | **PASS** | 43/43 | 481.37s | 15 | adversarial_check,bash,verify_probe,write |
| 27 | `3770` | leetcode | hard | **PASS** | 43/43 | 442.05s | 13 | adversarial_check,bash,read,verify_probe,write |
| 28 | `abc394_f` | atcoder | hard | **PASS** | 43/43 | 749.04s | 17 | adversarial_check,bash,edit,verify_probe,write |
| 29 | `arc195_e` | atcoder | hard | **PASS** | 43/43 | 418.29s | 16 | adversarial_check,bash,edit,read,verify_probe,write |
| 30 | `abc395_e` | atcoder | hard | **PASS** | 44/44 | 900.08s | 14 | bash,read,write |
| 31 | `abc389_g` | atcoder | hard | **PASS** | 43/43 | 900.07s | 29 | bash,edit,write |
| 32 | `3801` | leetcode | hard | **PASS** | 42/42 | 186.89s | 8 | adversarial_check,bash,read,verify_probe,write |
| 33 | `abc390_f` | atcoder | hard | **PASS** | 43/43 | 405.76s | 12 | adversarial_check,bash,verify_probe,write |
| 34 | `abc395_f` | atcoder | hard | **PASS** | 44/44 | 526.13s | 11 | adversarial_check,bash,verify_probe,write |
| 35 | `abc389_f` | atcoder | hard | **PASS** | 43/43 | 900.08s | 12 | bash,edit,verify_probe,write |
| 36 | `3692` | leetcode | hard | **PASS** | 44/44 | 239.45s | 10 | adversarial_check,bash,verify_probe,write |
| 37 | `3765` | leetcode | hard | **PASS** | 42/42 | 244.45s | 7 | adversarial_check,bash,verify_probe,write |
| 38 | `3762` | leetcode | hard | FAIL (WA on test #2) | 1/42 | 900.09s | 8 | bash,verify_probe,write |
| 39 | `abc397_d` | atcoder | hard | FAIL (WA on test #42) | 41/43 | 167.84s | 9 | adversarial_check,bash,read,verify_probe,write |
| 40 | `3717` | leetcode | hard | **PASS** | 42/42 | 227.46s | 5 | adversarial_check,verify_probe,write |
