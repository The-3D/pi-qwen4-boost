# LiveCodeBench v6 Evaluation — `pi + pi-qwen4-boost (v0.2)` vs Official Reference Numbers

- **Dataset:** Official `livecodebench/code_generation_lite` (`test6.jsonl` / `v6`, stratified fixed-seed `seed=42` sample of `N=40` out of `175` matching exact Easy/Medium/Hard proportions)
- **Model:** `Qwen4-35B-A3B-NVFP4` (Basalt v0.7.0 + `DFlash2`, `--thinking high`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.2.0

## Comparison Against Published Qwen 35B-A3B Reference Scores

| Model / Harness | LiveCodeBench v6 Pass@1 | Easy | Medium | Hard | Notes |
|---|---:|---:|---:|---:|---|
| Qwen4-35B-A3B (BF16 Single-Pass Community Reference) | 70.9% | — | — | — | Single-pass (124/175 on `test6.jsonl`) |
| Qwen3.5-35B-A3B (Official Alibaba Model Card Reference) | 74.6% | — | — | — | Published official reference |
| Qwen3.6-35B-A3B (Official Alibaba Model Card Reference) | 80.4% | — | — | — | Published official reference |
| **Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost` (v0.2)** | **85.0% (34/40)** | **10/10 (100.0%)** | **11/12 (91.7%)** | **13/18 (72.2%)** | **Agentic `verify_probe` + `adversarial_check`** |

## Per-Problem Results

| # | ID | Platform | Difficulty | Result | Official Tests | Time | Tools Used |
|---:|---|---|---|---|---:|---:|---|
| 1 | `3768` | leetcode | easy | **PASS** | 33/33 | 7.24s | verify_probe,write |
| 2 | `3709` | leetcode | easy | **PASS** | 33/33 | 5.3s | verify_probe,write |
| 3 | `3773` | leetcode | easy | **PASS** | 33/33 | 92.12s | bash,edit,read,verify_probe,write |
| 4 | `abc391_b` | atcoder | easy | **PASS** | 42/42 | 8.42s | bash,verify_probe,write |
| 5 | `abc398_a` | atcoder | easy | **PASS** | 42/42 | 6.88s | bash,verify_probe |
| 6 | `abc387_b` | atcoder | easy | **PASS** | 43/43 | 6.84s | read,verify_probe,write |
| 7 | `abc400_b` | atcoder | easy | **PASS** | 44/44 | 5.99s | verify_probe,write |
| 8 | `abc391_a` | atcoder | easy | **PASS** | 42/42 | 2.31s | verify_probe,write |
| 9 | `3723` | leetcode | easy | **PASS** | 33/33 | 6.6s | read,verify_probe,write |
| 10 | `abc395_a` | atcoder | easy | **PASS** | 43/43 | 6.55s | verify_probe,write |
| 11 | `3751` | leetcode | medium | **PASS** | 42/42 | 55.52s | bash,verify_probe,write |
| 12 | `3754` | leetcode | medium | **PASS** | 42/42 | 22.32s | verify_probe,write |
| 13 | `abc398_b` | atcoder | medium | **PASS** | 44/44 | 11.84s | edit,read,verify_probe,write |
| 14 | `3714` | leetcode | medium | **PASS** | 43/43 | 10.02s | verify_probe,write |
| 15 | `3677` | leetcode | medium | **PASS** | 42/42 | 58.89s | verify_probe,write |
| 16 | `3763` | leetcode | medium | **PASS** | 42/42 | 13.26s | bash,verify_probe,write |
| 17 | `3771` | leetcode | medium | **PASS** | 43/43 | 243.94s | adversarial_check,bash,edit,verify_probe,write |
| 18 | `abc387_c` | atcoder | medium | **PASS** | 43/43 | 142.15s | bash,edit,read,verify_probe,write |
| 19 | `abc397_b` | atcoder | medium | **PASS** | 43/43 | 18.52s | verify_probe,write |
| 20 | `abc391_d` | atcoder | medium | **PASS** | 42/42 | 270.03s | bash,edit,write |
| 21 | `abc399_d` | atcoder | medium | **PASS** | 2/2 | 181.35s | adversarial_check,edit,read,verify_probe,write |
| 22 | `arc191_a` | atcoder | medium | FAIL (WA on test #33) | 32/43 | 270.04s | bash,read,write |
| 23 | `3687` | leetcode | hard | **PASS** | 42/42 | 69.22s | bash,edit,read,verify_probe,write |
| 24 | `abc393_e` | atcoder | hard | **PASS** | 43/43 | 187.34s | bash,verify_probe,write |
| 25 | `3781` | leetcode | hard | FAIL (RE on test #2: NameError: name 'D' is no) | 1/43 | 270.03s | bash,read,write |
| 26 | `arc190_d` | atcoder | hard | **PASS** | 43/43 | 270.08s | adversarial_check,bash,edit,read,verify_probe,write |
| 27 | `3770` | leetcode | hard | **PASS** | 43/43 | 248.0s | adversarial_check,edit,read,verify_probe,write |
| 28 | `abc394_f` | atcoder | hard | FAIL (WA on test #7) | 6/43 | 82.19s | bash,edit,read,verify_probe,write |
| 29 | `arc195_e` | atcoder | hard | **PASS** | 43/43 | 270.04s | bash,edit,verify_probe,write |
| 30 | `abc395_e` | atcoder | hard | **PASS** | 44/44 | 55.43s | bash,verify_probe,write |
| 31 | `abc389_g` | atcoder | hard | FAIL (WA on test #1) | 0/43 | 270.02s | bash,edit,read,verify_probe,write |
| 32 | `3801` | leetcode | hard | **PASS** | 42/42 | 69.0s | bash,verify_probe,write |
| 33 | `abc390_f` | atcoder | hard | **PASS** | 43/43 | 21.4s | bash,verify_probe,write |
| 34 | `abc395_f` | atcoder | hard | **PASS** | 44/44 | 60.91s | bash,read,verify_probe,write |
| 35 | `abc389_f` | atcoder | hard | FAIL (empty_solution) | 0/0 | 270.02s | bash,verify_probe |
| 36 | `3692` | leetcode | hard | **PASS** | 44/44 | 40.97s | bash,verify_probe,write |
| 37 | `3765` | leetcode | hard | **PASS** | 42/42 | 166.53s | adversarial_check,verify_probe,write |
| 38 | `3762` | leetcode | hard | **PASS** | 42/42 | 270.04s | adversarial_check,bash,edit,read,verify_probe,write |
| 39 | `abc397_d` | atcoder | hard | FAIL (WA on test #42) | 41/43 | 20.78s | read,verify_probe,write |
| 40 | `3717` | leetcode | hard | **PASS** | 42/42 | 167.35s | adversarial_check,bash,edit,read,verify_probe,write |
