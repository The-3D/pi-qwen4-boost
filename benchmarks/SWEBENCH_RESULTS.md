# SWE-bench Verified Evaluation — `pi + pi-qwen4-boost (v0.2)` vs Official Reference Numbers

- **Dataset:** Official `princeton-nlp/SWE-bench_Verified` (stratified fixed-seed `seed=42` dual-oracle-validated sample of `N=20` matching official `<15m / 15m-1h / 1-4h` difficulty proportions across `django`, `sympy`, `pytest`, and `requests`)
- **Model:** `Qwen4-35B-A3B-NVFP4` (Basalt v0.7.0 + `DFlash2`, `--thinking high`)
- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.2.0

## Comparison Against Published Qwen 35B-A3B Reference Scores

| Model / Harness | SWE-bench Verified (% Resolved) | Notes |
|---|---:|---|
| Qwen4-35B-A3B on DeepSWE v1.1 (Official Model Card Chart) | 61.8% | Official Qwen4-35B-A3B agentic SWE reference |
| Qwen3.5-35B-A3B (Official Alibaba Model Card Reference) | 70.0% | Published SWE-bench Verified reference |
| Qwen3.6-35B-A3B (Official Alibaba Model Card Reference) | 73.4% | Published SWE-bench Verified reference |
| **Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost` (v0.2)** | **85.0% (17/20)** | **`code_slice` + `verify_probe` + `adversarial_check`** |

## Per-Instance Results

| # | Instance ID | Repo | Difficulty | Status | F2P | P2P | Time | Tools Used |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | `sympy__sympy-22714` | `sympy/sympy` | <15 min fix | **RESOLVED** | 1/1 | 11/11 | 165.12s | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 2 | `sympy__sympy-16450` | `sympy/sympy` | <15 min fix | **RESOLVED** | 1/1 | 38/38 | 360.11s | bash,edit,read,verify_probe |
| 3 | `psf__requests-5414` | `psf/requests` | <15 min fix | **RESOLVED** | 1/1 | 130/130 | 121.44s | adversarial_check,bash,edit,read,verify_probe |
| 4 | `django__django-10880` | `django/django` | <15 min fix | **RESOLVED** | 1/1 | 55/55 | 87.08s | adversarial_check,bash,edit,read,verify_probe |
| 5 | `sympy__sympy-16766` | `sympy/sympy` | <15 min fix | **RESOLVED** | 1/1 | 7/7 | 153.31s | adversarial_check,bash,edit,read,verify_probe |
| 6 | `sympy__sympy-15017` | `sympy/sympy` | <15 min fix | UNRESOLVED (F2P=0/1, P2P=14/14) | 0/1 | 14/14 | 159.45s | adversarial_check,bash,edit,read,verify_probe |
| 7 | `sympy__sympy-15345` | `sympy/sympy` | <15 min fix | **RESOLVED** | 1/1 | 8/8 | 102.66s | adversarial_check,bash,code_slice,edit,read,verify_probe |
| 8 | `django__django-12308` | `django/django` | <15 min fix | **RESOLVED** | 2/2 | 20/20 | 147.45s | adversarial_check,bash,edit,read,verify_probe |
| 9 | `django__django-16901` | `django/django` | 15 min - 1 hour | **RESOLVED** | 1/1 | 6/6 | 177.57s | adversarial_check,bash,edit,read,verify_probe |
| 10 | `sympy__sympy-23950` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 4/4 | 206.27s | adversarial_check,bash,edit,read,verify_probe |
| 11 | `sympy__sympy-19783` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 2/2 | 9/9 | 212.72s | adversarial_check,bash,edit |
| 12 | `sympy__sympy-16792` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 54/54 | 152.69s | adversarial_check,bash,edit,read,verify_probe |
| 13 | `django__django-11206` | `django/django` | 15 min - 1 hour | **RESOLVED** | 2/2 | 4/4 | 360.11s | bash,edit,read,verify_probe |
| 14 | `sympy__sympy-21612` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 98/98 | 205.7s | adversarial_check,bash,edit,read,verify_probe |
| 15 | `sympy__sympy-23413` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 2/2 | 189.63s | adversarial_check,bash,edit,read,verify_probe |
| 16 | `sympy__sympy-21930` | `sympy/sympy` | 15 min - 1 hour | UNRESOLVED (F2P=3/6, P2P=43/45) | 3/6 | 43/45 | 153.7s | adversarial_check,bash,edit,verify_probe |
| 17 | `sympy__sympy-18211` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 54/54 | 176.58s | adversarial_check,bash,edit,read,verify_probe |
| 18 | `sympy__sympy-18698` | `sympy/sympy` | 15 min - 1 hour | **RESOLVED** | 1/1 | 147/147 | 360.04s | bash,edit,read,verify_probe |
| 19 | `sympy__sympy-18199` | `sympy/sympy` | 1-4 hours | UNRESOLVED (F2P=0/1, P2P=113/113) | 0/1 | 113/113 | 95.19s | adversarial_check,bash,edit,read,verify_probe |
| 20 | `django__django-11885` | `django/django` | 1-4 hours | **RESOLVED** | 1/1 | 43/43 | 128.72s | adversarial_check,bash,edit,read,verify_probe |
