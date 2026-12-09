# `pi-qwen4-boost` v0.2 Frontier Head-to-Head Benchmark Results

- **Model:** `Qwen4-35B-A3B-NVFP4` (`35B` total / `3B` active MoE, Basalt v0.7.0 + `DFlash2`, `--thinking high`)
- **Agent CLI:** `@earendil-works/pi-coding-agent` v1.8.0 (identical `models.json` and prompts across both runs)

## Aggregate Summary

| Track | Tasks | Stock `pi` (`raw_pi`) | **`pi + pi-qwen4-boost (v0.2)`** | Delta |
|---|---:|---:|---:|---:|
| Track F-A1 — Hard Pure Reasoning (Zero Code Execution) | 6 | 5/6 (83.3%) | **6/6 (100.0%)** | **+16.7 pp** |
| Track F-B — Realistic Multi-File Software Engineering (Python & TypeScript) | 6 | 3/6 (50.0%) | **6/6 (100.0%)** | **+50.0 pp** |
| **Overall Frontier Total** | **12** | 8/12 (66.7%) | **12/12 (100.0%)** | **+33.3 pp** |

## Per-Task Breakdown

| Task | Track | Stock `pi` | **`pi + pi-qwen4-boost (v0.2)`** | Stock Notes | Boost Notes |
|---|---|---|---|---|---|
| `H1_even_derangement_split_cycles` | `FA1_hard_pure_reasoning` | PASS (7.33s) | **PASS (16.0s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `H2_asymmetric_rook_inequality` | `FA1_hard_pure_reasoning` | PASS (30.5s) | **PASS (105.28s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `H3_five_witness_alternator` | `FA1_hard_pure_reasoning` | PASS (20.94s) | **PASS (74.86s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `H5_alternating_cubic_binomial_mod` | `FA1_hard_pure_reasoning` | PASS (14.62s) | **PASS (35.36s)** | tools=1, trunc=0 | tools=adversarial_check, trunc=0 |
| `H6_grid_independent_sets_corners` | `FA1_hard_pure_reasoning` | PASS (28.24s) | **PASS (80.87s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `F1_py_dag_scheduler` | `FB_realistic_multifile_coding` | PASS (45.95s) | **PASS (88.59s)** | tools=23, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `F2_py_json_query_eval` | `FB_realistic_multifile_coding` | PASS (31.62s) | **PASS (206.45s)** | tools=17, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `F3_py_mvcc_kv_store` | `FB_realistic_multifile_coding` | FAIL (16.82s) | **PASS (102.73s)** | tools=10, trunc=0, stray=1 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `F4_ts_lru_inflight_cache` | `FB_realistic_multifile_coding` | PASS (38.82s) | **PASS (91.26s)** | tools=15, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `F5_ts_url_router` | `FB_realistic_multifile_coding` | FAIL (23.57s) | **PASS (119.79s)** | tools=18, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `F6_ts_reactive_signals` | `FB_realistic_multifile_coding` | FAIL (38.55s) | **PASS (192.62s)** | tools=16, trunc=0, stray=1 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `H4_tournament_king_extremes` | `FA1_hard_pure_reasoning` | FAIL (40.95s) | **PASS (220.53s)** | tools=0, trunc=0, got=`2,3` | tools=adversarial_check, trunc=0 |
