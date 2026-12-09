# `pi-qwen4-boost` Head-to-Head Benchmark Results

- **Model:** `Qwen4-35B-A3B-NVFP4` (`35B` total / `3B` active MoE, Basalt v0.7.0 + `DFlash2`, `--thinking high`)
- **Agent CLI:** `@earendil-works/pi-coding-agent` v1.8.0 (identical `models.json` and prompts across both runs)

## Aggregate Summary

| Track | Tasks | Stock `pi` (`raw_pi`) | **`pi + pi-qwen4-boost`** | Delta |
|---|---:|---:|---:|---:|
| Track A1 — Pure Non-Code Reasoning (Zero Code Execution) | 4 | 4/4 (100.0%) | **4/4 (100.0%)** | **+0.0 pp** |
| Track A2 — Quantitative & Algorithmic Reasoning (Default `pi` Tools) | 4 | 4/4 (100.0%) | **4/4 (100.0%)** | **+0.0 pp** |
| Track B — Multi-File Software Engineering (Python & TypeScript, Hidden Test Suites) | 6 | 4/6 (66.7%) | **4/6 (66.7%)** | **+0.0 pp** |
| **Overall Total** | **14** | 12/14 (85.7%) | **12/14 (85.7%)** | **+0.0 pp** |

## Per-Task Breakdown

| Task | Track | Stock `pi` | **`pi + pi-qwen4-boost`** | Stock Tools / Notes | Boost Tools / Notes |
|---|---|---|---|---|---|
| `R1_circular_seating` | `A1_pure_reasoning` | PASS (6.18s) | **PASS (55.89s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `R2_knights_knaves_spy` | `A1_pure_reasoning` | PASS (6.92s) | **PASS (39.06s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `R3_misere_two_pile_game` | `A1_pure_reasoning` | PASS (14.64s) | **PASS (72.46s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `R4_lcm_gcd_divisibility_triples` | `A1_pure_reasoning` | PASS (6.67s) | **PASS (33.98s)** | tools=0, trunc=0 | tools=adversarial_check, trunc=0 |
| `R5_absorbing_markov_desync` | `A2_quant_reasoning` | PASS (14.82s) | **PASS (5.59s)** | tools=4, trunc=0 | tools=verify_probe, trunc=0 |
| `R6_constrained_automaton_strings` | `A2_quant_reasoning` | PASS (5.44s) | **PASS (44.53s)** | tools=1, trunc=0 | tools=verify_probe, trunc=0 |
| `R7_alternating_floor_quotient_sum` | `A2_quant_reasoning` | PASS (0.93s) | **PASS (1.86s)** | tools=1, trunc=0 | tools=bash,verify_probe, trunc=0 |
| `R8_optimal_3d6_subset_reroll` | `A2_quant_reasoning` | PASS (7.89s) | **PASS (9.27s)** | tools=2, trunc=0 | tools=bash, trunc=0 |
| `C2_py_interval_booking` | `B_multifile_coding` | PASS (28.05s) | **PASS (116.63s)** | tools=11, trunc=0 | tools=adversarial_check,bash,code_slice,edit, trunc=0 |
| `C3_py_query_eval` | `B_multifile_coding` | PASS (42.95s) | **PASS (133.54s)** | tools=24, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
| `C4_ts_lru_inflight_cache` | `B_multifile_coding` | PASS (26.06s) | **PASS (84.35s)** | tools=17, trunc=0 | tools=adversarial_check,bash,edit,read,write, trunc=0 |
| `C6_ts_event_ledger` | `B_multifile_coding` | PASS (31.5s) | **PASS (78.57s)** | tools=19, trunc=0 | tools=bash,edit,read,verify_probe,write, trunc=0 |
| `C1_py_dag_scheduler` | `B_multifile_coding` | FAIL (15.36s) | **FAIL (56.05s)** | tools=10, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe, trunc=0 |
| `C5_ts_url_router` | `B_multifile_coding` | FAIL (23.2s) | **FAIL (99.43s)** | tools=12, trunc=0 | tools=adversarial_check,bash,edit,read,verify_probe,write, trunc=0 |
