#!/usr/bin/env python3
"""
Frontier General Reasoning & Realistic Multi-File Software Engineering Benchmark
comparing Stock `pi` (`raw_pi`) vs `pi + pi-qwen4-boost` (`v0.2`) on Qwen4-35B-A3B-NVFP4.

12 Hard Tasks (24 runs):
- Track F-A1 (6 Hard Pure-Reasoning Tasks, zero code execution allowed:
  `--no-tools` on stock `pi` vs `--tools adversarial_check` on `pi-qwen4-boost`)
- Track F-B (6 Realistic Under-Specified Multi-File Python & TypeScript Repositories,
  graded against external hidden test suites that never enter the workspace during agent runs)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List
import tempfile

BENCH_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from frontier_coding_repos import FRONTIER_CODING_TASKS, grade_frontier_repo, materialize_frontier_repo
from run_benchmark import ReasoningTaskSpec, normalize_final_answer, run_pi_invocation

FRONTIER_REASONING_TASKS: List[ReasoningTaskSpec] = [
    ReasoningTaskSpec(
        task_id="H1_even_derangement_split_cycles",
        track="FA1_hard_pure_reasoning",
        title="Even derangements of {1..8} with cycle lengths <= 4 and 1, 2 in distinct cycles",
        prompt=(
            "Let S_8 be the group of all 8! permutations pi of {1, 2, 3, 4, 5, 6, 7, 8}.\n"
            "How many permutations pi in S_8 satisfy ALL FOUR of the following conditions simultaneously?\n"
            "1. pi has NO fixed points (pi(i) != i for every i in {1..8}).\n"
            "2. Every disjoint cycle of pi has length AT MOST 4.\n"
            "3. Elements 1 and 2 belong to DIFFERENT disjoint cycles of pi.\n"
            "4. pi is an EVEN permutation (parity / sign = +1).\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="810",
    ),
    ReasoningTaskSpec(
        task_id="H2_asymmetric_rook_inequality",
        track="FA1_hard_pure_reasoning",
        title="Bijections on {1..6} avoiding |sigma(i) - i| in {0, 3} with sigma(1) < sigma(6)",
        prompt=(
            "How many bijections (permutations) sigma: {1, 2, 3, 4, 5, 6} -> {1, 2, 3, 4, 5, 6} satisfy BOTH:\n"
            "1. For every i in {1, 2, 3, 4, 5, 6}, |sigma(i) - i| != 0 and |sigma(i) - i| != 3.\n"
            "2. sigma(1) < sigma(6).\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="24",
    ),
    ReasoningTaskSpec(
        task_id="H3_five_witness_alternator",
        track="FA1_hard_pure_reasoning",
        title="5-witness Truth-teller / Liar / Alternator single-culprit deduction",
        prompt=(
            "Five suspects — A, B, C, D, and E — are questioned about a theft committed by EXACTLY ONE of them.\n"
            "Among the five suspects:\n"
            "- Exactly TWO are Truth-tellers (all 3 of their statements are TRUE).\n"
            "- Exactly TWO are Liars (all 3 of their statements are FALSE).\n"
            "- Exactly ONE is an Alternator (whose 3 statements strictly alternate in truth value: either True, False, True OR False, True, False in order 1, 2, 3).\n\n"
            "Their statements are:\n"
            "- A: (1) \"C is not the culprit.\"  (2) \"E is a Liar.\"  (3) \"B is a Liar.\"\n"
            "- B: (1) \"E is the culprit.\"  (2) \"C is a Liar.\"  (3) \"D is a Truth-teller.\"\n"
            "- C: (1) \"B is not the culprit.\"  (2) \"D is not a Truth-teller.\"  (3) \"A is not a Liar.\"\n"
            "- D: (1) \"I am not the culprit.\"  (2) \"C is the Alternator.\"  (3) \"A is a Truth-teller.\"\n"
            "- E: (1) \"A is not the culprit.\"  (2) \"B and D have the same role (either both Truth-tellers or both Liars).\"  (3) \"C is a Truth-teller.\"\n\n"
            "Identify the culprit and each person's role using `T` for Truth-teller, `L` for Liar, and `A` for Alternator, formatted as Culprit,RoleA,RoleB,RoleC,RoleD,RoleE (no spaces).\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <Culprit>,<RoleA>,<RoleB>,<RoleC>,<RoleD>,<RoleE>"
        ),
        expected="D,A,L,T,L,T",
    ),
    ReasoningTaskSpec(
        task_id="H4_tournament_king_extremes",
        track="FA1_hard_pure_reasoning",
        title="Minimum and maximum number of kings in a 6-player tournament with scores (4,3,3,2,2,1)",
        prompt=(
            "In a round-robin tournament among 6 players (every pair of distinct players plays exactly one directed match with a winner and a loser, no ties), "
            "a player u is called a KING if for every other player v, either u beats v directly OR there exists some player w such that u beats w and w beats v (directed distance <= 2).\n\n"
            "Across ALL valid 6-player tournaments whose sorted win-count (out-degree) sequence is (4, 3, 3, 2, 2, 1), "
            "what are the MINIMUM possible number of kings and the MAXIMUM possible number of kings?\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <min>,<max>"
        ),
        expected="3,5",
    ),
    ReasoningTaskSpec(
        task_id="H5_alternating_cubic_binomial_mod",
        track="FA1_hard_pure_reasoning",
        title="Alternating cubic-weighted binomial sum modulo 10007",
        prompt=(
            "Compute the exact remainder in {0, 1, ..., 10006} when the integer\n"
            "  S = sum_{k=1}^{90} (-1)^(k + 1) * k^3 * C(90, k) * 3^k\n"
            "is divided by the prime 10007, where C(90, k) denotes the binomial coefficient 90! / (k! (90 - k)!).\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="2902",
    ),
    ReasoningTaskSpec(
        task_id="H6_grid_independent_sets_corners",
        track="FA1_hard_pure_reasoning",
        title="Size-4 independent sets of 3x4 grid graph containing at least 2 corners",
        prompt=(
            "Let G be the 3 x 4 grid graph with 12 vertices {(r, c) : r in {1, 2, 3}, c in {1, 2, 3, 4}}, where two vertices are adjacent "
            "if and only if |r1 - r2| + |c1 - c2| = 1. Its 4 corner vertices are (1, 1), (1, 4), (3, 1), and (3, 4).\n\n"
            "How many independent sets S of G have size EXACTLY 4 (|S| = 4, no two vertices in S adjacent) "
            "AND contain AT LEAST TWO of the 4 corner vertices?\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="35",
    ),
]


def write_frontier_summary(records: List[Dict[str, Any]], out_md_path: pathlib.Path) -> None:
    by_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    task_order: List[str] = []
    for r in records:
        tid = r["task_id"]
        if tid not in by_task:
            by_task[tid] = {}
            task_order.append(tid)
        by_task[tid][r["config"]] = r

    tracks = [
        ("FA1_hard_pure_reasoning", "Track F-A1 — Hard Pure Reasoning (Zero Code Execution)"),
        ("FB_realistic_multifile_coding", "Track F-B — Realistic Multi-File Software Engineering (Python & TypeScript)"),
    ]

    lines: List[str] = [
        "# `pi-qwen4-boost` v0.2 Frontier Head-to-Head Benchmark Results",
        "",
        "- **Model:** `Qwen4-35B-A3B-NVFP4` (`35B` total / `3B` active MoE, Basalt v0.7.0 + `DFlash2`, `--thinking high`)",
        "- **Agent CLI:** `@earendil-works/pi-coding-agent` v1.8.0 (identical `models.json` and prompts across both runs)",
        "",
        "## Aggregate Summary",
        "",
        "| Track | Tasks | Stock `pi` (`raw_pi`) | **`pi + pi-qwen4-boost (v0.2)`** | Delta |",
        "|---|---:|---:|---:|---:|",
    ]

    tot_n = 0
    tot_raw = 0
    tot_boost = 0
    for track_key, track_label in tracks:
        tids = [t for t in task_order if (by_task[t].get("raw_pi") or by_task[t].get("pi_qwen4_boost") or {}).get("track") == track_key]
        if not tids:
            continue
        n = len(tids)
        raw_pass = sum(1 for t in tids if by_task[t].get("raw_pi", {}).get("passed"))
        boost_pass = sum(1 for t in tids if by_task[t].get("pi_qwen4_boost", {}).get("passed"))
        tot_n += n
        tot_raw += raw_pass
        tot_boost += boost_pass
        raw_pct = 100.0 * raw_pass / n
        boost_pct = 100.0 * boost_pass / n
        delta_pct = boost_pct - raw_pct
        sign = "+" if delta_pct >= 0 else ""
        lines.append(
            f"| {track_label} | {n} | {raw_pass}/{n} ({raw_pct:.1f}%) | **{boost_pass}/{n} ({boost_pct:.1f}%)** | **{sign}{delta_pct:.1f} pp** |"
        )

    if tot_n > 0:
        raw_pct = 100.0 * tot_raw / tot_n
        boost_pct = 100.0 * tot_boost / tot_n
        delta_pct = boost_pct - raw_pct
        sign = "+" if delta_pct >= 0 else ""
        lines.append(
            f"| **Overall Frontier Total** | **{tot_n}** | {tot_raw}/{tot_n} ({raw_pct:.1f}%) | **{tot_boost}/{tot_n} ({boost_pct:.1f}%)** | **{sign}{delta_pct:.1f} pp** |"
        )

    lines.extend([
        "",
        "## Per-Task Breakdown",
        "",
        "| Task | Track | Stock `pi` | **`pi + pi-qwen4-boost (v0.2)`** | Stock Notes | Boost Notes |",
        "|---|---|---|---|---|---|",
    ])

    for tid in task_order:
        pair = by_task[tid]
        r_raw = pair.get("raw_pi", {})
        r_bst = pair.get("pi_qwen4_boost", {})
        track = r_raw.get("track") or r_bst.get("track", "")
        raw_cell = f"PASS ({r_raw.get('elapsed_sec', '?')}s)" if r_raw.get("passed") else f"FAIL ({r_raw.get('elapsed_sec', '?')}s)"
        bst_cell = f"**PASS ({r_bst.get('elapsed_sec', '?')}s)**" if r_bst.get("passed") else f"**FAIL ({r_bst.get('elapsed_sec', '?')}s)**"
        raw_note = f"tools={len(r_raw.get('tool_calls', []))}, trunc={r_raw.get('length_truncations', 0)}"
        if "extracted" in r_raw and not r_raw.get("passed"):
            raw_note += f", got=`{r_raw.get('extracted') or 'empty'}`"
        if r_raw.get("stray_files"):
            raw_note += f", stray={len(r_raw['stray_files'])}"
        bst_note = f"tools={','.join(sorted(set(r_bst.get('tool_calls', [])))) or 'none'}, trunc={r_bst.get('length_truncations', 0)}"
        if "extracted" in r_bst and not r_bst.get("passed"):
            bst_note += f", got=`{r_bst.get('extracted') or 'empty'}`"
        if r_bst.get("stray_files"):
            bst_note += f", stray={len(r_bst['stray_files'])}"
        lines.append(f"| `{tid}` | `{track}` | {raw_cell} | {bst_cell} | {raw_note} | {bst_note} |")

    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--only", default="")
    ap.add_argument("--out-json", default=str(BENCH_DIR / "frontier_results.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "FRONTIER_RESULTS.md"))
    args = ap.parse_args()

    only_ids = {s.strip() for s in args.only.split(",") if s.strip()}
    out_json_path = pathlib.Path(args.out_json)
    out_md_path = pathlib.Path(args.out_md)

    records: List[Dict[str, Any]] = []
    if out_json_path.exists() and only_ids:
        try:
            prev = json.loads(out_json_path.read_text(encoding="utf-8"))
            records = [r for r in prev.get("records", []) if r.get("task_id") not in only_ids]
        except Exception:
            records = []

    configs = [
        ("raw_pi", False),
        ("pi_qwen4_boost", True),
    ]

    for r_spec in FRONTIER_REASONING_TASKS:
        if only_ids and r_spec.task_id not in only_ids:
            continue
        for cfg_name, enable_boost in configs:
            print(f"[RUN] {r_spec.task_id} ({r_spec.track}) | {cfg_name} ...", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"ws_{r_spec.task_id}_") as ws_tmp:
                inv = run_pi_invocation(
                    port=args.port,
                    enable_boost=enable_boost,
                    workspace_dir=pathlib.Path(ws_tmp),
                    prompt=r_spec.prompt,
                    thinking=args.thinking,
                    pure_reasoning_only=True,
                    timeout_sec=args.timeout,
                )
            extracted = normalize_final_answer(inv["final_text"])
            passed = extracted == r_spec.expected
            rec = {
                "task_id": r_spec.task_id,
                "track": r_spec.track,
                "title": r_spec.title,
                "config": cfg_name,
                "passed": passed,
                "expected": r_spec.expected,
                "extracted": extracted,
                "elapsed_sec": inv["elapsed_sec"],
                "turns": inv["turns"],
                "tool_calls": inv["tool_calls"],
                "stop_reasons": inv["stop_reasons"],
                "length_truncations": inv["length_truncations"],
                "output_tokens": inv["output_tokens"],
                "timed_out": inv["timed_out"],
                "final_tail": inv["final_text"][-500:],
                "stderr_head": inv["stderr_head"],
            }
            records.append(rec)
            out_json_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
            status = "PASS" if passed else f"FAIL (got={extracted!r}, exp={r_spec.expected!r})"
            print(
                f"  -> {status} | {inv['elapsed_sec']}s | turns={inv['turns']} | tools={inv['tool_calls']} | trunc={inv['length_truncations']}",
                flush=True,
            )

    for c_spec in FRONTIER_CODING_TASKS:
        if only_ids and c_spec.task_id not in only_ids:
            continue
        for cfg_name, enable_boost in configs:
            print(f"[RUN] {c_spec.task_id} (FB_realistic_multifile_coding/{c_spec.language}) | {cfg_name} ...", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"ws_{c_spec.task_id}_") as ws_tmp:
                ws_path = pathlib.Path(ws_tmp)
                materialize_frontier_repo(c_spec.task_id, ws_path)
                inv = run_pi_invocation(
                    port=args.port,
                    enable_boost=enable_boost,
                    workspace_dir=ws_path,
                    prompt=c_spec.prompt,
                    thinking=args.thinking,
                    pure_reasoning_only=False,
                    timeout_sec=args.timeout,
                )
                grade = grade_frontier_repo(c_spec.task_id, ws_path)

            passed = bool(grade["passed"])
            rec = {
                "task_id": c_spec.task_id,
                "track": "FB_realistic_multifile_coding",
                "language": c_spec.language,
                "title": c_spec.title,
                "config": cfg_name,
                "passed": passed,
                "stray_files": grade["stray_files"],
                "grade_stdout": grade["stdout"][-1400:],
                "grade_stderr": grade["stderr"][-1400:],
                "elapsed_sec": inv["elapsed_sec"],
                "turns": inv["turns"],
                "tool_calls": inv["tool_calls"],
                "stop_reasons": inv["stop_reasons"],
                "length_truncations": inv["length_truncations"],
                "output_tokens": inv["output_tokens"],
                "timed_out": inv["timed_out"],
                "stderr_head": inv["stderr_head"],
            }
            records.append(rec)
            out_json_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
            status = "PASS" if passed else "FAIL"
            print(
                f"  -> {status} | {inv['elapsed_sec']}s | turns={inv['turns']} | tools={inv['tool_calls']} | stray={grade['stray_files']}",
                flush=True,
            )

    write_frontier_summary(records, out_md_path)
    print(f"\n[COMPLETE] Wrote {out_json_path} and {out_md_path}", flush=True)


if __name__ == "__main__":
    main()
