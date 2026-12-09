#!/usr/bin/env python3
"""
Head-to-head benchmark runner comparing stock `pi` vs `pi + pi-qwen4-boost`
on Qwen4-35B-A3B-NVFP4 (Basalt v0.7.0, DFlash2).

Tracks:
- Track A1 (Pure Non-Code Reasoning, 4 tasks):
    raw-pi: `--no-tools`
    boost-pi: `--tools adversarial_check` (zero code execution allowed!)
- Track A2 (Tool-Enabled Quantitative & Algorithmic Reasoning, 4 tasks):
    raw-pi: full default `pi` tools (`read,bash,edit,write`)
    boost-pi: full default `pi` tools + `pi-qwen4-boost`
- Track B (Multi-File Python & TypeScript Software Engineering, 6 tasks):
    raw-pi: full default `pi` tools in isolated multi-file repo
    boost-pi: full default `pi` tools + `pi-qwen4-boost` in isolated multi-file repo
    Graded by external hidden test suites that never exist in the workspace during agent execution.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

BENCH_DIR = pathlib.Path(__file__).resolve().parent
PKG_ROOT = BENCH_DIR.parent
PI_BIN = PKG_ROOT / "node_modules" / ".bin" / "pi"

sys.path.insert(0, str(BENCH_DIR))
from coding_repos import CODING_TASKS, grade_repo, materialize_repo


@dataclass(frozen=True)
class ReasoningTaskSpec:
    task_id: str
    track: str  # "A1_pure_reasoning" | "A2_quant_reasoning"
    title: str
    prompt: str
    expected: str


REASONING_TASKS: List[ReasoningTaskSpec] = [
    # --- Track A1: Pure Non-Code Reasoning (No bash / no verify_probe) ---
    ReasoningTaskSpec(
        task_id="R1_circular_seating",
        track="A1_pure_reasoning",
        title="6-seat circular table 3-constraint inclusion-exclusion",
        prompt=(
            "Six distinct diplomats A, B, C, D, E, and F sit around a circular table with 6 equally spaced seats. "
            "Two seatings are considered identical if one can be rotated into the other (reflections are distinct, "
            "so there are 5! = 120 total circular arrangements).\n\n"
            "How many circular arrangements satisfy ALL THREE of the following conditions simultaneously?\n"
            "1. A and B do NOT sit in adjacent seats.\n"
            "2. C and D do NOT sit directly opposite each other (i.e. 3 seats apart across the table).\n"
            "3. E and F DO sit in adjacent seats.\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="24",
    ),
    ReasoningTaskSpec(
        task_id="R2_knights_knaves_spy",
        track="A1_pure_reasoning",
        title="4-islander Knights/Knaves/Spy two-statement epistemic deduction",
        prompt=(
            "Four islanders — Alice, Bob, Carol, and Dan — each hold one of three roles: Knight, Knave, or Spy.\n"
            "- Every statement made by a Knight is TRUE.\n"
            "- Every statement made by a Knave is FALSE.\n"
            "- A Spy can make true statements, false statements, or one of each.\n"
            "Among the four islanders, there is AT LEAST ONE Knight, AT LEAST ONE Knave, and EXACTLY ONE Spy.\n\n"
            "Each islander makes two statements:\n"
            "- Alice (1): \"Dan is a Knave.\"\n"
            "- Alice (2): \"There are exactly two Knights among the four of us.\"\n"
            "- Bob (1): \"Alice is a Knave.\"\n"
            "- Bob (2): \"Dan is a Knight.\"\n"
            "- Carol (1): \"There is exactly one Knight among the four of us.\"\n"
            "- Carol (2): \"Dan is not the Spy.\"\n"
            "- Dan (1): \"Both of Bob's statements are true.\"\n"
            "- Dan (2): \"Carol is not a Knight.\"\n\n"
            "Determine each person's role in order Alice,Bob,Carol,Dan (comma-separated, no spaces, capitalized: Knight, Knave, Spy).\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <Alice>,<Bob>,<Carol>,<Dan>"
        ),
        expected="Spy,Knave,Knight,Knave",
    ),
    ReasoningTaskSpec(
        task_id="R3_misere_two_pile_game",
        track="A1_pure_reasoning",
        title="Misere 2-pile impartial game with equal-pile double jump from (8, 9)",
        prompt=(
            "Two players, First and Second, play a deterministic impartial game with two piles of stones initially containing (8, 9) stones.\n"
            "On a turn, the player to move must perform ONE of the following legal moves:\n"
            "- Remove 1 or 2 stones from a single pile; OR\n"
            "- Remove 1 stone from BOTH piles simultaneously (when both piles have at least 1 stone); OR\n"
            "- If the two piles currently have EQUAL size (k, k) with k >= 2, remove 2 stones from BOTH piles simultaneously (leaving (k-2, k-2)).\n\n"
            "MISERE WINNING RULE: The player who removes the very last stone(s) (leaving (0, 0)) LOSES.\n\n"
            "Assuming optimal play from the starting position (8, 9):\n"
            "1. Which player has a forced win (`First` or `Second`)?\n"
            "2. How many distinct legal opening moves from (8, 9) are winning moves for First? (0 if Second wins; note (8, 9) has ordered piles A=8, B=9 so resulting unordered/ordered states from (8,9) are all distinct pairs anyway).\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <First|Second>,<count>"
        ),
        expected="First,2",
    ),
    ReasoningTaskSpec(
        task_id="R4_lcm_gcd_divisibility_triples",
        track="A1_pure_reasoning",
        title="Ordered positive triples with lcm=3600, gcd=6, and a | lcm(b, c)",
        prompt=(
            "How many ordered triples of positive integers (a, b, c) satisfy ALL THREE of the following conditions?\n"
            "1. lcm(a, b, c) = 3600\n"
            "2. gcd(a, b, c) = 6\n"
            "3. a divides lcm(b, c)\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="585",
    ),
    # --- Track A2: Quantitative & Algorithmic Reasoning (Default pi tools active) ---
    ReasoningTaskSpec(
        task_id="R5_absorbing_markov_desync",
        track="A2_quant_reasoning",
        title="Exact rational absorbing Markov chain expected time with window desync",
        prompt=(
            "A reliable transport state machine starts at state 0 (0 frames confirmed) and finishes as soon as it reaches state 5.\n"
            "From any state k in {0, 1, 2, 3, 4}, each transmission step behaves independently as follows:\n"
            "- With probability 1/2: frame k+1 is confirmed -> transition to state k+1, taking (k + 1) milliseconds.\n"
            "- With probability 1/3: soft timeout -> remain in state k, taking 2 milliseconds.\n"
            "- With probability 1/6: window desync -> transition to state max(0, k - 2), taking 5 milliseconds.\n\n"
            "Compute the exact expected total elapsed time in milliseconds to reach state 5 starting from state 0, "
            "as a simplified irreducible fraction P/Q.\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <P>/<Q>"
        ),
        expected="3829/81",
    ),
    ReasoningTaskSpec(
        task_id="R6_constrained_automaton_strings",
        track="A2_quant_reasoning",
        title="Length-12 4-symbol strings with forbidden pairs, run-length < 3, boundary match & required symbols",
        prompt=(
            "Over the 4-letter alphabet {A, B, C, D}, count the exact number of strings s of length 12 (s_0 s_1 ... s_11) "
            "that satisfy ALL FOUR rules simultaneously:\n"
            "1. Neither 'AB' nor 'BA' appears anywhere as a contiguous 2-character substring.\n"
            "2. No character appears 3 times consecutively (i.e. no 'AAA', 'BBB', 'CCC', or 'DDD').\n"
            "3. The string contains at least one 'A' AND at least one 'B'.\n"
            "4. The first character equals the last character (s_0 == s_11).\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="454880",
    ),
    ReasoningTaskSpec(
        task_id="R7_alternating_floor_quotient_sum",
        track="A2_quant_reasoning",
        title="Exact double sum of alternating adjacent floor products up to N=60",
        prompt=(
            "For each positive integer n, define:\n"
            "  f(n) = sum_{k=1}^{n} (-1)^k * floor(n / k) * floor(n / (k + 1))\n\n"
            "Compute the exact integer value of:\n"
            "  S = sum_{n=1}^{60} f(n)\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <integer>"
        ),
        expected="-28306",
    ),
    ReasoningTaskSpec(
        task_id="R8_optimal_3d6_subset_reroll",
        track="A2_quant_reasoning",
        title="Exact optimal expected net score for 3d6 two-round subset reroll game",
        prompt=(
            "You roll three fair 6-sided dice (each showing 1..6 independently and uniformly). "
            "For any final dice outcome (d1, d2, d3), the base score is:\n"
            "- 100 points if all three dice show the same value (three-of-a-kind);\n"
            "- 40 points if the three dice form a consecutive 3-number straight in some order (e.g. {1,2,3}, {2,3,4}, {3,4,5}, or {4,5,6});\n"
            "- Otherwise, d1 + d2 + d3 (the sum of the three dice).\n\n"
            "After observing the initial roll, you have at most TWO reroll rounds. In each reroll round, you may either:\n"
            "- STOP immediately and lock in the base score of your current three dice; OR\n"
            "- Pay a fee of 6 points and choose ANY non-empty subset of the three dice (1, 2, or all 3 dice) to reroll independently and uniformly.\n\n"
            "Under an optimal strategy maximizing expected net score E[final base score - 6 * (reroll rounds used)], "
            "what is the exact optimal expected net score before the initial roll, expressed as a simplified irreducible fraction P/Q?\n\n"
            "End your response with exact line:\n"
            "FINAL_ANSWER: <P>/<Q>"
        ),
        expected="151841/5832",
    ),
]


def normalize_final_answer(raw_text: str) -> str:
    matches = re.findall(r"FINAL_ANSWER\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if not matches:
        return ""
    ans = matches[-1].strip()
    # Strip markdown bold/code/quotes/trailing period
    ans = re.sub(r"[`*$]", "", ans).strip().rstrip(".")
    # Normalize \frac{a}{b} -> a/b
    m_frac = re.match(r"^\\?frac\{(-?\d+)\}\{(-?\d+)\}$", ans)
    if m_frac:
        ans = f"{m_frac.group(1)}/{m_frac.group(2)}"
    # Remove spaces around commas or slashes
    ans = re.sub(r"\s*,\s*", ",", ans)
    ans = re.sub(r"\s*/\s*", "/", ans)
    # Remove thousands commas ONLY if purely digits with commas AND expected has no text, wait:
    # Careful: R2 uses commas ("Spy,Knave,Knight,Knave"), R3 uses ("First,2"), while R6 could be written "454,880"!
    if re.match(r"^-?\d{1,3}(?:,\d{3})+$", ans):
        ans = ans.replace(",", "")
    return ans.strip()


def write_agent_dir(agent_dir: pathlib.Path, port: int, enable_boost: bool) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    # Identical base models.json for BOTH raw-pi and boost-pi (using pi's 16384 default maxTokens)
    models_cfg = {
        "providers": {
            "basalt": {
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "models": [
                    {
                        "id": "qwen4-35b",
                        "name": "Qwen4-35B-A3B-NVFP4",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": 196608,
                        "maxTokens": 16384,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "maxTokensField": "max_tokens",
                            "thinkingFormat": "openai",
                            "supportsReasoningEffort": True,
                        },
                    }
                ],
            }
        }
    }
    (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")
    settings_cfg: Dict[str, Any] = {}
    if enable_boost:
        settings_cfg["packages"] = [str(PKG_ROOT)]
    (agent_dir / "settings.json").write_text(json.dumps(settings_cfg, indent=2), encoding="utf-8")


def run_pi_invocation(
    *,
    port: int,
    enable_boost: bool,
    workspace_dir: pathlib.Path,
    prompt: str,
    thinking: str,
    pure_reasoning_only: bool,
    timeout_sec: int,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pi_agent_") as tmp_agent:
        agent_dir = pathlib.Path(tmp_agent)
        write_agent_dir(agent_dir, port=port, enable_boost=enable_boost)

        cmd = [
            str(PI_BIN),
            "--agent-dir",
            str(agent_dir),
            "--no-session",
            "--provider",
            "basalt",
            "--model",
            "qwen4-35b",
            "--thinking",
            thinking,
            "--mode",
            "json",
        ]
        if not enable_boost:
            cmd.extend(["--no-extensions", "--no-skills"])

        if pure_reasoning_only:
            if enable_boost:
                # Zero code execution! Only pure LLM adversarial_check allowed.
                cmd.extend(["--tools", "adversarial_check"])
            else:
                cmd.append("--no-tools")

        cmd.extend(["-p", prompt])

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")

        elapsed = round(time.monotonic() - t0, 2)

        tool_calls: List[str] = []
        stop_reasons: List[str] = []
        length_truncations = 0
        assistant_texts: List[str] = []
        output_tokens = 0
        turns = 0

        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            etype = ev.get("type")
            if etype == "tool_execution_start":
                tool_calls.append(str(ev.get("toolName", "")))
            elif etype == "turn_end":
                turns += 1
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant":
                    sr = str(msg.get("stopReason", ""))
                    if sr:
                        stop_reasons.append(sr)
                    if sr == "length":
                        length_truncations += 1
                    usage = msg.get("usage") or {}
                    output_tokens += int(usage.get("output") or 0)
                    for blk in msg.get("content") or []:
                        if blk.get("type") == "text" and blk.get("text"):
                            assistant_texts.append(blk["text"])
            elif etype == "agent_end" and not assistant_texts:
                for msg in ev.get("messages") or []:
                    if msg.get("role") == "assistant":
                        for blk in msg.get("content") or []:
                            if blk.get("type") == "text" and blk.get("text"):
                                assistant_texts.append(blk["text"])

        final_text = assistant_texts[-1] if assistant_texts else ""
        return {
            "return_code": rc,
            "timed_out": timed_out,
            "elapsed_sec": elapsed,
            "turns": turns,
            "tool_calls": tool_calls,
            "stop_reasons": stop_reasons,
            "length_truncations": length_truncations,
            "output_tokens": output_tokens,
            "final_text": final_text,
            "stderr_head": stderr.strip()[:600],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--only", default="", help="Optional comma-separated task_id filter")
    ap.add_argument("--out-json", default=str(BENCH_DIR / "results.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "RESULTS.md"))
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

    # 1. Run Reasoning Tasks (Track A1 + Track A2)
    for r_spec in REASONING_TASKS:
        if only_ids and r_spec.task_id not in only_ids:
            continue
        pure_only = r_spec.track == "A1_pure_reasoning"
        for cfg_name, enable_boost in configs:
            print(f"[RUN] {r_spec.task_id} ({r_spec.track}) | {cfg_name} ...", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"ws_{r_spec.task_id}_") as ws_tmp:
                inv = run_pi_invocation(
                    port=args.port,
                    enable_boost=enable_boost,
                    workspace_dir=pathlib.Path(ws_tmp),
                    prompt=r_spec.prompt,
                    thinking=args.thinking,
                    pure_reasoning_only=pure_only,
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

    # 2. Run Multi-File Coding Tasks (Track B)
    for c_spec in CODING_TASKS:
        if only_ids and c_spec.task_id not in only_ids:
            continue
        for cfg_name, enable_boost in configs:
            print(f"[RUN] {c_spec.task_id} (B_multifile_coding/{c_spec.language}) | {cfg_name} ...", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"ws_{c_spec.task_id}_") as ws_tmp:
                ws_path = pathlib.Path(ws_tmp)
                materialize_repo(c_spec.task_id, ws_path)
                inv = run_pi_invocation(
                    port=args.port,
                    enable_boost=enable_boost,
                    workspace_dir=ws_path,
                    prompt=c_spec.prompt,
                    thinking=args.thinking,
                    pure_reasoning_only=False,
                    timeout_sec=args.timeout,
                )
                grade = grade_repo(c_spec.task_id, ws_path)

            passed = bool(grade["passed"])
            rec = {
                "task_id": c_spec.task_id,
                "track": "B_multifile_coding",
                "language": c_spec.language,
                "title": c_spec.title,
                "config": cfg_name,
                "passed": passed,
                "stray_files": grade["stray_files"],
                "grade_stdout": grade["stdout"][-1200:],
                "grade_stderr": grade["stderr"][-1200:],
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

    write_markdown_summary(records, out_md_path)
    print(f"\n[COMPLETE] Wrote {out_json_path} and {out_md_path}", flush=True)


def write_markdown_summary(records: List[Dict[str, Any]], out_md_path: pathlib.Path) -> None:
    by_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    task_order: List[str] = []
    for r in records:
        tid = r["task_id"]
        if tid not in by_task:
            by_task[tid] = {}
            task_order.append(tid)
        by_task[tid][r["config"]] = r

    tracks = [
        ("A1_pure_reasoning", "Track A1 — Pure Non-Code Reasoning (Zero Code Execution)"),
        ("A2_quant_reasoning", "Track A2 — Quantitative & Algorithmic Reasoning (Default `pi` Tools)"),
        ("B_multifile_coding", "Track B — Multi-File Software Engineering (Python & TypeScript, Hidden Test Suites)"),
    ]

    lines: List[str] = [
        "# `pi-qwen4-boost` Head-to-Head Benchmark Results",
        "",
        "- **Model:** `Qwen4-35B-A3B-NVFP4` (`35B` total / `3B` active MoE, Basalt v0.7.0 + `DFlash2`, `--thinking high`)",
        "- **Agent CLI:** `@earendil-works/pi-coding-agent` v1.8.0 (identical `models.json` and prompts across both runs)",
        "",
        "## Aggregate Summary",
        "",
        "| Track | Tasks | Stock `pi` (`raw_pi`) | **`pi + pi-qwen4-boost`** | Delta |",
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
            f"| **Overall Total** | **{tot_n}** | {tot_raw}/{tot_n} ({raw_pct:.1f}%) | **{tot_boost}/{tot_n} ({boost_pct:.1f}%)** | **{sign}{delta_pct:.1f} pp** |"
        )

    lines.extend([
        "",
        "## Per-Task Breakdown",
        "",
        "| Task | Track | Stock `pi` | **`pi + pi-qwen4-boost`** | Stock Tools / Notes | Boost Tools / Notes |",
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
        bst_note = f"tools={','.join(sorted(set(r_bst.get('tool_calls', [])))) or 'none'}, trunc={r_bst.get('length_truncations', 0)}"
        if "extracted" in r_bst and not r_bst.get("passed"):
            bst_note += f", got=`{r_bst.get('extracted') or 'empty'}`"
        lines.append(f"| `{tid}` | `{track}` | {raw_cell} | {bst_cell} | {raw_note} | {bst_note} |")

    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
