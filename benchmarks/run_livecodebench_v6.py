#!/usr/bin/env python3
"""
Official LiveCodeBench v6 (`livecodebench/code_generation_lite`, `test6.jsonl`)
evaluation runner for `pi + pi-qwen4-boost` on Qwen4-35B-A3B-NVFP4, compared
against official published Qwen 35B-A3B reference numbers.

Methodology:
- Stratified deterministic sample (seed=42) matching exact `test6.jsonl`
  difficulty proportions (Easy ~25%, Medium ~30%, Hard ~45%), or full 175-task split.
- Zero private-test leakage: the agent only receives `question_content` and
  `starter_code` (never `private_test_cases`).
- Strict official grading: `solution.py` must pass 100% of all `public_test_cases`
  AND `private_test_cases` within per-test execution timeouts.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import pathlib
import pickle
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

BENCH_DIR = pathlib.Path(__file__).resolve().parent
PKG_ROOT = BENCH_DIR.parent
PI_BIN = PKG_ROOT / "node_modules" / ".bin" / "pi"


def decode_test_cases(raw: str) -> List[Dict[str, Any]]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        decompressed = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        inner = pickle.loads(decompressed)
        if isinstance(inner, (bytes, bytearray)):
            inner = inner.decode("utf-8")
        if isinstance(inner, str):
            return json.loads(inner)
        return list(inner)


def select_stratified_lcb_v6(rows: List[Dict[str, Any]], n: int, seed: int = 42) -> List[Dict[str, Any]]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    by_diff: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for r in sorted(rows, key=lambda x: str(x.get("question_id", ""))):
        d = str(r.get("difficulty", "medium")).lower()
        by_diff.setdefault(d, []).append(r)

    rng = random.Random(seed)
    for d in ("easy", "medium", "hard"):
        rng.shuffle(by_diff[d])

    total = len(rows)
    n_easy = round(n * len(by_diff["easy"]) / total)
    n_med = round(n * len(by_diff["medium"]) / total)
    n_hard = n - n_easy - n_med

    selected = (
        by_diff["easy"][:n_easy]
        + by_diff["medium"][:n_med]
        + by_diff["hard"][:n_hard]
    )
    return selected


def outputs_match_stdin(actual: str, expected: str) -> bool:
    act_s = actual.strip()
    exp_s = expected.strip()
    if act_s == exp_s:
        return True
    act_toks = act_s.split()
    exp_toks = exp_s.split()
    if len(act_toks) != len(exp_toks):
        return False
    for a, e in zip(act_toks, exp_toks):
        if a == e:
            continue
        # Official LCB float tolerance ONLY when token represents a floating-point decimal
        if "." in e or "e" in e.lower():
            try:
                af = float(a)
                ef = float(e)
                if math.isfinite(af) and math.isfinite(ef) and math.isclose(af, ef, rel_tol=1e-6, abs_tol=1e-6):
                    continue
            except ValueError:
                pass
        return False
    return True


def extract_code_fallback(final_text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", final_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    return ""


def grade_lcb_solution(
    solution_code: str,
    problem: Dict[str, Any],
    per_test_timeout_sec: float = 6.0,
) -> Dict[str, Any]:
    if not solution_code.strip():
        return {"passed": False, "passed_tests": 0, "total_tests": 0, "reason": "empty_solution"}

    pub_cases = decode_test_cases(problem.get("public_test_cases", ""))
    priv_cases = decode_test_cases(problem.get("private_test_cases", ""))
    all_cases = pub_cases + priv_cases
    total_tests = len(all_cases)
    if total_tests == 0:
        return {"passed": False, "passed_tests": 0, "total_tests": 0, "reason": "no_tests"}

    meta_raw = problem.get("metadata") or "{}"
    meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
    func_name = meta.get("func_name")
    is_functional = bool(func_name) or (all_cases[0].get("testtype") == "functional")

    with tempfile.TemporaryDirectory(prefix="lcb_grade_") as tmpd:
        tmp_path = pathlib.Path(tmpd)
        if not is_functional:
            sol_file = tmp_path / "solution.py"
            sol_file.write_text(solution_code, encoding="utf-8")
            passed_cnt = 0
            for idx, tc in enumerate(all_cases):
                inp = str(tc.get("input", ""))
                if not inp.endswith("\n"):
                    inp += "\n"
                exp = str(tc.get("output", ""))
                try:
                    proc = subprocess.run(
                        [sys.executable, "-u", str(sol_file)],
                        input=inp,
                        capture_output=True,
                        text=True,
                        timeout=per_test_timeout_sec,
                        cwd=tmpd,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "passed": False,
                        "passed_tests": passed_cnt,
                        "total_tests": total_tests,
                        "reason": f"TLE on test #{idx + 1}",
                    }
                if proc.returncode != 0:
                    return {
                        "passed": False,
                        "passed_tests": passed_cnt,
                        "total_tests": total_tests,
                        "reason": f"RE on test #{idx + 1}: {proc.stderr.strip()[-240:]}",
                    }
                if not outputs_match_stdin(proc.stdout, exp):
                    return {
                        "passed": False,
                        "passed_tests": passed_cnt,
                        "total_tests": total_tests,
                        "reason": f"WA on test #{idx + 1}",
                    }
                passed_cnt += 1
            return {"passed": True, "passed_tests": passed_cnt, "total_tests": total_tests, "reason": "OK"}

        # Functional (LeetCode class Solution) harness
        prelude = (
            "from typing import *\n"
            "from collections import *\n"
            "from functools import *\n"
            "from heapq import *\n"
            "from bisect import *\n"
            "import itertools, math, sys, re, copy\n"
            "sys.setrecursionlimit(200000)\n\n"
        )
        (tmp_path / "user_sol.py").write_text(prelude + solution_code + "\n", encoding="utf-8")
        (tmp_path / "cases.json").write_text(json.dumps(all_cases), encoding="utf-8")
        harness_code = f"""
import json, math, signal, sys
import user_sol

def _alarm_handler(signum, frame):
    raise TimeoutError("TLE")

signal.signal(signal.SIGALRM, _alarm_handler)

def values_equal(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(values_equal(a[k], b[k]) for k in a)
    return a == b

cases = json.load(open("cases.json"))
passed = 0
for idx, tc in enumerate(cases):
    raw_lines = [ln for ln in tc["input"].splitlines() if ln.strip() != ""]
    args = [json.loads(ln) for ln in raw_lines]
    expected = json.loads(tc["output"])
    sol = user_sol.Solution()
    fn = getattr(sol, {func_name!r})
    signal.setitimer(signal.ITIMER_REAL, {per_test_timeout_sec})
    try:
        actual = fn(*args)
    except TimeoutError:
        print(json.dumps({{"passed": False, "passed_tests": passed, "reason": f"TLE on test #{{idx+1}}"}}))
        sys.exit(0)
    except Exception as exc:
        print(json.dumps({{"passed": False, "passed_tests": passed, "reason": f"RE on test #{{idx+1}}: {{type(exc).__name__}}: {{exc}}"}}))
        sys.exit(0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if not values_equal(actual, expected):
        print(json.dumps({{"passed": False, "passed_tests": passed, "reason": f"WA on test #{{idx+1}}"}}))
        sys.exit(0)
    passed += 1

print(json.dumps({{"passed": True, "passed_tests": passed, "reason": "OK"}}))
"""
        (tmp_path / "runner.py").write_text(harness_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-u", str(tmp_path / "runner.py")],
                capture_output=True,
                text=True,
                timeout=max(30.0, per_test_timeout_sec * min(total_tests, 30)),
                cwd=tmpd,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "passed_tests": 0, "total_tests": total_tests, "reason": "Batch TLE"}

        if proc.returncode != 0:
            return {
                "passed": False,
                "passed_tests": 0,
                "total_tests": total_tests,
                "reason": f"Import/Syntax Error: {proc.stderr.strip()[-260:]}",
            }
        last_ln = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if not last_ln:
            return {"passed": False, "passed_tests": 0, "total_tests": total_tests, "reason": "Malformed runner output"}
        res = json.loads(last_ln[-1])
        res["total_tests"] = total_tests
        return res


def build_lcb_prompt(problem: Dict[str, Any]) -> str:
    title = problem.get("question_title", "")
    content = problem.get("question_content", "")
    starter = (problem.get("starter_code") or "").strip()
    meta_raw = problem.get("metadata") or "{}"
    meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
    func_name = meta.get("func_name")

    if starter or func_name:
        format_instr = (
            f"Write your complete Python 3 solution into `solution.py` in the current working directory, "
            f"implementing `class Solution` with method `{func_name}` matching this starter template:\n\n"
            f"```python\n{starter}\n```\n\n"
            "Include any required standard-library imports at the top of `solution.py`. Do NOT read from stdin at import time."
        )
    else:
        format_instr = (
            "Write a complete standalone Python 3 program into `solution.py` in the current working directory "
            "that reads input from `sys.stdin` and prints the exact required output to `stdout`."
        )

    return (
        f"Solve the following competitive programming problem accurately and efficiently in Python 3:\n\n"
        f"### {title}\n\n"
        f"{content}\n\n"
        f"### Deliverable & Verification Instructions\n"
        f"1. {format_instr}\n"
        f"2. Before finalizing `solution.py`, use `verify_probe` (`runtime='python'`) to test all sample cases, "
        f"degenerate boundary inputs (N=0/1/2, extremes, ties, negative/modular edge cases), small-N brute-force differential checks where applicable, "
        f"and worst-case asymptotic runtime in Python 3 (must run well under 2 seconds on max constraints).\n"
        f"3. Ensure `solution.py` is saved cleanly on disk before finishing."
    )


def run_single_lcb_problem(
    problem: Dict[str, Any],
    port: int,
    thinking: str,
    timeout_sec: int,
    model_label: str = "Qwen4-35B-A3B-MXFP8",
) -> Dict[str, Any]:
    qid = str(problem.get("question_id", ""))
    diff = str(problem.get("difficulty", ""))
    platform = str(problem.get("platform", ""))
    prompt = build_lcb_prompt(problem)

    with tempfile.TemporaryDirectory(prefix=f"lcb_ws_{qid}_") as ws_tmp, tempfile.TemporaryDirectory(
        prefix="lcb_agent_"
    ) as ag_tmp:
        ws_dir = pathlib.Path(ws_tmp)
        ag_dir = pathlib.Path(ag_tmp)

        models_cfg = {
            "providers": {
                "basalt": {
                    "baseUrl": f"http://127.0.0.1:{port}/v1",
                    "api": "openai-completions",
                    "apiKey": "local",
                    "models": [
                        {
                            "id": "qwen4-35b",
                            "name": model_label,
                            "reasoning": True,
                            "input": ["text"],
                            "contextWindow": 196608,
                            "maxTokens": 16384,
                            "thinkingLevelMap": {
                                "minimal": "low",
                                "low": "low",
                                "medium": "medium",
                                "high": "high",
                                "xhigh": "xhigh",
                                "max": "xhigh",
                            },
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
        (ag_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")
        (ag_dir / "settings.json").write_text(
            json.dumps({"packages": [str(PKG_ROOT)]}, indent=2),
            encoding="utf-8",
        )

        cmd = [
            str(PI_BIN),
            "--agent-dir",
            str(ag_dir),
            "--no-session",
            "--provider",
            "basalt",
            "--model",
            "qwen4-35b",
            "--thinking",
            thinking,
            "--mode",
            "json",
            "-p",
            prompt,
        ]

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(ws_dir), capture_output=True, text=True, timeout=timeout_sec)
            stdout = proc.stdout
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (
                exc.stdout
                if isinstance(exc.stdout, str)
                else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            )
        elapsed = round(time.monotonic() - t0, 2)

        tool_calls: List[str] = []
        turns = 0
        assistant_texts: List[str] = []
        for ln in stdout.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            et = ev.get("type")
            if et == "tool_execution_start":
                tool_calls.append(str(ev.get("toolName", "")))
            elif et == "turn_end":
                turns += 1
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant":
                    for blk in msg.get("content") or []:
                        if blk.get("type") == "text" and blk.get("text"):
                            assistant_texts.append(blk["text"])

        sol_path = ws_dir / "solution.py"
        if sol_path.exists():
            sol_code = sol_path.read_text(encoding="utf-8")
        else:
            sol_code = extract_code_fallback(assistant_texts[-1] if assistant_texts else "")

        grade = grade_lcb_solution(sol_code, problem)
        return {
            "question_id": qid,
            "question_title": problem.get("question_title", ""),
            "platform": platform,
            "difficulty": diff,
            "passed": bool(grade["passed"]),
            "passed_tests": grade["passed_tests"],
            "total_tests": grade["total_tests"],
            "reason": grade["reason"],
            "elapsed_sec": elapsed,
            "turns": turns,
            "tool_calls": tool_calls,
            "timed_out": timed_out,
        }


def get_boost_version() -> str:
    try:
        pkg = json.loads((PKG_ROOT / "package.json").read_text(encoding="utf-8"))
        return str(pkg.get("version", "0.6.2"))
    except Exception:
        return "0.6.2"


def write_lcb_markdown(
    records: List[Dict[str, Any]],
    out_md: pathlib.Path,
    total_pool: int,
    model_label: str = "Qwen4-35B-A3B-MXFP8",
    thinking: str = "xhigh",
    timeout_sec: int = 900,
) -> None:
    n = len(records)
    passed = sum(1 for r in records if r["passed"])
    pct = 100.0 * passed / n if n else 0.0
    boost_ver = get_boost_version()

    by_diff = {}
    for d in ("easy", "medium", "hard"):
        sub = [r for r in records if r["difficulty"].lower() == d]
        if sub:
            p = sum(1 for r in sub if r["passed"])
            by_diff[d] = f"{p}/{len(sub)} ({100.0 * p / len(sub):.1f}%)"
        else:
            by_diff[d] = "n/a"

    lines = [
        f"# LiveCodeBench v6 Evaluation — `{model_label}` + `pi-qwen4-boost (v{boost_ver})` vs Official Reference Numbers",
        "",
        f"- **Dataset:** Official `livecodebench/code_generation_lite` (`test6.jsonl` / `v6`, stratified fixed-seed `seed=42` sample of `N={n}` out of `{total_pool}` matching exact Easy/Medium/Hard proportions)",
        f"- **Model:** `{model_label}` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking {thinking}`, `{timeout_sec}s` timeout)",
        f"- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v{boost_ver} (`--thinking {thinking}`)",
        "",
        "## Comparison Against Published Qwen 35B-A3B Reference Scores",
        "",
        "| Model / Harness | LiveCodeBench v6 Pass@1 | Easy | Medium | Hard | Notes |",
        "|---|---:|---:|---:|---:|---|",
        "| Qwen4-35B-A3B (BF16 Single-Pass Community Reference) | 70.9% | — | — | — | Single-pass (124/175 on `test6.jsonl`) |",
        "| Qwen3.5-35B-A3B (Official Alibaba Model Card Reference) | 74.6% | — | — | — | Published official reference |",
        "| Qwen3.6-35B-A3B (Official Alibaba Model Card Reference) | 80.4% | — | — | — | Published official reference |",
        "| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost` (v0.2.0) | 85.0% (34/40) | 10/10 (100.0%) | 11/12 (91.7%) | 13/18 (72.2%) | Prior v0.2 run (`--thinking high`, `270s` cap) |",
        "| Qwen4-35B-A3B-MXFP8 (fp16 KV) + `pi-qwen4-boost` (v0.6.2) | 87.5% (35/40) | 10/10 (100.0%) | 10/12 (83.3%) | 15/18 (83.3%) | Prior v0.6.2 run (`--thinking xhigh`, `900s` cap) |",
        f"| **`{model_label}` + `pi-qwen4-boost` (v{boost_ver})** | **{pct:.1f}% ({passed}/{n})** | **{by_diff['easy']}** | **{by_diff['medium']}** | **{by_diff['hard']}** | **Agentic `verify_probe` + `adversarial_check` (`--thinking {thinking}`)** |",
        "",
        "## Per-Problem Results",
        "",
        "| # | ID | Platform | Difficulty | Result | Official Tests | Time | Turns | Tools Used |",
        "|---:|---|---|---|---|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(records, start=1):
        res_str = "**PASS**" if r["passed"] else f"FAIL ({r['reason'][:40]})"
        tools_str = ",".join(sorted(set(r["tool_calls"]))) or "none"
        lines.append(
            f"| {idx} | `{r['question_id']}` | {r['platform']} | {r['difficulty']} | {res_str} | {r['passed_tests']}/{r['total_tests']} | {r['elapsed_sec']}s | {r.get('turns', 0)} | {tools_str} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--timeout", type=int, default=270)
    ap.add_argument("--model-label", default="Qwen4-35B-A3B-MXFP8 (fp16 KV)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out-json completed records")
    ap.add_argument("--out-json", default=str(BENCH_DIR / "lcb_v6_results.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "LIVECODEBENCH_RESULTS.md"))
    args = ap.parse_args()

    cached_snaps = sorted(
        pathlib.Path.home().glob(
            ".cache/huggingface/hub/datasets--livecodebench--code_generation_lite/snapshots/*/test6.jsonl"
        )
    )
    if cached_snaps:
        t6_path = str(cached_snaps[-1])
    else:
        from huggingface_hub import hf_hub_download

        t6_path = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    all_rows = [json.loads(line) for line in open(t6_path, encoding="utf-8")]
    selected = select_stratified_lcb_v6(all_rows, args.sample_size, seed=args.seed)

    print(
        f"[LCB-v6] Selected N={len(selected)}/{len(all_rows)} problems (seed={args.seed}): "
        f"{dict(Counter(r['difficulty'] for r in selected))} | workers={args.workers}",
        flush=True,
    )

    out_json = pathlib.Path(args.out_json)
    out_md = pathlib.Path(args.out_md)
    lock = threading.Lock()
    records: List[Dict[str, Any]] = []
    done_qids: set[str] = set()
    if args.resume and out_json.exists():
        existing = json.loads(out_json.read_text(encoding="utf-8")).get("records", [])
        qid_to_idx = {str(p.get("question_id", "")): i for i, p in enumerate(selected)}
        for r in existing:
            qid = str(r.get("question_id", ""))
            if qid in qid_to_idx and qid not in done_qids:
                r["order_idx"] = qid_to_idx[qid]
                records.append(r)
                done_qids.add(qid)
        print(f"[LCB-v6] Resumed {len(records)}/{len(selected)} completed problems from {out_json}", flush=True)

    def _task(idx_prob: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, prob = idx_prob
        print(
            f"[LCB START {idx + 1}/{len(selected)}] {prob['question_id']} ({prob['platform']}/{prob['difficulty']}): {prob['question_title']}",
            flush=True,
        )
        rec = run_single_lcb_problem(
            prob,
            port=args.port,
            thinking=args.thinking,
            timeout_sec=args.timeout,
            model_label=args.model_label,
        )
        rec["order_idx"] = idx
        with lock:
            records.append(rec)
            ordered = sorted(records, key=lambda x: x["order_idx"])
            passed_so_far = sum(1 for x in ordered if x["passed"])
            out_json.write_text(json.dumps({"records": ordered}, indent=2), encoding="utf-8")
            write_lcb_markdown(
                ordered,
                out_md,
                len(all_rows),
                model_label=args.model_label,
                thinking=args.thinking,
                timeout_sec=args.timeout,
            )
            status = "PASS" if rec["passed"] else f"FAIL ({rec['reason']})"
            print(
                f"[LCB DONE {len(ordered)}/{len(selected)}] {rec['question_id']} ({rec['difficulty']}) -> {status} "
                f"[{rec['passed_tests']}/{rec['total_tests']} tests, {rec['elapsed_sec']}s] | Running score: {passed_so_far}/{len(ordered)} ({100.0 * passed_so_far / len(ordered):.1f}%)",
                flush=True,
            )
        return rec

    pending = [(i, p) for i, p in enumerate(selected) if str(p.get("question_id", "")) not in done_qids]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_task, pending))

    ordered = sorted(records, key=lambda x: x["order_idx"])
    passed_total = sum(1 for x in ordered if x["passed"])
    print(
        f"\n[LCB-v6 COMPLETE] Final Score: {passed_total}/{len(ordered)} ({100.0 * passed_total / len(ordered):.1f}%) -> {out_md}",
        flush=True,
    )


if __name__ == "__main__":
    main()
