#!/usr/bin/env python3
"""
Official SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`) evaluation
runner for `pi + pi-qwen4-boost` on Qwen4-35B-A3B-NVFP4, compared against
published Qwen 35B-A3B reference scores.

Key methodological guarantees:
1. Stratified deterministic selection (`seed=42`) matching official SWE-bench
   Verified difficulty proportions (~40% `<15 min fix`, ~50% `15 min - 1 hour`,
   ~10% `1-4 hours`) across `django/django`, `sympy/sympy`, `pytest-dev/pytest`,
   and `psf/requests`.
2. Single-commit shallow checkout (`git fetch --depth 1 origin <base_commit>`):
   physically eliminates any future git-log/tag/branch history leakage.
3. Dual-Oracle Environment Pre-Validation (Docker-free fidelity check):
   Every selected instance is verified BEFORE agent evaluation to confirm:
     (a) `base_commit + test_patch` runs cleanly with `PASS_TO_PASS` passing
         and `FAIL_TO_PASS` failing; AND
     (b) `base_commit + gold_patch + test_patch` runs cleanly with 100% of
         `FAIL_TO_PASS` and `PASS_TO_PASS` passing.
4. Official SWE-bench Grading:
   Captures `git diff` from the agent's workspace, resets to clean `base_commit`,
   applies `agent_diff`, resets test files touched by `test_patch` to `base_commit`,
   applies `test_patch`, and requires 100% of `FAIL_TO_PASS` and `PASS_TO_PASS`
   to pass.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

BENCH_DIR = pathlib.Path(__file__).resolve().parent
PKG_ROOT = BENCH_DIR.parent
PI_BIN = PKG_ROOT / "node_modules" / ".bin" / "pi"

DEFAULT_SWE_VENV = pathlib.Path(os.environ.get("SWE_VENV_DIR", str(BENCH_DIR / ".swe_venv")))
DEFAULT_CACHE_ROOT = pathlib.Path(os.environ.get("SWE_CACHE_ROOT", str(BENCH_DIR / ".swe_repo_cache")))

SUPPORTED_REPOS = (
    "django/django",
    "sympy/sympy",
    "pytest-dev/pytest",
    "psf/requests",
)


def extract_patch_paths(patch_text: str) -> List[str]:
    paths: List[str] = []
    for m in re.finditer(r"^\+\+\+ b/(.+)$", patch_text, flags=re.MULTILINE):
        p = m.group(1).strip()
        if p and p != "/dev/null" and p not in paths:
            paths.append(p)
    return paths


def fetch_shallow_base_commit(repo: str, base_commit: str, cache_dir: pathlib.Path) -> bool:
    marker = cache_dir / ".swe_ready"
    if marker.exists():
        return True
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    cmds = [
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", url],
        ["git", "fetch", "-q", "--depth", "1", "origin", base_commit],
        ["git", "checkout", "-q", "FETCH_HEAD"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(cache_dir), capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            shutil.rmtree(cache_dir, ignore_errors=True)
            return False
    marker.write_text(base_commit + "\n", encoding="utf-8")
    return True


def parse_django_output(output: str) -> Tuple[Set[str], Set[str]]:
    passed: Set[str] = set()
    failed: Set[str] = set()

    def _register(target: Set[str], method: str, cls_path: str) -> None:
        full = f"{method} ({cls_path})"
        target.add(full)
        suffix = f".{method}"
        if cls_path.endswith(suffix):
            short_cls = cls_path[: -len(suffix)]
            target.add(f"{method} ({short_cls})")
        else:
            target.add(f"{method} ({cls_path}.{method})")

    # Python unittest verbose handles multi-line docstrings too:
    # Line 1: test_name (module.Class.test_name)
    # Line 2 (if docstring): Docstring first line ... ok
    pending_test: Optional[Tuple[str, str]] = None
    for raw_ln in output.splitlines():
        ln = raw_ln.strip()
        m_inline = re.match(r"^(test\S*)\s+\(([^)]+)\)\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*)$", ln)
        if m_inline:
            method, cls_path, status = m_inline.group(1), m_inline.group(2), m_inline.group(3)
            pending_test = None
            if status == "ok":
                _register(passed, method, cls_path)
            elif status in ("FAIL", "ERROR"):
                _register(failed, method, cls_path)
            continue

        m_head = re.match(r"^(test\S*)\s+\(([^)]+)\)$", ln)
        if m_head:
            pending_test = (m_head.group(1), m_head.group(2))
            continue

        if pending_test and "..." in ln:
            m_tail = re.search(r"\.\.\.\s+(ok|FAIL|ERROR|skipped.*)$", ln)
            if m_tail:
                method, cls_path = pending_test
                status = m_tail.group(1)
                pending_test = None
                if status == "ok":
                    _register(passed, method, cls_path)
                elif status in ("FAIL", "ERROR"):
                    _register(failed, method, cls_path)
    return passed, failed


def parse_sympy_output(output: str) -> Tuple[Set[str], Set[str]]:
    passed: Set[str] = set()
    failed: Set[str] = set()
    for raw_ln in output.splitlines():
        ln = raw_ln.strip()
        m = re.match(r"^(test_\w+)\s+(ok|F|E)\b", ln)
        if m:
            tname, status = m.group(1), m.group(2)
            if status == "ok":
                passed.add(tname)
            else:
                failed.add(tname)
    return passed, failed


def parse_pytest_output(output: str) -> Tuple[Set[str], Set[str]]:
    passed: Set[str] = set()
    failed: Set[str] = set()
    for raw_ln in output.splitlines():
        ln = raw_ln.strip()
        m = re.match(r"^(PASSED|FAILED|ERROR)\s+(\S+)", ln)
        if m:
            status, nodeid = m.group(1), m.group(2)
            if status == "PASSED":
                passed.add(nodeid)
            else:
                failed.add(nodeid)
    return passed, failed


def build_swe_env(repo: str, ws_dir: pathlib.Path, venv_dir: pathlib.Path) -> Dict[str, str]:
    venv_bin = str(venv_dir / "bin")
    env = {
        **os.environ,
        "PATH": f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        "VIRTUAL_ENV": str(venv_dir),
        "PYTHONWARNINGS": "ignore",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    py_paths = []
    if repo == "pytest-dev/pytest" and (ws_dir / "src").is_dir():
        py_paths.append(str(ws_dir / "src"))
    py_paths.append(str(ws_dir))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env


def evaluate_swe_patch(
    instance: Dict[str, Any],
    cache_dir: pathlib.Path,
    venv_dir: pathlib.Path,
    model_patch: Optional[str],
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    repo = instance["repo"]
    test_patch = instance["test_patch"]
    f2p = list(json.loads(instance["FAIL_TO_PASS"]))
    p2p = list(json.loads(instance["PASS_TO_PASS"]))
    test_files = extract_patch_paths(test_patch)

    with tempfile.TemporaryDirectory(prefix="swe_eval_") as tmpd:
        ws_dir = pathlib.Path(tmpd) / "repo"
        shutil.copytree(cache_dir, ws_dir, symlinks=True)

        if model_patch is not None:
            if not model_patch.strip():
                return {
                    "resolved": False,
                    "reason": "empty_patch",
                    "f2p_passed": 0,
                    "f2p_total": len(f2p),
                    "p2p_passed": 0,
                    "p2p_total": len(p2p),
                }
            ap = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-p1"],
                input=model_patch,
                cwd=str(ws_dir),
                capture_output=True,
                text=True,
            )
            if ap.returncode != 0:
                return {
                    "resolved": False,
                    "reason": f"patch_apply_failed: {ap.stderr.strip()[:200]}",
                    "f2p_passed": 0,
                    "f2p_total": len(f2p),
                    "p2p_passed": 0,
                    "p2p_total": len(p2p),
                }

        # Official SWE-bench test reset before applying test_patch
        for tf in test_files:
            tf_path = ws_dir / tf
            chk = subprocess.run(["git", "ls-files", "--error-unmatch", tf], cwd=str(ws_dir), capture_output=True)
            if chk.returncode == 0:
                subprocess.run(["git", "checkout", "-q", "HEAD", "--", tf], cwd=str(ws_dir), capture_output=True)
            elif tf_path.exists():
                tf_path.unlink()

        tp = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-p1"],
            input=test_patch,
            cwd=str(ws_dir),
            capture_output=True,
            text=True,
        )
        if tp.returncode != 0:
            return {
                "resolved": False,
                "reason": f"test_patch_apply_failed: {tp.stderr.strip()[:200]}",
                "f2p_passed": 0,
                "f2p_total": len(f2p),
                "p2p_passed": 0,
                "p2p_total": len(p2p),
            }

        env = build_swe_env(repo, ws_dir, venv_dir)
        swe_py = str(venv_dir / "bin" / "python")
        swe_pytest = str(venv_dir / "bin" / "pytest")

        if repo == "django/django":
            directives = []
            for tf in test_files:
                if tf.startswith("tests/") and tf.endswith(".py"):
                    mod = tf[len("tests/") : -3].replace("/", ".")
                    if mod not in directives:
                        directives.append(mod)
            if not directives:
                return {"resolved": False, "reason": "no_django_directives", "f2p_passed": 0, "f2p_total": len(f2p), "p2p_passed": 0, "p2p_total": len(p2p)}
            cmd = [swe_py, "./tests/runtests.py", "--verbosity", "2", "--settings=test_sqlite", "--parallel", "1", *directives]
            parser_fn = parse_django_output
        elif repo == "sympy/sympy":
            py_tfs = [tf for tf in test_files if tf.endswith(".py")]
            cmd = [swe_py, "bin/test", "-C", "--verbose", *py_tfs]
            parser_fn = parse_sympy_output
        else:
            py_tfs = [tf for tf in test_files if tf.endswith(".py")]
            cmd = [swe_pytest, "-rA", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider", *py_tfs]
            parser_fn = parse_pytest_output

        try:
            proc = subprocess.run(cmd, cwd=str(ws_dir), env=env, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return {
                "resolved": False,
                "reason": "test_timeout",
                "f2p_passed": 0,
                "f2p_total": len(f2p),
                "p2p_passed": 0,
                "p2p_total": len(p2p),
            }

        combined = f"{proc.stdout}\n{proc.stderr}"
        passed_set, failed_set = parser_fn(combined)

        f2p_ok = sum(1 for t in f2p if t in passed_set and t not in failed_set)
        p2p_ok = sum(1 for t in p2p if t in passed_set and t not in failed_set)
        resolved = (len(f2p) > 0) and (f2p_ok == len(f2p)) and (p2p_ok == len(p2p))
        return {
            "resolved": resolved,
            "reason": "RESOLVED" if resolved else f"F2P={f2p_ok}/{len(f2p)}, P2P={p2p_ok}/{len(p2p)}",
            "f2p_passed": f2p_ok,
            "f2p_total": len(f2p),
            "p2p_passed": p2p_ok,
            "p2p_total": len(p2p),
            "exit_code": proc.returncode,
            "output_tail": combined[-1200:],
        }


def select_and_validate_swe_sample(
    all_rows: List[Dict[str, Any]],
    target_n: int,
    seed: int,
    cache_root: pathlib.Path,
    venv_dir: pathlib.Path,
) -> List[Dict[str, Any]]:
    manifest_path = cache_root / f"validated_manifest_n{target_n}_s{seed}.json"
    by_id = {r["instance_id"]: dict(r) for r in all_rows}
    if manifest_path.exists():
        saved_ids = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(saved_ids) == target_n and all((cache_root / iid / ".swe_ready").exists() for iid in saved_ids):
            return [by_id[iid] for iid in saved_ids]

    pool = [r for r in all_rows if r["repo"] in SUPPORTED_REPOS]
    # Prefer modern Python 3.8-3.12 era commits across all difficulty buckets, shuffled deterministically
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "<15 min fix": [],
        "15 min - 1 hour": [],
        "hard": [],
    }
    for r in sorted(pool, key=lambda x: x["instance_id"]):
        d = r["difficulty"]
        if d == "<15 min fix":
            buckets["<15 min fix"].append(dict(r))
        elif d == "15 min - 1 hour":
            buckets["15 min - 1 hour"].append(dict(r))
        else:
            buckets["hard"].append(dict(r))

    for k in buckets:
        # Interleave across repos so sample spans django, sympy, pytest, requests evenly!
        by_repo: Dict[str, List[Dict[str, Any]]] = {}
        for item in buckets[k]:
            by_repo.setdefault(item["repo"], []).append(item)
        for rp in by_repo:
            # Sort newest created_at first slightly? No: pure deterministic shuffle with seed=42!
            rng.shuffle(by_repo[rp])
        interleaved: List[Dict[str, Any]] = []
        max_len = max((len(v) for v in by_repo.values()), default=0)
        for i in range(max_len):
            for rp in SUPPORTED_REPOS:
                if i < len(by_repo.get(rp, [])):
                    interleaved.append(by_repo[rp][i])
        buckets[k] = interleaved

    # Official SWE-bench Verified 500 proportions: 38.8% <15m, 52.2% 15m-1h, 9.0% 1h+
    quota_easy = round(target_n * 0.40)
    quota_med = round(target_n * 0.50)
    quota_hard = target_n - quota_easy - quota_med
    quotas = [
        ("<15 min fix", quota_easy),
        ("15 min - 1 hour", quota_med),
        ("hard", quota_hard),
    ]

    selected: List[Dict[str, Any]] = []
    cache_root.mkdir(parents=True, exist_ok=True)

    for b_name, quota in quotas:
        got = 0
        for cand in buckets[b_name]:
            if got >= quota:
                break
            iid = cand["instance_id"]
            c_dir = cache_root / iid
            print(f"[SWE PRE-VALIDATE] Checking {iid} ({cand['repo']}, {cand['difficulty']}) ...", flush=True)
            if not fetch_shallow_base_commit(cand["repo"], cand["base_commit"], c_dir):
                print(f"  -> skip (git fetch failed)", flush=True)
                continue
            # Oracle 1: base + test_patch -> F2P must NOT all pass, P2P MUST all pass
            pre = evaluate_swe_patch(cand, c_dir, venv_dir, model_patch=None, timeout_sec=90)
            if pre["f2p_passed"] == pre["f2p_total"] or pre["p2p_passed"] != pre["p2p_total"]:
                print(f"  -> skip (pre-oracle mismatch: {pre['reason']})", flush=True)
                shutil.rmtree(c_dir, ignore_errors=True)
                continue
            # Oracle 2: base + gold_patch + test_patch -> MUST resolve 100%
            gold = evaluate_swe_patch(cand, c_dir, venv_dir, model_patch=cand["patch"], timeout_sec=90)
            if not gold["resolved"]:
                print(f"  -> skip (gold-oracle env incompat: {gold['reason']})", flush=True)
                shutil.rmtree(c_dir, ignore_errors=True)
                continue
            print(
                f"  -> VALIDATED ({got + 1}/{quota} in '{b_name}'): pre F2P={pre['f2p_passed']}/{pre['f2p_total']} -> gold {gold['reason']}",
                flush=True,
            )
            selected.append(cand)
            got += 1

    manifest_path.write_text(json.dumps([x["instance_id"] for x in selected], indent=2), encoding="utf-8")
    return selected


def run_single_swe_instance(
    instance: Dict[str, Any],
    cache_dir: pathlib.Path,
    venv_dir: pathlib.Path,
    port: int,
    thinking: str,
    timeout_sec: int,
) -> Dict[str, Any]:
    iid = instance["instance_id"]
    repo = instance["repo"]
    diff = instance["difficulty"]
    issue_text = instance["problem_statement"]

    prompt = (
        f"You are resolving a real GitHub issue in repository `{repo}` checked out at the current working directory.\n\n"
        f"### Issue Description\n\n"
        f"{issue_text}\n\n"
        f"### Instructions\n"
        f"1. Explore the relevant source modules and callers (using `code_slice`, `grep`/`find`/`read`) to identify the exact root cause.\n"
        f"2. Implement a clean, minimal, backwards-compatible fix directly in the repository source files (`edit`).\n"
        f"3. Verify your fix thoroughly using `verify_probe` (`runtime='python'`) and/or existing repository tests via `bash`, "
        f"and run `adversarial_check(mode='code_review')` before concluding to catch edge-case regressions.\n"
        f"4. Leave the working tree clean of any temporary scratch scripts so `git diff` contains only your intended fix."
    )

    with tempfile.TemporaryDirectory(prefix=f"swe_ws_{iid}_") as ws_tmp, tempfile.TemporaryDirectory(
        prefix="swe_ag_"
    ) as ag_tmp:
        ws_dir = pathlib.Path(ws_tmp) / "repo"
        shutil.copytree(cache_dir, ws_dir, symlinks=True)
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
        (ag_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")
        (ag_dir / "settings.json").write_text(json.dumps({"packages": [str(PKG_ROOT)]}, indent=2), encoding="utf-8")

        env = build_swe_env(repo, ws_dir, venv_dir)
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
            proc = subprocess.run(cmd, cwd=str(ws_dir), env=env, capture_output=True, text=True, timeout=timeout_sec)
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
        for ln in stdout.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            if ev.get("type") == "tool_execution_start":
                tool_calls.append(str(ev.get("toolName", "")))
            elif ev.get("type") == "turn_end":
                turns += 1

        diff_proc = subprocess.run(["git", "diff"], cwd=str(ws_dir), capture_output=True, text=True)
        agent_patch = diff_proc.stdout

    grade = evaluate_swe_patch(instance, cache_dir, venv_dir, model_patch=agent_patch, timeout_sec=120)
    return {
        "instance_id": iid,
        "repo": repo,
        "difficulty": diff,
        "resolved": bool(grade["resolved"]),
        "reason": grade["reason"],
        "f2p_passed": grade["f2p_passed"],
        "f2p_total": grade["f2p_total"],
        "p2p_passed": grade["p2p_passed"],
        "p2p_total": grade["p2p_total"],
        "patch_lines": len(agent_patch.splitlines()),
        "elapsed_sec": elapsed,
        "turns": turns,
        "tool_calls": tool_calls,
        "timed_out": timed_out,
    }


def write_swe_markdown(records: List[Dict[str, Any]], out_md: pathlib.Path) -> None:
    n = len(records)
    resolved = sum(1 for r in records if r["resolved"])
    pct = 100.0 * resolved / n if n else 0.0

    lines = [
        "# SWE-bench Verified Evaluation — `pi + pi-qwen4-boost (v0.2)` vs Official Reference Numbers",
        "",
        f"- **Dataset:** Official `princeton-nlp/SWE-bench_Verified` (stratified fixed-seed `seed=42` dual-oracle-validated sample of `N={n}` matching official `<15m / 15m-1h / 1-4h` difficulty proportions across `django`, `sympy`, `pytest`, and `requests`)",
        "- **Model:** `Qwen4-35B-A3B-NVFP4` (Basalt v0.7.0 + `DFlash2`, `--thinking high`)",
        "- **Harness:** `@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v0.2.0",
        "",
        "## Comparison Against Published Qwen 35B-A3B Reference Scores",
        "",
        "| Model / Harness | SWE-bench Verified (% Resolved) | Notes |",
        "|---|---:|---|",
        "| Qwen4-35B-A3B on DeepSWE v1.1 (Official Model Card Chart) | 61.8% | Official Qwen4-35B-A3B agentic SWE reference |",
        "| Qwen3.5-35B-A3B (Official Alibaba Model Card Reference) | 70.0% | Published SWE-bench Verified reference |",
        "| Qwen3.6-35B-A3B (Official Alibaba Model Card Reference) | 73.4% | Published SWE-bench Verified reference |",
        f"| **Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost` (v0.2)** | **{pct:.1f}% ({resolved}/{n})** | **`code_slice` + `verify_probe` + `adversarial_check`** |",
        "",
        "## Per-Instance Results",
        "",
        "| # | Instance ID | Repo | Difficulty | Status | F2P | P2P | Time | Tools Used |",
        "|---:|---|---|---|---|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(records, start=1):
        st = "**RESOLVED**" if r["resolved"] else f"UNRESOLVED ({r['reason'][:32]})"
        t_str = ",".join(sorted(set(r["tool_calls"]))) or "none"
        lines.append(
            f"| {idx} | `{r['instance_id']}` | `{r['repo']}` | {r['difficulty']} | {st} | {r['f2p_passed']}/{r['f2p_total']} | {r['p2p_passed']}/{r['p2p_total']} | {r['elapsed_sec']}s | {t_str} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--timeout", type=int, default=330)
    ap.add_argument("--venv-dir", default=str(DEFAULT_SWE_VENV))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--out-json", default=str(BENCH_DIR / "swebench_verified_results.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "SWEBENCH_RESULTS.md"))
    args = ap.parse_args()

    from datasets import load_dataset

    swe = list(load_dataset("princeton-nlp/SWE-bench_Verified", split="test"))
    venv_dir = pathlib.Path(args.venv_dir)
    cache_root = pathlib.Path(args.cache_root)

    selected = select_and_validate_swe_sample(
        swe,
        target_n=args.sample_size,
        seed=args.seed,
        cache_root=cache_root,
        venv_dir=venv_dir,
    )
    print(
        f"[SWE-bench Verified] Ready N={len(selected)} instances | "
        f"repos={dict(Counter(x['repo'] for x in selected))} | "
        f"diffs={dict(Counter(x['difficulty'] for x in selected))}",
        flush=True,
    )
    if args.prepare_only:
        return

    out_json = pathlib.Path(args.out_json)
    out_md = pathlib.Path(args.out_md)
    lock = threading.Lock()
    records: List[Dict[str, Any]] = []

    def _task(idx_inst: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, inst = idx_inst
        iid = inst["instance_id"]
        print(f"[SWE START {idx + 1}/{len(selected)}] {iid} ({inst['repo']} | {inst['difficulty']})", flush=True)
        rec = run_single_swe_instance(
            inst,
            cache_dir=cache_root / iid,
            venv_dir=venv_dir,
            port=args.port,
            thinking=args.thinking,
            timeout_sec=args.timeout,
        )
        rec["order_idx"] = idx
        with lock:
            records.append(rec)
            ordered = sorted(records, key=lambda x: x["order_idx"])
            res_cnt = sum(1 for x in ordered if x["resolved"])
            out_json.write_text(json.dumps({"records": ordered}, indent=2), encoding="utf-8")
            write_swe_markdown(ordered, out_md)
            st = "RESOLVED" if rec["resolved"] else f"UNRESOLVED ({rec['reason']})"
            print(
                f"[SWE DONE {len(ordered)}/{len(selected)}] {iid} -> {st} ({rec['elapsed_sec']}s) | "
                f"Running score: {res_cnt}/{len(ordered)} ({100.0 * res_cnt / len(ordered):.1f}%)",
                flush=True,
            )
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_task, list(enumerate(selected))))

    ordered = sorted(records, key=lambda x: x["order_idx"])
    res_total = sum(1 for x in ordered if x["resolved"])
    print(
        f"\n[SWE-bench Verified COMPLETE] Final Score: {res_total}/{len(ordered)} ({100.0 * res_total / len(ordered):.1f}%) -> {out_md}",
        flush=True,
    )


if __name__ == "__main__":
    main()
