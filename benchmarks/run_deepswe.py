#!/usr/bin/env python3
"""
Official DeepSWE v1.1 (`datacurve-ai/deep-swe`) evaluation runner for
`pi + pi-qwen4-boost (v0.2)` on Qwen4-35B-A3B-NVFP4, compared against official
published DeepSWE v1.1 leaderboard reference scores (Qwen4-35B-A3B 61.8%,
Claude Opus 4.8 59.0%, Claude Opus 4.7 54.0%, Qwen3.8-Flash-Next 58.7%,
GPT-5.5 70.0%, Claude Opus 5 73.6%).

Methodological guarantees:
1. Stratified fixed-seed (`seed=0`, matching Pier's `--sample-seed 0`) sampling
   across Python, TypeScript, and JavaScript repositories from official
   `datacurve-ai/deep-swe` v1.1 (`tasks/`).
2. Strict Git Time-Travel & Zero Leakage:
   Single-commit shallow fetch of `base_commit_hash`, `origin` remote removed,
   tags/branches pruned, `tests/` and `solution/` held completely outside the
   agent's workspace.
3. Dual-Oracle Pre-Validation via Official `tests/grader.py`:
   Every selected task is pre-validated before agent evaluation to confirm:
     (a) NOP (`model.patch` empty on `base_commit`) -> `reward == 0` and
         `p2p == 1.0` (`p2p_passed == p2p_total`, `f2p_passed == 0`); AND
     (b) GOLD (`model.patch = solution/solution.patch`) -> `reward == 1`
         (`f2p_passed == f2p_total > 0` and `p2p_passed == p2p_total`).
4. Official Behavioral Grading:
   Captures `git diff --binary <base_commit> HEAD` from the agent workspace
   and grades it on a pristine copy of `app` using each task's official
   `tests/test.sh` + `tests/grader.py` CTRF / JUnit XML node-ID whitelist.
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
import tomllib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

BENCH_DIR = pathlib.Path(__file__).resolve().parent
PKG_ROOT = BENCH_DIR.parent
PI_BIN = PKG_ROOT / "node_modules" / ".bin" / "pi"
QWEN_CODE_BIN = pathlib.Path(os.environ.get("QWEN_CODE_BIN", "/home/emilio/.local/bin/qwen"))

DEEP_SWE_REPO = BENCH_DIR / ".deep_swe_repo" / "tasks"
DEFAULT_CACHE_ROOT = pathlib.Path(os.environ.get("DEEPSWE_CACHE_ROOT", str(BENCH_DIR / ".deepswe_cache")))
UV_BIN = "/home/emilio/.hermes/bin/uv"
LOCAL_BIN = "/home/emilio/.local/bin"


def ensure_shared_js_tools(cache_root: pathlib.Path) -> pathlib.Path:
    tools_dir = cache_root / "_shared_tools"
    cap_shim = tools_dir / "_cap_parallelism.cjs"
    marker = tools_dir / ".ready_v1"
    tools_dir.mkdir(parents=True, exist_ok=True)
    if not cap_shim.exists():
        cap_shim.write_text(
            'const os = require("node:os");\n'
            'const cap = Math.max(2, Number(process.env.DEEPSWE_CPU_CAP || 3));\n'
            'if (typeof os.availableParallelism === "function" && os.availableParallelism() > cap) {\n'
            '  os.availableParallelism = () => cap;\n'
            '}\n',
            encoding="utf-8",
        )
    if marker.exists():
        return tools_dir
    global_dir = tools_dir / "global"
    opt_ctrf = tools_dir / "opt" / "ctrf"
    opt_jest = tools_dir / "opt" / "jest-ctrf"
    global_dir.mkdir(parents=True, exist_ok=True)
    opt_ctrf.mkdir(parents=True, exist_ok=True)
    opt_jest.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"{LOCAL_BIN}:{env.get('PATH', '')}"

    cmds = [
        ["npm", "install", "-g", "--prefix", str(global_dir), "pnpm@9", "yarn@1", "junit-to-ctrf@0.0.14"],
        ["npm", "install", "--prefix", str(opt_ctrf), "mocha-ctrf-json-reporter@0.0.11"],
        ["npm", "install", "--prefix", str(opt_jest), "jest-ctrf-json-reporter"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed shared tool setup {' '.join(cmd)}:\n{proc.stderr[-800:]}")
    marker.write_text("ok\n", encoding="utf-8")
    return tools_dir


def parse_dockerfile_runs(dockerfile_text: str) -> List[str]:
    """Extract logical multi-line RUN commands from Dockerfile."""
    lines = dockerfile_text.splitlines()
    runs: List[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        if not raw or raw.startswith("#"):
            i += 1
            continue
        if raw.startswith("RUN "):
            buf = [raw[4:]]
            while buf[-1].rstrip().endswith("\\") and i + 1 < len(lines):
                buf[-1] = buf[-1].rstrip()[:-1]
                i += 1
                nxt = lines[i].strip()
                if nxt.startswith("#"):
                    buf.append(" \\")
                    continue
                buf.append(nxt)
            cmd = " ".join(x.strip() for x in buf if x.strip())
            runs.append(cmd)
        i += 1
    return runs


def load_candidate_tasks() -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for d in sorted(DEEP_SWE_REPO.iterdir()):
        if not d.is_dir() or not (d / "task.toml").exists():
            continue
        toml_data = tomllib.loads((d / "task.toml").read_text(encoding="utf-8"))
        meta = toml_data.get("metadata", {})
        lang = meta.get("language", "")
        if lang not in ("python", "typescript", "javascript"):
            continue
        df_path = d / "environment" / "Dockerfile"
        test_sh = d / "tests" / "test.sh"
        sol_patch = d / "solution" / "solution.patch"
        instr = d / "instruction.md"
        if not (df_path.exists() and test_sh.exists() and sol_patch.exists() and instr.exists()):
            continue
        df_text = df_path.read_text(encoding="utf-8")
        # Skip tasks requiring root apt-get or non-installed runtimes (bun/deno/rust/go)
        if any(tok in df_text for tok in ("apt-get ", "apt ", "bun ", "deno ", "cargo ", "maturin", "go build")):
            continue
        tasks.append(
            {
                "task_id": meta.get("task_id", d.name),
                "display_title": meta.get("display_title", d.name),
                "category": meta.get("category", "unknown"),
                "language": lang,
                "repo_url": meta["repository_url"],
                "base_commit": meta["base_commit_hash"],
                "task_dir": d,
                "dockerfile": df_text,
                "instruction": instr.read_text(encoding="utf-8"),
            }
        )
    return tasks


def rewrite_container_paths(
    text: str,
    app_dir: pathlib.Path,
    tests_dir: pathlib.Path,
    verifier_dir: pathlib.Path,
    artifacts_dir: pathlib.Path,
    opt_dir: pathlib.Path,
    global_dir: pathlib.Path,
) -> str:
    out = text
    out = out.replace("/logs/verifier", str(verifier_dir))
    out = out.replace("/logs/artifacts", str(artifacts_dir))
    out = re.sub(r"(?<![A-Za-z0-9_.-])/tests(?=/|\b)", str(tests_dir), out)
    out = re.sub(r"(?<![A-Za-z0-9_.-])/opt(?=/|\b)", str(opt_dir), out)
    out = re.sub(r"(?<![A-Za-z0-9_.-])/app(?=/|\b)", str(app_dir), out)
    out = re.sub(r"\bnpm\s+install\s+-g\b", f"npm install -g --prefix {global_dir}", out)
    return out


def build_task_env_vars(
    task_cache_dir: pathlib.Path,
    shared_tools: pathlib.Path,
    app_dir: pathlib.Path,
    lang: str,
) -> Dict[str, str]:
    env = os.environ.copy()
    venv_bin = task_cache_dir / "venv" / "bin"
    global_bin = shared_tools / "global" / "bin"
    task_global_bin = task_cache_dir / "global" / "bin"
    path_parts = [str(task_global_bin), str(global_bin), LOCAL_BIN, os.path.dirname(UV_BIN)]
    if venv_bin.exists():
        path_parts.insert(0, str(venv_bin))
        env["VIRTUAL_ENV"] = str(task_cache_dir / "venv")
    path_parts.append(env.get("PATH", "/usr/bin:/bin"))
    env["PATH"] = ":".join(path_parts)
    if lang == "python":
        py_paths = [str(app_dir)]
        if (app_dir / "src").is_dir():
            py_paths.insert(0, str(app_dir / "src"))
        env["PYTHONPATH"] = ":".join(py_paths)
    env["NODE_ENV"] = "development"
    env["CI"] = "true"
    # Match official Harbor task container vCPU parallelism (2-3 vCPUs) so unscoped Jest/Vitest runs
    # cannot spawn 31 Node VMs (~12 GiB RSS) on 32-thread hosts alongside local GPU/CPU inference,
    # while keeping 4096 MB V8 heap headroom for heavy recursive TypeScript typecheckers (e.g. dynamodb-toolbox).
    env["DEEPSWE_CPU_CAP"] = env.get("DEEPSWE_CPU_CAP", "3")
    env["RAYON_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    env["UV_THREADPOOL_SIZE"] = "4"
    cap_shim = shared_tools / "_cap_parallelism.cjs"
    shim_flags = f"--max-old-space-size=4096 --require {cap_shim}" if cap_shim.exists() else "--max-old-space-size=4096"
    existing_node_opts = env.get("NODE_OPTIONS", "").strip()
    if str(cap_shim) not in existing_node_opts:
        env["NODE_OPTIONS"] = f"{existing_node_opts} {shim_flags}".strip()
    return env


def prepare_task_cache(task: Dict[str, Any], cache_root: pathlib.Path, shared_tools: pathlib.Path) -> Optional[pathlib.Path]:
    tid = task["task_id"]
    tdir = cache_root / tid
    marker = tdir / ".env_built_v1"
    if marker.exists():
        return tdir
    if tdir.exists():
        shutil.rmtree(tdir, ignore_errors=True)
    app_dir = tdir / "app"
    opt_dir = tdir / "opt"
    global_dir = tdir / "global"
    app_dir.mkdir(parents=True, exist_ok=True)
    opt_dir.mkdir(parents=True, exist_ok=True)
    global_dir.mkdir(parents=True, exist_ok=True)

    # Seed shared /opt reporters (ctrf, jest-ctrf) via symlinks/copy so tasks find them immediately
    for sub in (shared_tools / "opt").iterdir():
        shutil.copytree(sub, opt_dir / sub.name, symlinks=True)

    # 1. Shallow time-travel checkout at exact base_commit (zero future history)
    base_sha = task["base_commit"]
    repo_url = task["repo_url"]
    git_cmds = [
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", repo_url],
        ["git", "fetch", "-q", "--depth", "1", "origin", base_sha],
        ["git", "checkout", "-q", "-B", "main", "FETCH_HEAD"],
        ["git", "remote", "remove", "origin"],
        ["git", "config", "core.hooksPath", "/dev/null"],
    ]
    for cmd in git_cmds:
        r = subprocess.run(cmd, cwd=str(app_dir), capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            shutil.rmtree(tdir, ignore_errors=True)
            return None

    # 2. If Python, create Python 3.12 virtualenv via uv with pip/pytest/wheel preinstalled
    if task["language"] == "python":
        r = subprocess.run(
            [UV_BIN, "venv", "--python", "3.12", "--seed", str(tdir / "venv")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0:
            shutil.rmtree(tdir, ignore_errors=True)
            return None
        subprocess.run(
            [UV_BIN, "pip", "install", "--python", str(tdir / "venv" / "bin" / "python"), "pytest", "setuptools", "wheel"],
            capture_output=True,
            text=True,
            timeout=120,
        )

    env = build_task_env_vars(tdir, shared_tools, app_dir, task["language"])
    dummy_dir = tdir / "_dummy"
    dummy_dir.mkdir(exist_ok=True)

    # 3. Execute Dockerfile RUN install steps (skipping git clone & porcelain check)
    for run_cmd in parse_dockerfile_runs(task["dockerfile"]):
        if "git clone " in run_cmd or "porcelain.txt" in run_cmd or "core.hooksPath" in run_cmd:
            continue
        rewritten = rewrite_container_paths(
            run_cmd,
            app_dir=app_dir,
            tests_dir=dummy_dir,
            verifier_dir=dummy_dir,
            artifacts_dir=dummy_dir,
            opt_dir=opt_dir,
            global_dir=global_dir,
        )
        # Replace editable `pip install ... -e .` with non-editable dependency install + PYTHONPATH
        # and accelerate pip with `uv pip install` (uses local wheel cache & fast resolver).
        if task["language"] == "python":
            rewritten = re.sub(r"\b(?:python3?\s+-m\s+)?pip3?\s+install\b", f"{UV_BIN} pip install", rewritten)
            rewritten = re.sub(r"--no-cache-dir\b", "", rewritten)
            rewritten = re.sub(r"(\buv\s+pip\s+install\s+[^&;|]*?)-e\s+\.", r"\1.", rewritten)
        proc = subprocess.run(
            ["bash", "-lc", rewritten],
            cwd=str(app_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=360,
        )
        if proc.returncode != 0:
            print(f"  [ENV SKIP] {tid}: RUN failed: {rewritten[:90]} -> {proc.stderr[-240:].strip()}", flush=True)
            shutil.rmtree(tdir, ignore_errors=True)
            return None

    # Restore pristine tracked tree (e.g. lockfiles/build metadata)
    subprocess.run(["git", "checkout", "--", "."], cwd=str(app_dir), capture_output=True)
    # Remove any untracked *.egg-info or build artifacts that could confuse editable/src imports
    for egg in app_dir.rglob("*.egg-info"):
        shutil.rmtree(egg, ignore_errors=True)

    # If python package installed itself into site-packages (non-editable), remove ONLY the top-level
    # repo package from site-packages so `PYTHONPATH=<ws>/src:<ws>` ALWAYS loads live workspace source!
    if task["language"] == "python":
        site_pkgs = list((tdir / "venv" / "lib").glob("python*/site-packages"))
        if site_pkgs:
            sp = site_pkgs[0]
            candidates = set()
            for base in [app_dir / "src", app_dir]:
                if not base.is_dir():
                    continue
                for child in base.iterdir():
                    if child.is_dir() and (child / "__init__.py").exists() and child.name not in ("tests", "test", "docs", "examples", "benchmarks"):
                        candidates.add(child.name)
            for pkg_name in candidates:
                if (sp / pkg_name).exists():
                    shutil.rmtree(sp / pkg_name, ignore_errors=True)

    marker.write_text("ok\n", encoding="utf-8")
    return tdir


def copy_app_workspace(cache_app: pathlib.Path, dst_app: pathlib.Path) -> None:
    """Exact copy preserving relative symlinks (`node_modules/.pnpm` workspace links stay inside dst_app)."""
    dst_app.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", f"{cache_app}/.", str(dst_app)], check=True, timeout=120)


def grade_deepswe_patch(
    task: Dict[str, Any],
    task_cache_dir: pathlib.Path,
    shared_tools: pathlib.Path,
    model_patch: str,
    timeout_sec: int = 240,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"dswe_grade_{task['task_id'][:20]}_") as tmp:
        tmp_root = pathlib.Path(tmp)
        app_dir = tmp_root / "app"
        tests_dir = tmp_root / "tests"
        verifier_dir = tmp_root / "logs" / "verifier"
        artifacts_dir = tmp_root / "logs" / "artifacts"
        verifier_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        copy_app_workspace(task_cache_dir / "app", app_dir)
        shutil.copytree(task["task_dir"] / "tests", tests_dir)

        if model_patch:
            (artifacts_dir / "model.patch").write_text(model_patch, encoding="utf-8")

        opt_dir = task_cache_dir / "opt"
        global_dir = task_cache_dir / "global"

        # Rewrite fixed container paths in tests/config.json and tests/test.sh
        for fname in ("config.json", "test.sh"):
            fpath = tests_dir / fname
            if fpath.exists():
                txt = fpath.read_text(encoding="utf-8")
                txt = rewrite_container_paths(
                    txt,
                    app_dir=app_dir,
                    tests_dir=tests_dir,
                    verifier_dir=verifier_dir,
                    artifacts_dir=artifacts_dir,
                    opt_dir=opt_dir,
                    global_dir=global_dir,
                )
                # Also rewrite any inner /app/test.sh created right after `grader.py prepare`
                if fname == "test.sh":
                    hook = (
                        f'\nif [ -f "{app_dir}/test.sh" ]; then '
                        f'sed -i "s|/logs/verifier|{verifier_dir}|g; s|/opt/|{opt_dir}/|g; s|/app|{app_dir}|g" "{app_dir}/test.sh"; '
                        f"fi\n"
                    )
                    txt = txt.replace(
                        f"python3 {tests_dir}/grader.py prepare || exit $?",
                        f"python3 {tests_dir}/grader.py prepare || exit $?{hook}",
                    )
                fpath.write_text(txt, encoding="utf-8")
        (tests_dir / "test.sh").chmod(0o755)

        env = build_task_env_vars(task_cache_dir, shared_tools, app_dir, task["language"])
        env["TESTS_DIR"] = str(tests_dir)
        env["VERIFIER_DIR"] = str(verifier_dir)
        env["APP_DIR"] = str(app_dir)
        env["ARTIFACTS_DIR"] = str(artifacts_dir)

        try:
            proc = subprocess.run(
                ["bash", str(tests_dir / "test.sh")],
                cwd=str(app_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "resolved": False,
                "reward": 0,
                "f2p_passed": 0,
                "f2p_total": 0,
                "p2p_passed": 0,
                "p2p_total": 0,
                "reason": "verifier_timeout",
            }

        reward_file = verifier_dir / "reward.json"
        if not reward_file.exists():
            tail = (proc.stdout + "\n" + proc.stderr)[-300:].strip().replace("\n", " ")
            return {
                "resolved": False,
                "reward": 0,
                "f2p_passed": 0,
                "f2p_total": 0,
                "p2p_passed": 0,
                "p2p_total": 0,
                "reason": f"no_reward_json(rc={proc.returncode}:{tail[:120]})",
            }

        rdata = json.loads(reward_file.read_text(encoding="utf-8"))
        reward = int(rdata.get("reward", 0))
        f2p_p = int(rdata.get("f2p_passed", 0))
        f2p_t = int(rdata.get("f2p_total", 0))
        p2p_p = int(rdata.get("p2p_passed", 0))
        p2p_t = int(rdata.get("p2p_total", 0))
        if rdata.get("apply_failed"):
            reason = "apply_failed"
        elif reward == 1:
            reason = "ok"
        else:
            reason = f"f2p={f2p_p}/{f2p_t},p2p={p2p_p}/{p2p_t}"
        return {
            "resolved": reward == 1,
            "reward": reward,
            "f2p_passed": f2p_p,
            "f2p_total": f2p_t,
            "p2p_passed": p2p_p,
            "p2p_total": p2p_t,
            "reason": reason,
        }


def select_and_validate_deepswe_sample(
    candidates: List[Dict[str, Any]],
    target_n: int,
    seed: int,
    cache_root: pathlib.Path,
    shared_tools: pathlib.Path,
    manifest_suffix: str = "",
) -> List[Dict[str, Any]]:
    manifest_path = cache_root / f"validated_manifest_n{target_n}_seed{seed}{manifest_suffix}.json"
    by_id = {c["task_id"]: c for c in candidates}
    if manifest_path.exists():
        saved_ids = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(saved_ids) == target_n and all((cache_root / tid / ".oracle_ok_v1").exists() and tid in by_id for tid in saved_ids):
            return [by_id[tid] for tid in saved_ids]

    rng = random.Random(seed)
    by_lang: Dict[str, List[Dict[str, Any]]] = {"python": [], "typescript": [], "javascript": []}
    for c in candidates:
        by_lang[c["language"]].append(c)
    for k in by_lang:
        rng.shuffle(by_lang[k])

    # Match DeepSWE v1.1 Python:TypeScript:JavaScript proportions (~46% : ~47% : ~7%)
    n_js = max(1, round(target_n * 5 / 74)) if target_n >= 6 else 0
    n_py = round((target_n - n_js) * 34 / 69)
    n_ts = target_n - n_js - n_py
    quotas = [("python", n_py), ("typescript", n_ts), ("javascript", n_js)]

    selected: List[Dict[str, Any]] = []
    selected_ids = set()

    def try_validate(task: Dict[str, Any]) -> bool:
        tid = task["task_id"]
        oracle_ok = cache_root / tid / ".oracle_ok_v1"
        tdir = prepare_task_cache(task, cache_root, shared_tools)
        if tdir is None:
            return False
        if oracle_ok.exists():
            return True

        nop = grade_deepswe_patch(task, tdir, shared_tools, model_patch="", timeout_sec=180)
        if nop["reward"] != 0 or nop["f2p_total"] <= 0 or nop["f2p_passed"] != 0 or nop["p2p_passed"] != nop["p2p_total"]:
            print(f"  [ORACLE NOP SKIP] {tid}: {nop}", flush=True)
            return False

        gold_patch = (task["task_dir"] / "solution" / "solution.patch").read_text(encoding="utf-8")
        gold = grade_deepswe_patch(task, tdir, shared_tools, model_patch=gold_patch, timeout_sec=180)
        if gold["reward"] != 1 or gold["f2p_passed"] != gold["f2p_total"] or gold["p2p_passed"] != gold["p2p_total"]:
            print(f"  [ORACLE GOLD SKIP] {tid}: {gold}", flush=True)
            return False

        oracle_ok.write_text(json.dumps({"nop": nop, "gold": gold}) + "\n", encoding="utf-8")
        print(
            f"  [ORACLE PASS] {tid} ({task['language']}) | F2P={gold['f2p_total']} P2P={gold['p2p_total']}",
            flush=True,
        )
        return True

    for lang, quota in quotas:
        got = 0
        for task in by_lang[lang]:
            if got >= quota:
                break
            if task["task_id"] in selected_ids:
                continue
            if try_validate(task):
                selected.append(task)
                selected_ids.add(task["task_id"])
                got += 1

    # Backfill if any bucket fell short
    if len(selected) < target_n:
        pool = [t for lang in ("python", "typescript", "javascript") for t in by_lang[lang] if t["task_id"] not in selected_ids]
        for task in pool:
            if len(selected) >= target_n:
                break
            if try_validate(task):
                selected.append(task)
                selected_ids.add(task["task_id"])

    manifest_path.write_text(json.dumps([x["task_id"] for x in selected], indent=2), encoding="utf-8")
    return selected


def run_single_deepswe_task(
    task: Dict[str, Any],
    task_cache_dir: pathlib.Path,
    shared_tools: pathlib.Path,
    port: int,
    thinking: str,
    timeout_sec: int,
    harness: str = "pi-boost",
) -> Dict[str, Any]:
    tid = task["task_id"]
    lang = task["language"]
    probe_rt = "python" if lang == "python" else "node"
    enable_boost = harness == "pi-boost"

    if harness == "pi-boost":
        prompt = (
            f"You are completing a software engineering task in a `{lang}` repository checked out at the current working directory.\n\n"
            f"### Task Specification\n\n"
            f"{task['instruction']}\n\n"
            f"### Workflow Guidelines\n"
            f"1. Inspect the codebase architecture, types, and existing tests carefully (using `code_slice`, `grep`/`find`/`read`).\n"
            f"2. Implement a complete, production-grade solution matching every behavioral requirement and edge case in the specification.\n"
            f"3. Run the repository's existing test suite via `bash` AND write targeted behavioral probes via `verify_probe` (`runtime='{probe_rt}'`) covering BOTH happy paths AND negative/rejection/conflict cases (invalid/malformed inputs, exact exception/status types, explicit-vs-implicit override or field/route collision precedence, opt-out/disabled flags `false`/`None`, and empty/null/falsy boundaries).\n"
            f"4. Run `adversarial_check(mode='code_review')` before finishing, and ensure no untracked scratch/temp files or unintended lockfile edits remain in `git status`."
        )
    else:
        prompt = (
            f"You are completing a software engineering task in a `{lang}` repository checked out at the current working directory.\n\n"
            f"### Task Specification\n\n"
            f"{task['instruction']}\n\n"
            f"### Workflow Guidelines\n"
            f"1. Inspect the codebase architecture, types, and existing tests carefully.\n"
            f"2. Implement a complete, production-grade solution matching every behavioral requirement and edge case in the specification.\n"
            f"3. Run the repository's existing test suite and verify all newly added behaviors and error paths, ensuring no untracked scratch/temp files or unintended lockfile edits remain in `git status`."
        )

    with tempfile.TemporaryDirectory(prefix=f"dswe_ws_{tid[:20]}_") as ws_tmp, tempfile.TemporaryDirectory(
        prefix="dswe_ag_"
    ) as ag_tmp:
        ws_dir = pathlib.Path(ws_tmp) / "app"
        copy_app_workspace(task_cache_dir / "app", ws_dir)
        ag_dir = pathlib.Path(ag_tmp)
        env = build_task_env_vars(task_cache_dir, shared_tools, ws_dir, lang)

        if harness == "qwen-code":
            qwen_settings = {
                "providers": {
                    "basalt": {
                        "baseUrl": f"http://127.0.0.1:{port}/v1",
                        "apiKey": "local",
                        "type": "openai-compatible",
                        "protocol": "openai",
                        "authType": "bearer",
                        "displayName": "Basalt",
                        "model": "qwen4-35b",
                        "models": [
                            {
                                "model": "qwen4-35b",
                                "displayName": "Qwen4-35B-A3B-MXFP8",
                                "contextWindow": 196608,
                                "maxOutputTokens": 32768,
                                "capabilities": {
                                    "vision": False,
                                    "thinking": {
                                        "modes": ["enabled"],
                                        "requiresBudgetForEnabled": False,
                                        "supportsEffort": True,
                                        "supportedEffortLevels": ["low", "medium", "high", "xhigh"],
                                    },
                                },
                            }
                        ],
                    }
                },
                "security": {"auth": {"selectedType": "openai"}},
                "model": {"name": "basalt/qwen4-35b"},
                "permissions": {"trustDirectories": ["/tmp", str(ws_dir)]},
            }
            (ag_dir / "settings.json").write_text(json.dumps(qwen_settings, indent=2), encoding="utf-8")
            cmd = [
                str(QWEN_CODE_BIN),
                "--config-dir",
                str(ag_dir),
                "-w",
                str(ws_dir),
                "-m",
                "basalt/qwen4-35b",
                "--reasoning-effort",
                thinking,
                "--max-output-tokens",
                "32768",
                "--dangerously-skip-permissions",
                "--no-session-persistence",
                "-o",
                "stream-json",
                "-p",
                prompt,
            ]
        else:
            models_cfg = {
                "providers": {
                    "basalt": {
                        "baseUrl": f"http://127.0.0.1:{port}/v1",
                        "api": "openai-completions",
                        "apiKey": "local",
                        "models": [
                            {
                                "id": "qwen4-35b",
                                "name": "Qwen4-35B-A3B-MXFP8",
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
            settings_cfg: Dict[str, Any] = {"packages": [str(PKG_ROOT)]} if enable_boost else {}
            (ag_dir / "settings.json").write_text(json.dumps(settings_cfg, indent=2), encoding="utf-8")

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
            ]
            if not enable_boost:
                cmd.extend(["--no-extensions", "--no-skills"])
            cmd.extend(["-p", prompt])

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
            etype = ev.get("type")
            if etype == "tool_execution_start":
                tool_calls.append(str(ev.get("toolName", "")))
            elif etype == "turn_end":
                turns += 1
            elif etype == "assistant":
                msg = ev.get("message") or {}
                if msg.get("stop_reason") in ("tool_use", "end_turn", "max_tokens"):
                    turns += 1
                for blk in msg.get("content") or []:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        tool_calls.append(str(blk.get("name", "")))
            elif etype == "result" and ev.get("num_turns"):
                turns = max(turns, int(ev.get("num_turns") or 0))

        # Official DeepSWE collect rule: git add any new source files (excluding node_modules/artifacts) OR git diff against base_commit?
        # Wait: let's check how DeepSWE's collect command works when the agent creates NEW files without committing!
        # Look at task.toml: `git diff --binary <base_commit> HEAD` ONLY captures new untracked files if staged or committed,
        # OR `git status --porcelain` untracked source files! Wait: in mini-swe-agent / Claude Code inside /app,
        # if an agent creates a new module file without `git add`, `git diff base HEAD` wouldn't include untracked files
        # unless `git add -N` (intent-to-add) is run on untracked non-ignored files!
        # Let's check `.gitignore` via `git add -N .` (which respects `.gitignore` and never adds `node_modules`)
        # while excluding obvious temp/report files!
        for lock_f in ("package-lock.json", "pnpm-lock.yaml", "yarn.lock"):
            subprocess.run(["git", "checkout", "--", lock_f], cwd=str(ws_dir), capture_output=True)
        # Stage intent-to-add ONLY for legitimate new source files (never build/cache/report outputs)
        untracked_proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(ws_dir),
            capture_output=True,
            text=True,
        )
        allowed_exts = {".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
        banned_parts = {"node_modules", "__pycache__", ".pytest_cache", "dist", "build", "coverage", "ctrf", ".egg-info"}
        for rel in untracked_proc.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            p_rel = pathlib.Path(rel)
            if any(bp in rel for bp in banned_parts) or p_rel.name.startswith(".qwen_probe_"):
                continue
            if p_rel.suffix in allowed_exts:
                subprocess.run(["git", "add", "-N", "--", rel], cwd=str(ws_dir), capture_output=True)
        diff_proc = subprocess.run(
            ["git", "diff", "--binary", task["base_commit"]],
            cwd=str(ws_dir),
            capture_output=True,
            text=True,
        )
        agent_patch = diff_proc.stdout

    grade = grade_deepswe_patch(task, task_cache_dir, shared_tools, model_patch=agent_patch, timeout_sec=240)
    return {
        "task_id": tid,
        "language": lang,
        "category": task["category"],
        "repo_url": task["repo_url"],
        "resolved": bool(grade["resolved"]),
        "reward": grade["reward"],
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


def write_deepswe_markdown(
    records: List[Dict[str, Any]],
    out_md: pathlib.Path,
    model_label: str = "Qwen4-35B-A3B-MXFP8",
    harness: str = "pi-boost",
    thinking: str = "high",
    seed: int = 0,
    disjoint: bool = False,
) -> None:
    n = len(records)
    resolved = sum(1 for r in records if r["resolved"])
    pct = 100.0 * resolved / n if n else 0.0
    tot_f2p_p = sum(int(r.get("f2p_passed", 0)) for r in records)
    tot_f2p_t = sum(int(r.get("f2p_total", 0)) for r in records)
    f2p_pct = (100.0 * tot_f2p_p / tot_f2p_t) if tot_f2p_t else 0.0
    tot_p2p_p = sum(int(r.get("p2p_passed", 0)) for r in records)
    tot_p2p_t = sum(int(r.get("p2p_total", 0)) for r in records)
    p2p_pct = (100.0 * tot_p2p_p / tot_p2p_t) if tot_p2p_t else 0.0

    if harness == "pi-boost":
        pkg_ver = json.loads((PKG_ROOT / "package.json").read_text(encoding="utf-8")).get("version", "0.6.2")
        harness_tag = f"`pi-qwen4-boost (v{pkg_ver})`"
        harness_desc = f"`@earendil-works/pi-coding-agent` v1.8.0 + `pi-qwen4-boost` v{pkg_ver} (`--thinking {thinking}`)"
        notes_desc = f"Domain-neutral v{pkg_ver} (`--thinking {thinking}`, {f2p_pct:.1f}% F2P, {p2p_pct:.2f}% P2P)"
    elif harness == "qwen-code":
        harness_tag = "`Qwen Code (v1.0.0-preview.2)`"
        harness_desc = f"`@qwen-code/qwen-code` (`qwen` CLI v1.0.0-preview.2, `--reasoning-effort {thinking}`, `--max-output-tokens 32768`)"
        notes_desc = f"Official Qwen Code CLI harness ({f2p_pct:.1f}% F2P, {p2p_pct:.2f}% P2P)"
    else:
        harness_tag = "Stock `pi` (no boost)"
        harness_desc = f"`@earendil-works/pi-coding-agent` v1.8.0 (`--no-extensions --no-skills --thinking {thinking}`)"
        notes_desc = f"Stock `pi` baseline without `pi-qwen4-boost` (`--thinking {thinking}`, {f2p_pct:.1f}% F2P, {p2p_pct:.2f}% P2P)"

    split_note = f"blind held-out `seed={seed}` (100% disjoint from `seed=0`)" if disjoint else f"stratified `seed={seed}`"
    lines = [
        f"# DeepSWE v1.1 Evaluation — `{model_label}` + {harness_tag} vs Official Leaderboard Reference Numbers",
        "",
        f"- **Dataset:** Official `datacurve-ai/deep-swe` v1.1 (contamination-free benchmark; {split_note} dual-oracle-validated sample of `N={n}` across Python, TypeScript, and JavaScript)",
        f"- **Model:** `{model_label}` (Basalt v0.7.2 `--gpu 0,1 --gpu-mode peer`, `--thinking {thinking}`)",
        f"- **Harness:** {harness_desc}",
        f"- **Aggregate Sub-Test Pass Rate:** `{tot_f2p_p}/{tot_f2p_t}` (`{f2p_pct:.1f}%`) fail-to-pass behavioral assertions; `{tot_p2p_p}/{tot_p2p_t}` (`{p2p_pct:.2f}%`) pass-to-pass regression assertions",
        "",
        "## Comparison Against Published DeepSWE v1.1 Leaderboard Scores",
        "",
        "| Model / Harness | DeepSWE v1.1 (% Resolved) | Notes |",
        "|---|---:|---|",
        "| Qwen4-35B-A3B-MXFP8 + Stock `pi` (no boost) | 41.7% (5/12) | Stock `pi` baseline (85.9% F2P, 1 broken P2P test) |",
        "| Qwen4-35B-A3B-NVFP4 + `pi-qwen4-boost (v0.2)` | 50.0% (6/12) | Prior v0.2 run (260-line snapshot cap + 600s timeout; 96.8% F2P) |",
        "| Qwen4-35B-A3B-MXFP8 + `Qwen Code (v1.0.0-preview.2)` | 50.0% (6/12) | Official Qwen Code CLI harness (98.4% F2P, 1 broken P2P, 2 timeouts @ 1800s) |",
        "| Claude Opus 4.7 (Max Effort, `mini-swe-agent`) | 54.0% | Official DeepSWE leaderboard reference (10,800s timeout) |",
        "| GPT-5.4 (XHigh Effort, `mini-swe-agent`) | 56.0% | Official DeepSWE leaderboard reference (10,800s timeout) |",
        "| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.3)` | 58.3% (7/12) | `pi-qwen4-boost` v0.3.0 (95.2% F2P, 100.00% P2P) |",
        "| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.4)` | 58.3% (7/12) | `pi-qwen4-boost` v0.4.0 (97.7% F2P, 99.99% P2P) |",
        "| Qwen4-35B-A3B-MXFP8 + `pi-qwen4-boost (v0.5)` | 58.3% (7/12) | `pi-qwen4-boost` v0.5.0 (96.0% F2P, 100.00% P2P, 0 timeouts) |",
        "| Qwen3.8-Flash-Next (Official Reference) | 58.7% | Published open-weights reference (10,800s timeout) |",
        "| Claude Opus 4.8 (`mini-swe-agent`) | 59.0% | Published DeepSWE v1.1 reference (10,800s timeout) |",
        "| Qwen4-35B-A3B (Official Model Card Reference) | 61.8% | Official Qwen4-35B-A3B BF16 DeepSWE v1.1 baseline |",
        "| GPT-5.5 (XHigh Effort, `mini-swe-agent`) | 70.0% | Frontier proprietary reference (10,800s timeout) |",
        "| Claude Opus 5 / 5.1 (Max Effort, `mini-swe-agent`) | 73.6% | Frontier proprietary reference (10,800s timeout) |",
        f"| **{model_label} + {harness_tag}** | **{pct:.1f}% ({resolved}/{n})** | **{notes_desc}** |",
        "",
        "## Per-Task Results",
        "",
        "| # | Task ID | Lang | Category | Status | F2P | P2P | Time | Turns | Tools Used |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(records, start=1):
        st = "**RESOLVED**" if r["resolved"] else f"UNRESOLVED ({r['reason'][:32]})"
        t_str = ",".join(sorted(set(r["tool_calls"]))) or "none"
        lines.append(
            f"| {idx} | `{r['task_id']}` | {r['language']} | {r['category']} | {st} | {r['f2p_passed']}/{r['f2p_total']} | {r['p2p_passed']}/{r['p2p_total']} | {r['elapsed_sec']}s | {r['turns']} | {t_str} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--model-label", default="Qwen4-35B-A3B-MXFP8")
    ap.add_argument(
        "--harness",
        choices=["pi-boost", "pi-stock", "qwen-code"],
        default="pi-boost",
        help="Agent harness to evaluate (`pi-boost`, `pi-stock`, or `qwen-code`)",
    )
    ap.add_argument("--no-boost", action="store_true", help="Alias for --harness pi-stock")
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--exclude-manifest", default="", help="Optional manifest JSON of task_ids to exclude for strict disjoint held-out splits")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--only-tasks", default="", help="Optional comma-separated task_ids subset to run")
    ap.add_argument("--merge-existing", action="store_true", help="Merge updated task records into existing --out-json")
    ap.add_argument("--out-json", default=str(BENCH_DIR / "deepswe_results.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "DEEPSWE_RESULTS.md"))
    args = ap.parse_args()

    cache_root = pathlib.Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    print("[DeepSWE] Initializing shared CTRF / JS reporters...", flush=True)
    shared_tools = ensure_shared_js_tools(cache_root)

    candidates = load_candidate_tasks()
    excluded_ids = set()
    if args.exclude_manifest:
        excluded_ids = set(json.loads(pathlib.Path(args.exclude_manifest).read_text(encoding="utf-8")))
        candidates = [c for c in candidates if c["task_id"] not in excluded_ids]
        print(f"[DeepSWE] Excluded {len(excluded_ids)} dev-split tasks -> {len(candidates)} strictly disjoint held-out candidates ({dict(Counter(x['language'] for x in candidates))})", flush=True)
    else:
        print(f"[DeepSWE] Found {len(candidates)} user-space candidate tasks ({dict(Counter(x['language'] for x in candidates))})", flush=True)

    manifest_suffix = "_disjoint" if excluded_ids else ""

    if args.prepare_only:
        selected = select_and_validate_deepswe_sample(
            candidates,
            target_n=args.sample_size,
            seed=args.seed,
            cache_root=cache_root,
            shared_tools=shared_tools,
            manifest_suffix=manifest_suffix,
        )
        print(
            f"[DeepSWE] Dual-Oracle Validated N={len(selected)} tasks | langs={dict(Counter(x['language'] for x in selected))}",
            flush=True,
        )
        return

    out_json = pathlib.Path(args.out_json)
    out_md = pathlib.Path(args.out_md)
    lock = threading.Lock()
    records_by_id: Dict[str, Dict[str, Any]] = {}
    only_set = {x.strip() for x in args.only_tasks.split(",") if x.strip()}
    if args.merge_existing and out_json.exists():
        prev_data = json.loads(out_json.read_text(encoding="utf-8"))
        for r in prev_data.get("records", []):
            if r.get("task_id") not in only_set:
                records_by_id[r["task_id"]] = r
    records: List[Dict[str, Any]] = list(records_by_id.values())

    effective_harness = "pi-stock" if args.no_boost else args.harness

    def _run(idx_task: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, task = idx_task
        tid = task["task_id"]
        print(f"[DEEPSWE START {idx + 1}/{args.sample_size}] {tid} ({task['language']} | {task['category']})", flush=True)
        rec = run_single_deepswe_task(
            task,
            task_cache_dir=cache_root / tid,
            shared_tools=shared_tools,
            port=args.port,
            thinking=args.thinking,
            timeout_sec=args.timeout,
            harness=effective_harness,
        )
        rec["order_idx"] = idx
        with lock:
            records_by_id[tid] = rec
            ordered = sorted(records_by_id.values(), key=lambda x: x["order_idx"])
            records.clear()
            records.extend(ordered)
            res_cnt = sum(1 for x in ordered if x["resolved"])
            out_json.write_text(json.dumps({"records": ordered}, indent=2), encoding="utf-8")
            write_deepswe_markdown(
                ordered,
                out_md,
                model_label=args.model_label,
                harness=effective_harness,
                thinking=args.thinking,
                seed=args.seed,
                disjoint=bool(excluded_ids),
            )
            st = "RESOLVED" if rec["resolved"] else f"UNRESOLVED ({rec['reason']})"
            print(
                f"[DEEPSWE DONE {len(ordered)}/{args.sample_size}] {tid} -> {st} ({rec['elapsed_sec']}s, {rec['turns']} turns) | "
                f"Running score: {res_cnt}/{len(ordered)} ({100.0 * res_cnt / len(ordered):.1f}%)",
                flush=True,
            )
        return rec

    # Pipeline Dual-Oracle validation directly into 2-worker GPU execution so GPUs start immediately!
    rng = random.Random(args.seed)
    by_lang: Dict[str, List[Dict[str, Any]]] = {"python": [], "typescript": [], "javascript": []}
    for c in candidates:
        by_lang[c["language"]].append(c)
    for k in by_lang:
        rng.shuffle(by_lang[k])

    target_n = args.sample_size
    n_js = max(1, round(target_n * 5 / 74)) if target_n >= 6 else 0
    n_py = round((target_n - n_js) * 34 / 69)
    n_ts = target_n - n_js - n_py
    quotas = [("python", n_py), ("typescript", n_ts), ("javascript", n_js)]

    def try_validate_one(task: Dict[str, Any]) -> bool:
        tid = task["task_id"]
        oracle_ok = cache_root / tid / ".oracle_ok_v1"
        tdir = prepare_task_cache(task, cache_root, shared_tools)
        if tdir is None:
            return False
        if oracle_ok.exists():
            print(f"  [ORACLE CACHED] {tid} ({task['language']})", flush=True)
            return True
        nop = grade_deepswe_patch(task, tdir, shared_tools, model_patch="", timeout_sec=180)
        if nop["reward"] != 0 or nop["f2p_total"] <= 0 or nop["f2p_passed"] != 0 or nop["p2p_passed"] != nop["p2p_total"]:
            print(f"  [ORACLE NOP SKIP] {tid}: {nop}", flush=True)
            return False
        gold_patch = (task["task_dir"] / "solution" / "solution.patch").read_text(encoding="utf-8")
        gold = grade_deepswe_patch(task, tdir, shared_tools, model_patch=gold_patch, timeout_sec=180)
        if gold["reward"] != 1 or gold["f2p_passed"] != gold["f2p_total"] or gold["p2p_passed"] != gold["p2p_total"]:
            print(f"  [ORACLE GOLD SKIP] {tid}: {gold}", flush=True)
            return False
        oracle_ok.write_text(json.dumps({"nop": nop, "gold": gold}) + "\n", encoding="utf-8")
        print(f"  [ORACLE PASS] {tid} ({task['language']}) | F2P={gold['f2p_total']} P2P={gold['p2p_total']}", flush=True)
        return True

    selected: List[Dict[str, Any]] = []
    selected_ids = set()
    futures = []
    manifest_path = cache_root / f"validated_manifest_n{target_n}_seed{args.seed}{manifest_suffix}.json"
    by_id = {c["task_id"]: c for c in candidates}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        if manifest_path.exists():
            saved_ids = json.loads(manifest_path.read_text(encoding="utf-8"))
            if len(saved_ids) == target_n and all(
                tid in by_id and (cache_root / tid / ".oracle_ok_v1").exists() and (cache_root / tid / ".env_built_v1").exists()
                for tid in saved_ids
            ):
                print(f"[DeepSWE] Reusing cached Dual-Oracle manifest ({len(saved_ids)} tasks) for exact apples-to-apples run!", flush=True)
                for idx, tid in enumerate(saved_ids):
                    t = by_id[tid]
                    selected.append(t)
                    selected_ids.add(tid)
                    if not only_set or tid in only_set:
                        futures.append(pool.submit(_run, (idx, t)))

        # Interleave Python / TypeScript / JavaScript selection if manifest wasn't already complete
        iterators = {lang: iter(by_lang[lang]) for lang, _ in quotas}
        rem_quota = {lang: q for lang, q in quotas}
        for s in selected:
            rem_quota[s["language"]] = max(0, rem_quota.get(s["language"], 0) - 1)
        while len(selected) < target_n and sum(rem_quota.values()) > 0:
            progressed = False
            for lang, _ in quotas:
                if rem_quota[lang] <= 0 or len(selected) >= target_n:
                    continue
                for task in iterators[lang]:
                    progressed = True
                    if task["task_id"] in selected_ids:
                        continue
                    if try_validate_one(task):
                        idx = len(selected)
                        selected.append(task)
                        selected_ids.add(task["task_id"])
                        rem_quota[lang] -= 1
                        futures.append(pool.submit(_run, (idx, task)))
                        break
            if not progressed:
                break

        if len(selected) < target_n:
            backfill = [t for lang in ("python", "typescript", "javascript") for t in by_lang[lang] if t["task_id"] not in selected_ids]
            for task in backfill:
                if len(selected) >= target_n:
                    break
                if try_validate_one(task):
                    idx = len(selected)
                    selected.append(task)
                    selected_ids.add(task["task_id"])
                    futures.append(pool.submit(_run, (idx, task)))

        manifest_path = cache_root / f"validated_manifest_n{target_n}_seed{args.seed}{manifest_suffix}.json"
        manifest_path.write_text(json.dumps([x["task_id"] for x in selected], indent=2), encoding="utf-8")
        print(
            f"[DeepSWE] All N={len(selected)} tasks dispatched | langs={dict(Counter(x['language'] for x in selected))}",
            flush=True,
        )
        for fut in futures:
            fut.result()

    ordered = sorted(records, key=lambda x: x["order_idx"])
    res_total = sum(1 for x in ordered if x["resolved"])
    print(
        f"\n[DeepSWE v1.1 COMPLETE] Final Score: {res_total}/{len(ordered)} ({100.0 * res_total / len(ordered):.1f}%) -> {out_md}",
        flush=True,
    )


if __name__ == "__main__":
    main()
