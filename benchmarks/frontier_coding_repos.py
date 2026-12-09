"""
Realistic, non-spoon-fed multi-file Python & TypeScript software-engineering
benchmark repositories (F1..F6) for testing stock `pi` vs `pi + pi-qwen4-boost`.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict

from coding_repos import CODING_TASK_MAP


@dataclass(frozen=True)
class FrontierCodingSpec:
    task_id: str
    title: str
    language: str  # "python" | "typescript"
    prompt: str
    files: Dict[str, str]
    hidden_test: str


FRONTIER_CODING_TASKS: list[FrontierCodingSpec] = [
    # F1: Realistic non-spoon-fed DAG scheduler
    FrontierCodingSpec(
        task_id="F1_py_dag_scheduler",
        title="Multi-file Python DAG workflow runner (diamond skip, retry policy, cycle check & deep context isolation)",
        language="python",
        prompt=(
            "Users reported several reliability bugs in our `scheduler` package (`scheduler/graph.py`, `scheduler/retry.py`, `scheduler/runner.py`). Please investigate and fix them:\n\n"
            "- When a task fails in a diamond/branching DAG, downstream join tasks and their descendants can still execute instead of being marked `TaskStatus.SKIPPED`.\n"
            "- `RetryPolicy(max_retries=N, retryable=..., non_retryable=...)` should run up to `1 + N` total attempts and immediately abort without retrying whenever an exception matches `non_retryable`.\n"
            "- `topological_order()` misses cycles when the graph also contains valid root nodes.\n"
            "- Re-running the same `WorkflowGraph` instance or mutating the `ctx` dictionary (or nested structures inside it) within a task leaks mutations back into caller-provided `initial_context`, sibling tasks, or subsequent runs.\n\n"
            "Keep all public classes, enums, and method signatures backwards-compatible."
        ),
        files=CODING_TASK_MAP["C1_py_dag_scheduler"].files,
        hidden_test=CODING_TASK_MAP["C1_py_dag_scheduler"].hidden_test,
    ),
    # F2: Realistic non-spoon-fed JSON filter query evaluator
    FrontierCodingSpec(
        task_id="F2_py_json_query_eval",
        title="Multi-file Python JSON filter query engine (string escapes, boolean precedence & strict JSON type semantics)",
        language="python",
        prompt=(
            "Fix the bugs across `ql/lexer.py`, `ql/parser.py`, and `ql/evaluator.py` in our structured JSON record filter engine (`evaluate_query(expr, record) -> bool`):\n\n"
            "- Double-quoted string literals must properly decode `\\\"`, `\\\\`, `\\n`, and `\\t` (including escaped backslashes right before a closing quote) and raise `QuerySyntaxError` on malformed or unterminated input.\n"
            "- Enforce standard precedence (`(...)` > comparisons & `in` > unary `not` [including chained `not`] > `and` > `or`) and reject trailing unconsumed tokens with `QuerySyntaxError`.\n"
            "- Dotted paths resolve nested dicts with missing keys resolving to `null` (`None`). `and`/`or` must short-circuit, and comparisons / `in` membership must follow strict JSON data-model types (`boolean`, `number`, `string`, `null`, `array` are distinct types—booleans never equal or order-compare with numbers; incompatible or `null` ordering comparisons return `False` without raising; `in` checks element equality on arrays and substring containment on strings).\n\n"
            "Keep `evaluate_query` and `QuerySyntaxError` signatures unchanged."
        ),
        files=CODING_TASK_MAP["C3_py_query_eval"].files,
        hidden_test=CODING_TASK_MAP["C3_py_query_eval"].hidden_test,
    ),
    # F3: Brand-new Multi-File Python MVCC Transactional Key-Value Store
    FrontierCodingSpec(
        task_id="F3_py_mvcc_kv_store",
        title="Multi-file Python MVCC transactional KV store (tombstone shadowing, nested savepoints & write-write conflicts)",
        language="python",
        prompt=(
            "Fix the transactional consistency bugs across `kv/storage.py`, `kv/tx.py`, and `kv/store.py`:\n\n"
            "- Transactions operate over a consistent snapshot taken at `begin()` with read-your-own-writes isolation (`get`, `set`, `delete`): deleting a key that existed in the base snapshot must immediately read back as `None` (absent) within that transaction and remove the key upon `commit()`, while callers mutating objects passed to `set` or returned by `get` must not corrupt committed or uncommitted state.\n"
            "- Savepoints (`savepoint(name)` and `rollback_to(name)`): rolling back to `name` must restore the transaction's staged writes/deletes to their exact state when `name` was created, invalidate any newer savepoints created *after* `name` (raising `KeyError` if rolled back to later), while keeping `name` itself reusable for another `rollback_to(name)`.\n"
            "- Optimistic concurrency control on `commit()`: if ANY key written or deleted by the committing transaction was modified (inserted, updated, or deleted) by another transaction committed after this transaction's `begin()` snapshot, `commit()` must raise `ConflictError` atomically without applying partial changes. Read-only keys or disjoint write sets must commit cleanly.\n\n"
            "Keep all public classes (` transactional KVStore`, `Transaction`, `ConflictError`) and method signatures compatible."
        ),
        files={
            "kv/__init__.py": (
                "from .storage import ConflictError, VersionedStorage\n"
                "from .store import KVStore\n"
                "from .tx import Transaction\n"
            ),
            "kv/storage.py": (
                "from dataclasses import dataclass\n"
                "from typing import Dict, Optional, Tuple\n\n"
                "class ConflictError(RuntimeError):\n"
                "    pass\n\n"
                "@dataclass\n"
                "class ValueCell:\n"
                "    value: object\n"
                "    version: int\n\n"
                "class VersionedStorage:\n"
                "    def __init__(self) -> None:\n"
                "        self.version: int = 0\n"
                "        self._cells: Dict[str, ValueCell] = {}\n\n"
                "    def snapshot(self) -> Tuple[int, Dict[str, object]]:\n"
                "        return self.version, {k: cell.value for k, cell in self._cells.items()}\n\n"
                "    def commit_changes(\n"
                "        self,\n"
                "        read_version: int,\n"
                "        writes: Dict[str, object],\n"
                "        deletes: set[str],\n"
                "    ) -> int:\n"
                "        # Buggy conflict check: misses keys deleted by concurrent tx or newly inserted keys!\n"
                "        for k in writes:\n"
                "            cell = self._cells.get(k)\n"
                "            if cell is not None and cell.version > read_version:\n"
                "                raise ConflictError(f'Write conflict on {k}')\n"
                "        self.version += 1\n"
                "        for k, v in writes.items():\n"
                "            self._cells[k] = ValueCell(value=v, version=self.version)\n"
                "        for k in deletes:\n"
                "            self._cells.pop(k, None)\n"
                "        return self.version\n"
            ),
            "kv/tx.py": (
                "from typing import Dict, Optional\n"
                "from .storage import VersionedStorage\n\n"
                "class Transaction:\n"
                "    def __init__(self, storage: VersionedStorage) -> None:\n"
                "        self._storage = storage\n"
                "        self._read_version, self._base = storage.snapshot()\n"
                "        self._writes: Dict[str, object] = {}\n"
                "        self._deletes: set[str] = set()\n"
                "        self._savepoints: Dict[str, tuple[Dict[str, object], set[str]]] = {}\n"
                "        self._closed = False\n\n"
                "    def _ensure_open(self) -> None:\n"
                "        if self._closed:\n"
                "            raise RuntimeError('Transaction already closed')\n\n"
                "    def get(self, key: str, default: Optional[object] = None) -> object:\n"
                "        self._ensure_open()\n"
                "        if key in self._writes:\n"
                "            return self._writes[key]\n"
                "        return self._base.get(key, default)\n\n"
                "    def set(self, key: str, value: object) -> None:\n"
                "        self._ensure_open()\n"
                "        self._writes[key] = value\n\n"
                "    def delete(self, key: str) -> None:\n"
                "        self._ensure_open()\n"
                "        self._writes.pop(key, None)\n"
                "        self._deletes.add(key)\n\n"
                "    def savepoint(self, name: str) -> None:\n"
                "        self._ensure_open()\n"
                "        self._savepoints[name] = (self._writes, self._deletes)\n\n"
                "    def rollback_to(self, name: str) -> None:\n"
                "        self._ensure_open()\n"
                "        if name not in self._savepoints:\n"
                "            raise KeyError(name)\n"
                "        w, d = self._savepoints[name]\n"
                "        self._writes = dict(w)\n"
                "        self._deletes = set(d)\n\n"
                "    def commit(self) -> int:\n"
                "        self._ensure_open()\n"
                "        ver = self._storage.commit_changes(self._read_version, self._writes, self._deletes)\n"
                "        self._closed = True\n"
                "        return ver\n"
            ),
            "kv/store.py": (
                "from typing import Optional\n"
                "from .storage import VersionedStorage\n"
                "from .tx import Transaction\n\n"
                "class KVStore:\n"
                "    def __init__(self) -> None:\n"
                "        self._storage = VersionedStorage()\n\n"
                "    def begin(self) -> Transaction:\n"
                "        return Transaction(self._storage)\n\n"
                "    def get(self, key: str, default: Optional[object] = None) -> object:\n"
                "        tx = self.begin()\n"
                "        return tx.get(key, default)\n"
            ),
            "tests/test_smoke.py": (
                "import unittest\n"
                "from kv import KVStore\n\n"
                "class SmokeKVTest(unittest.TestCase):\n"
                "    def test_basic_commit(self):\n"
                "        store = KVStore()\n"
                "        tx = store.begin()\n"
                "        tx.set('greeting', 'hello')\n"
                "        tx.commit()\n"
                "        self.assertEqual(store.get('greeting'), 'hello')\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        hidden_test=(
            "import unittest\n"
            "from kv import ConflictError, KVStore\n\n"
            "class HiddenMVCCStoreTests(unittest.TestCase):\n"
            "    def test_tombstone_shadowing_and_reinsert_within_tx(self):\n"
            "        s = KVStore()\n"
            "        t0 = s.begin()\n"
            "        t0.set('a', 100)\n"
            "        t0.set('b', 200)\n"
            "        t0.commit()\n\n"
            "        t1 = s.begin()\n"
            "        t1.delete('a')\n"
            "        self.assertIsNone(t1.get('a'))\n"
            "        self.assertEqual(t1.get('a', 'missing'), 'missing')\n"
            "        # Re-setting after delete in same tx must resurrect 'b' cleanly!\n"
            "        t1.delete('b')\n"
            "        self.assertIsNone(t1.get('b'))\n"
            "        t1.set('b', 250)\n"
            "        self.assertEqual(t1.get('b'), 250)\n"
            "        t1.commit()\n"
            "        self.assertIsNone(s.get('a'))\n"
            "        self.assertEqual(s.get('b'), 250)\n\n"
            "    def test_nested_savepoints_invalidation_reuse_and_deep_mutation_isolation(self):\n"
            "        s = KVStore()\n"
            "        t0 = s.begin()\n"
            "        payload = {'tags': ['v1']}\n"
            "        t0.set('doc', payload)\n"
            "        payload['tags'].append('caller_mutated')\n"
            "        t0.commit()\n"
            "        doc_read = s.get('doc')\n"
            "        self.assertEqual(doc_read['tags'], ['v1'])\n"
            "        doc_read['tags'].append('reader_mutated')\n"
            "        self.assertEqual(s.get('doc')['tags'], ['v1'])\n\n"
            "        tx = s.begin()\n"
            "        tx.set('k', ['s0'])\n"
            "        tx.savepoint('sp1')\n"
            "        tx.get('k').append('mut_in_tx')\n"
            "        tx.set('k2', 'val2')\n"
            "        tx.savepoint('sp2')\n"
            "        tx.delete('doc')\n"
            "        tx.rollback_to('sp1')\n"
            "        # Inner savepoint sp2 created after sp1 must now be invalid!\n"
            "        with self.assertRaises(KeyError):\n"
            "            tx.rollback_to('sp2')\n"
            "        self.assertEqual(tx.get('k'), ['s0'])\n"
            "        self.assertIsNone(tx.get('k2'))\n"
            "        self.assertEqual(tx.get('doc'), {'tags': ['v1']})\n"
            "        # sp1 itself remains reusable!\n"
            "        tx.set('k', ['changed_again'])\n"
            "        tx.rollback_to('sp1')\n"
            "        self.assertEqual(tx.get('k'), ['s0'])\n"
            "        tx.commit()\n"
            "        self.assertEqual(s.get('k'), ['s0'])\n\n"
            "    def test_write_write_and_delete_conflicts_atomic(self):\n"
            "        s = KVStore()\n"
            "        init = s.begin()\n"
            "        init.set('x', 1)\n"
            "        init.set('y', 2)\n"
            "        init.commit()\n\n"
            "        # Case 1: tx1 deletes 'x', concurrent tx2 updates 'x' -> tx2 MUST raise ConflictError!\n"
            "        tx1 = s.begin()\n"
            "        tx2 = s.begin()\n"
            "        tx1.delete('x')\n"
            "        tx1.commit()\n"
            "        tx2.set('x', 99)\n"
            "        tx2.set('z', 777)  # must NOT be partially applied when commit fails!\n"
            "        with self.assertRaises(ConflictError):\n"
            "            tx2.commit()\n"
            "        self.assertIsNone(s.get('x'))\n"
            "        self.assertIsNone(s.get('z'))\n\n"
            "        # Case 2: tx3 updates 'y', concurrent tx4 deletes 'y' -> tx4 MUST raise ConflictError!\n"
            "        tx3 = s.begin()\n"
            "        tx4 = s.begin()\n"
            "        tx3.set('y', 20)\n"
            "        tx3.commit()\n"
            "        tx4.delete('y')\n"
            "        with self.assertRaises(ConflictError):\n"
            "            tx4.commit()\n"
            "        self.assertEqual(s.get('y'), 20)\n\n"
            "        # Case 3: Disjoint writes commit cleanly even if reading shared key\n"
            "        tx5 = s.begin()\n"
            "        tx6 = s.begin()\n"
            "        _ = tx5.get('y')\n"
            "        _ = tx6.get('y')\n"
            "        tx5.set('left', 10)\n"
            "        tx6.set('right', 20)\n"
            "        tx5.commit()\n"
            "        tx6.commit()\n"
            "        self.assertEqual(s.get('left'), 10)\n"
            "        self.assertEqual(s.get('right'), 20)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        ),
    ),
    # F4: Realistic non-spoon-fed TypeScript Async Coalescing Cache
    FrontierCodingSpec(
        task_id="F4_ts_lru_inflight_cache",
        title="Multi-file TypeScript async LRU+TTL cache (expiry vs capacity, mid-flight invalidation & deep clone isolation)",
        language="typescript",
        prompt=(
            "Fix the bugs in our TypeScript `AsyncCoalescingCache` (`src/clone.ts`, `src/lru.ts`, `src/cache.ts`; run tests with `node --test`):\n\n"
            "- Entries with `expiresAt <= now()` (or `ttlMs <= 0`) are expired: expired items must never count as hits, refresh LRU order, or force eviction of live unexpired items when inserting at capacity.\n"
            "- Concurrent `getOrLoad(key, loader)` calls must coalesce into one active `loader()`, recover cleanly after rejections, and ensure `invalidate(key)`, `clear()`, or `set(key, val)` called mid-flight prevents the older in-flight load from overwriting state or blocking a subsequent `getOrLoad`.\n"
            "- Mutating values passed to `set` or returned by `get` / `getOrLoad` (including across concurrent coalesced callers, nested objects/arrays, `Date`, `Map`, and `Set`) must never mutate cached state or sibling callers' values.\n\n"
            "Keep all exported classes, interfaces, and method signatures compatible."
        ),
        files=CODING_TASK_MAP["C4_ts_lru_inflight_cache"].files,
        hidden_test=CODING_TASK_MAP["C4_ts_lru_inflight_cache"].hidden_test,
    ),
    # F5: Realistic TypeScript URL Router
    FrontierCodingSpec(
        task_id="F5_ts_url_router",
        title="Multi-file TypeScript bidirectional URL router (specificity ranking, literal escaping, percent round-trip & HEAD fallback)",
        language="typescript",
        prompt=(
            "Fix the bugs across `src/query.ts`, `src/compile.ts`, and `src/router.ts` (run tests with `node --test`):\n\n"
            "- Static path segments may contain regex punctuation (`.`, `+`, `(`, `)`, etc.) and must match literally, normalizing optional trailing slashes (`/` matches `/`, `/users/42/` matches `/users/:id`).\n"
            "- Route matching must select the highest-specificity route segment-by-segment (static > `:param` > `:param?` > `*wildcard`) regardless of registration order, and `HEAD` requests without an explicit `HEAD` route must fall back to matching `GET` routes.\n"
            "- `urlFor` and `match` must round-trip arbitrary characters in `:param` (single segment) and `*wildcard` (slash-separated segments), decode `+` as space in query strings, preserve repeated query keys (`?tag=a&tag=b` <-> `{ tag: ['a', 'b'] }`), ignore `undefined` optional params/query keys, and return `null` from `Router.match` (never throwing `URIError`) if either the pathname or query string contains malformed percent-encoding.\n\n"
            "Preserve all exported names and TypeScript signatures."
        ),
        files=CODING_TASK_MAP["C5_ts_url_router"].files,
        hidden_test=CODING_TASK_MAP["C5_ts_url_router"].hidden_test,
    ),
    # F6: Brand-new Multi-File TypeScript Glitch-Free Reactive Signal Graph
    FrontierCodingSpec(
        task_id="F6_ts_reactive_signals",
        title="Multi-file TypeScript reactive signal DAG (diamond glitch freedom, dynamic dependency pruning & nested batch/dispose)",
        language="typescript",
        prompt=(
            "Fix the reactivity bugs across `src/graph.ts`, `src/signal.ts`, and `src/effect.ts` (run tests with `node --test`):\n\n"
            "- **Glitch-free diamond propagation**: In a dependency DAG such as `A -> B`, `A -> C`, and `(B, C) -> D` (where `B`, `C`, `D` are `createComputed` nodes or `createEffect` observers), updating signal `A` must never expose an inconsistent intermediate `(new B, stale C)` state to `D` and must run an effect watching `D` (or watching both `B` and `C`) at most **once** per state change when values actually change (`Object.is` equality).\n"
            "- **Dynamic branch dependency pruning**: If a computed or effect reads `cond.get() ? a.get() : b.get()` and `cond` changes from `true` to `false`, subsequent updates to `a` must NOT trigger re-evaluation or effect runs.\n"
            "- **Nested `batch(fn)` & `dispose()`**: `batch` calls may be nested (`batch(() => { batch(() => ...); ... })`) and must defer effect execution until the outermost `batch` completes (even if `fn` throws, batch depth must recover cleanly!). Calling an effect's returned `dispose()` function must permanently stop it—including if it was already queued to run inside the current batch.\n\n"
            "Keep `createSignal`, `createComputed`, `createEffect`, and `batch` exports and TypeScript types compatible."
        ),
        files={
            "package.json": '{\n  "name": "bench-reactive-signals",\n  "type": "module"\n}\n',
            "src/graph.ts": (
                "export interface Subscriber {\n"
                "  notify(): void;\n"
                "}\n\n"
                "let currentObserver: Subscriber | null = null;\n"
                "let batchDepth = 0;\n"
                "const pendingEffects = new Set<() => void>();\n\n"
                "export function getCurrentObserver(): Subscriber | null {\n"
                "  return currentObserver;\n"
                "}\n\n"
                "export function withObserver<T>(obs: Subscriber | null, fn: () => T): T {\n"
                "  const prev = currentObserver;\n"
                "  currentObserver = obs;\n"
                "  try {\n"
                "    return fn();\n"
                "  } finally {\n"
                "    currentObserver = prev;\n"
                "  }\n"
                "}\n\n"
                "export function scheduleEffect(run: () => void): void {\n"
                "  if (batchDepth > 0) {\n"
                "    pendingEffects.add(run);\n"
                "  } else {\n"
                "    run();\n"
                "  }\n"
                "}\n\n"
                "export function batch<T>(fn: () => T): T {\n"
                "  batchDepth += 1;\n"
                "  const res = fn();\n"
                "  batchDepth = 0;\n"
                "  const toRun = [...pendingEffects];\n"
                "  pendingEffects.clear();\n"
                "  for (const eff of toRun) {\n"
                "    eff();\n"
                "  }\n"
                "  return res;\n"
                "}\n"
            ),
            "src/signal.ts": (
                "import { type Subscriber, getCurrentObserver, withObserver } from './graph.ts';\n\n"
                "export interface Signal<T> {\n"
                "  get(): T;\n"
                "  set(next: T): void;\n"
                "}\n\n"
                "export interface Computed<T> {\n"
                "  get(): T;\n"
                "}\n\n"
                "export function createSignal<T>(initial: T): Signal<T> {\n"
                "  let value = initial;\n"
                "  const subs = new Set<Subscriber>();\n"
                "  return {\n"
                "    get(): T {\n"
                "      const obs = getCurrentObserver();\n"
                "      if (obs) subs.add(obs);\n"
                "      return value;\n"
                "    },\n"
                "    set(next: T): void {\n"
                "      if (Object.is(value, next)) return;\n"
                "      value = next;\n"
                "      for (const s of [...subs]) {\n"
                "        s.notify();\n"
                "      }\n"
                "    },\n"
                "  };\n"
                "}\n\n"
                "export function createComputed<T>(compute: () => T): Computed<T> {\n"
                "  let cached!: T;\n"
                "  let dirty = true;\n"
                "  const subs = new Set<Subscriber>();\n"
                "  const self: Subscriber = {\n"
                "    notify() {\n"
                "      dirty = true;\n"
                "      for (const s of [...subs]) {\n"
                "        s.notify();\n"
                "      }\n"
                "    },\n"
                "  };\n"
                "  return {\n"
                "    get(): T {\n"
                "      const obs = getCurrentObserver();\n"
                "      if (obs) subs.add(obs);\n"
                "      if (dirty) {\n"
                "        cached = withObserver(self, compute);\n"
                "        dirty = false;\n"
                "      }\n"
                "      return cached;\n"
                "    },\n"
                "  };\n"
                "}\n"
            ),
            "src/effect.ts": (
                "import { type Subscriber, scheduleEffect, withObserver } from './graph.ts';\n\n"
                "export function createEffect(fn: () => void): () => void {\n"
                "  let disposed = false;\n"
                "  const run = () => {\n"
                "    withObserver(sub, fn);\n"
                "  };\n"
                "  const sub: Subscriber = {\n"
                "    notify() {\n"
                "      if (!disposed) {\n"
                "        scheduleEffect(run);\n"
                "      }\n"
                "    },\n"
                "  };\n"
                "  run();\n"
                "  return () => {\n"
                "    disposed = true;\n"
                "  };\n"
                "}\n"
            ),
            "tests/smoke.test.ts": (
                "import assert from 'node:assert/strict';\n"
                "import { test } from 'node:test';\n"
                "import { createEffect } from '../src/effect.ts';\n"
                "import { createComputed, createSignal } from '../src/signal.ts';\n\n"
                "test('basic signal and computed', () => {\n"
                "  const count = createSignal(2);\n"
                "  const doubled = createComputed(() => count.get() * 2);\n"
                "  const seen: number[] = [];\n"
                "  createEffect(() => { seen.push(doubled.get()); });\n"
                "  count.set(5);\n"
                "  assert.deepEqual(seen, [4, 10]);\n"
                "});\n"
            ),
        },
        hidden_test=(
            "import assert from 'node:assert/strict';\n"
            "import { test } from 'node:test';\n"
            "import { createEffect } from '../src/effect.ts';\n"
            "import { batch } from '../src/graph.ts';\n"
            "import { createComputed, createSignal } from '../src/signal.ts';\n\n"
            "test('diamond DAG is glitch-free and effect runs once per real state change', () => {\n"
            "  const a = createSignal(1);\n"
            "  const b = createComputed(() => a.get() * 10);\n"
            "  const c = createComputed(() => a.get() * 100);\n"
            "  const sum = createComputed(() => b.get() + c.get());\n"
            "  const observed: number[] = [];\n"
            "  createEffect(() => {\n"
            "    // Must NEVER observe mixed old/new (like 20 + 100 = 120 or 10 + 200 = 210)!\n"
            "    observed.push(sum.get());\n"
            "  });\n"
            "  assert.deepEqual(observed, [110]);\n"
            "  a.set(2);\n"
            "  assert.deepEqual(observed, [110, 220]);\n\n"
            "  // Unchanged derived value must not trigger downstream effect!\n"
            "  const parity = createComputed(() => a.get() % 2);\n"
            "  let parityRuns = 0;\n"
            "  createEffect(() => { parity.get(); parityRuns++; });\n"
            "  assert.equal(parityRuns, 1);\n"
            "  a.set(4); // parity stays 0!\n"
            "  assert.equal(parityRuns, 1);\n"
            "  a.set(5); // parity becomes 1\n"
            "  assert.equal(parityRuns, 2);\n"
            "});\n\n"
            "test('dynamic branch dependency cleanup removes stale subscriptions', () => {\n"
            "  const flag = createSignal(true);\n"
            "  const left = createSignal('L1');\n"
            "  const right = createSignal('R1');\n"
            "  let computeCalls = 0;\n"
            "  const picked = createComputed(() => {\n"
            "    computeCalls++;\n"
            "    return flag.get() ? left.get() : right.get();\n"
            "  });\n"
            "  const log: string[] = [];\n"
            "  createEffect(() => { log.push(picked.get()); });\n"
            "  assert.deepEqual(log, ['L1']);\n\n"
            "  flag.set(false);\n"
            "  assert.deepEqual(log, ['L1', 'R1']);\n"
            "  const callsAfterSwitch = computeCalls;\n"
            "  // Mutating `left` now must NOT re-evaluate `picked` or run the effect!\n"
            "  left.set('L2');\n"
            "  left.set('L3');\n"
            "  assert.equal(computeCalls, callsAfterSwitch);\n"
            "  assert.deepEqual(log, ['L1', 'R1']);\n"
            "  right.set('R2');\n"
            "  assert.deepEqual(log, ['L1', 'R1', 'R2']);\n"
            "});\n\n"
            "test('nested batch defers until outermost exit, recovers on throw, and honors mid-batch dispose', () => {\n"
            "  const x = createSignal(0);\n"
            "  const seen: number[] = [];\n"
            "  const dispose = createEffect(() => { seen.push(x.get()); });\n"
            "  assert.deepEqual(seen, [0]);\n\n"
            "  batch(() => {\n"
            "    x.set(1);\n"
            "    batch(() => {\n"
            "      x.set(2);\n"
            "    });\n"
            "    // Inner batch exited, but outer batch is still active -> effect must NOT have run yet!\n"
            "    assert.deepEqual(seen, [0]);\n"
            "    x.set(3);\n"
            "  });\n"
            "  assert.deepEqual(seen, [0, 3]);\n\n"
            "  // Throwing inside batch must restore batch depth so future updates work\n"
            "  assert.throws(() => batch(() => { x.set(4); throw new Error('boom'); }));\n"
            "  x.set(5);\n"
            "  assert.equal(seen[seen.length - 1], 5);\n\n"
            "  // Disposing mid-batch prevents queued effect from firing on batch exit\n"
            "  const beforeDisposeLen = seen.length;\n"
            "  batch(() => {\n"
            "    x.set(6);\n"
            "    dispose();\n"
            "  });\n"
            "  assert.equal(seen.length, beforeDisposeLen);\n"
            "  x.set(7);\n"
            "  assert.equal(seen.length, beforeDisposeLen);\n"
            "});\n"
        ),
    ),
]

FRONTIER_CODING_MAP: Dict[str, FrontierCodingSpec] = {t.task_id: t for t in FRONTIER_CODING_TASKS}


def materialize_frontier_repo(task_id: str, target_dir: pathlib.Path) -> FrontierCodingSpec:
    spec = FRONTIER_CODING_MAP[task_id]
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in spec.files.items():
        full = target_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    return spec


def grade_frontier_repo(task_id: str, target_dir: pathlib.Path) -> dict:
    spec = FRONTIER_CODING_MAP[task_id]
    expected_files = set(spec.files.keys())
    actual_files = set()
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "node_modules", ".git", ".pi")]
        for f in files:
            if f.endswith(".pyc"):
                continue
            rel = pathlib.Path(root, f).relative_to(target_dir).as_posix()
            actual_files.add(rel)
    stray_files = sorted(actual_files - expected_files)

    tests_dir = target_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    ext = ".py" if spec.language == "python" else ".test.ts"
    fd, tmp_test_str = tempfile.mkstemp(prefix="_hidden_eval_", suffix=ext, dir=str(tests_dir))
    os.close(fd)
    tmp_test_path = pathlib.Path(tmp_test_str)

    try:
        tmp_test_path.write_text(spec.hidden_test, encoding="utf-8")
        if spec.language == "python":
            env = {**os.environ, "PYTHONPATH": str(target_dir), "PYTHONDONTWRITEBYTECODE": "1"}
            cmd = ["python3", "-m", "unittest", "-v", f"tests/{tmp_test_path.name}"]
        else:
            env = {**os.environ}
            cmd = ["node", "--test", str(tmp_test_path)]

        proc = subprocess.run(
            cmd,
            cwd=str(target_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "passed": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stray_files": stray_files,
            "stdout": proc.stdout[-3000:],
            "stderr": proc.stderr[-3000:],
        }
    finally:
        try:
            tmp_test_path.unlink()
        except OSError:
            pass
