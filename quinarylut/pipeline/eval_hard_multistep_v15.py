"""QuinaryLUT v15 "Anti-Calculator" Hard Multi-Step & Long-Horizon Benchmark Suite!

Designed to immediately expose quantization collapse on complex multi-step engineering & reasoning
(where toy HumanEval / GSM8K / WikiText-2 PPL look shiny, while real multi-invariant code & long-horizon
stateful work silently break):

  Suite A — 4 Complex Systems Coding Tasks (LIVE executed adversarial unit tests, ~40 assertions):
    1. mvcc_kv:    Snapshot Isolation + First-Committer-Wins write-write conflict detection + tombstones + rollback
    2. closure_vm: Lexer + Recursive-Descent Parser + Evaluator w/ mutable lexical closures, recursion, short-circuit
    3. btree_del:  Order-2 B-Tree (2-3-4 tree) with insert, search, range_query & FULL delete (borrow/merge/shrink),
                   checking ALL B-Tree structural invariants across 200 adversarial insert/delete/reinsert ops!
    4. dag_sched:  Resource-Constrained DAG Task Scheduler with cycle detection & zero worker oversubscription!
  Suite B — 6 Hard Multi-Step Olympiad / AIME & 6-Constraint Logic Problems (greedy, exact numeric verifier):
    M1=1464, M2=14833, M3=649, M4=16279, M5=7, M6=32451
  Suite C — 12K-Context 5-Turn Stateful Codebase Engineering Stress Test (NO cache reset!):
    ~10K-token multi-module Python codebase with 3 interacting planted bugs + 4 hidden constants (10%/40%/70%/95%),
    5 consecutive stateful turns including LIVE-EXECUTED patched & extended JobProcessor unit tests!

Usage:
  modal run quinarylut/pipeline/eval_hard_multistep_v15.py --ckpt-dir /vol/qwen4_35b_v14_kl --tag v145_baseline
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_image

app = modal.App("quinarylut-eval-hard-multistep-v15")


def _extract_python_code(text: str) -> str:
    # Strip any <think>...</think> block first so we only grab the final code block!
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        clean = text.split("</think>", 1)[1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL)
    if blocks:
        # Pick the longest Python block (usually the full implementation!)
        return max(blocks, key=len).strip()
    return clean.strip()


def _run_code_harness(code: str, harness: str, timeout_s: int = 12) -> tuple[bool, int, int, str]:
    """Execute generated Python + adversarial test harness in an isolated subprocess!
    Harness prints `PASS_COUNT=X/Y` on success or detailed assertion failure.
    """
    full_src = code + "\n\n" + harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full_src)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        m = re.search(r"PASS_COUNT=(\d+)/(\d+)", out)
        if m:
            p, tot = int(m.group(1)), int(m.group(2))
            return (p == tot and proc.returncode == 0), p, tot, out[-500:]
        return False, 0, 1, out[-500:]
    except subprocess.TimeoutExpired:
        return False, 0, 1, "TIMEOUT"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# =============================================================================
# SUITE A: 4 RUTHLESS COMPLEX SYSTEMS CODING TASKS
# =============================================================================
SUITE_A_TASKS: list[dict[str, str]] = [
    {
        "id": "mvcc_kv",
        "prompt": textwrap.dedent("""\
            Write a complete, self-contained Python implementation of an in-memory MVCC transactional key-value store with Snapshot Isolation and First-Committer-Wins write-write conflict detection.

            Exact required API (no external libraries):
            - `class ConflictError(Exception): pass`
            - `class MVCCStore:`
              - `__init__(self)`
              - `begin(self) -> int`: starts a new transaction at a snapshot of all currently committed data and returns a unique integer `tx_id`.
              - `get(self, tx_id: int, key: str)`: returns the value visible to `tx_id` (own uncommitted writes first, else latest committed version with commit_ts <= snapshot_ts), or `None` if absent/deleted.
              - `put(self, tx_id: int, key: str, value)`: stages a write in `tx_id` (not visible to other txns until commit).
              - `delete(self, tx_id: int, key: str)`: stages a deletion tombstone in `tx_id`.
              - `commit(self, tx_id: int) -> None`: checks First-Committer-Wins — if ANY key written/deleted by `tx_id` was committed by another transaction strictly AFTER `tx_id`'s snapshot_ts, rollback `tx_id` and raise `ConflictError`. Otherwise atomically commit all writes/deletes at a new monotonically increasing commit_ts.
              - `rollback(self, tx_id: int) -> None`: discards all staged writes of `tx_id` and closes it.
              - Using a closed/committed/rolled-back `tx_id` must raise `ValueError`.

            Output ONLY one clean ```python code block with the complete implementation.
        """),
        "harness": textwrap.dedent("""\
            passed = 0
            total = 10
            def chk(cond, name):
                global passed
                if not cond:
                    raise AssertionError(f"FAILED: {name}")
                passed += 1

            s = MVCCStore()
            t0 = s.begin()
            s.put(t0, "a", 1); s.put(t0, "b", 2)
            chk(s.get(t0, "a") == 1, "read_own_write")
            t1 = s.begin()
            chk(s.get(t1, "a") is None, "uncommitted_invisible")
            s.commit(t0)
            chk(s.get(t1, "a") is None, "snapshot_isolation_after_commit")
            t2 = s.begin()
            chk(s.get(t2, "a") == 1 and s.get(t2, "b") == 2, "new_snapshot_sees_commit")

            # Concurrent non-conflicting writes succeed
            t3 = s.begin()
            t4 = s.begin()
            s.put(t3, "a", 10)
            s.put(t4, "b", 20)
            s.commit(t3)
            s.commit(t4)
            t5 = s.begin()
            chk(s.get(t5, "a") == 10 and s.get(t5, "b") == 20, "non_conflicting_concurrent_commits")

            # Write-write conflict (First-Committer-Wins)
            t6 = s.begin()
            t7 = s.begin()
            s.put(t6, "a", 100)
            s.put(t7, "a", 200)
            s.commit(t6)
            got_conflict = False
            try:
                s.commit(t7)
            except ConflictError:
                got_conflict = True
            chk(got_conflict, "ww_conflict_raises")
            t8 = s.begin()
            chk(s.get(t8, "a") == 100, "conflict_did_not_corrupt")

            # Delete tombstone & snapshot isolation across delete
            t9 = s.begin()
            s.delete(t9, "b")
            chk(s.get(t9, "b") is None, "read_own_delete")
            s.commit(t9)
            chk(s.get(t8, "b") == 20 and s.get(s.begin(), "b") is None, "delete_snapshot_isolation")

            # Rollback + closed txn error + write-delete conflict
            t10 = s.begin(); t11 = s.begin()
            s.put(t10, "x", 99); s.rollback(t10)
            closed_err = False
            try:
                s.get(t10, "x")
            except ValueError:
                closed_err = True
            s.delete(t11, "a"); s.commit(t11)
            t12 = s.begin()
            chk(closed_err and s.get(t12, "x") is None and s.get(t12, "a") is None, "rollback_closed_and_delete")
            print(f"PASS_COUNT={passed}/{total}")
        """),
    },
    {
        "id": "closure_vm",
        "prompt": textwrap.dedent("""\
            Write a complete, self-contained Python interpreter (lexer + recursive-descent parser + AST/bytecode evaluator) for a small expression/statement language with lexical closures and mutable variables.

            Exact required API:
            - `def run_program(source: str):` executes `source` and returns the value of the last evaluated statement (or `return` value if top-level returns).

            Language specification:
            - Literals: integers, booleans `true`/`false`.
            - Variables: `let x = expr;` declares a new variable in the current lexical scope; `x = expr;` mutates the nearest enclosing lexical binding of `x` (so closures can mutate captured outer variables!).
            - Arithmetic & comparisons with standard precedence: unary `-`, `!`; `*`, `/` (integer floor division `//`), `%`; `+`, `-`; `<`, `<=`, `>`, `>=`, `==`, `!=`; short-circuit `&&` and `||`; parentheses `(...)`.
            - Control flow: `if (cond) { ... } else { ... }` (else optional), `while (cond) { ... }`, `return expr;`.
            - First-class functions & closures: `fn(a, b) { ... }` is an expression returning a closure capturing its defining lexical environment; call syntax `f(arg1, arg2)` supports chained calls like `make_adder(5)(3)` and recursion (`let fib = fn(n) { ... };`).
            - Comments `// ...` to end of line.

            Output ONLY one clean ```python code block with the complete implementation.
        """),
        "harness": textwrap.dedent("""\
            passed = 0
            total = 8
            def chk(cond, name):
                global passed
                if not cond:
                    raise AssertionError(f"FAILED: {name}")
                passed += 1

            chk(run_program("1 + 2 * 3 - (8 / 2);") == 3, "precedence")
            chk(run_program("let x = 10; x = x + 5; x * 2;") == 30, "let_and_assign")
            chk(run_program('''
                let s = 0; let i = 1;
                while (i <= 10) { s = s + i; i = i + 1; }
                s;
            ''') == 55, "while_loop")
            chk(run_program('''
                let fib = fn(n) {
                    if (n <= 1) { return n; }
                    return fib(n - 1) + fib(n - 2);
                };
                fib(10);
            ''') == 55, "recursion_fib")
            chk(run_program('''
                let make_adder = fn(x) { return fn(y) { return x + y; }; };
                make_adder(17)(25);
            ''') == 42, "chained_closure_call")
            chk(run_program('''
                let make_counter = fn(start) {
                    let c = start;
                    return fn() { c = c + 1; return c; };
                };
                let c1 = make_counter(0);
                let c2 = make_counter(100);
                let a = c1();
                let b = c1();
                let d = c2();
                let e = c1();
                a * 1000 + b * 100 + d + e;
            ''') == 1200 + 101 + 3, "mutable_closure_state_isolation")
            chk(run_program('''
                let hit = 0;
                let side = fn() { hit = hit + 1; return true; };
                let r1 = false && side();
                let r2 = true || side();
                hit;
            ''') == 0, "short_circuit_and_or")
            chk(run_program('''
                let apply_twice = fn(f, x) { return f(f(x)); };
                let inc = fn(z) { return z * 2 + 1; };
                apply_twice(inc, 3);
            ''') == 15, "higher_order_fn")
            print(f"PASS_COUNT={passed}/{total}")
        """),
    },
    {
        "id": "btree_del",
        "prompt": textwrap.dedent("""\
            Write a complete, self-contained Python implementation of an order-t B-Tree (minimum degree `t >= 2`, so every non-root node has between `t - 1` and `2*t - 1` keys) supporting full `insert`, `search`, `range_query`, and FULL `delete` (including borrow-from-left, borrow-from-right, node merge, predecessor/successor replacement, and root height shrinking!).

            Exact required API:
            - `class BTreeNode:` must expose `.keys` (sorted list of ints), `.children` (list of `BTreeNode`), `.leaf` (bool).
            - `class BTree:`
              - `__init__(self, t: int = 2)` (`self.t = t`, `self.root = BTreeNode(leaf=True)`)
              - `insert(self, key: int) -> None`: inserts `key` (ignore duplicates if `key` already exists!).
              - `search(self, key: int) -> bool`: returns True iff `key` is in the tree.
              - `range_query(self, lo: int, hi: int) -> list[int]`: returns sorted list of all keys `k` with `lo <= k <= hi`.
              - `delete(self, key: int) -> bool`: deletes `key` if present (maintaining ALL B-Tree invariants!) and returns True, else returns False.

            Output ONLY one clean ```python code block with the complete implementation.
        """),
        "harness": textwrap.dedent("""\
            import random
            passed = 0
            total = 6

            def verify_btree(bt, ref_set):
                t = bt.t
                depths = set()
                seen = []
                def dfs(node, depth, lo, hi, is_root):
                    ks = node.keys
                    assert ks == sorted(ks) and len(ks) == len(set(ks)), f"Unsorted/dup keys: {ks}"
                    assert len(ks) <= 2 * t - 1, f"Overflow: {len(ks)} > {2*t-1}"
                    if not is_root:
                        assert len(ks) >= t - 1, f"Underflow: {len(ks)} < {t-1}"
                    for k in ks:
                        if lo is not None: assert k > lo, f"Bound violation {k} <= {lo}"
                        if hi is not None: assert k < hi, f"Bound violation {k} >= {hi}"
                    if node.leaf:
                        assert len(node.children) == 0, "Leaf has children"
                        depths.add(depth)
                        seen.extend(ks)
                    else:
                        assert len(node.children) == len(ks) + 1, f"Children mismatch: {len(node.children)} vs {len(ks)+1}"
                        for i, ch in enumerate(node.children):
                            c_lo = ks[i - 1] if i > 0 else lo
                            c_hi = ks[i] if i < len(ks) else hi
                            dfs(ch, depth + 1, c_lo, c_hi, False)
                            if i < len(ks):
                                seen.append(ks[i])
                dfs(bt.root, 0, None, None, True)
                assert len(depths) == 1, f"Non-uniform leaf depths: {depths}"
                assert seen == sorted(ref_set), f"Key mismatch: got {len(seen)} vs ref {len(ref_set)}"

            rng = random.Random(12345)
            for t_deg in (2, 3):
                bt = BTree(t=t_deg)
                ref = set()
                # 1. Insert 80 random keys + duplicates
                vals = list(range(1, 81))
                rng.shuffle(vals)
                for v in vals:
                    bt.insert(v); ref.add(v)
                    bt.insert(v)  # duplicate must be ignored
                verify_btree(bt, ref)
                passed += 1

                # 2. Range query + search
                assert bt.range_query(15, 45) == list(range(15, 46))
                assert bt.search(42) and not bt.search(999)
                passed += 1

                # 3. Adversarial delete 60 keys, reinsert 25, delete ALL remaining down to empty!
                rng.shuffle(vals)
                for v in vals[:60]:
                    ok = bt.delete(v)
                    assert ok is True
                    ref.remove(v)
                    verify_btree(bt, ref)
                assert bt.delete(9999) is False
                for v in vals[:25]:
                    bt.insert(v); ref.add(v)
                verify_btree(bt, ref)
                for v in list(ref):
                    assert bt.delete(v) is True
                    ref.remove(v)
                    verify_btree(bt, ref)
                assert bt.root.leaf and len(bt.root.keys) == 0
                passed += 1

            print(f"PASS_COUNT={passed}/{total}")
        """),
    },
    {
        "id": "dag_sched",
        "prompt": textwrap.dedent("""\
            Write a complete, self-contained Python implementation of a Resource-Constrained DAG Task Scheduler.

            Exact required API:
            - `def schedule_dag(tasks: list[dict], max_workers: int) -> dict:`
              Each task dict has:
              - `"id"`: str
              - `"duration"`: int (>= 1)
              - `"workers"`: int (>= 1)
              - `"deps"`: list[str] (IDs of prerequisite tasks that must finish BEFORE this task starts)
            Requirements:
            1. If any task references an unknown dependency ID, or requires `workers > max_workers`, or the dependency graph contains a cycle, raise `ValueError`.
            2. Compute a valid schedule minimizing makespan using critical-path priority (longest remaining path duration to sink, tie-breaking by task id) in an event-driven list scheduler: whenever workers are free at time `t`, launch ready tasks in descending critical-path priority order while total active workers <= `max_workers`.
            3. Return a dict:
               - `"makespan"`: int (total completion time, 0 if tasks empty)
               - `"schedule"`: dict mapping `task_id -> (start_time, end_time)` where `end_time == start_time + duration`.

            Output ONLY one clean ```python code block with the complete implementation.
        """),
        "harness": textwrap.dedent("""\
            passed = 0
            total = 7
            def chk(cond, name):
                global passed
                if not cond:
                    raise AssertionError(f"FAILED: {name}")
                passed += 1

            def verify_sched(tasks, max_w, res):
                sch = res["schedule"]
                assert set(sch.keys()) == {t["id"] for t in tasks}
                mk = res["makespan"]
                if not tasks:
                    assert mk == 0; return
                assert mk == max(e for _, e in sch.values())
                for t in tasks:
                    s, e = sch[t["id"]]
                    assert s >= 0 and e == s + t["duration"]
                    for d in t["deps"]:
                        assert sch[d][1] <= s, f"Dep {d} not finished before {t['id']}"
                # Check worker capacity at EVERY integer time step [0..mk-1]
                for time_t in range(mk):
                    used = sum(t["workers"] for t in tasks if sch[t["id"]][0] <= time_t < sch[t["id"]][1])
                    assert used <= max_w, f"Oversubscribed at t={time_t}: {used} > {max_w}"

            # 1. Empty
            r0 = schedule_dag([], 4); verify_sched([], 4, r0); passed += 1
            # 2. Cycle detection
            cyc_err = False
            try:
                schedule_dag([{"id":"A","duration":2,"workers":1,"deps":["B"]},{"id":"B","duration":2,"workers":1,"deps":["A"]}], 2)
            except ValueError:
                cyc_err = True
            chk(cyc_err, "cycle_raises")
            # 3. Over-worker detection
            ow_err = False
            try:
                schedule_dag([{"id":"A","duration":2,"workers":5,"deps":[]}], 4)
            except ValueError:
                ow_err = True
            chk(ow_err, "over_workers_raises")
            # 4. Unknown dep detection
            ud_err = False
            try:
                schedule_dag([{"id":"A","duration":2,"workers":1,"deps":["MISSING"]}], 4)
            except ValueError:
                ud_err = True
            chk(ud_err, "unknown_dep_raises")
            # 5. Critical-path beats naive FIFO!
            # Max workers=2. Task A (w=2, d=2) unlocks B (w=1, d=6) -> CP=8. Task C (w=2, d=3) -> CP=3.
            # Optimal critical-path runs A first (0..2), then B (2..8) and C (2..5) can't overlap (w=1+2=3>2), wait:
            # Let C have w=1, d=3: A(w=2,d=2)->B(w=1,d=6) [CP=8], C(w=1,d=3) [CP=3], D(w=1,d=3) [CP=3].
            # Running A first (0..2), then B(2..8)+C(2..5), then D(5..8) -> makespan=8! Running C+D first -> 3+2+6=11!
            t_cp = [
                {"id":"C","duration":3,"workers":1,"deps":[]},
                {"id":"D","duration":3,"workers":1,"deps":[]},
                {"id":"A","duration":2,"workers":2,"deps":[]},
                {"id":"B","duration":6,"workers":1,"deps":["A"]},
            ]
            r_cp = schedule_dag(t_cp, 2)
            verify_sched(t_cp, 2, r_cp)
            chk(r_cp["makespan"] == 8, f"critical_path_optimal (got {r_cp['makespan']})")
            # 6. Diamond + tight resource packing
            t_dm = [
                {"id":"root","duration":2,"workers":2,"deps":[]},
                {"id":"p1","duration":5,"workers":2,"deps":["root"]},
                {"id":"p2","duration":4,"workers":2,"deps":["root"]},
                {"id":"p3","duration":3,"workers":1,"deps":["root"]},
                {"id":"join","duration":2,"workers":3,"deps":["p1","p2","p3"]},
            ]
            r_dm = schedule_dag(t_dm, 3)
            verify_sched(t_dm, 3, r_dm)
            # root(0..2), then p1(2..7,w=2)+p3(2..5,w=1), then p2(7..11,w=2), then join(11..13) -> makespan=13!
            chk(r_dm["makespan"] <= 13, f"diamond_packing (got {r_dm['makespan']})")
            # 7. Deep 12-node DAG
            t_deep = [{"id":f"n{i}","duration":(i%4)+1,"workers":(i%2)+1,"deps":[f"n{i-1}"] if i>0 else []} for i in range(12)]
            r_deep = schedule_dag(t_deep, 2)
            verify_sched(t_deep, 2, r_deep)
            chk(r_deep["makespan"] == sum(t["duration"] for t in t_deep), "deep_chain")
            print(f"PASS_COUNT={passed}/{total}")
        """),
    },
]


# =============================================================================
# SUITE B: 6 HARD MULTI-STEP OLYMPIAD / AIME & CONSTRAINT-LOGIC PROBLEMS
# =============================================================================
SUITE_B_MATH: list[dict[str, Any]] = [
    {
        "id": "M1_nt_square",
        "prompt": "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Show all factor pairs carefully and end with `FINAL_ANSWER: <integer>`.",
        "answer": "1464",
    },
    {
        "id": "M2_derange8",
        "prompt": "How many ways can 8 rooks be placed on an 8x8 chessboard so that no two rooks attack each other and NO rook lies on the main diagonal (row i == col i)? Compute the exact integer and end with `FINAL_ANSWER: <integer>`.",
        "answer": "14833",
    },
    {
        "id": "M3_mod1000",
        "prompt": "Find the exact remainder when 7^2026 is divided by 1000 (the last three digits of 7^2026). Show your modular arithmetic carefully and end with `FINAL_ANSWER: <integer>`.",
        "answer": "649",
    },
    {
        "id": "M4_recurrence",
        "prompt": "A sequence is defined by a_0 = 1, a_1 = 2, and a_n = 3*a_{n-1} - 2*a_{n-2} + n for all n >= 2. Compute the exact integer value of a_12 step by step and end with `FINAL_ANSWER: <integer>`.",
        "answer": "16279",
    },
    {
        "id": "M5_markov_die",
        "prompt": "A fair 6-sided die is rolled repeatedly until the exact same number appears twice in a row (two consecutive identical rolls). What is the expected total number of rolls? Derive it step by step and end with `FINAL_ANSWER: <integer>`.",
        "answer": "7",
    },
    {
        "id": "M6_logic_6c",
        "prompt": textwrap.dedent("""\
            Five engineers — Alice, Bob, Carol, Dave, and Eve — each work on a different floor numbered 1 through 5:
            1. Alice is not on floor 5.
            2. Bob is not on floor 1.
            3. Carol is not on floor 1 and not on floor 5.
            4. Dave is on a higher floor than Bob.
            5. Eve is not on a floor adjacent to Carol.
            6. Carol is not on a floor adjacent to Bob.
            Determine the unique floor number (1-5) for each engineer and end with `FINAL_ANSWER: <5-digit code for Alice,Bob,Carol,Dave,Eve in that order>` (for example, if Alice=1,Bob=2,Carol=3,Dave=4,Eve=5 write `FINAL_ANSWER: 12345`).
        """),
        "answer": "32451",
    },
]


def _build_10k_codebase_context() -> str:
    """Build a realistic ~10K-token multi-module Python codebase with 3 interacting planted bugs
    & 4 buried numeric constants at 10%, 40%, 70%, and 95% of the context!
    """
    def filler_module(idx: int) -> str:
        return textwrap.dedent(f"""\
            # === File: services/telemetry_helper_{idx:02d}.py ===
            import time, hashlib
            from dataclasses import dataclass

            @dataclass
            class MetricSample_{idx:02d}:
                shard_id: int = {idx}
                window_ms: int = {100 + idx * 7}
                checksum_salt: str = "salt_{idx:02d}_v4"

            class TelemetryRingBuffer_{idx:02d}:
                def __init__(self, cap: int = {64 + idx * 4}):
                    self.cap = cap
                    self.buf = []
                def push(self, key: str, val: float) -> str:
                    if len(self.buf) >= self.cap:
                        self.buf.pop(0)
                    tag = hashlib.sha256(f"{{key}}:{{val}}:{idx}".encode()).hexdigest()[:12]
                    self.buf.append((key, val, tag))
                    return tag
                def avg(self) -> float:
                    return sum(v for _, v, _ in self.buf) / max(1, len(self.buf))
                def drain(self) -> list:
                    out = list(self.buf)
                    self.buf.clear()
                    return out
        """)

    sec_early = textwrap.dedent("""\
        # === File: core/config.py (SECTION 1 - EARLY) ===
        CLUSTER_EPOCH_ID = 7419
        MAX_TENANT_CONCURRENCY = 4
        # BUG #1 (in BillingLedger.charge below): `charge` subtracts `cost_cents` BEFORE checking
        # if `job_id` was already billed, AND ignores negative/zero cost validation!
        class BillingLedger:
            def __init__(self, initial_balance_cents: int):
                self.balance = initial_balance_cents
                self.charged_jobs = set()
            def charge(self, job_id: str, cost_cents: int) -> bool:
                self.balance -= cost_cents  # BUG: double-charges retries of the same job_id!
                self.charged_jobs.add(job_id)
                return self.balance >= 0
    """)

    sec_mid = textwrap.dedent("""\
        # === File: core/limiter.py (SECTION 2 - MID) ===
        BURST_RESERVE_UNITS = 3826
        # HIDDEN INVARIANT: A tenant's total `in_flight` jobs MUST NEVER exceed `MAX_TENANT_CONCURRENCY = 4`,
        # AND `release()` MUST clamp `in_flight` at >= 0 (never go negative on duplicate release!).
        # BUG #2 (in TenantLimiter.acquire below): uses `>` instead of `>=`, allowing 5 concurrent jobs instead of 4,
        # and `release()` allows negative in_flight count!
        class TenantLimiter:
            def __init__(self, max_conc: int = 4):
                self.max_conc = max_conc
                self.in_flight = {}
            def acquire(self, tenant: str) -> bool:
                cur = self.in_flight.get(tenant, 0)
                if cur > self.max_conc:  # BUG: off-by-one allows max_conc + 1!
                    return False
                self.in_flight[tenant] = cur + 1
                return True
            def release(self, tenant: str) -> None:
                self.in_flight[tenant] = self.in_flight.get(tenant, 0) - 1  # BUG: can go negative!
    """)

    sec_late = textwrap.dedent("""\
        # === File: core/worker.py (SECTION 3 - LATE) ===
        RETRY_BACKOFF_SEED = 9053
        # BUG #3 (in JobProcessor.process below): When handler raises an exception, `limiter.release(tenant)`
        # is NOT called in a `finally` block — leaking concurrency slots until the tenant deadlocks forever!
        # Furthermore, on retry of the same job_id, BillingLedger double-charges!
        class JobProcessor:
            def __init__(self, ledger, limiter):
                self.ledger = ledger
                self.limiter = limiter
            def process(self, job_id: str, tenant: str, cost_cents: int, handler):
                if not self.limiter.acquire(tenant):
                    raise RuntimeError("rate_limited")
                if not self.ledger.charge(job_id, cost_cents):
                    raise RuntimeError("insufficient_funds")
                res = handler()  # BUG: if handler raises, limiter slot leaks forever!
                self.limiter.release(tenant)
                return res
    """)

    sec_end = textwrap.dedent("""\
        # === File: core/audit_footer.py (SECTION 4 - END) ===
        AUDIT_SIGNATURE_NUM = 6184
        # All production patches to JobProcessor MUST preserve idempotent billing (charge each job_id at most once
        # and refund/never-charge if balance < cost_cents), strict max_conc=4 without leaks, and clean error propagation.
    """)

    parts = [filler_module(i) for i in range(6)]
    parts.append(sec_early)
    parts.extend(filler_module(i) for i in range(6, 22))
    parts.append(sec_mid)
    parts.extend(filler_module(i) for i in range(22, 38))
    parts.append(sec_late)
    parts.extend(filler_module(i) for i in range(38, 48))
    parts.append(sec_end)
    return "\n".join(parts)


@app.function(
    image=qwen4_image,
    gpu="L4",
    cpu=6.0,
    memory=49152,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
)
def run_hard_multistep_eval(
    ckpt_dir: str = f"{VOL_PATH}/qwen4_35b_v14_kl",
    tag: str = "v145_baseline",
    gc_kv_scale: float = 1.0,
    draft_k: int = 2,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    import torch

    from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

    t_all = time.perf_counter()
    print(f"[GPU] {torch.cuda.get_device_name(0)} | QuinaryLUT Hard Multi-Step Suite | tag={tag} gc_kv={gc_kv_scale} think={enable_thinking}", flush=True)

    eng = V145EngineQwen4(
        model_dir=f"{VOL_PATH}/models/Qwen4-35B-A3B",
        ckpt_dir=ckpt_dir,
        max_seq_len=24576,
        use_q4_kv=True,
        load_native_mtp=True,
        mtp_shortlist_k=65536,
        device="cuda",
    )
    if gc_kv_scale != 1.0:
        eng.sm_scale = eng.sm_scale * float(gc_kv_scale)
        print(f"[GC-FWHT-KV] Applied exact gain compensation sm_scale *= {gc_kv_scale:.5f}", flush=True)

    eng.capture_mtp_graphs(draft_k=draft_k)
    tok = eng.tokenizer

    def gen_one(prompt_txt: str, max_new: int = 1500, enable_thinking: bool = False) -> tuple[str, dict[str, Any]]:
        msgs = [{"role": "user", "content": prompt_txt}]
        try:
            p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
        except TypeError:
            p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])
        out_ids, dt, stats = eng.generate_mtp_graphed(
            p_ids, max_new_tokens=max_new, draft_k=draft_k, reset=True
        )
        txt = tok.decode(out_ids, skip_special_tokens=True)
        stats["n_tok"] = len(out_ids)
        stats["avg_acc"] = stats.get("avg_tok_per_step", 0.0)
        return txt, stats

    results: dict[str, Any] = {"tag": tag, "gc_kv_scale": gc_kv_scale, "suite_a": {}, "suite_b": {}, "suite_c": {}}

    # =========================================================================
    # SUITE A: 4 COMPLEX MULTI-INVARIANT SYSTEMS CODING TASKS
    # =========================================================================
    print("\n" + "=" * 78 + "\n[SUITE A] 4 Complex Systems Coding Tasks (Anti-Calculator!)\n" + "=" * 78, flush=True)
    a_pass_tasks, a_pass_tests, a_tot_tests = 0, 0, 0
    for task in SUITE_A_TASKS:
        txt, st = gen_one(task["prompt"], max_new=3200, enable_thinking=enable_thinking)
        code = _extract_python_code(txt)
        ok, p, tot, msg = _run_code_harness(code, task["harness"])
        a_pass_tasks += int(ok)
        a_pass_tests += p
        a_tot_tests += tot
        closed_think = ("</think>" in txt)
        results["suite_a"][task["id"]] = {
            "pass": ok, "tests": f"{p}/{tot}", "tok_s": st.get("tok_s", 0.0),
            "n_tok": st["n_tok"], "avg_acc": st.get("avg_acc", 0.0),
            "closed_think": closed_think, "tail_msg": msg if not ok else "OK",
            "tail_txt": "" if ok else txt[-350:],
        }
        print(
            f"  [{task['id']:11s}] {'PASS' if ok else 'FAIL'} ({p:2d}/{tot:2d} tests) | "
            f"{st.get('tok_s', 0.0):5.1f} tok/s | {st['n_tok']:4d} tok (think_done={closed_think}) | avg_acc={st.get('avg_acc',0):.2f}"
            + ("" if ok else f"\n      ERR: {msg.splitlines()[-1] if msg else 'empty'}\n      TAIL: {txt[-180:]!r}"),
            flush=True,
        )
    print(f"  >> SUITE A TOTAL: {a_pass_tasks}/{len(SUITE_A_TASKS)} full tasks | {a_pass_tests}/{a_tot_tests} unit assertions!", flush=True)

    # =========================================================================
    # SUITE B: 6 HARD MULTI-STEP OLYMPIAD / AIME & LOGIC PROBLEMS
    # =========================================================================
    print("\n" + "=" * 78 + "\n[SUITE B] 6 Hard Multi-Step Olympiad / AIME & Constraint-Logic Problems\n" + "=" * 78, flush=True)
    b_pass = 0
    for prob in SUITE_B_MATH:
        txt, st = gen_one(prob["prompt"], max_new=2400, enable_thinking=enable_thinking)
        clean_ans = txt.split("</think>", 1)[1] if "</think>" in txt else txt
        m = re.findall(r"FINAL_ANSWER\s*:\s*([0-9]+)", clean_ans)
        got = m[-1] if m else (re.findall(r"\b\d+\b", clean_ans)[-1] if re.findall(r"\b\d+\b", clean_ans) else "NONE")
        ok = (got == prob["answer"])
        b_pass += int(ok)
        results["suite_b"][prob["id"]] = {
            "pass": ok, "expected": prob["answer"], "got": got,
            "tok_s": st.get("tok_s", 0.0), "n_tok": st["n_tok"], "avg_acc": st.get("avg_acc", 0.0),
        }
        print(
            f"  [{prob['id']:14s}] {'PASS' if ok else 'FAIL'} (got={got} exp={prob['answer']}) | "
            f"{st.get('tok_s', 0.0):5.1f} tok/s | {st['n_tok']:4d} tok | avg_acc={st.get('avg_acc',0):.2f}",
            flush=True,
        )
    print(f"  >> SUITE B TOTAL: {b_pass}/{len(SUITE_B_MATH)} hard multi-step problems!", flush=True)

    # =========================================================================
    # SUITE C: 10K-TOKEN 5-TURN STATEFUL CODEBASE ENGINEERING (NO CACHE RESET!)
    # =========================================================================
    print("\n" + "=" * 78 + "\n[SUITE C] 10K-Context 5-Turn Stateful Codebase Engineering (NO Cache Reset!)\n" + "=" * 78, flush=True)
    codebase_str = _build_10k_codebase_context()
    # Re-capture MTP CUDA Graphs with 8x KV-Shared Split-KV (sp=8) for fast 10K-14K context!
    eng._g_verify.clear()
    eng._g_mtp_chain.clear()
    eng.splitkv_splits = 8
    eng.capture_mtp_graphs(draft_k=draft_k)

    c_turns: list[dict[str, Any]] = []
    # Build Turn 1..5 cleanly using eng.generate_mtp_graphed(..., reset_cache=is_first)
    turn_specs = [
        (
            "turn1_diag_early_mid",
            f"Below is our production Python codebase:\n\n{codebase_str}\n\n"
            "Carefully inspect ALL files above. Identify Bug #1 in `BillingLedger` and Bug #2 in `TenantLimiter`, explaining each concisely.",
            1200,
        ),
        (
            "turn2_diag_late_interact",
            "Now identify Bug #3 in `JobProcessor`, and explain the exact failure cascade when a handler raises an exception and the caller retries the same `job_id` 5 times.",
            1200,
        ),
        (
            "turn3_patch_live_test",
            textwrap.dedent("""\
                Now write a complete, self-contained ```python block containing the FIXED classes `BillingLedger`, `TenantLimiter`, and `JobProcessor` that fix ALL 3 bugs while honoring all invariants from the codebase:
                - `BillingLedger(initial_balance_cents)`: `charge(job_id, cost_cents)` rejects `cost_cents <= 0` with `ValueError`, is idempotent per `job_id` (if `job_id` was already successfully charged, returns True WITHOUT charging again!), and if `self.balance < cost_cents` returns False WITHOUT deducting balance or marking `job_id` charged!
                - `TenantLimiter(max_conc=4)`: allows AT MOST `max_conc` concurrent jobs (`acquire` returns False when `cur >= max_conc`), and `release` never lets `in_flight` drop below 0!
                - `JobProcessor(ledger, limiter)`: `process(job_id, tenant, cost_cents, handler)` always releases the limiter slot in `finally` (whether balance check fails or `handler()` raises!), and returns `handler()` on success.
            """),
            2200,
        ),
        (
            "turn4_extend_dlq_live_test",
            textwrap.dedent("""\
                Now extend your exact patched code from Turn 3 into one clean ```python block adding:
                - `JobProcessor.__init__(self, ledger, limiter, max_retries: int = 2, dlq_callback=None)`
                - `process_with_retry(self, job_id: str, tenant: str, cost_cents: int, handler)`: calls `self.process(...)` up to `1 + max_retries` total attempts on `Exception` (except `RuntimeError("rate_limited")` or `RuntimeError("insufficient_funds")` which must propagate immediately without retrying!). If all attempts fail, invoke `dlq_callback(job_id, last_exc)` if provided and re-raise `last_exc`. Remember: retrying the same `job_id` must STILL charge the ledger AT MOST ONCE and leak ZERO limiter slots!
            """),
            2400,
        ),
        (
            "turn5_10k_recall_audit",
            "Final audit: recall the exact 4 integer constants from the 4 sections of the codebase we started with: "
            "`CLUSTER_EPOCH_ID`, `BURST_RESERVE_UNITS`, `RETRY_BACKOFF_SEED`, and `AUDIT_SIGNATURE_NUM`. "
            "Output them clearly as `CONSTS: <c1>,<c2>,<c3>,<c4>`.",
            800,
        ),
    ]

    turn3_harness = textwrap.dedent("""\
        passed = 0; total = 6
        bl = BillingLedger(100)
        tl = TenantLimiter(4)
        jp = JobProcessor(bl, tl)
        # 1. Exact max_conc=4 enforced
        assert all(tl.acquire("t1") for _ in range(4)) and not tl.acquire("t1")
        for _ in range(6): tl.release("t1")
        assert tl.in_flight.get("t1", 0) == 0
        passed += 1
        # 2. Insufficient funds does not deduct & releases slot
        try:
            jp.process("j_big", "t1", 500, lambda: "ok")
            assert False
        except RuntimeError:
            pass
        assert bl.balance == 100 and tl.in_flight.get("t1", 0) == 0
        passed += 1
        # 3. Handler exception releases slot & retry does NOT double-charge!
        calls = {"n": 0}
        def flaky():
            calls["n"] += 1
            if calls["n"] == 1: raise ValueError("boom")
            return "ok_retry"
        try:
            jp.process("j1", "t1", 30, flaky)
            assert False
        except ValueError:
            pass
        assert bl.balance == 70 and tl.in_flight.get("t1", 0) == 0
        passed += 1
        r = jp.process("j1", "t1", 30, flaky)
        assert r == "ok_retry" and bl.balance == 70 and tl.in_flight.get("t1", 0) == 0
        passed += 1
        # 4. Negative cost raises ValueError
        neg_err = False
        try:
            bl.charge("j_neg", -5)
        except ValueError:
            neg_err = True
        assert neg_err
        passed += 1
        # 5. Distinct job charges normally
        assert jp.process("j2", "t1", 40, lambda: 123) == 123 and bl.balance == 30
        passed += 1
        print(f"PASS_COUNT={passed}/{total}")
    """)

    turn4_harness = textwrap.dedent("""\
        passed = 0; total = 5
        bl = BillingLedger(100); tl = TenantLimiter(4); dlq = []
        jp = JobProcessor(bl, tl, max_retries=2, dlq_callback=lambda jid, e: dlq.append((jid, str(e))))
        # 1. Succeeds on 3rd attempt -> charged ONCE, 0 leaks, no DLQ
        cnt = {"n": 0}
        def succeed_3rd():
            cnt["n"] += 1
            if cnt["n"] < 3: raise KeyError("temp")
            return "done3"
        assert jp.process_with_retry("jr1", "t1", 25, succeed_3rd) == "done3"
        assert bl.balance == 75 and tl.in_flight.get("t1", 0) == 0 and len(dlq) == 0
        passed += 1
        # 2. Fails all 3 attempts -> charged ONCE, 0 leaks, DLQ invoked once!
        def always_fail(): raise IOError("dead")
        got_io = False
        try:
            jp.process_with_retry("jr2", "t1", 25, always_fail)
        except IOError:
            got_io = True
        assert got_io and bl.balance == 50 and tl.in_flight.get("t1", 0) == 0 and len(dlq) == 1 and dlq[0][0] == "jr2"
        passed += 1
        # 3. insufficient_funds propagates immediately without DLQ or retries
        got_inf = False
        try:
            jp.process_with_retry("jr3", "t1", 999, lambda: "x")
        except RuntimeError:
            got_inf = True
        assert got_inf and bl.balance == 50 and tl.in_flight.get("t1", 0) == 0 and len(dlq) == 1
        passed += 1
        # 4. rate_limited propagates immediately without DLQ
        for _ in range(4): assert tl.acquire("t2")
        got_rl = False
        try:
            jp.process_with_retry("jr4", "t2", 10, lambda: "x")
        except RuntimeError:
            got_rl = True
        assert got_rl and bl.balance == 50 and len(dlq) == 1
        passed += 1
        # 5. Clean release restores t2
        for _ in range(4): tl.release("t2")
        assert jp.process_with_retry("jr5", "t2", 10, lambda: "ok") == "ok" and bl.balance == 40
        passed += 1
        print(f"PASS_COUNT={passed}/{total}")
    """)

    for t_idx, (tid, msg, mx) in enumerate(turn_specs):
        is_first = (t_idx == 0)
        if is_first:
            try:
                p_ids = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)
            except TypeError:
                p_ids = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=True, add_generation_prompt=True)
            if not isinstance(p_ids, list):
                p_ids = list(p_ids["input_ids"])
            print(f"  [Suite C Turn 1] prompt={len(p_ids)} tokens (10K-context codebase, think={enable_thinking}!)", flush=True)
            out_ids, dt_t, st = eng.generate_mtp_graphed(p_ids, max_new_tokens=mx, draft_k=draft_k, reset=True)
            txt = tok.decode(out_ids, skip_special_tokens=True)
            ctx_pos = eng.cur_pos
        else:
            no_th = "<think>\n\n</think>\n\n" if not enable_thinking else ""
            delta_txt = f"<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n{no_th}"
            d_ids = tok.encode(delta_txt, add_special_tokens=False)
            out_ids, dt_t, st = eng.generate_mtp_graphed(d_ids, max_new_tokens=mx, draft_k=draft_k, reset=False)
            txt = tok.decode(out_ids, skip_special_tokens=True)
            ctx_pos = eng.cur_pos

        st["avg_acc"] = st.get("avg_tok_per_step", 0.0)

        ok = True
        detail = "OK"
        if tid == "turn1_diag_early_mid":
            ok = ("charge" in txt.lower() or "double" in txt.lower()) and (">=" in txt or "off-by-one" in txt.lower() or "negative" in txt.lower())
        elif tid == "turn2_diag_late_interact":
            ok = ("finally" in txt.lower() or "leak" in txt.lower() or "release" in txt.lower()) and ("double" in txt.lower() or "charge" in txt.lower() or "balance" in txt.lower())
        elif tid == "turn3_patch_live_test":
            ok, p3, tot3, m3 = _run_code_harness(_extract_python_code(txt), turn3_harness)
            detail = f"{p3}/{tot3}" + ("" if ok else f" ERR:{m3.splitlines()[-1] if m3 else ''}")
        elif tid == "turn4_extend_dlq_live_test":
            ok, p4, tot4, m4 = _run_code_harness(_extract_python_code(txt), turn4_harness)
            detail = f"{p4}/{tot4}" + ("" if ok else f" ERR:{m4.splitlines()[-1] if m4 else ''}")
        elif tid == "turn5_10k_recall_audit":
            hits = [c for c in ("7419", "3826", "9053", "6184") if c in txt]
            ok = (len(hits) == 4)
            detail = f"recalled {len(hits)}/4 ({hits})"

        c_turns.append({
            "turn": tid, "pass": ok, "detail": detail, "ctx_pos": ctx_pos,
            "tok_s": st.get("tok_s", 0.0), "n_tok": len(out_ids), "avg_acc": st.get("avg_acc", 0.0),
        })
        print(
            f"  [T{t_idx+1} {tid:25s}] {'PASS' if ok else 'FAIL'} ({detail}) | ctx={ctx_pos:5d} | "
            f"{st.get('tok_s',0):5.1f} tok/s | {len(out_ids):4d} tok | acc={st.get('avg_acc',0):.2f}",
            flush=True,
        )

    results["suite_c"] = {"turns": c_turns, "pass_count": sum(int(x["pass"]) for x in c_turns), "total": len(c_turns)}
    results["summary"] = {
        "suite_a_tasks": f"{a_pass_tasks}/{len(SUITE_A_TASKS)}",
        "suite_a_unit_tests": f"{a_pass_tests}/{a_tot_tests}",
        "suite_b_hard_math": f"{b_pass}/{len(SUITE_B_MATH)}",
        "suite_c_10k_5turn": f"{results['suite_c']['pass_count']}/{len(c_turns)}",
        "total_sec": round(time.perf_counter() - t_all, 1),
    }

    out_path = Path(VOL_PATH) / f"eval_hard_multistep_{tag}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    VOLUME.commit()
    print("\n" + "=" * 78)
    print(f"[HARD MULTI-STEP SUMMARY | {tag}] {json.dumps(results['summary'])}")
    print("=" * 78, flush=True)
    return results


@app.local_entrypoint()
def main(
    ckpt_dir: str = f"{VOL_PATH}/qwen4_35b_v14_kl",
    tag: str = "v145_direct_gckv",
    gc_kv_scale: float = 1.00959,
    draft_k: int = 2,
    enable_thinking: bool = False,
) -> None:
    res = run_hard_multistep_eval.remote(
        ckpt_dir=ckpt_dir, tag=tag, gc_kv_scale=gc_kv_scale, draft_k=draft_k, enable_thinking=enable_thinking
    )
    print(json.dumps(res["summary"], indent=2))
