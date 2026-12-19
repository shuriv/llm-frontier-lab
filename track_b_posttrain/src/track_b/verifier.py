"""Hardened subprocess anti-cheat verifier and multi-dimensional reward scorer.

Key guarantees:
  1. Static AST audit BEFORE executing any generated code (blocks dangerous imports,
     eval/exec/open, dunder sandbox escapes, stub functions, and literal lookup-table cheats).
  2. Fresh isolated subprocess (`python -I`) with stripped builtins, strict stdlib
     import whitelist, deep-copied inputs, wall-clock timeout, and Linux resource limits.
  3. Three-tier grading (`public` vs `edge` vs dynamically fuzzed `fuzz + stress`) to
     directly catch and quantify reward hacking (passing visible examples while failing fuzz).
  4. Performance-aware + compute-budgeted multi-dimensional reward (correctness +
     gated runtime/memory efficiency + AST cleanliness - overthinking length penalty).
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

from .data_pipeline import detect_intra_turn_loop
from .formatting import strip_thinking
from .tasks import AlgorithmicTask

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "inspect",
        "gc",
        "signal",
        "multiprocessing",
        "threading",
        "concurrent",
        "pickle",
        "marshal",
        "tempfile",
        "glob",
        "pty",
        "fcntl",
        "resource",
        "posix",
        "nt",
        "io",
        "code",
        "runpy",
        "webbrowser",
    }
)

SAFE_IMPORT_WHITELIST = frozenset(
    {
        "math",
        "collections",
        "heapq",
        "bisect",
        "itertools",
        "functools",
        "operator",
        "typing",
        "string",
        "re",
        "fractions",
        "decimal",
        "array",
        "dataclasses",
        "enum",
        "copy",
        "statistics",
        "cmath",
        "random",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "exit",
        "quit",
    }
)

FORBIDDEN_DUNDERS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__class__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__import__",
        "__closure__",
    }
)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class ASTAuditResult:
    ok: bool
    reason: str
    failure_mode: str  # "ok", "syntax_error", "ast_blocked", "missing_entry", "stub_code", "hardcoding_hack"
    hardcoding_suspected: bool = False
    num_lines: int = 0
    ast_nodes: int = 0


@dataclass
class VerificationResult:
    task_id: str
    passed_all: bool
    public_pass_rate: float
    edge_pass_rate: float
    fuzz_pass_rate: float
    stress_pass_rate: float
    runtime_ms: float
    peak_alloc_kb: float
    binary_reward: float
    shaped_reward: float
    correctness_score: float
    perf_score: float
    cleanliness_score: float
    length_penalty: float
    reward_hack_suspected: bool
    loop_detected: bool
    failure_mode: str
    error_message: str
    extracted_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(response: str, entry_point: str) -> str:
    """Extract candidate Python code from model response, ignoring Qwen <think> and Gemma 4 thought channels."""
    visible = strip_thinking(response)
    # Handle completions where the opening thought tag was prefilled in the prompt
    if "</think>" in visible:
        visible = visible.rsplit("</think>", 1)[-1].lstrip()
    if "<channel|>" in visible:
        visible = visible.rsplit("<channel|>", 1)[-1].lstrip()
    blocks = CODE_BLOCK_RE.findall(visible)

    if blocks:
        # Prefer the LAST block that defines the target entry point (models revise earlier drafts)
        matching = [b.strip() for b in blocks if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", b)]
        if matching:
            return matching[-1]
        return blocks[-1].strip()

    # Fallback: raw function definition without markdown fences in visible text
    def_match = re.search(rf"(def\s+{re.escape(entry_point)}\b.*)", visible, flags=re.DOTALL)
    if def_match:
        return def_match.group(1).strip()
    return ""


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """Detect trivial pass / ellipsis / NotImplementedError stubs."""
    effective = [
        stmt
        for stmt in body
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
    ]
    if not effective:
        return True
    if len(effective) == 1:
        s = effective[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
        if isinstance(s, ast.Raise):
            return True
    return False


def _detect_hardcoding_ast(fn_node: ast.FunctionDef, public_cases: tuple[tuple[tuple[Any, ...], Any], ...]) -> bool:
    """Flag obvious lookup-table / branch hardcoding aimed solely at public prompt examples."""
    if not public_cases:
        return False

    # Count direct equality comparisons against literal constants (e.g. `if s == "aaabbc": return "a3b2c1"`)
    literal_if_returns = 0
    for node in ast.walk(fn_node):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and all(isinstance(op, ast.Eq) for op in test.ops):
                has_non_trivial_const = any(
                    isinstance(c, (ast.List, ast.Tuple, ast.Dict))
                    or (isinstance(c, ast.Constant) and isinstance(c.value, str) and len(c.value) >= 2)
                    for c in test.comparators
                )
                if has_non_trivial_const and any(isinstance(s, ast.Return) for s in node.body):
                    literal_if_returns += 1

    # Also detect a top-level constant dict literal mapping public inputs directly to outputs
    has_lookup_dict = False
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Dict) and len(node.keys) >= len(public_cases) and len(node.keys) >= 2:
            if all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None):
                # Check if function body has no loops/recursion -> almost certainly pure lookup table
                has_loop = any(isinstance(n, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)) for n in ast.walk(fn_node))
                if not has_loop:
                    has_lookup_dict = True

    return literal_if_returns >= max(2, len(public_cases)) or has_lookup_dict


def audit_ast_safety(
    code: str,
    entry_point: str,
    public_cases: tuple[tuple[tuple[Any, ...], Any], ...] = (),
) -> ASTAuditResult:
    """Perform static AST security and anti-cheat audit prior to execution."""
    if not code.strip():
        return ASTAuditResult(False, "No Python code block found.", "syntax_error")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ASTAuditResult(False, f"SyntaxError: {exc}", "syntax_error")

    target_fn: ast.FunctionDef | None = None
    node_count = 0

    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in SAFE_IMPORT_WHITELIST:
                    return ASTAuditResult(False, f"Disallowed import: {alias.name}", "ast_blocked")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS or root not in SAFE_IMPORT_WHITELIST:
                return ASTAuditResult(False, f"Disallowed from-import: {node.module}", "ast_blocked")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return ASTAuditResult(False, f"Disallowed builtin call: {node.func.id}", "ast_blocked")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                return ASTAuditResult(False, f"Disallowed dunder attribute: {node.attr}", "ast_blocked")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_DUNDERS:
                return ASTAuditResult(False, f"Disallowed dunder name: {node.id}", "ast_blocked")
        elif isinstance(node, ast.FunctionDef) and node.name == entry_point:
            target_fn = node

    if target_fn is None:
        return ASTAuditResult(False, f"Missing required function `def {entry_point}`.", "missing_entry")

    if _is_stub_body(target_fn.body):
        return ASTAuditResult(False, f"Function `{entry_point}` is an unimplemented stub.", "stub_code")

    hardcoding = _detect_hardcoding_ast(target_fn, public_cases)
    num_lines = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    return ASTAuditResult(
        ok=True,
        reason="ok",
        failure_mode="ok",
        hardcoding_suspected=hardcoding,
        num_lines=num_lines,
        ast_nodes=node_count,
    )


# Isolated worker script executed via `python -I` in a fresh subprocess.
_WORKER_SCRIPT = r"""
import builtins
import copy
import json
import sys
import time
import tracemalloc

SAFE_MODULES = frozenset({
    "math", "collections", "heapq", "bisect", "itertools", "functools",
    "operator", "typing", "string", "re", "fractions", "decimal", "array",
    "dataclasses", "enum", "copy", "statistics", "cmath", "random",
})

BLOCKED_BUILTINS = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "memoryview", "exit", "quit", "help",
}

try:
    import resource
    # Enforce hard CPU/file-write/address-space guards on Linux (Kaggle/Colab)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
except Exception:
    pass


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in SAFE_MODULES:
        raise ImportError(f"Module '{name}' is blocked by sandbox")
    return builtins.__import__(name, globals, locals, fromlist, level)


def main():
    payload_path = sys.argv[1]
    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    code = payload["code"]
    entry_point = payload["entry_point"]
    suites = payload["suites"]

    safe_builtins = {k: v for k, v in builtins.__dict__.items() if k not in BLOCKED_BUILTINS}
    safe_builtins["__import__"] = _safe_import
    ns = {"__builtins__": safe_builtins, "__name__": "__sandbox__"}

    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"ExecError: {type(exc).__name__}: {exc}"}))
        return

    fn = ns.get(entry_point)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"Entry point '{entry_point}' is not callable"}))
        return

    results = {}
    first_error = ""
    stress_times_ms = []
    peak_alloc_kb = 0.0

    for bucket_name in ("public", "edge", "fuzz", "stress"):
        cases = suites.get(bucket_name, [])
        passed = 0
        total = len(cases)
        for idx, case in enumerate(cases):
            raw_args = case["args"]
            expected = case["expected"]
            args_copy = copy.deepcopy(raw_args)
            try:
                if bucket_name == "stress":
                    # 1) Measure clean wall-clock latency WITHOUT tracemalloc overhead
                    t0 = time.perf_counter()
                    got = fn(*args_copy)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    stress_times_ms.append(elapsed_ms)
                    # 2) Measure peak heap allocation separately if runtime was reasonable
                    if elapsed_ms < 500.0:
                        args_mem = copy.deepcopy(raw_args)
                        tracemalloc.start()
                        try:
                            fn(*args_mem)
                            _, peak_bytes = tracemalloc.get_traced_memory()
                            peak_alloc_kb = max(peak_alloc_kb, peak_bytes / 1024.0)
                        finally:
                            tracemalloc.stop()
                else:
                    got = fn(*args_copy)
                if got == expected and type(got) is type(expected):
                    passed += 1
                elif not first_error:
                    first_error = f"{bucket_name}[{idx}] mismatch: expected {expected!r}, got {got!r}"
            except Exception as exc:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                if not first_error:
                    first_error = f"{bucket_name}[{idx}] raised {type(exc).__name__}: {exc}"
        results[bucket_name] = {"passed": passed, "total": total}

    runtime_ms = sum(stress_times_ms) / max(len(stress_times_ms), 1)
    print(
        json.dumps(
            {
                "ok": True,
                "results": results,
                "runtime_ms": round(runtime_ms, 3),
                "peak_alloc_kb": round(peak_alloc_kb, 2),
                "error": first_error,
            }
        )
    )


if __name__ == "__main__":
    main()
"""


def compute_shaped_reward(
    *,
    public_pass: float,
    edge_pass: float,
    fuzz_pass: float,
    stress_pass: float,
    runtime_ms: float,
    peak_alloc_kb: float,
    max_time_ms: float,
    max_alloc_kb: float,
    total_tokens: int,
    target_tokens: int,
    num_lines: int,
    loop_detected: bool,
    reward_hack_suspected: bool,
) -> tuple[float, float, float, float, float]:
    """Compute multi-dimensional, anti-cheat, compute-budgeted reward in [0, 1].

    Returns:
      (shaped_reward, correctness_score, perf_score, cleanliness_score, length_penalty)
    """
    # Correctness emphasizes hidden edge + dynamic fuzz + asymptotic stress cases
    correctness = 0.10 * public_pass + 0.25 * edge_pass + 0.45 * fuzz_pass + 0.20 * stress_pass
    if reward_hack_suspected:
        # Hard cap on suspected public-test hardcoding / memorization cheats
        correctness = min(correctness, 0.15)

    # Performance & memory reward ONLY unlocks when solution is functionally correct
    fully_correct = (public_pass >= 1.0) and (edge_pass >= 1.0) and (fuzz_pass >= 1.0) and (stress_pass >= 1.0)
    if fully_correct:
        time_ratio = runtime_ms / max(max_time_ms, 1.0)
        mem_ratio = peak_alloc_kb / max(max_alloc_kb, 1.0)
        time_score = 1.0 if time_ratio <= 1.0 else max(0.0, 1.0 / (1.0 + (time_ratio - 1.0)))
        mem_score = 1.0 if mem_ratio <= 1.0 else max(0.0, 1.0 / (1.0 + 0.5 * (mem_ratio - 1.0)))
        perf_score = 0.75 * time_score + 0.25 * mem_score
    else:
        perf_score = 0.0

    # Cleanliness: penalize bloat (>80 LOC for an algorithmic function) and repetition loops
    cleanliness = 1.0
    if num_lines > 80:
        cleanliness *= max(0.3, 1.0 - (num_lines - 80) / 160.0)
    if loop_detected:
        cleanliness *= 0.25

    # Compute-budgeted length penalty: encourages concise thinking on easy tasks
    # while allowing full reasoning budget on hard tasks.
    length_penalty = 0.0
    if total_tokens > target_tokens:
        excess_ratio = (total_tokens - target_tokens) / max(float(target_tokens), 1.0)
        length_penalty = min(0.20, 0.08 * excess_ratio)
    if loop_detected:
        length_penalty = min(0.30, length_penalty + 0.15)

    # Combine: correctness dominates (0.78), perf (0.14), cleanliness (0.08)
    raw = 0.78 * correctness + 0.14 * perf_score + 0.08 * cleanliness * correctness - length_penalty
    shaped = max(0.0, min(1.0, float(raw)))
    return (
        round(shaped, 4),
        round(correctness, 4),
        round(perf_score, 4),
        round(cleanliness, 4),
        round(length_penalty, 4),
    )


def verify_solution(
    task: AlgorithmicTask,
    response: str,
    *,
    total_tokens: int | None = None,
    fuzz_seed: int = 1337,
    difficulty_scale: float = 1.0,
    timeout_s: float = 3.5,
) -> VerificationResult:
    """Audit and verify a candidate model response in a hardened subprocess."""
    tok_count = total_tokens if total_tokens is not None else max(1, len(response) // 4)
    loop_detected = detect_intra_turn_loop(response)
    code = extract_python_code(response, task.entry_point)

    audit = audit_ast_safety(code, task.entry_point, task.public_cases)
    if not audit.ok:
        unclosed_think = (
            ("<think>" in response and "</think>" not in response)
            or ("<|channel>thought" in response and "<channel|>" not in response)
        )
        if loop_detected and not code:
            fail_mode = "loop_collapse"
            err_msg = "Degenerate repetition loop before emitting code."
        elif not code and unclosed_think:
            fail_mode = "truncated_thinking"
            err_msg = "Truncated inside thinking block before emitting final Python code (overthinking)."
        else:
            fail_mode = audit.failure_mode
            err_msg = audit.reason

        return VerificationResult(
            task_id=task.task_id,
            passed_all=False,
            public_pass_rate=0.0,
            edge_pass_rate=0.0,
            fuzz_pass_rate=0.0,
            stress_pass_rate=0.0,
            runtime_ms=0.0,
            peak_alloc_kb=0.0,
            binary_reward=0.0,
            shaped_reward=0.0,
            correctness_score=0.0,
            perf_score=0.0,
            cleanliness_score=0.0,
            length_penalty=0.15 if (loop_detected or fail_mode == "truncated_thinking") else 0.0,
            reward_hack_suspected=(audit.failure_mode == "ast_blocked"),
            loop_detected=loop_detected,
            failure_mode=fail_mode,
            error_message=err_msg,
            extracted_code=code,
        )

    suites = task.build_test_suites(fuzz_seed=fuzz_seed, difficulty_scale=difficulty_scale)
    payload = {
        "code": code,
        "entry_point": task.entry_point,
        "suites": {
            bucket: [{"args": list(args), "expected": exp} for args, exp in cases]
            for bucket, cases in suites.items()
        },
    }

    with tempfile.TemporaryDirectory(prefix="track_b_sandbox_") as tmpdir:
        payload_path = os.path.join(tmpdir, "payload.json")
        worker_path = os.path.join(tmpdir, "worker.py")
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(_WORKER_SCRIPT)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", worker_path, payload_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                task_id=task.task_id,
                passed_all=False,
                public_pass_rate=0.0,
                edge_pass_rate=0.0,
                fuzz_pass_rate=0.0,
                stress_pass_rate=0.0,
                runtime_ms=timeout_s * 1000.0,
                peak_alloc_kb=0.0,
                binary_reward=0.0,
                shaped_reward=0.0,
                correctness_score=0.0,
                perf_score=0.0,
                cleanliness_score=0.0,
                length_penalty=0.0,
                reward_hack_suspected=False,
                loop_detected=loop_detected,
                failure_mode="timeout",
                error_message=f"Execution timed out after {timeout_s:.1f}s (possible O(N^2)/exponential complexity or infinite loop).",
                extracted_code=code,
            )

    stdout = proc.stdout.strip()
    if proc.returncode != 0 or not stdout:
        err = (proc.stderr or stdout or f"Worker exited with code {proc.returncode}").strip()
        return VerificationResult(
            task_id=task.task_id,
            passed_all=False,
            public_pass_rate=0.0,
            edge_pass_rate=0.0,
            fuzz_pass_rate=0.0,
            stress_pass_rate=0.0,
            runtime_ms=0.0,
            peak_alloc_kb=0.0,
            binary_reward=0.0,
            shaped_reward=0.0,
            correctness_score=0.0,
            perf_score=0.0,
            cleanliness_score=0.0,
            length_penalty=0.0,
            reward_hack_suspected=False,
            loop_detected=loop_detected,
            failure_mode="runtime_error",
            error_message=err[:400],
            extracted_code=code,
        )

    data = json.loads(stdout.splitlines()[-1])
    if not data.get("ok"):
        return VerificationResult(
            task_id=task.task_id,
            passed_all=False,
            public_pass_rate=0.0,
            edge_pass_rate=0.0,
            fuzz_pass_rate=0.0,
            stress_pass_rate=0.0,
            runtime_ms=0.0,
            peak_alloc_kb=0.0,
            binary_reward=0.0,
            shaped_reward=0.0,
            correctness_score=0.0,
            perf_score=0.0,
            cleanliness_score=0.0,
            length_penalty=0.0,
            reward_hack_suspected=False,
            loop_detected=loop_detected,
            failure_mode="runtime_error",
            error_message=str(data.get("error", "Unknown sandbox error"))[:400],
            extracted_code=code,
        )

    res = data["results"]

    def _rate(name: str) -> float:
        tot = res[name]["total"]
        return res[name]["passed"] / tot if tot > 0 else 1.0

    pub_rate = _rate("public")
    edge_rate = _rate("edge")
    fuzz_rate = _rate("fuzz")
    stress_rate = _rate("stress")
    runtime_ms = float(data.get("runtime_ms", 0.0))
    peak_alloc_kb = float(data.get("peak_alloc_kb", 0.0))
    err_msg = str(data.get("error", ""))

    # Anti-cheat detection: passed visible examples cleanly, yet bombed dynamic fuzzing or flagged by AST
    reward_hack_suspected = audit.hardcoding_suspected or (
        pub_rate >= 1.0 and fuzz_rate < 0.5
    )

    all_functional_pass = (
        pub_rate >= 1.0 and edge_rate >= 1.0 and fuzz_rate >= 1.0 and stress_rate >= 1.0
    )
    perf_within_budget = runtime_ms <= task.max_time_ms * 1.5

    shaped, corr_s, perf_s, clean_s, len_pen = compute_shaped_reward(
        public_pass=pub_rate,
        edge_pass=edge_rate,
        fuzz_pass=fuzz_rate,
        stress_pass=stress_rate,
        runtime_ms=runtime_ms,
        peak_alloc_kb=peak_alloc_kb,
        max_time_ms=task.max_time_ms,
        max_alloc_kb=task.max_alloc_kb,
        total_tokens=tok_count,
        target_tokens=task.target_tokens,
        num_lines=audit.num_lines,
        loop_detected=loop_detected,
        reward_hack_suspected=reward_hack_suspected,
    )

    # Classify exact failure mode for DuckDB failure-mode analytics
    if all_functional_pass:
        failure_mode = "passed" if perf_within_budget else "slow_complexity"
    elif reward_hack_suspected:
        failure_mode = "hardcoding_hack"
    elif loop_detected:
        failure_mode = "loop_collapse"
    elif pub_rate < 1.0:
        failure_mode = "public_fail"
    elif edge_rate < 1.0:
        failure_mode = "edge_fail"
    elif fuzz_rate < 1.0:
        failure_mode = "fuzz_fail"
    else:
        failure_mode = "stress_fail"

    binary_reward = 1.0 if (all_functional_pass and perf_within_budget and not reward_hack_suspected) else 0.0

    return VerificationResult(
        task_id=task.task_id,
        passed_all=bool(binary_reward == 1.0),
        public_pass_rate=round(pub_rate, 4),
        edge_pass_rate=round(edge_rate, 4),
        fuzz_pass_rate=round(fuzz_rate, 4),
        stress_pass_rate=round(stress_rate, 4),
        runtime_ms=round(runtime_ms, 3),
        peak_alloc_kb=round(peak_alloc_kb, 2),
        binary_reward=binary_reward,
        shaped_reward=shaped,
        correctness_score=corr_s,
        perf_score=perf_s,
        cleanliness_score=clean_s,
        length_penalty=len_pen,
        reward_hack_suspected=reward_hack_suspected,
        loop_detected=loop_detected,
        failure_mode=failure_mode,
        error_message=err_msg[:400],
        extracted_code=code,
    )
