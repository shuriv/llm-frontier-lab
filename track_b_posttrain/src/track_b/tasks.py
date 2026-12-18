"""Parametric algorithmic task suite with randomized stress fuzzing and complexity traps.

Designed specifically to resist memorization and reward hacking during RLVR / evals:
  - Public tests are shown in the prompt (2-3 clean examples).
  - Edge tests probe corner cases (empty, duplicates, negatives, cycles, exponential traps).
  - Fuzz tests are generated deterministically from (seed, difficulty_scale) and graded
    against verified reference oracles, plus an asymptotic stress case to catch O(N^2)
    or exponential-backtracking brute force.
"""

from __future__ import annotations

import bisect
import heapq
import random
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class AlgorithmicTask:
    task_id: str
    difficulty: str  # "easy", "medium", "hard"
    entry_point: str
    signature: str
    description: str
    public_cases: tuple[tuple[tuple[Any, ...], Any], ...]
    edge_cases: tuple[tuple[tuple[Any, ...], Any], ...]
    fuzz_generator: Callable[[random.Random, float], list[tuple[Any, ...]]]
    stress_generator: Callable[[random.Random, float], list[tuple[Any, ...]]]
    oracle: Callable[..., Any]
    max_time_ms: float
    max_alloc_kb: float
    target_tokens: int

    def format_prompt(self) -> str:
        examples = []
        for args, expected in self.public_cases:
            arg_str = ", ".join(repr(a) for a in args)
            examples.append(f"  {self.entry_point}({arg_str}) == {expected!r}")
        examples_block = "\n".join(examples)
        return (
            f"Solve the following Python algorithmic problem.\n"
            f"Write ONLY standard-library Python code defining `{self.signature}` inside a ```python``` block.\n"
            f"Your solution will be graded on randomized stress tests, edge cases, runtime speed, and memory usage.\n\n"
            f"Problem ({self.difficulty}):\n{self.description}\n\n"
            f"Examples:\n{examples_block}\n"
        )

    def build_test_suites(
        self,
        fuzz_seed: int = 1337,
        difficulty_scale: float = 1.0,
    ) -> dict[str, list[tuple[tuple[Any, ...], Any]]]:
        """Materialize public, edge, and freshly generated fuzz + stress cases with oracle outputs."""
        rng = random.Random(fuzz_seed)
        fuzz_inputs = self.fuzz_generator(rng, difficulty_scale)
        stress_inputs = self.stress_generator(rng, difficulty_scale)
        fuzz_cases = [(args, self.oracle(*args)) for args in fuzz_inputs]
        stress_cases = [(args, self.oracle(*args)) for args in stress_inputs]
        return {
            "public": list(self.public_cases),
            "edge": list(self.edge_cases),
            "fuzz": fuzz_cases,
            "stress": stress_cases,
        }


# ---------------------------------------------------------------------------
# Verified Reference Oracles
# ---------------------------------------------------------------------------

def _oracle_rle_compress(s: str) -> str:
    if not s:
        return ""
    out: list[str] = []
    cur = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append(f"{cur}{cnt}")
            cur = ch
            cnt = 1
    out.append(f"{cur}{cnt}")
    return "".join(out)


def _oracle_merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    if not intervals:
        return []
    ordered = sorted((a, b) for a, b in intervals)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _oracle_two_sum_pairs(nums: list[int], target: int) -> list[list[int]]:
    seen: set[int] = set()
    pairs: set[tuple[int, int]] = set()
    for x in nums:
        need = target - x
        if need in seen:
            a, b = (x, need) if x <= need else (need, x)
            pairs.add((a, b))
        seen.add(x)
    return [[a, b] for a, b in sorted(pairs)]


def _oracle_valid_bracket_depth(s: str) -> int:
    pairs = {")": "(", "]": "[", "}": "{"}
    opens = set(pairs.values())
    stack: list[str] = []
    max_d = 0
    for ch in s:
        if ch in opens:
            stack.append(ch)
            if len(stack) > max_d:
                max_d = len(stack)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return -1
            stack.pop()
    return max_d if not stack else -1


def _oracle_rotate_matrix_90(matrix: list[list[int]]) -> list[list[int]]:
    n = len(matrix)
    if n == 0:
        return []
    return [[matrix[n - 1 - r][c] for r in range(n)] for c in range(n)]


def _oracle_top_k_frequent_lex(words: list[str], k: int) -> list[str]:
    if k <= 0 or not words:
        return []
    counts = Counter(words)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:k]]


def _oracle_subarray_sum_equals_k(nums: list[int], k: int) -> int:
    prefix_counts: dict[int, int] = defaultdict(int)
    prefix_counts[0] = 1
    total = 0
    ans = 0
    for x in nums:
        total += x
        ans += prefix_counts[total - k]
        prefix_counts[total] += 1
    return ans


def _oracle_longest_k_distinct(nums: list[int], k: int) -> int:
    if k <= 0 or not nums:
        return 0
    counts: dict[int, int] = defaultdict(int)
    left = 0
    distinct = 0
    best = 0
    for right, val in enumerate(nums):
        if counts[val] == 0:
            distinct += 1
        counts[val] += 1
        while distinct > k:
            lv = nums[left]
            counts[lv] -= 1
            if counts[lv] == 0:
                distinct -= 1
            left += 1
        length = right - left + 1
        if length > best:
            best = length
    return best


def _oracle_daily_temperatures(temps: list[int]) -> list[int]:
    n = len(temps)
    res = [0] * n
    stack: list[int] = []
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            prev = stack.pop()
            res[prev] = i - prev
        stack.append(i)
    return res


def _oracle_min_meeting_rooms(intervals: list[list[int]]) -> int:
    if not intervals:
        return 0
    events: list[tuple[int, int]] = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort()  # (-1) comes before (+1) at equal timestamp -> half-open [s, e)
    cur = 0
    best = 0
    for _, delta in events:
        cur += delta
        if cur > best:
            best = cur
    return best


def _oracle_eval_arithmetic(expr: str) -> int:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            tokens.append(ch)
            i += 1

    pos = 0

    def parse_expr() -> int:
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> int:
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = parse_factor()
            if op == "*":
                val *= rhs
            else:
                # Truncate toward zero
                val = int(val / rhs)
        return val

    def parse_factor() -> int:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_expr()
            pos += 1  # consume ')'
            return val
        if tok == "-":
            pos += 1
            return -parse_factor()
        if tok == "+":
            pos += 1
            return parse_factor()
        pos += 1
        return int(tok)

    return parse_expr()


def _oracle_coin_change_min(coins: list[int], amount: int) -> int:
    if amount == 0:
        return 0
    uniq = sorted({c for c in coins if 0 < c <= amount})
    if not uniq:
        return -1
    inf = amount + 1
    dp = [inf] * (amount + 1)
    dp[0] = 0
    for c in uniq:
        for a in range(c, amount + 1):
            cand = dp[a - c] + 1
            if cand < dp[a]:
                dp[a] = cand
    return dp[amount] if dp[amount] <= amount else -1


def _oracle_lis_length(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        idx = bisect.bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)


def _oracle_dijkstra(n: int, edges: list[list[int]], src: int, dst: int) -> int:
    if src == dst:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [float("inf")] * n
    dist[src] = 0.0
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return -1


def _oracle_min_ship_capacity(weights: list[int], days: int) -> int:
    lo = max(weights)
    hi = sum(weights)
    while lo < hi:
        mid = (lo + hi) // 2
        needed = 1
        cur = 0
        for w in weights:
            if cur + w > mid:
                needed += 1
                cur = w
            else:
                cur += w
        if needed <= days:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _oracle_lru_cache_ops(capacity: int, ops: list[list[Any]]) -> list[int]:
    cache: OrderedDict[int, int] = OrderedDict()
    out: list[int] = []
    for op in ops:
        kind = op[0]
        if kind == "get":
            key = op[1]
            if key in cache:
                cache.move_to_end(key)
                out.append(cache[key])
            else:
                out.append(-1)
        elif kind == "put":
            key, val = op[1], op[2]
            if key in cache:
                cache.move_to_end(key)
                cache[key] = val
            else:
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[key] = val
    return out


def _oracle_glob_match(text: str, pattern: str) -> bool:
    ti = 0
    pi = 0
    star_idx = -1
    match_idx = 0
    nt, np_ = len(text), len(pattern)
    while ti < nt:
        if pi < np_ and (pattern[pi] == "?" or pattern[pi] == text[ti]):
            ti += 1
            pi += 1
        elif pi < np_ and pattern[pi] == "*":
            star_idx = pi
            match_idx = ti
            pi += 1
        elif star_idx != -1:
            pi = star_idx + 1
            match_idx += 1
            ti = match_idx
        else:
            return False
    while pi < np_ and pattern[pi] == "*":
        pi += 1
    return pi == np_


def _oracle_topo_sort_lex(n: int, edges: list[list[int]]) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    seen_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        if (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        adj[u].append(v)
        indeg[v] += 1
    pq = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(pq)
    order: list[int] = []
    while pq:
        u = heapq.heappop(pq)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(pq, v)
    return order if len(order) == n else []


# ---------------------------------------------------------------------------
# Parametric Fuzz & Stress Generators
# ---------------------------------------------------------------------------

def _fuzz_rle(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    alphabet = "abcde"
    for _ in range(12):
        n = rng.randint(1, int(40 * scale))
        s = "".join(rng.choice(alphabet) * rng.randint(1, 5) for _ in range(max(1, n // 3)))
        cases.append((s,))
    return cases


def _stress_rle(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(12000 * scale)
    s = "".join(rng.choice("ab") for _ in range(n))
    return [(s,), ("z" * n,)]


def _fuzz_intervals(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(0, int(25 * scale))
        arr = []
        for _ in range(n):
            a = rng.randint(-30, 30)
            b = a + rng.randint(0, 15)
            arr.append([a, b])
        cases.append((arr,))
    return cases


def _stress_intervals(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(4000 * scale)
    arr = []
    for _ in range(n):
        a = rng.randint(-5000, 5000)
        arr.append([a, a + rng.randint(0, 25)])
    return [(arr,)]


def _fuzz_two_sum(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(2, int(30 * scale))
        nums = [rng.randint(-15, 15) for _ in range(n)]
        target = rng.randint(-20, 20)
        cases.append((nums, target))
    return cases


def _stress_two_sum(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(5000 * scale)
    nums = [rng.randint(-2000, 2000) for _ in range(n)]
    return [(nums, rng.randint(-500, 500))]


def _fuzz_brackets(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    pairs = [("(", ")"), ("[", "]"), ("{", "}")]
    for _ in range(12):
        # Mix balanced and intentionally corrupted strings
        if rng.random() < 0.65:
            out: list[str] = []
            stack: list[str] = []
            steps = rng.randint(4, int(35 * scale))
            for _ in range(steps):
                if not stack or (rng.random() < 0.55 and len(stack) < 8):
                    o, c = rng.choice(pairs)
                    out.append(o)
                    stack.append(c)
                else:
                    out.append(stack.pop())
                if rng.random() < 0.25:
                    out.append(rng.choice("ab01+-"))
            while stack:
                out.append(stack.pop())
            cases.append(("".join(out),))
        else:
            s = "".join(rng.choice("()[]{}xy") for _ in range(rng.randint(2, 25)))
            cases.append((s,))
    return cases


def _stress_brackets(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    d = int(2500 * scale)
    return [("(" * d + ")" * d,)]


def _fuzz_rotate(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(10):
        n = rng.randint(1, max(2, int(10 * scale)))
        mat = [[rng.randint(-50, 50) for _ in range(n)] for _ in range(n)]
        cases.append((mat,))
    return cases


def _stress_rotate(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(80 * scale)
    mat = [[(r * n + c) % 97 for c in range(n)] for r in range(n)]
    return [(mat,)]


def _fuzz_top_k(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    vocab = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta", "iota", "kappa"]
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(40 * scale))
        words = [rng.choice(vocab) for _ in range(n)]
        k = rng.randint(0, len(vocab) + 2)
        cases.append((words, k))
    return cases


def _stress_top_k(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    vocab = [f"w{i:03d}" for i in range(250)]
    n = int(8000 * scale)
    words = [rng.choice(vocab) for _ in range(n)]
    return [(words, 40)]


def _fuzz_subarray_sum(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(35 * scale))
        nums = [rng.randint(-6, 6) for _ in range(n)]
        k = rng.randint(-10, 10)
        cases.append((nums, k))
    return cases


def _stress_subarray_sum(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(4000 * scale)
    nums = [rng.randint(-5, 5) for _ in range(n)]
    return [(nums, 3), ([0] * int(1500 * scale), 0)]


def _fuzz_k_distinct(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(40 * scale))
        nums = [rng.randint(0, 8) for _ in range(n)]
        k = rng.randint(0, 6)
        cases.append((nums, k))
    return cases


def _stress_k_distinct(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(5000 * scale)
    nums = [rng.randint(0, 30) for _ in range(n)]
    return [(nums, 7)]


def _fuzz_daily_temps(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(35 * scale))
        temps = [rng.randint(30, 100) for _ in range(n)]
        cases.append((temps,))
    return cases


def _stress_daily_temps(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(5000 * scale)
    # Worst-case descending followed by spike breaks naive O(N^2)
    return [(list(range(n, 0, -1)) + [n + 1],)]


def _fuzz_meeting_rooms(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(0, int(30 * scale))
        arr = []
        for _ in range(n):
            s = rng.randint(0, 40)
            arr.append([s, s + rng.randint(1, 15)])
        cases.append((arr,))
    return cases


def _stress_meeting_rooms(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(4000 * scale)
    arr = []
    for _ in range(n):
        s = rng.randint(0, 2000)
        arr.append([s, s + rng.randint(1, 300)])
    return [(arr,)]


def _gen_expr(rng: random.Random, depth: int) -> str:
    if depth <= 0 or rng.random() < 0.35:
        return str(rng.randint(1, 20))
    left = _gen_expr(rng, depth - 1)
    right = _gen_expr(rng, depth - 1)
    op = rng.choice(["+", "-", "*", "/"])
    if op == "/":
        # Ensure non-zero denominator
        val = _oracle_eval_arithmetic(right)
        if val == 0:
            right = str(rng.randint(1, 9))
    if rng.random() < 0.45:
        return f"({left} {op} {right})"
    return f"{left} {op} {right}"


def _fuzz_arithmetic(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    depth = max(2, int(3 * scale))
    for _ in range(12):
        cases.append((_gen_expr(rng, depth),))
    return cases


def _stress_arithmetic(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(300 * scale)
    parts = [str(rng.randint(1, 15)) for _ in range(n)]
    ops = [rng.choice(["+", "-", "*"]) for _ in range(n - 1)]
    expr = parts[0]
    for op, p in zip(ops, parts[1:]):
        expr += f" {op} {p}"
    return [(expr,)]


def _fuzz_coin_change(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        k = rng.randint(1, 6)
        coins = [rng.randint(1, 25) for _ in range(k)]
        amount = rng.randint(0, int(80 * scale))
        cases.append((coins, amount))
    return cases


def _stress_coin_change(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    coins = [3, 7, 11, 19, 29, 43, 61]
    amount = int(1500 * scale)
    return [(coins, amount)]


def _fuzz_lis(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(0, int(35 * scale))
        nums = [rng.randint(-30, 30) for _ in range(n)]
        cases.append((nums,))
    return cases


def _stress_lis(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(3500 * scale)
    nums = [rng.randint(-10000, 10000) for _ in range(n)]
    return [(nums,)]


def _fuzz_dijkstra(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(2, int(18 * scale))
        m = rng.randint(0, n * 3)
        edges = [
            [rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 20)]
            for _ in range(m)
        ]
        src = rng.randint(0, n - 1)
        dst = rng.randint(0, n - 1)
        cases.append((n, edges, src, dst))
    return cases


def _stress_dijkstra(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(1200 * scale)
    edges = [[i, i + 1, rng.randint(1, 10)] for i in range(n - 1)]
    for _ in range(n * 3):
        edges.append([rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(1, 100)])
    return [(n, edges, 0, n - 1)]


def _fuzz_ship(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(30 * scale))
        weights = [rng.randint(1, 50) for _ in range(n)]
        days = rng.randint(1, n + 2)
        cases.append((weights, days))
    return cases


def _stress_ship(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(4000 * scale)
    weights = [rng.randint(1, 500) for _ in range(n)]
    return [(weights, max(1, n // 20))]


def _fuzz_lru(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(10):
        cap = rng.randint(1, 6)
        n_ops = rng.randint(5, int(45 * scale))
        ops = []
        for _ in range(n_ops):
            if rng.random() < 0.55:
                ops.append(["put", rng.randint(0, cap * 2), rng.randint(1, 100)])
            else:
                ops.append(["get", rng.randint(0, cap * 2)])
        cases.append((cap, ops))
    return cases


def _stress_lru(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cap = int(500 * scale)
    n_ops = int(8000 * scale)
    ops = []
    for i in range(n_ops):
        if i % 2 == 0:
            ops.append(["put", rng.randint(0, cap * 2), i])
        else:
            ops.append(["get", rng.randint(0, cap * 2)])
    return [(cap, ops)]


def _fuzz_glob(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(0, int(18 * scale))
        text = "".join(rng.choice("abc") for _ in range(n))
        # Build either matching or mutated pattern
        if rng.random() < 0.5 and text:
            chars = list(text)
            pat = []
            i = 0
            while i < len(chars):
                r = rng.random()
                if r < 0.2:
                    pat.append("?")
                    i += 1
                elif r < 0.35:
                    pat.append("*")
                    i += rng.randint(0, min(4, len(chars) - i))
                else:
                    pat.append(chars[i])
                    i += 1
            pattern = "".join(pat)
        else:
            pattern = "".join(rng.choice("abc*?") for _ in range(rng.randint(0, 12)))
        cases.append((text, pattern))
    return cases


def _stress_glob(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    # Classic exponential backtracking trap!
    k = max(8, int(12 * scale))
    text = "a" * (k * 4) + "b"
    pattern = "*a" * k + "*c"
    return [(text, pattern), ("a" * (k * 4), "*a" * k + "*")]


def _fuzz_topo(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    cases = []
    for _ in range(12):
        n = rng.randint(1, int(16 * scale))
        if rng.random() < 0.7:
            # Random DAG (permuted node order)
            perm = list(range(n))
            rng.shuffle(perm)
            edges = []
            for _ in range(rng.randint(0, n * 2)):
                a = rng.randint(0, n - 1)
                b = rng.randint(0, n - 1)
                if a < b:
                    edges.append([perm[a], perm[b]])
        else:
            # Possibly cyclic graph
            edges = [
                [rng.randint(0, n - 1), rng.randint(0, n - 1)]
                for _ in range(rng.randint(1, n * 2))
            ]
        cases.append((n, edges))
    return cases


def _stress_topo(rng: random.Random, scale: float) -> list[tuple[Any, ...]]:
    n = int(1200 * scale)
    edges = [[i, i + 1] for i in range(n - 1)]
    for _ in range(n * 2):
        u = rng.randint(0, n - 2)
        v = rng.randint(u + 1, n - 1)
        edges.append([u, v])
    return [(n, edges)]


# ---------------------------------------------------------------------------
# Full Task Registry (18 Tasks: 6 Easy, 6 Medium, 6 Hard)
# ---------------------------------------------------------------------------

TASK_SUITE: tuple[AlgorithmicTask, ...] = (
    # --- EASY (6) ---
    AlgorithmicTask(
        task_id="easy_rle_compress",
        difficulty="easy",
        entry_point="rle_compress",
        signature="def rle_compress(s: str) -> str",
        description="Run-length encode string `s` by replacing each maximal contiguous run of character `c` of length `k` with `f'{c}{k}'`. Return `''` for an empty string.",
        public_cases=((("aaabbc",), "a3b2c1"), (("x",), "x1"), (("",), "")),
        edge_cases=((("aaaa",), "a4"), (("abab",), "a1b1a1b1"), (("a" * 12 + "b",), "a12b1")),
        fuzz_generator=_fuzz_rle,
        stress_generator=_stress_rle,
        oracle=_oracle_rle_compress,
        max_time_ms=80.0,
        max_alloc_kb=2048.0,
        target_tokens=160,
    ),
    AlgorithmicTask(
        task_id="easy_merge_intervals",
        difficulty="easy",
        entry_point="merge_intervals",
        signature="def merge_intervals(intervals: list[list[int]]) -> list[list[int]]",
        description="Merge all overlapping or touching closed intervals `[start, end]` and return them sorted ascending by start. Return `[]` if input is empty.",
        public_cases=(
            (([[1, 3], [2, 6], [8, 10]],), [[1, 6], [8, 10]]),
            (([[1, 4], [4, 5]],), [[1, 5]]),
        ),
        edge_cases=(
            (([],), []),
            (([[-5, -1], [-3, 2], [2, 2], [10, 12], [11, 11]],), [[-5, 2], [10, 12]]),
            (([[5, 10], [1, 3], [2, 6]],), [[1, 10]]),
        ),
        fuzz_generator=_fuzz_intervals,
        stress_generator=_stress_intervals,
        oracle=_oracle_merge_intervals,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=160,
    ),
    AlgorithmicTask(
        task_id="easy_two_sum_pairs",
        difficulty="easy",
        entry_point="two_sum_pairs",
        signature="def two_sum_pairs(nums: list[int], target: int) -> list[list[int]]",
        description="Return all unique pairs `[a, b]` (`a <= b`) of distinct elements from `nums` whose sum equals `target`, sorted lexicographically.",
        public_cases=(
            (([2, 7, 11, 15, -2, 11], 9), [[-2, 11], [2, 7]]),
            (([3, 3, 3], 6), [[3, 3]]),
        ),
        edge_cases=(
            (([], 0), []),
            (([5], 10), []),
            (([2, 2, 2, 2, 1, 3], 4), [[1, 3], [2, 2]]),
            (([-4, -1, 0, 1, 4], 0), [[-4, 4], [-1, 1]]),
        ),
        fuzz_generator=_fuzz_two_sum,
        stress_generator=_stress_two_sum,
        oracle=_oracle_two_sum_pairs,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=160,
    ),
    AlgorithmicTask(
        task_id="easy_valid_bracket_depth",
        difficulty="easy",
        entry_point="valid_bracket_depth",
        signature="def valid_bracket_depth(s: str) -> int",
        description="Given string `s` containing brackets `()[]{}` and possibly other characters, return the maximum bracket nesting depth if all brackets are properly balanced, or `-1` otherwise.",
        public_cases=((("(a+[b*{c}])",), 3), (("([)]",), -1), (("hello",), 0)),
        edge_cases=((("",), 0), (("(((",), -1), ((")",), -1), (("()[]{}",), 1), (("{[()]}[{}]",), 3)),
        fuzz_generator=_fuzz_brackets,
        stress_generator=_stress_brackets,
        oracle=_oracle_valid_bracket_depth,
        max_time_ms=80.0,
        max_alloc_kb=2048.0,
        target_tokens=160,
    ),
    AlgorithmicTask(
        task_id="easy_rotate_matrix_90",
        difficulty="easy",
        entry_point="rotate_matrix_90",
        signature="def rotate_matrix_90(matrix: list[list[int]]) -> list[list[int]]",
        description="Return a new matrix obtained by rotating the N x N integer matrix `matrix` 90 degrees clockwise. Return `[]` if `matrix` is empty.",
        public_cases=(
            (([[1, 2], [3, 4]],), [[3, 1], [4, 2]]),
            (([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), [[7, 4, 1], [8, 5, 2], [9, 6, 3]]),
        ),
        edge_cases=((([],), []), (([[42]],), [[42]])),
        fuzz_generator=_fuzz_rotate,
        stress_generator=_stress_rotate,
        oracle=_oracle_rotate_matrix_90,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=160,
    ),
    AlgorithmicTask(
        task_id="easy_top_k_frequent_lex",
        difficulty="easy",
        entry_point="top_k_frequent_lex",
        signature="def top_k_frequent_lex(words: list[str], k: int) -> list[str]",
        description="Return the `k` most frequent strings in `words`, ordered by descending frequency and breaking ties lexicographically ascending. Return `[]` if `k <= 0` or `words` is empty.",
        public_cases=(
            ((["i", "love", "code", "i", "love", "math"], 2), ["i", "love"]),
            ((["b", "a", "c", "a", "b"], 2), ["a", "b"]),
        ),
        edge_cases=((([], 3), []), ((["x", "y"], 0), []), ((["z", "a"], 10), ["a", "z"])),
        fuzz_generator=_fuzz_top_k,
        stress_generator=_stress_top_k,
        oracle=_oracle_top_k_frequent_lex,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=160,
    ),
    # --- MEDIUM (6) ---
    AlgorithmicTask(
        task_id="med_subarray_sum_k",
        difficulty="medium",
        entry_point="subarray_sum_equals_k",
        signature="def subarray_sum_equals_k(nums: list[int], k: int) -> int",
        description="Return the total number of contiguous non-empty subarrays of `nums` (which may contain negative numbers and zeros) whose elements sum to `k`. Must run in O(N) time.",
        public_cases=((([1, 1, 1], 2), 2), (([1, -1, 0], 0), 3)),
        edge_cases=((([], 0), 0), (([0, 0, 0], 0), 6), (([-1, -1, 1], 0), 1)),
        fuzz_generator=_fuzz_subarray_sum,
        stress_generator=_stress_subarray_sum,
        oracle=_oracle_subarray_sum_equals_k,
        max_time_ms=60.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    AlgorithmicTask(
        task_id="med_longest_k_distinct",
        difficulty="medium",
        entry_point="longest_k_distinct",
        signature="def longest_k_distinct(nums: list[int], k: int) -> int",
        description="Return the length of the longest contiguous subarray of `nums` containing at most `k` distinct integers. Return `0` if `k <= 0` or `nums` is empty. Must run in O(N) time.",
        public_cases=((([1, 2, 1, 2, 3], 2), 4), (([4, 4, 4], 1), 3)),
        edge_cases=((([], 2), 0), (([1, 2, 3], 0), 0), (([1, 2, 3], 5), 3)),
        fuzz_generator=_fuzz_k_distinct,
        stress_generator=_stress_k_distinct,
        oracle=_oracle_longest_k_distinct,
        max_time_ms=60.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    AlgorithmicTask(
        task_id="med_daily_temperatures",
        difficulty="medium",
        entry_point="daily_temperatures",
        signature="def daily_temperatures(temps: list[int]) -> list[int]",
        description="For each day `i`, return how many days you must wait after day `i` to get a strictly warmer temperature (`temps[j] > temps[i]`), or `0` if none exists. Must run in O(N) time.",
        public_cases=(
            (([73, 74, 75, 71, 69, 72, 76, 73],), [1, 1, 4, 2, 1, 1, 0, 0]),
            (([30, 40, 50, 60],), [1, 1, 1, 0]),
        ),
        edge_cases=((([],), []), (([50],), [0]), (([50, 50, 50],), [0, 0, 0]), (([5, 4, 3, 2, 6],), [4, 3, 2, 1, 0])),
        fuzz_generator=_fuzz_daily_temps,
        stress_generator=_stress_daily_temps,
        oracle=_oracle_daily_temperatures,
        max_time_ms=60.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    AlgorithmicTask(
        task_id="med_min_meeting_rooms",
        difficulty="medium",
        entry_point="min_meeting_rooms",
        signature="def min_meeting_rooms(intervals: list[list[int]]) -> int",
        description="Given half-open meeting intervals `[start, end)` (`start < end`), return the minimum number of concurrent rooms needed. Adjacent intervals `[1, 5)` and `[5, 8)` do NOT overlap.",
        public_cases=(
            (([[0, 30], [5, 10], [15, 20]],), 2),
            (([[1, 5], [5, 8]],), 1),
        ),
        edge_cases=((([],), 0), (([[1, 2]],), 1), (([[1, 5], [1, 5], [5, 10]],), 2)),
        fuzz_generator=_fuzz_meeting_rooms,
        stress_generator=_stress_meeting_rooms,
        oracle=_oracle_min_meeting_rooms,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    AlgorithmicTask(
        task_id="med_eval_arithmetic",
        difficulty="medium",
        entry_point="eval_arithmetic",
        signature="def eval_arithmetic(expr: str) -> int",
        description="Evaluate an integer arithmetic expression string supporting non-negative integers, `+`, `-`, `*`, `/` (integer division truncating toward zero, i.e., `int(a / b)`), parentheses `(...)`, unary `-`, and whitespace. Do NOT use `eval`.",
        public_cases=(
            (("3 + 2 * 2",), 7),
            (("(1 + (4 + 5 + 2) - 3) + (6 + 8)",), 23),
            (("14 - 3 / 2",), 13),
        ),
        edge_cases=((("-7 / 2",), -3), (("-(2 + 3) * 4",), -20), (("0",), 0), (("((42))",), 42)),
        fuzz_generator=_fuzz_arithmetic,
        stress_generator=_stress_arithmetic,
        oracle=_oracle_eval_arithmetic,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    AlgorithmicTask(
        task_id="med_coin_change_min",
        difficulty="medium",
        entry_point="coin_change_min",
        signature="def coin_change_min(coins: list[int], amount: int) -> int",
        description="Given positive integer coin denominations `coins` (unlimited supply of each) and non-negative integer `amount`, return the fewest coins needed to make `amount`, or `-1` if impossible.",
        public_cases=((([1, 2, 5], 11), 3), (([2], 3), -1), (([1], 0), 0)),
        edge_cases=((([5, 5, 2], 6), 3), (([10], 5), -1), (([4, 6], 11), -1), (([1, 3, 4], 6), 2)),
        fuzz_generator=_fuzz_coin_change,
        stress_generator=_stress_coin_change,
        oracle=_oracle_coin_change_min,
        max_time_ms=90.0,
        max_alloc_kb=4096.0,
        target_tokens=384,
    ),
    # --- HARD (6) ---
    AlgorithmicTask(
        task_id="hard_lis_length",
        difficulty="hard",
        entry_point="lis_length",
        signature="def lis_length(nums: list[int]) -> int",
        description="Return the length of the longest strictly increasing subsequence of `nums`. Must run in O(N log N) time (O(N^2) DP will exceed time budget on stress tests).",
        public_cases=((([10, 9, 2, 5, 3, 7, 101, 18],), 4), (([7, 7, 7],), 1)),
        edge_cases=((([],), 0), (([5],), 1), (([5, 4, 3, 2, 1],), 1), (([-3, -2, -1, 0],), 4)),
        fuzz_generator=_fuzz_lis,
        stress_generator=_stress_lis,
        oracle=_oracle_lis_length,
        max_time_ms=60.0,
        max_alloc_kb=4096.0,
        target_tokens=768,
    ),
    AlgorithmicTask(
        task_id="hard_dijkstra_shortest_path",
        difficulty="hard",
        entry_point="dijkstra_shortest_path",
        signature="def dijkstra_shortest_path(n: int, edges: list[list[int]], src: int, dst: int) -> int",
        description="Given `n` directed graph nodes `0..n-1`, non-negative weighted edges `[u, v, w]` (may have parallel edges or self-loops), return the minimum total weight from `src` to `dst`, or `-1` if unreachable.",
        public_cases=(
            ((4, [[0, 1, 4], [0, 2, 1], [2, 1, 2], [1, 3, 1]], 0, 3), 4),
            ((3, [[0, 1, 5]], 0, 2), -1),
        ),
        edge_cases=(
            ((3, [], 1, 1), 0),
            ((3, [[0, 1, 10], [0, 1, 2], [1, 1, 0], [1, 2, 3]], 0, 2), 5),
            ((3, [[0, 1, 0], [1, 2, 0]], 0, 2), 0),
        ),
        fuzz_generator=_fuzz_dijkstra,
        stress_generator=_stress_dijkstra,
        oracle=_oracle_dijkstra,
        max_time_ms=100.0,
        max_alloc_kb=8192.0,
        target_tokens=768,
    ),
    AlgorithmicTask(
        task_id="hard_min_ship_capacity",
        difficulty="hard",
        entry_point="min_ship_capacity",
        signature="def min_ship_capacity(weights: list[int], days: int) -> int",
        description="Packages with positive integer `weights` must be shipped in order within `days` days. Each day the ship loads contiguous packages without exceeding its capacity. Return the minimum ship capacity required.",
        public_cases=(
            (([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5), 15),
            (([3, 2, 2, 4, 1, 4], 3), 6),
        ),
        edge_cases=((([10], 1), 10), (([1, 2, 3], 1), 6), (([1, 2, 3], 10), 3), (([5, 5, 5, 5], 2), 10)),
        fuzz_generator=_fuzz_ship,
        stress_generator=_stress_ship,
        oracle=_oracle_min_ship_capacity,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=768,
    ),
    AlgorithmicTask(
        task_id="hard_lru_cache_ops",
        difficulty="hard",
        entry_point="lru_cache_ops",
        signature="def lru_cache_ops(capacity: int, ops: list[list]) -> list[int]",
        description="Simulate an LRU cache of positive integer `capacity` over `ops` where each item is `['put', key, value]` or `['get', key]`. Return the list of outputs for every `'get'` (`-1` on miss). Must run in O(1) amortized per op.",
        public_cases=(
            ((2, [["put", 1, 10], ["put", 2, 20], ["get", 1], ["put", 3, 30], ["get", 2], ["get", 3]]), [10, -1, 30]),
        ),
        edge_cases=(
            ((1, [["put", 1, 1], ["put", 1, 2], ["get", 1], ["put", 2, 3], ["get", 1], ["get", 2]]), [2, -1, 3]),
            ((2, [["get", 99]]), [-1]),
        ),
        fuzz_generator=_fuzz_lru,
        stress_generator=_stress_lru,
        oracle=_oracle_lru_cache_ops,
        max_time_ms=100.0,
        max_alloc_kb=8192.0,
        target_tokens=768,
    ),
    AlgorithmicTask(
        task_id="hard_glob_match",
        difficulty="hard",
        entry_point="glob_match",
        signature="def glob_match(text: str, pattern: str) -> bool",
        description="Return `True` iff the entire string `text` matches wildcard `pattern`, where `'?'` matches any single character and `'*'` matches any sequence of characters (including empty). Must avoid exponential backtracking.",
        public_cases=((("aa", "a"), False), (("aa", "*"), True), (("adceb", "*a*b"), True)),
        edge_cases=(
            (("", ""), True),
            (("", "***"), True),
            (("", "?"), False),
            (("a" * 35 + "b", "*a*a*a*a*a*a*c"), False),
        ),
        fuzz_generator=_fuzz_glob,
        stress_generator=_stress_glob,
        oracle=_oracle_glob_match,
        max_time_ms=80.0,
        max_alloc_kb=4096.0,
        target_tokens=768,
    ),
    AlgorithmicTask(
        task_id="hard_topo_sort_lex",
        difficulty="hard",
        entry_point="topo_sort_lex",
        signature="def topo_sort_lex(n: int, edges: list[list[int]]) -> list[int]",
        description="Given `n` tasks `0..n-1` and directed prerequisites `[u, v]` (`u` must precede `v`; duplicate edges may exist), return the lexicographically smallest valid topological ordering, or `[]` if a cycle exists.",
        public_cases=(
            ((4, [[2, 0], [2, 1], [1, 3]]), [2, 0, 1, 3]),
            ((2, [[0, 1], [1, 0]]), []),
        ),
        edge_cases=(
            ((3, []), [0, 1, 2]),
            ((3, [[1, 2], [1, 2]]), [0, 1, 2]),
            ((1, [[0, 0]]), []),
        ),
        fuzz_generator=_fuzz_topo,
        stress_generator=_stress_topo,
        oracle=_oracle_topo_sort_lex,
        max_time_ms=100.0,
        max_alloc_kb=8192.0,
        target_tokens=768,
    ),
)

TASKS_BY_ID: dict[str, AlgorithmicTask] = {t.task_id: t for t in TASK_SUITE}


def select_tasks(
    difficulties: tuple[str, ...] | list[str] | None = None,
    task_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[AlgorithmicTask]:
    tasks = list(TASK_SUITE)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
    if difficulties:
        allowed = set(difficulties)
        tasks = [t for t in tasks if t.difficulty in allowed]
    if limit is not None:
        tasks = tasks[:limit]
    return tasks
