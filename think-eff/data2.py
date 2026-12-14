#!/usr/bin/env python3
"""ERN-661 round 2: harder local prompt sets (multi-step math, logic, code tracing). No downloads; every answer is
computed by code here. Each family takes a level (1-3) so stock difficulty can be tuned.

Families: math (8 + 2 holdout), code/logic (8 + 2 holdout). HOLDOUT families are eval only (unseen-family split;
they are harder variants of the round 1 holdout families: paths, dice, collatz, order).

Usage:
  python3 -I data2.py pool  [--out ~/models/think-eff/r2]   -> pool.jsonl (calibration: n per family x level)
  python3 -I data2.py build --levels JSON [--out ...]          -> eval.jsonl, train.jsonl (levels per family)
Row: {"id", "set", "kind": "math"|"code", "family", "level", "holdout", "prompt", "answer"}
"""
import argparse, itertools, json, math, random
from fractions import Fraction
from pathlib import Path

SUFFIX = "\n\nPut only the final answer inside \\boxed{}."


def frac(f):
    f = Fraction(f)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


# ---------------------------------------------------------------- math
def m_count(r, L):  # count integers with several conditions
    N = [2000, 6000, 20000][L - 1]
    N = r.randint(N // 2, N)
    a, b = r.sample([3, 4, 6, 7, 9, 11, 13], 2)
    c = r.choice([5, 8, 10, 12])
    conds = [f"divisible by {a} or by {b}", f"not divisible by {c}"]
    fs = [lambda k: k % a == 0 or k % b == 0, lambda k: k % c != 0]
    if L >= 2:
        d = r.choice([1, 2, 3, 4, 6])
        conds.append(f"its last digit is not {d}")
        fs.append(lambda k, d=d: k % 10 != d)
    if L >= 3:
        conds.append("the sum of its digits is even")
        fs.append(lambda k: sum(map(int, str(k))) % 2 == 0)
    n = sum(1 for k in range(1, N + 1) if all(f(k) for f in fs))
    return f"How many integers k with 1 <= k <= {N} satisfy all of: " + "; ".join(conds) + "?", str(n)


def m_crt(r, L):
    ms = r.sample([[5, 7, 9, 11, 13], [7, 8, 9, 11, 13, 17], [11, 13, 16, 17, 19, 23, 25], [13, 16, 17, 19, 23, 25, 27, 29]][L - 1], min(L + 1, 5))
    while math.lcm(*ms) != math.prod(ms):
        ms = r.sample([5, 7, 8, 9, 11, 13, 16, 17, 19, 23, 25], L + 1)
    x = r.randint(1, math.prod(ms) - 1)
    parts = ", ".join(f"x = {x % m} (mod {m})" for m in ms)
    return f"Find the smallest positive integer x such that {parts}.", str(x)


def m_coins(r, L):
    coins = sorted(r.sample([1, 2, 3, 5, 7, 10, 20, 25, 50], [3, 4, 5][L - 1]))
    if 1 not in coins:
        coins[0] = 1
    N = r.randint(*[(30, 60), (60, 120), (100, 200)][L - 1])
    w = [1] + [0] * N
    for c in coins:
        for v in range(c, N + 1):
            w[v] += w[v - c]
    return (f"In how many ways can you pay exactly {N} cents using coins of values {', '.join(map(str, coins))} cents? "
            f"You may use any number of each coin, and the order of coins does not matter.", str(w[N]))


def m_seq(r, L):
    p, q, m = r.randint(2, 5), r.randint(1, 4), r.choice([97, 101, 1009])
    a0, a1, n = r.randint(1, 9), r.randint(1, 9), r.randint(*[(10, 14), (16, 22), (25, 32)][L - 1])
    a = [a0, a1]
    for _ in range(n - 1):
        a.append((p * a[-1] + q * a[-2]) % m)
    return (f"A sequence has a_0 = {a0}, a_1 = {a1}, and a_n = ({p} a_(n-1) + {q} a_(n-2)) mod {m} for n >= 2. "
            f"What is a_{n}?", str(a[n]))


def m_digits(r, L):
    nd = [4, 5, 6][L - 1]
    S = r.randint(nd * 2, nd * 6)
    k = r.choice([3, 7, 11])
    n = sum(1 for v in range(10 ** (nd - 1), 10 ** nd) if sum(map(int, str(v))) == S and v % k == 0
            and (L < 3 or len(set(str(v))) == nd))
    extra = " and all of whose digits are different" if L == 3 else ""
    return (f"How many {nd}-digit positive integers have digit sum {S}, are divisible by {k}{extra}?", str(n))


def m_lattice(r, L):
    R = r.randint(*[(6, 12), (12, 25), (25, 45)][L - 1])
    a, b = r.randint(1, 3), r.randint(1, 4)
    n = sum(1 for x in range(-R, R + 1) for y in range(-R, R + 1) if a * x * x + b * y * y <= R * R)
    return f"How many pairs of integers (x, y) satisfy {a}x^2 + {b}y^2 <= {R * R}?", str(n)


def m_words(r, L):
    w = r.choice([["BANANA", "LETTER", "COFFEE", "PEPPER"], ["BALLOON", "COMMITTEE", "MISSISSIPPI"],
                  ["ASSESSES", "SUCCESSES", "MISSISSIPPI", "BOOKKEEPER"]][L - 1])
    ch = max(set(w), key=lambda c: (w.count(c), c))
    if L == 1:
        n = len(set(itertools.permutations(w)))
        return f"How many distinct arrangements of the letters of the word {w} are there?", str(n)
    perms = set(itertools.permutations(w)) if len(w) <= 9 else None
    if perms is None:  # count with a DP over remaining letter counts and last letter
        from functools import lru_cache
        cnt = {c: w.count(c) for c in sorted(set(w))}
        keys = sorted(cnt)

        @lru_cache(None)
        def f(rem, last):
            if sum(rem) == 0:
                return 1
            t = 0
            for i, c in enumerate(keys):
                if rem[i] and not (c == ch and last == ch):
                    t += f(rem[:i] + (rem[i] - 1,) + rem[i + 1:], c)
            return t
        n = f(tuple(cnt[c] for c in keys), "")
    else:
        n = sum(1 for p in perms if ch + ch not in "".join(p))
    return (f"How many distinct arrangements of the letters of the word {w} have no two letters {ch} next to each "
            f"other?", str(n))


def m_floorsum(r, L):
    N, m = r.randint(*[(20, 40), (40, 90), (90, 200), (60, 120)][L - 1]), r.randint(5, 17)
    e = 2 if L < 3 else (r.choice([2, 3]) if L == 3 else 3)
    if L == 4:
        m = r.choice([7, 9, 11, 13])
    return (f"Compute the sum of floor(k^{e} / {m}) for k = 1, 2, ..., {N}.", str(sum(k ** e // m for k in range(1, N + 1))))


def m_paths2(r, L):  # HOLDOUT: grid paths avoiding two points
    m, n = r.randint(*[(5, 7), (7, 9), (9, 12), (8, 11)][L - 1]), r.randint(*[(5, 7), (7, 9), (9, 12), (8, 11)][L - 1])
    k = 2 if L < 4 else 4
    pts = set()
    while len(pts) < k:
        pts.add((r.randint(1, m - 1), r.randint(1, n - 1)))
    pts = sorted(pts, key=lambda _: r.random())
    W = [[0] * (n + 1) for _ in range(m + 1)]
    for x in range(m + 1):
        for y in range(n + 1):
            if (x, y) in pts:
                continue
            W[x][y] = 1 if x == y == 0 else (W[x - 1][y] if x else 0) + (W[x][y - 1] if y else 0)
    names = ", ".join(f"({x},{y})" for x, y in pts[:-1]) + f" or ({pts[-1][0]},{pts[-1][1]})"
    return (f"On a grid you walk from (0,0) to ({m},{n}) with unit steps right (+1,0) or up (0,+1). How many such paths "
            f"pass through none of the points {names}?", str(W[m][n]))


def m_dice3(r, L):  # HOLDOUT: three or four dice
    k = [3, 3, 4, 4][L - 1]
    S, P = r.randint(k + 3, 6 * k - 3), r.choice([12, 24, 36, 60, 72, 120])
    cond = ((lambda t: sum(t) == S or math.prod(t) == P) if L < 3 else (lambda t: sum(t) == S and math.prod(t) % 4 == 0)
            if L == 3 else (lambda t: sum(t) >= S and len(set(t)) == 3))
    good = sum(1 for t in itertools.product(range(1, 7), repeat=k) if cond(t))
    what = (f"the sum is {S} or the product is {P}" if L < 3 else f"the sum is {S} and the product is divisible by 4"
            if L == 3 else f"the sum is at least {S} and exactly three different numbers show")
    return (f"{k} fair six-sided dice are rolled. What is the probability that {what}? Give the answer as a reduced "
            f"fraction a/b.", frac(Fraction(good, 6 ** k)))


# ---------------------------------------------------------------- code / logic
def run_py(src):
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})
    return buf.getvalue().strip()


def c_nested(r, L):
    n, m, k = r.randint(5, [8, 12, 16][L - 1]), r.randint(3, [5, 7, 9][L - 1]), r.randint(2, 5)
    return (f"t = 0\nfor i in range({n}):\n    for j in range(i, {n + m}):\n        if (i * j) % {k} == 1:\n"
            f"            t += i - j\n        elif j % {m} == 0:\n            t += 2\nprint(t)")


def c_stack(r, L):
    ops = []
    for _ in range([10, 16, 24, 36][L - 1]):
        o = r.choice(["push", "push", "pop", "dup", "add", "swap"])
        ops.append(f"('{o}', {r.randint(1, 9)})" if o == "push" else f"('{o}',)")
    return ("st = [1]\nops = [" + ", ".join(ops) + "]\nfor op in ops:\n    if op[0] == 'push':\n"
            "        st.append(op[1])\n    elif op[0] == 'pop' and len(st) > 1:\n        st.pop()\n"
            "    elif op[0] == 'dup':\n        st.append(st[-1])\n    elif op[0] == 'add' and len(st) > 1:\n"
            "        st.append(st.pop() + st.pop())\n    elif op[0] == 'swap' and len(st) > 1:\n"
            "        st[-1], st[-2] = st[-2], st[-1]\nprint(st[-1] * len(st), sum(st))")


def c_sortkey(r, L):
    ws = r.sample(["kiwi", "fig", "banana", "cherry", "apple", "date", "grape", "lime", "mango", "pear", "plum",
                   "melon", "olive", "peach", "lemon"], [6, 8, 11, 15][L - 1])
    return (f"ws = {ws}\nws.sort(key=lambda w: (len(w) % 3, w[-1], -ord(w[0])))\n"
            f"print(''.join(w[i % len(w)] for i, w in enumerate(ws)))")


def c_josephus(r, L):
    n, k = r.randint(*[(7, 11), (12, 18), (19, 30), (19, 30)][L - 1]), r.randint(3, 5)
    return (f"q = list(range(1, {n + 1}))\ni, out = 0, []\nwhile len(q) > 1:\n    i = (i + {k} - 1) % len(q)\n"
            f"    out.append(q.pop(i))\nprint(q[0], sum(out[:{min(n - 1, 5)}]))")


def c_memo(r, L):
    a, b, m = r.randint(2, 4), r.randint(1, 3), r.choice([97, 1000])
    n = r.randint(*[(8, 12), (14, 20), (24, 35), (45, 70)][L - 1])
    return (f"from functools import lru_cache\n@lru_cache(None)\ndef g(n):\n    if n <= 2:\n        return n\n"
            f"    if n % 2 == 0:\n        return (g(n // 2) * {a} + g(n - 1)) % {m}\n    return (g(n - 1) + {b} * g(n - 3)) % {m}\n"
            f"print(g({n}))")


def c_strproc(r, L):
    w = "".join(r.choice("abcxyz") for _ in range([14, 22, 32][L - 1]))
    return (f"s = '{w}'\nres = []\ncnt = 1\nfor a, b in zip(s, s[1:] + '#'):\n    if a == b:\n        cnt += 1\n"
            f"    else:\n        res.append(a.upper() if cnt % 2 else a + str(cnt))\n        cnt = 1\n"
            f"t = ''.join(res)\nprint(t[::2] + str(len(t)))")


def l_knights(r, L):  # knights always tell the truth, knaves always lie
    n = [3, 4, 5, 7][L - 1]
    names = r.sample(["Ada", "Bo", "Cy", "Di", "Ed", "Fay", "Gus", "Hal"], n)
    for _ in range(2000):
        st = []
        for i in range(n):
            j = r.choice([x for x in range(n) if x != i])
            kind = r.choice(["is", "same", "count"])
            if kind == "is":
                v = r.choice([True, False])
                st.append((i, lambda s, j=j, v=v: s[j] == v, f"{names[j]} is a {'knight' if v else 'knave'}."))
            elif kind == "same":
                st.append((i, lambda s, i=i, j=j: s[i] == s[j], f"{names[j]} and I are the same kind."))
            else:
                c = r.randint(1, n - 1)
                st.append((i, lambda s, c=c: sum(s) == c, f"Exactly {c} of us are knights."))
        sols = [s for s in itertools.product([True, False], repeat=n) if all(s[i] == f(s) for i, f, _ in st)]
        if len(sols) == 1:
            s = sols[0]
            txt = " ".join(f"{names[i]} says: \"{t}\"" for i, _, t in st)
            return (f"On an island, knights always tell the truth and knaves always lie. {txt} Which of "
                    f"{', '.join(names)} are knights? Answer with their names in alphabetical order, separated by "
                    f"commas (or 'none').", ",".join(sorted(names[i] for i in range(n) if s[i])) or "none")
    raise RuntimeError("no unique puzzle")


def l_houses(r, L):  # small zebra puzzle: clues added until the solution is unique
    n = [3, 4, 4][L - 1]
    attrs = {"color": ["red", "green", "blue", "white"][:n], "pet": ["cat", "dog", "fish", "bird"][:n],
             "drink": ["tea", "milk", "coffee", "juice"][:n]}
    if L == 3:
        attrs["job"] = ["baker", "nurse", "pilot", "judge"][:n]
    keys = list(attrs)
    sol = {k: r.sample(v, n) for k, v in attrs.items()}  # sol[k][house] = value
    allsol = [dict(zip(keys, ps)) for ps in itertools.product(*[list(itertools.permutations(attrs[k])) for k in keys])]

    def mk():
        t = r.choice(["same", "pos", "left", "next"])
        k1, k2 = r.sample(keys, 2)
        h = r.randrange(n)
        v1, v2 = sol[k1][h], sol[k2][h]
        if t == "same":
            return (f"The {v1} {k1} house has the {v2} {k2}." if k1 == "color" else f"The {k1} {v1} and the {k2} {v2} are in the same house.",
                    lambda s: s[k1].index(v1) == s[k2].index(v2))
        if t == "pos":
            return f"The {k1} {v1} is in house {h + 1}.", lambda s: s[k1][h] == v1
        h2 = r.randrange(n)
        if h2 == h:
            return None
        u = sol[k2][h2]
        if t == "left" and h < h2:
            return (f"The {k1} {v1} is somewhere to the left of the {k2} {u}.", lambda s: s[k1].index(v1) < s[k2].index(u))
        if t == "next" and abs(h - h2) == 1:
            return (f"The {k1} {v1} is next to the {k2} {u}.", lambda s: abs(s[k1].index(v1) - s[k2].index(u)) == 1)
        return None
    clues, live = [], allsol
    while len(live) > 1:
        c = mk()
        if c is None:
            continue
        nl = [s for s in live if c[1](s)]
        if len(nl) < len(live):
            clues.append(c[0]); live = nl
    qk = r.choice(keys[1:])
    qv = r.choice(attrs[qk])
    ans = sol["color"][sol[qk].index(qv)]
    return (f"There are {n} houses in a row, numbered 1 to {n} from left to right. Each house has a different "
            + ", a different ".join(keys) + f" ({'; '.join(k + ': ' + ', '.join(v) for k, v in attrs.items())}). "
            + " ".join(clues) + f" What is the color of the house with the {qk} {qv}?", ans)


def c_collatz2(r, L):  # HOLDOUT
    lo = r.randint(*[(5, 20), (20, 60), (60, 200)][L - 1])
    hi = lo + [4, 6, 8][L - 1]
    return (f"best, arg = -1, 0\nfor s in range({lo}, {hi}):\n    n, steps = s, 0\n    while n != 1:\n"
            f"        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    if steps > best:\n"
            f"        best, arg = steps, s\nprint(arg, best)")


def l_order2(r, L):  # HOLDOUT (logic): ranking with mixed clues, unique answer
    n = [5, 6, 7][L - 1]
    names = r.sample(["Anna", "Ben", "Cara", "Dan", "Eva", "Finn", "Gita", "Hugo"], n)
    rank = names[:]  # rank[0] tallest
    perms = list(itertools.permutations(names))
    clues, live = [], perms
    while len(live) > 1:
        a, b = r.sample(names, 2)
        t = r.choice(["taller", "gap", "notfirst"])
        ia, ib = rank.index(a), rank.index(b)
        if t == "taller":
            if ia > ib:
                a, b, ia, ib = b, a, ib, ia
            c, f = f"{a} is taller than {b}.", lambda p, a=a, b=b: p.index(a) < p.index(b)
        elif t == "gap":
            g = abs(ia - ib) - 1
            c, f = (f"Exactly {g} {'person stands' if g == 1 else 'people stand'} between {a} and {b} in height order.",
                    lambda p, a=a, b=b, g=g: abs(p.index(a) - p.index(b)) - 1 == g)
        else:
            if ia in (0, n - 1):
                continue
            c, f = f"{a} is neither the tallest nor the shortest.", lambda p, a=a: 0 < p.index(a) < n - 1
        nl = [p for p in live if f(p)]
        if len(nl) < len(live):
            clues.append(c); live = nl
    k = r.randint(2, n - 1)
    return (" ".join(clues) + f" No two people have the same height. Who is the {k}{['', 'st', 'nd', 'rd'][k] if k < 4 else 'th'} tallest?",
            rank[k - 1])


CODE_Q = "What does this Python program print? Answer with the exact printed output.\n\n```python\n{}\n```"


def code_task(fn):
    def g(r, L):
        src = fn(r, L)
        return CODE_Q.format(src), run_py(src)
    return g


MATH = {"count": m_count, "crt": m_crt, "coins": m_coins, "seq": m_seq, "digits": m_digits, "lattice": m_lattice,
        "words": m_words, "floorsum": m_floorsum, "paths2": m_paths2, "dice3": m_dice3}
CODE = {"nested": code_task(c_nested), "stack": code_task(c_stack), "sortkey": code_task(c_sortkey),
        "josephus": code_task(c_josephus), "memo": code_task(c_memo), "strproc": code_task(c_strproc),
        "knights": l_knights, "houses": l_houses, "collatz2": code_task(c_collatz2), "order2": l_order2}
HOLDOUT = {"paths2", "dice3", "collatz2", "order2"}
FAMS = {**{k: ("math", v) for k, v in MATH.items()}, **{k: ("code", v) for k, v in CODE.items()}}


def draw(levels, n_each, seed, tag, fams):
    """levels: {family: level or [levels]}; n_each rows per (family, level)."""
    r = random.Random(seed)
    out, seen = [], set()
    for f in fams:
        kind, fn = FAMS[f]
        for L in (levels[f] if isinstance(levels[f], list) else [levels[f]]):
            got, tries = 0, 0
            while got < n_each and tries < 50 * n_each:
                tries += 1
                q, a = fn(r, L)
                key = " ".join(q.split())
                if key in seen:
                    continue
                seen.add(key); got += 1
                out.append({"id": f"{tag}-{f}-L{L}-{got}", "set": tag, "kind": kind, "family": f, "level": L,
                            "holdout": f in HOLDOUT, "prompt": q + SUFFIX, "answer": a})
    return out, seen


def write(path, rows):
    with open(path, "w") as fh:
        for x in rows:
            fh.write(json.dumps(x) + "\n")
    print(path.name, len(rows), {k: sum(1 for x in rows if x["kind"] == k) for k in ("math", "code")},
          "holdout", sum(x["holdout"] for x in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pool", "build"])
    ap.add_argument("--out", default=str(Path.home() / "models/think-eff/r2"))
    ap.add_argument("--levels", default="")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3661); ap.add_argument("--name", default="pool")
    ap.add_argument("--eval-each", type=int, default=6)
    ap.add_argument("--train-each", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "pool":
        lv = json.loads(a.levels) if a.levels else {f: [1, 2, 3] for f in FAMS}
        rows, _ = draw(lv, a.n, a.seed, "pool", list(lv))
        write(out / (a.name + ".jsonl"), rows)
        return
    lv = json.loads(a.levels)
    ev, evq = draw(lv, a.eval_each, 4661, "eval", list(FAMS))
    tr, _ = draw(lv, a.train_each, 5661, "train", [f for f in FAMS if f not in HOLDOUT])
    tr = [x for x in tr if " ".join(x["prompt"][:-len(SUFFIX)].split()) not in evq]
    write(out / "eval.jsonl", ev)
    write(out / "train.jsonl", tr)


if __name__ == "__main__":
    main()
