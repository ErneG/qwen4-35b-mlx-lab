#!/usr/bin/env python3
"""ERN-661: local prompt sets with checkable answers (no downloads). Every answer is computed by code here.

Families: math (10) and code/logic (8). Two math and two code/logic families are HOLDOUT: eval only, never in train
(they test transfer to unseen problem types). Train and eval are drawn with different seeds; any prompt text that
appears in eval is dropped from train (exact match after normalising spaces).

Usage: python3 -I data.py [--out ~/models/think-eff]   -> eval.jsonl (60 math + 40 code/logic), train.jsonl, pool.jsonl
Row: {"id", "set": "eval"|"train", "kind": "math"|"code", "family", "holdout", "prompt", "answer"}
"""
import argparse, itertools, json, math, random
from fractions import Fraction
from pathlib import Path

SUFFIX = "\n\nPut only the final answer inside \\boxed{}."


# ---------------------------------------------------------------- math
def m_crates(r):
    while True:
        a, b, c, d, e = r.randint(12, 90), r.randint(3, 9), r.randint(5, 60), r.randint(3, 8), r.randint(2, 9)
        tot = a * b - c + e * b
        if tot % d == 0 and tot > 0:
            break
    q = (f"A shop has {b} boxes with {a} apples in each box. It sells {c} apples. Then a delivery brings {b} bags "
         f"with {e} apples each. The shop packs all apples equally into {d} crates. How many apples go into each crate?")
    return q, str(tot // d)


def m_modpow(r):
    a, b, m = r.randint(2, 30), r.randint(25, 400), r.choice([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 97, 100, 1000])
    return f"What is the remainder when {a}^{b} is divided by {m}?", str(pow(a, b, m))


def m_inclexcl(r):
    N = r.randint(300, 3000)
    a, b = r.sample([3, 4, 5, 6, 7, 9, 11], 2)
    c = r.choice([2, 10, 13])
    n = sum(1 for k in range(1, N + 1) if (k % a == 0 or k % b == 0) and k % c != 0)
    return f"How many integers from 1 to {N} (inclusive) are divisible by {a} or by {b}, but not by {c}?", str(n)


def m_divisors(r):
    while True:
        N = 1
        for p in r.sample([2, 3, 5, 7, 11, 13], r.randint(2, 4)):
            N *= p ** r.randint(1, 4)
        if 1000 < N < 3_000_000:
            break
    d = sum(1 if k * k == N else 2 for k in range(1, math.isqrt(N) + 1) if N % k == 0)
    return f"How many positive divisors does {N} have?", str(d)


def m_linsys(r):
    while True:
        x, y = r.randint(-12, 12), r.randint(-12, 12)
        a, b, c, d = (r.randint(-9, 9) for _ in range(4))
        if a * d - b * c != 0 and 0 not in (a, b, c, d) and x * y != 0:
            break
    e, f = a * x + b * y, c * x + d * y

    def lin(p, q, rhs):
        return f"{p}x {'+' if q > 0 else '-'} {abs(q)}y = {rhs}"
    return f"Solve the system {lin(a, b, e)} and {lin(c, d, f)}. What is the value of x*y?", str(x * y)


def m_multsum(r):
    k, A = r.randint(3, 19), r.randint(10, 400)
    B = A + r.randint(200, 1500)
    return (f"What is the sum of all multiples of {k} that are strictly between {A} and {B}?",
            str(sum(n for n in range(A + 1, B) if n % k == 0)))


def m_digitsum(r):
    nd, S = r.choice([3, 4]), None
    S = r.randint(5, 9 * nd - 6)
    n = sum(1 for v in range(10 ** (nd - 1), 10 ** nd) if sum(map(int, str(v))) == S)
    return f"How many {nd}-digit positive integers have digits that add up to {S}?", str(n)


def m_pipes(r):
    while True:
        a, b, c = r.randint(2, 12), r.randint(2, 12), r.randint(4, 30)
        rate = Fraction(1, a) + Fraction(1, b) - Fraction(1, c)
        if rate > 0 and (60 / rate).denominator == 1 and a != b:
            break
    return (f"Pipe A fills a tank in {a} hours, pipe B fills it in {b} hours, and a drain empties a full tank in {c} "
            f"hours. All three start together on an empty tank. How many minutes does it take to fill the tank?",
            str(int(60 / rate)))


def m_paths(r):  # HOLDOUT
    m, n = r.randint(4, 8), r.randint(4, 8)
    p, q = r.randint(1, m - 1), r.randint(1, n - 1)
    tot = math.comb(m + n, m) - math.comb(p + q, p) * math.comb(m - p + n - q, m - p)
    return (f"On a grid you walk from (0,0) to ({m},{n}) with unit steps right (+1,0) or up (0,+1). How many such paths "
            f"do not pass through the point ({p},{q})?", str(tot))


def m_dice(r):  # HOLDOUT
    S, P = r.randint(4, 10), r.choice([6, 8, 10, 12, 18, 20, 24])
    k = sum(1 for x, y in itertools.product(range(1, 7), repeat=2) if x + y == S or x * y == P)
    f = Fraction(k, 36)
    return (f"Two fair six-sided dice are rolled. What is the probability that the sum is {S} or the product is {P}? "
            f"Give the answer as a reduced fraction a/b.", f"{f.numerator}/{f.denominator}" if f.denominator > 1 else str(f.numerator))


# ---------------------------------------------------------------- code / logic
def run_py(src):
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})
    return buf.getvalue().strip()


def c_sumsq(r):
    n, k, rr = r.randint(15, 60), r.randint(3, 7), None
    rr = r.randint(0, k - 1)
    src = f"t = 0\nfor i in range({n}):\n    if i % {k} == {rr}:\n        t += i * i\n    elif i % 2 == 0:\n        t -= i\nprint(t)"
    return src


def c_string(r):
    w = r.sample(["delta", "orbit", "maple", "river", "quartz", "lemon", "tiger", "piano", "cloud", "ember"], 3)
    a, b = r.randint(0, 4), r.randint(8, 14)
    src = f"s = '{'-'.join(w)}'\nt = s[::-1].upper().replace('-', '')\nprint(t[{a}:{b}] + str(len(set(t))))"
    return src


def c_listcomp(r):
    n, m, k = r.randint(20, 50), r.randint(3, 9), r.randint(2, 5)
    src = (f"xs = [(i * {m}) % {n} for i in range({n})]\nys = [x for x in xs if x % {k} == 1]\n"
           f"print(len(ys) * 100 + sum(ys) % 100)")
    return src


def c_recur(r):
    a, b, n, m = r.randint(1, 4), r.randint(1, 3), r.randint(10, 22), r.choice([97, 101, 1000])
    src = (f"def f(n):\n    if n < 2:\n        return n + 1\n    return ({a} * f(n - 1) + {b} * f(n - 2)) % {m}\nprint(f({n}))")
    return src


def c_dict(r):
    w = "".join(r.choice("abcde") for _ in range(r.randint(18, 30)))
    src = (f"s = '{w}'\nd = {{}}\nfor ch in s:\n    d[ch] = d.get(ch, 0) + 1\n"
           f"best = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[0]\nprint(best[0] + str(best[1] * len(d)))")
    return src


def c_bits(r):
    a, b, c = r.randint(100, 999), r.randint(100, 999), r.randint(100, 999)
    return f"print(((({a} ^ {b}) & {c}) << 2) | ({a} >> 3))"


def c_collatz(r):  # HOLDOUT
    n = r.randint(20, 120)
    return f"n, steps = {n}, 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps)"


CODE_Q = "What does this Python program print? Answer with the exact printed output.\n\n```python\n{}\n```"


def code_task(fn):
    def g(r):
        src = fn(r)
        return CODE_Q.format(src), run_py(src)
    return g


def l_order(r):  # HOLDOUT (logic)
    names = r.sample(["Anna", "Ben", "Cara", "Dan", "Eva", "Finn", "Gita"], 5)
    clues = [f"{names[i]} is taller than {names[i + 1]}." for i in range(4)]
    extra = f"{names[0]} is taller than {names[3]}."
    r.shuffle(clues)
    k = r.randint(2, 4)
    ords = {2: "second", 3: "third", 4: "fourth"}
    return (" ".join(clues + [extra]) + f" No two people have the same height. Who is the {ords[k]} tallest?",
            names[k - 1])


MATH = {"crates": m_crates, "modpow": m_modpow, "inclexcl": m_inclexcl, "divisors": m_divisors,
        "linsys": m_linsys, "multsum": m_multsum, "digitsum": m_digitsum, "pipes": m_pipes,
        "paths": m_paths, "dice": m_dice}
CODE = {"sumsq": code_task(c_sumsq), "string": code_task(c_string), "listcomp": code_task(c_listcomp),
        "recur": code_task(c_recur), "dict": code_task(c_dict), "bits": code_task(c_bits),
        "collatz": code_task(c_collatz), "order": l_order}
HOLDOUT = {"paths", "dice", "collatz", "order"}


def draw(fams, n_each, seed, kind, tag):
    r = random.Random(seed)
    out = []
    for f, fn in fams.items():
        seen = set()
        while sum(1 for x in out if x["family"] == f) < n_each:
            q, a = fn(r)
            if q in seen:
                continue
            seen.add(q)
            out.append({"id": f"{tag}-{f}-{len(seen)}", "set": tag, "kind": kind, "family": f,
                        "holdout": f in HOLDOUT, "prompt": q + SUFFIX, "answer": a})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "models/think-eff"))
    ap.add_argument("--train-each", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    ev = draw(MATH, 6, 661, "math", "eval") + draw(CODE, 5, 662, "code", "eval")
    evq = {" ".join(x["prompt"].split()) for x in ev}
    tr = [x for x in draw({k: v for k, v in MATH.items() if k not in HOLDOUT}, a.train_each, 1661, "math", "train") +
          draw({k: v for k, v in CODE.items() if k not in HOLDOUT}, a.train_each, 1662, "code", "train")
          if " ".join(x["prompt"].split()) not in evq]
    for name, rows in (("eval", ev), ("train", tr)):
        with open(out / f"{name}.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        print(name, len(rows), {k: sum(1 for x in rows if x["kind"] == k) for k in ("math", "code")},
              "holdout", sum(x["holdout"] for x in rows))


if __name__ == "__main__":
    main()
