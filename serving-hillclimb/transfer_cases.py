"""Fixed integer questions for five paired trials. No model or generated code runs here."""
from math import lcm


# Each column supplies one arithmetic family. Values are fixed before inference.
CLOCKS = ((12, 18, 88), (14, 21, 100), (16, 24, 144), (9, 15, 142), (18, 30, 267))
RANGES = ((27, 207, 6, 8), (41, 254, 5, 12), (16, 348, 8, 14),
          (71, 433, 9, 15), (33, 387, 4, 10))
PRICES = ((1299, 15, 8), (2575, 18, 12), (3845, 10, 7), (4917, 25, 16), (1735, 30, 9))
TILES = ((23, 16, 7, 5), (35, 18, 8, 6), (19, 25, 5, 9), (24, 29, 7, 8), (31, 17, 6, 7))
COINS = ((59, 3, 7), (127, 4, 9), (255, 5, 8), (493, 6, 11), (761, 7, 12))
HILLS = ((39, 8, 3), (57, 13, 6), (61, 11, 5), (87, 14, 9), (105, 17, 6))
# Keep sign, duplicate and index effects visible even on short inputs.
VALUES = ((5, -4, 11, 5, 7, -9, 3), (-8, 13, -2, 6, -8, 4, 12),
          (14, 3, -11, 6, 3, -2, 10), (7, -5, 0, 9, -12, 7, 2),
          (-6, 8, -3, 8, 15, 7, -4))


def arithmetic(i):
    a, b, t = CLOCKS[i]
    period = lcm(a, b)
    yield "clocks", (f"Two lamps flash together at minute 0. One flashes every {a} minutes and "
                     f"the other every {b} minutes. At which minute strictly after minute {t} "
                     "will they next flash together?"), (t // period + 1) * period

    low, high, a, b = RANGES[i]
    def multiples(n):
        return high // n - (low-1) // n
    yield "exclusive", (f"How many integers from {low} through {high}, inclusive, are divisible "
                        f"by exactly one of {a} and {b}?"), multiples(a) + multiples(b) - 2*multiples(lcm(a,b))

    price, discount, tax = PRICES[i]
    net = (price*(100-discount)+50) // 100
    yield "rounding", (f"A ticket costs {price} cents. Reduce the price by {discount}%, then add "
                       f"{tax}% tax to the reduced price. Round the price to the nearest cent after "
                       "each operation. Round a half cent up. What is the final price in cents?"), (
                           net*(100+tax)+50) // 100

    w, h, hole_w, hole_h = TILES[i]
    yield "border", (f"A floor has {w} rows of {h} square tiles. Remove the outermost ring of "
                     f"tiles. Then remove a {hole_w} by {hole_h} rectangle entirely inside the "
                     "remaining floor. How many tiles remain?"), (w-2)*(h-2)-hole_w*hole_h

    total, small, large = COINS[i]
    pairs = sum((total - j*large) % small == 0 for j in range(1, (total-small)//large+1))
    yield "coins", (f"Use coins worth {small} and {large} cents to pay exactly {total} cents. "
                    "Use at least one coin of each value. How many different pairs of coin counts "
                    "are possible? Ignore coin order."), pairs

    height, up, back = HILLS[i]
    yield "climb", (f"A robot starts at the bottom of a {height} m pole. Each day it climbs "
                    f"{up} m. Each night it slips {back} m. It stops as soon as it reaches the top. "
                    "On which day does it finish? Count the first day as day 1."), (
                        1 + (height-up+up-back-1) // (up-back))


def python_cases(i):
    """Use algebra or direct counting to compute the keys independently of the snippets."""
    x = VALUES[i]
    start = f"xs = {list(x)}\n"
    yield "slice", start + (
        "ys = xs[-2::-2]\n"
        "print(sum((i + 1) * v for i, v in enumerate(ys)))"
    ), x[5] + 2*x[3] + 3*x[1]

    divisor = i+3
    q = [v//divisor for v in x]
    yield "division", start + (
        f"pairs = [divmod(v, {divisor}) for v in xs]\n"
        "print(sum(2 * a - b for a, b in pairs))"
    ), (divisor+2)*sum(q) - sum(x)

    last = {v: 6 - x[::-1].index(v) for v in set(x)}
    yield "overwrite", start + (
        "d = {v: i for i, v in enumerate(xs)}\n"
        "print(sum(d[v] for v in xs))"
    ), sum(x.count(v)*index for v,index in last.items())

    yield "alias", start + (
        "ys = xs\n"
        "zs = xs[:]\n"
        "ys[1:4] = xs[-3:]\n"
        "zs[2] += ys[1]\n"
        "print(xs[2] - zs[2] + ys[3])"
    ), x[5] - (x[2]+x[4]) + x[6]

    yield "prefix", start + (
        "for i in range(1, len(xs)):\n"
        "    xs[i] += xs[i - 1]\n"
        "print(sum(xs[::2]))"
    ), sum(v*(4-(j+1)//2) for j,v in enumerate(x))

    yield "adjacent", start + (
        "pairs = zip(xs, xs[1:])\n"
        "print(sum(b - a for a, b in pairs if a < b))"
    ), (sum(abs(x[j]-x[j-1]) for j in range(1,7)) + x[-1] - x[0]) // 2


def blocks():
    """Return fresh lists of (ID, prompt, exact integer text) in fixed order."""
    result = []
    for i in range(5):
        cases = []
        for math, code in zip(arithmetic(i), python_cases(i), strict=True):
            for kind, (family, text, key) in (("math",math),("python",code)):
                if kind == "python":
                    text = "What does this Python 3 code print?\n\n" + text
                cases.append((f"{kind}-{family}-{i+1}", text+"\nReturn only the integer.", str(key)))
        result.append(cases)
    return result
