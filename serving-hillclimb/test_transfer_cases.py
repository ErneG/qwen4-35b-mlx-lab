"""Cross-check every holdout answer without eval, exec or any model call."""
from decimal import Decimal, ROUND_HALF_UP
import re
import unittest

from profiles import PROFILES, select_profile
from transfer_cases import blocks


class TransferCases(unittest.TestCase):
    def test_unique_balanced_and_repeatable(self):
        trials = blocks()
        self.assertEqual(len(trials), 5)
        ids, prompts = set(), set()
        for i, block in enumerate(trials, 1):
            self.assertEqual(len(block), 12)
            self.assertEqual(len({name.split("-")[1] for name,_,_ in block}), 12)
            for j,(name,prompt,key) in enumerate(block):
                self.assertEqual(name.split("-")[0], "python" if j%2 else "math")
                self.assertTrue(name.endswith(f"-{i}"))
                self.assertRegex(key,r"^-?(?:0|[1-9]\d*)$")
                self.assertEqual(select_profile(prompt), "integer")
                before = PROFILES["integer"].apply(prompt, {})[0]
                after = PROFILES["integer-indexed"].apply(prompt, {})[0]
                self.assertTrue(after.endswith(before))
                self.assertEqual(before!=after, j%2==1)
                ids.add(name)
                prompts.add(prompt)
        self.assertEqual(len(ids), 60)
        self.assertEqual(len(prompts), 60)
        self.assertEqual(trials, blocks())
        trials[0].clear()
        self.assertEqual(len(blocks()[0]), 12)

    def test_arithmetic_from_displayed_numbers(self):
        for block in blocks():
            for name,prompt,key in block[::2]:
                family = name.split("-")[1]
                nums = list(map(int,re.findall(r"\d+",prompt)))
                if family == "clocks":
                    zero,a,b,t = nums
                    self.assertEqual(zero,0)
                    answer = next(m for m in range(t+1,t+a*b+1) if m%a==m%b==0)
                elif family == "exclusive":
                    low,high,a,b = nums
                    answer = sum((x%a==0) != (x%b==0) for x in range(low,high+1))
                elif family == "rounding":
                    price,discount,tax = map(Decimal,nums)
                    for pct in (-discount,tax):
                        price = (price + price*pct/100).quantize(Decimal(1),rounding=ROUND_HALF_UP)
                    answer = int(price)
                elif family == "border":
                    w,h,x,y = nums
                    self.assertLessEqual(x,w-2)
                    self.assertLessEqual(y,h-2)
                    answer = w*h - 2*w - 2*(h-2) - x*y
                elif family == "coins":
                    a,b,total = nums
                    answer = sum(a*x+b*y==total for x in range(1,total//a+1)
                                 for y in range(1,total//b+1))
                elif family == "climb":
                    height,up,down,first = nums
                    self.assertGreater(up,down)
                    answer = first
                    climbed = up
                    while climbed < height:
                        climbed -= down
                        climbed += up
                        answer += 1
                else:
                    self.fail(family)
                self.assertEqual(str(answer), key, name)

    def test_python_semantics_from_displayed_lists(self):
        for block in blocks():
            for name,prompt,key in block[1::2]:
                family = name.split("-")[1]
                xs = list(map(int,prompt.split("xs = [")[1].split("]")[0].split(", ")))
                self.assertEqual(len(xs), 7)
                self.assertLess(len(set(xs)), len(xs))
                if family == "slice":
                    answer = sum((i+1)*v for i,v in enumerate(xs[-2::-2]))
                elif family == "division":
                    k = int(re.search(r"divmod\(v, (\d+)\)",prompt)[1])
                    answer = sum(2*a-b for a,b in (divmod(v,k) for v in xs))
                elif family == "overwrite":
                    d = {v:i for i,v in enumerate(xs)}
                    answer = sum(d[v] for v in xs)
                elif family == "alias":
                    ys = xs
                    zs = xs[:]
                    ys[1:4] = xs[-3:]
                    zs[2] += ys[1]
                    answer = xs[2] - zs[2] + ys[3]
                elif family == "prefix":
                    for i in range(1,len(xs)):
                        xs[i] += xs[i-1]
                    answer = sum(xs[::2])
                elif family == "adjacent":
                    answer = sum(b-a for a,b in zip(xs,xs[1:]) if a < b)
                else:
                    self.fail(family)
                self.assertEqual(str(answer),key,name)
