import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import screen as S
sc = S.Screen()
ids = sc.ids[:6]
t0 = time.perf_counter(); ref = sc.generate(ids, 300); t1 = time.perf_counter()
lim = [64, 128, 300, 200, 300, 140]
out = sc.decode_until(ids, 300, lambda t, c=[0]: False, chunk=64)  # no filtering
out2 = [None]*6
# filtering: row r stops once len >= lim[r]
rows = list(range(6))
o = sc.decode_until(ids, 300, lambda t: False, chunk=64)
tok_lim = {}
def mk():
    seen = {}
    return lambda t: len(t) >= 128 and (hash(tuple(t[:8])) % 2 == 0)
o2 = sc.decode_until(ids, 300, mk(), chunk=64)
for r in range(6):
    a, b, c = ref[r].tolist(), out[r], o2[r]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    k2 = next((i for i in range(min(len(a), len(c))) if a[i] != c[i]), min(len(a), len(c)))
    print(r, 'nofilter agree prefix', k, len(b), '| filter agree prefix', k2, len(c))
print('time ref', round(t1 - t0, 1))
