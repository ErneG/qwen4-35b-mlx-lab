import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import screen as S
sc = S.Screen()
ids = sc.ids[:6]
ref6 = sc.generate(ids, 300)
sub = [1, 2, 3, 5]
ref4 = sc.generate([ids[i] for i in sub], 300)
def agree(a, b):
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
for j, r in enumerate(sub):
    print(r, 'batch4 vs batch6 agree', agree(ref4[j].tolist(), ref6[r].tolist()))
# filter at 128 but rows 0 and 4 drop; then compare with batch-4 continuation is not exact either; print text
o2 = sc.decode_until(ids, 300, lambda t: len(t) >= 128 and (hash(tuple(t[:8])) % 2 == 0), chunk=64)
for r in sub:
    k = agree(o2[r], ref6[r].tolist())
    print('--- row', r, 'div at', k); print('FILT:', repr(sc.tok.decode(o2[r][k-5:k+40]))); print('REF :', repr(sc.tok.decode(ref6[r].tolist()[k-5:k+40])))
