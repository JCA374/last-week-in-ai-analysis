"""Write order.txt: coarse to fine over quarters, so a full 2020-2026 timeline appears early.
Round r takes one random (seeded) episode per quarter, weekly news first; quarters are visited in
bit-reversed order so the first few episodes already span all years."""
import random
from collections import defaultdict
from feedmeta import meta, ROOT

def bitrev_order(n):
    bits = max(1, (n - 1).bit_length())
    idx = sorted(range(1 << bits), key=lambda i: int(f"{i:0{bits}b}"[::-1], 2))
    return [i for i in idx if i < n]

eps = meta()
rng = random.Random(2026)
byq = defaultdict(list)
for e in eps:
    byq[e["quarter"]].append(e)
for q in byq:
    pool = byq[q]
    rng.shuffle(pool)
    pool.sort(key=lambda e: e["format"] != "weekly news")  # stable: weekly news first, random within
quarters = sorted(byq)
visit = [quarters[i] for i in bitrev_order(len(quarters))]
lines, r = [], 0
while any(byq.values()):
    lines.append(f"# round {r + 1}")
    for q in visit:
        if byq[q]:
            lines.append(byq[q].pop(0)["name"])
    r += 1
(ROOT / "order.txt").write_text("\n".join(lines) + "\n")
print(f"{len(quarters)} quarters, {r} rounds, {sum(not l.startswith('#') for l in lines)} episodes")
