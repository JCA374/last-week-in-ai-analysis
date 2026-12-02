"""Per quarter: the coder's one-line paraphrases of the sampled minutes that contain risk talk -> data/examples.json.
Only paraphrases, episode titles and timestamps; no transcript text."""
import json
from collections import defaultdict
import estimate as E

smp = json.loads((E.DATA / "sample.json").read_text())["quarters"]
want, L = E.sample_labels(one_coder=True)
eps = {e["guid"]: e for e in E.corpus()}
chunk = {c["id"]: (e, c) for e in eps.values() for c in e["chunks"]}
out = defaultdict(list)
for q, ids in smp.items():
    for cid in ids:
        if cid not in L:
            continue
        l = L[cid]; e, c = chunk[cid]
        if set(l["safety_segments"]) - set(l["ad_segments"]) - set(e["ad_segments"]):
            out[q].append(dict(date=e["date"], title=e["title"], t=round(c["start"]), summary=l["summary"],
                               cats=l["categories"], stance=l["stance"]))
    out[q].sort(key=lambda x: (x["date"], x["t"]))
(E.DATA / "examples.json").write_text(json.dumps(out))
print({q: len(v) for q, v in out.items()})
