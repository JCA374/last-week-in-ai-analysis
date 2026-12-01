"""Label for free on the CPU: a local classifier trained on the Claude labels.
Unit = one Whisper segment plus its neighbours as context; targets = is it ad, is it safety talk, and which
safety categories. Evaluated on held-out EPISODES (grouped cross-validation) and on the Opus reference sample.
Usage: local_model.py eval [--emb]   # compare against Claude labels and the reference, no writes
       local_model.py apply [--emb]  # train on all Claude labels, write data/local_labels.json"""
import json, sys
import numpy as np
from collections import defaultdict
from corpus import DATA, segments
from label import CATS, load_labels

def era(q):
    return "before ChatGPT" if q < "2022-Q4" else "after ChatGPT"

def rows(ep, labels=None):
    """One row per segment: text with 1 neighbour each side, duration, targets if labelled."""
    segs = segments(ep["name"])
    by_chunk = {i: c for c in ep["chunks"] for i in c["seg_ids"]}
    out = []
    for k, s in enumerate(segs):
        ctx = " ".join(x["text"] for x in segs[max(0, k - 1):k + 2])
        r = dict(ep=ep["guid"], q=ep["quarter"], chunk=by_chunk[s["id"]]["id"], seg=s["id"],
                 dur=s["end"] - s["start"], text=s["text"], ctx=ctx, heur_ad=s["id"] in set(ep["ad_segments"]))
        if labels is not None:
            l = labels.get(r["chunk"])
            if l is None:
                continue
            r["ad"] = s["id"] in set(l["ad_segments"]) or r["heur_ad"]
            r["safe"] = (s["id"] in set(l["safety_segments"])) and not r["ad"]
            r["cats"] = l["categories"] if r["safe"] else []
        out.append(r)
    return out

def featurizer(kind):
    if kind == "emb":
        from fastembed import TextEmbedding
        m = TextEmbedding("BAAI/bge-small-en-v1.5", threads=4)
        cache = {}
        def f(texts, fit=False):
            new = [t for t in set(texts) if t not in cache]
            for t, v in zip(new, m.embed(new, batch_size=64)):
                cache[t] = v
            return np.array([cache[t] for t in texts])
        return f
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    def f(texts, fit=False):
        return vec.fit_transform(texts) if fit else vec.transform(texts)
    return f

def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000, C=4, class_weight="balanced").fit(X, y)

def smooth(p, rs, w=1):
    """Average each segment's probability with its neighbours in the same episode (talk comes in runs)."""
    out = p.copy()
    for i in range(len(rs)):
        lo, hi = i, i
        while lo > 0 and i - lo < w and rs[lo - 1]["ep"] == rs[i]["ep"]: lo -= 1
        while hi < len(rs) - 1 and hi - i < w and rs[hi + 1]["ep"] == rs[i]["ep"]: hi += 1
        out[i] = p[lo:hi + 1].mean()
    return out

def labelled_rows():
    eps = json.loads((DATA / "corpus.json").read_text())["episodes"]
    rs = []
    for e in eps:
        L = load_labels(e)
        if L:
            rs += rows(e, L)
    return eps, rs

def seconds_scores(rs, pred):
    by = defaultdict(lambda: defaultdict(float))
    for r, p in zip(rs, pred):
        for g in (era(r["q"]), "all"):
            d = by[g]
            d["tp"] += r["dur"] * (p and r["safe"]); d["fp"] += r["dur"] * (p and not r["safe"])
            d["fn"] += r["dur"] * ((not p) and r["safe"])
    out = {}
    for g, d in by.items():
        pr = d["tp"] / max(1e-9, d["tp"] + d["fp"]); rc = d["tp"] / max(1e-9, d["tp"] + d["fn"])
        out[g] = dict(precision=round(pr, 3), recall=round(rc, 3), f1=round(2 * pr * rc / max(1e-9, pr + rc), 3),
                      ratio=round((d["tp"] + d["fp"]) / max(1e-9, d["tp"] + d["fn"]), 3))
    return out

def evaluate(kind):
    from sklearn.model_selection import GroupKFold
    eps, rs = labelled_rows()
    rs = [r for r in rs if not r["heur_ad"]]
    f = featurizer(kind)
    y = np.array([r["safe"] for r in rs]); groups = [r["ep"] for r in rs]
    p = np.zeros(len(rs))
    for tr, te in GroupKFold(5).split(rs, y, groups):
        Xtr = f([rs[i]["ctx"] for i in tr], fit=True); Xte = f([rs[i]["ctx"] for i in te])
        p[te] = fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    print(f"{kind}: {len(rs)} labelled segments from {len(set(groups))} episodes, safety share {y.mean():.3f}")
    ps = smooth(p, rs)
    for th in (0.4, 0.5, 0.6):
        print(f"  vs Claude labels (held-out episodes), threshold {th}:", seconds_scores(rs, ps >= th))
    # per-episode safety share: local vs Claude
    by = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r, q in zip(rs, ps >= 0.5):
        by[r["ep"]][0] += r["dur"]; by[r["ep"]][1] += r["dur"] * r["safe"]; by[r["ep"]][2] += r["dur"] * q
    a = np.array([[v[1] / v[0], v[2] / v[0]] for v in by.values()])
    print(f"  per-episode safety share, Claude vs local: corr {np.corrcoef(a.T)[0, 1]:.3f}, mean abs diff {np.abs(a[:, 0] - a[:, 1]).mean():.3f}")
    return p

if __name__ == "__main__":
    kind = "emb" if "--emb" in sys.argv else "tfidf"
    if sys.argv[1] == "eval":
        evaluate(kind)
