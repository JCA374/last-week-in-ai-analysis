"""Model-assisted estimate of how much of the talk is about AI safety and risk, per quarter, with error bars.

Design (a standard survey-sampling "difference estimator", also known as prediction-powered inference):
  1. A free local classifier (TF-IDF + logistic regression, trained on the Claude labels) predicts for every
     minute (chunk) of every episode how many seconds are safety talk: s_hat.
     Chunks from episodes the classifier was trained on get out-of-fold predictions (cross-fitting), so no
     prediction has seen its own label.
  2. In each quarter a simple random sample of n chunks is drawn (seed fixed, sample frozen in data/sample.json)
     and labelled by Claude: s.
  3. Estimated safety seconds in the quarter = sum of s_hat over ALL chunks + (N/n) * sum of (s - s_hat) over the
     sample. The sample corrects the classifier's bias, so the estimate is unbiased whatever the classifier's
     quality; a better classifier only makes the error bar smaller.
     Share = that total / non-ad seconds (known for every chunk). SE from the residual variance with the
     finite-population correction; 95% CI = +-1.96 SE.
  Categories and stance are estimated from the sample alone (ratio estimator, SE by linearisation).

Usage: estimate.py predict | sample | label [--max-batches N] | estimate | all"""
import hashlib, json, random, sys, time
import numpy as np
from collections import defaultdict
from corpus import DATA, segments
from label import CATS, RUBRIC, SCHEMA, call, load_labels, sparse, MODEL
from llm import Paused, claude_ok

N_PER_QUARTER = 50
SEED = 2026
BATCH = 40
STANCES = ["concerned", "balanced", "skeptical", "neutral_report"]
EVENTS_SPLIT = "2022-Q4"  # ChatGPT, Nov 2022

def corpus():
    return json.loads((DATA / "corpus.json").read_text())["episodes"]

# ---------- 1. predictions ----------
def predict():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    eps = corpus()
    rows = []  # every non-ad segment of every episode
    for e in eps:
        segs = segments(e["name"]); ad = set(e["ad_segments"]); L = load_labels(e)
        chunk_of = {i: c["id"] for c in e["chunks"] for i in c["seg_ids"]}
        for k, s in enumerate(segs):
            if s["id"] in ad:
                continue
            l = L.get(chunk_of[s["id"]])
            rows.append(dict(ep=e["guid"], chunk=chunk_of[s["id"]], dur=s["end"] - s["start"],
                             ctx=" ".join(x["text"] for x in segs[max(0, k - 1):k + 2]),
                             y=None if l is None else (s["id"] in set(l["safety_segments"]) - set(l["ad_segments"]))))
    lab = [i for i, r in enumerate(rows) if r["y"] is not None]
    unl = [i for i, r in enumerate(rows) if r["y"] is None]
    p = np.zeros(len(rows))
    def model(idx):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
        X = v.fit_transform([rows[i]["ctx"] for i in idx])
        return v, LogisticRegression(max_iter=2000, C=4).fit(X, [rows[i]["y"] for i in idx])
    groups = [rows[i]["ep"] for i in lab]
    for tr, te in GroupKFold(8).split(lab, groups=groups):  # cross-fitting for labelled episodes
        v, m = model([lab[i] for i in tr])
        p[[lab[i] for i in te]] = m.predict_proba(v.transform([rows[lab[i]]["ctx"] for i in te]))[:, 1]
    v, m = model(lab)
    for i0 in range(0, len(unl), 20000):
        part = unl[i0:i0 + 20000]
        p[part] = m.predict_proba(v.transform([rows[i]["ctx"] for i in part]))[:, 1]
    per = defaultdict(lambda: [0.0, 0.0])
    for r, pi in zip(rows, p):
        per[r["chunk"]][0] += r["dur"] * pi; per[r["chunk"]][1] += r["dur"]
    out = {}
    for e in eps:
        for c in e["chunks"]:
            s_hat, d = per.get(c["id"], [0.0, 0.0])
            out[c["id"]] = dict(q=e["quarter"], ep=e["guid"], s_hat=round(s_hat, 2), d=round(d, 2))
    (DATA / "predictions.json").write_text(json.dumps(dict(n_train_segments=len(lab), n_train_episodes=len(set(groups)),
                                                           chunks=out)))
    print(f"predicted {len(out)} chunks; trained on {len(lab)} segments from {len(set(groups))} episodes")

# ---------- 2. sample ----------
def sample():
    path = DATA / "sample.json"
    if path.exists():
        print("sample already frozen:", path); return
    pred = json.loads((DATA / "predictions.json").read_text())["chunks"]
    byq = defaultdict(list)
    for cid, x in sorted(pred.items()):
        if x["d"] > 0:
            byq[x["q"]].append(cid)
    rng = random.Random(SEED)
    smp = {q: sorted(rng.sample(ids, min(N_PER_QUARTER, len(ids)))) for q, ids in sorted(byq.items())}
    path.write_text(json.dumps(dict(seed=SEED, n_per_quarter=N_PER_QUARTER, drawn=time.strftime("%Y-%m-%d"), quarters=smp)))
    print(f"sample: {sum(map(len, smp.values()))} chunks in {len(smp)} quarters")

# ---------- 3. Claude labels for the sample ----------
SL = DATA / "sample_labels.jsonl"
RKEY = hashlib.sha1(json.dumps([RUBRIC, SCHEMA]).encode()).hexdigest()[:12]

def sample_labels(one_coder=True):
    """chunk id -> Claude label for sampled chunks: from the full-episode cache or the sample cache."""
    smp = json.loads((DATA / "sample.json").read_text())["quarters"]
    want = {c for ids in smp.values() for c in ids}
    out = {}
    if one_coder:  # only the sample's own coding setup (minutes out of context, mixed episodes)
        for line in SL.read_text().splitlines() if SL.exists() else []:
            r = json.loads(line)
            if r["rubric"] == RKEY:
                out.update({c["chunk_id"]: c for c in r["chunks"] if c["chunk_id"] in want})
        return want, out
    for e in corpus():
        if any(c["id"] in want for c in e["chunks"]):
            for cid, l in load_labels(e).items():
                if cid in want:
                    out[cid] = l
    if SL.exists():
        for line in SL.read_text().splitlines():
            r = json.loads(line)
            if r["rubric"] == RKEY:
                out.update({c["chunk_id"]: c for c in r["chunks"] if c["chunk_id"] in want})
    return want, out

def label_sample(max_batches=10**9):
    want, have = sample_labels(one_coder=True)
    todo = sorted(want - set(have))
    print(f"sample: {len(want)} chunks, {len(have)} already labelled, {len(todo)} to label", flush=True)
    eps = {e["guid"]: e for e in corpus()}
    rng = random.Random(1); rng.shuffle(todo)
    for b in range(0, min(len(todo), max_batches * BATCH), BATCH):
        if not claude_ok():
            print("PAUSED: Claude usage limit", flush=True); return
        ids = todo[b:b + BATCH]
        part, blocks = [], []
        for cid in ids:
            e = eps[cid.rsplit(":", 1)[0]]
            c = next(c for c in e["chunks"] if c["id"] == cid)
            segs = {s["id"]: s for s in segments(e["name"])}
            part.append(c)
            blocks.append(f"=== chunk {cid} (episode: {e['title']}, {e['date']}) ===\n"
                          + "\n".join(f"[{j}] {segs[j]['text']}" for j in c["seg_ids"]))
        text = "Chunks from several episodes, in random order.\n\n" + "\n\n".join(blocks)
        try:
            out, stats = call(text, part, model=MODEL, thinking=False, allow_missing=True)
            if sparse(out, part) >= 4:  # unsure batch (see model_eval): redo once with thinking
                out, stats = call(text, part, model=MODEL, thinking=True, allow_missing=True)
        except Paused:
            print("PAUSED: Claude usage limit", flush=True); return
        except Exception as ex:  # noqa: BLE001 - logged; the chunks stay in the to-do list
            print(f"FAIL sample batch: {str(ex)[:200]}", flush=True); continue
        with open(SL, "a") as f:
            f.write(json.dumps(dict(rubric=RKEY, t=time.strftime("%Y-%m-%dT%H:%M:%S"), **stats, chunks=out)) + "\n")
        print(f"ok sample batch: {len(out)}/{len(part)} chunks, {stats['seconds']}s", flush=True)

# ---------- 4. estimates ----------
def chunk_truth(e, c, l):
    """Claude's safety seconds, per category and per stance, and the non-ad seconds, for one chunk."""
    segs = {s["id"]: s for s in segments(e["name"])}
    ad = set(e["ad_segments"])
    ids = [i for i in c["seg_ids"] if i not in ad]
    safe = set(l["safety_segments"]) - set(l["ad_segments"]) - ad
    dur = lambda xs: sum(segs[i]["end"] - segs[i]["start"] for i in xs)
    s = dur(safe)
    return dict(s=s, d=dur(ids), cats={k: s if k in l["categories"] else 0.0 for k in CATS},
                stance={k: s if l["stance"] == k else 0.0 for k in STANCES})

def ratio_est(ys, ds, N):
    """Ratio estimator sum(y)/sum(d) from a simple random sample, SE by linearisation with fpc."""
    ys, ds = np.array(ys), np.array(ds); n = len(ys)
    if n < 2 or ds.sum() == 0:
        return None, None
    r = ys.sum() / ds.sum()
    resid = ys - r * ds
    se = np.sqrt((1 - n / N) * resid.var(ddof=1) / n) / ds.mean()
    return float(r), float(se)

def estimate():
    pred = json.loads((DATA / "predictions.json").read_text())
    P = pred["chunks"]
    smp = json.loads((DATA / "sample.json").read_text())["quarters"]
    want, L = sample_labels()
    eps = {e["guid"]: e for e in corpus()}
    chunk = {c["id"]: c for e in eps.values() for c in e["chunks"]}
    res = []
    for q, ids in smp.items():
        allq = [x for x in P.values() if x["q"] == q and x["d"] > 0]
        N, D = len(allq), sum(x["d"] for x in allq)
        S_hat = sum(x["s_hat"] for x in allq)
        lab = [i for i in ids if i in L]
        truth = {i: chunk_truth(eps[P[i]["ep"]], chunk[i], L[i]) for i in lab}
        n = len(lab)
        row = dict(quarter=q, chunks=N, hours=round(D / 3600, 1), episodes=len({x["ep"] for x in allq}),
                   sample_n=len(ids), sample_labelled=n, classifier_only=round(S_hat / D, 4))
        if n >= 2:
            resid = np.array([truth[i]["s"] - P[i]["s_hat"] for i in lab])
            est = (S_hat + N * resid.mean()) / D
            se = N * np.sqrt((1 - n / N) * resid.var(ddof=1) / n) / D
            raw = np.array([truth[i]["s"] for i in lab])
            se_sample_only = N * np.sqrt((1 - n / N) * raw.var(ddof=1) / n) / D
            row.update(share=round(float(est), 4), se=round(float(se), 4),
                       ci=[round(float(est - 1.96 * se), 4), round(float(est + 1.96 * se), 4)],
                       se_without_classifier=round(float(se_sample_only), 4),
                       cats={k: ratio_est([truth[i]["cats"][k] for i in lab], [truth[i]["d"] for i in lab], N) for k in CATS},
                       stance_of_safety={k: ratio_est([truth[i]["stance"][k] for i in lab], [truth[i]["s"] for i in lab], N)
                                         for k in STANCES} if sum(truth[i]["s"] for i in lab) > 0 else None,
                       safety_minutes_per_episode=round(float(est) * D / 60 / max(1, row["episodes"]), 1))
        res.append(row)
    # eras: combine quarter estimates weighted by talk time (strata), SE by summing variances
    def pool(rows):
        rows = [r for r in rows if "share" in r]
        D = sum(r["hours"] for r in rows)
        est = sum(r["share"] * r["hours"] for r in rows) / D
        se = np.sqrt(sum((r["se"] * r["hours"]) ** 2 for r in rows)) / D
        return dict(quarters=len(rows), share=round(est, 4), se=round(float(se), 4),
                    ci=[round(est - 1.96 * se, 4), round(est + 1.96 * se, 4)])
    before = pool([r for r in res if r["quarter"] < EVENTS_SPLIT])
    after = pool([r for r in res if r["quarter"] >= EVENTS_SPLIT])
    diff = after["share"] - before["share"]; dse = float(np.hypot(after["se"], before["se"]))
    years = {}
    for y in sorted({r["quarter"][:4] for r in res}):
        years[y] = pool([r for r in res if r["quarter"].startswith(y)])
    # trend: weighted least squares of quarterly share on time (years), slope per year with SE
    pts = [(int(r["quarter"][:4]) + (int(r["quarter"][-1]) - 0.5) / 4, r["share"], r["se"]) for r in res if "share" in r]
    x, yv, s = map(np.array, zip(*pts)); w = 1 / np.maximum(s, 0.02) ** 2  # a census quarter (SE 0) gets a normal weight
    X = np.vstack([np.ones_like(x), x - x.mean()]).T
    cov = np.linalg.inv(X.T @ (X * w[:, None])); beta = cov @ X.T @ (w * yv)
    def pool_ratio(rows, key, sub):
        """Stratified (by quarter) pooled ratio from the per-quarter sample estimates, weighted by hours."""
        rows = [r for r in rows if r.get(key) and r[key].get(sub) and r[key][sub][0] is not None]
        if not rows:
            return None
        w = np.array([r["hours"] * (r["share"] if key == "stance_of_safety" else 1) for r in rows])
        est = sum(wi * r[key][sub][0] for wi, r in zip(w, rows)) / w.sum()
        se = np.sqrt(sum((wi * r[key][sub][1]) ** 2 for wi, r in zip(w, rows))) / w.sum()
        return [round(float(est), 4), round(float(se), 4)]
    groups = {"before ChatGPT": [r for r in res if r["quarter"] < EVENTS_SPLIT],
              "after ChatGPT": [r for r in res if r["quarter"] >= EVENTS_SPLIT]}
    groups.update({y: [r for r in res if r["quarter"].startswith(y)] for y in years})
    mix = {g: dict(cats={k: pool_ratio(rr, "cats", k) for k in CATS},
                   stance={k: pool_ratio(rr, "stance_of_safety", k) for k in STANCES},
                   safety_minutes_per_episode=round(sum(r["safety_minutes_per_episode"] * r["episodes"] for r in rr if "share" in r)
                                                    / max(1, sum(r["episodes"] for r in rr if "share" in r)), 1),
                   hours_per_episode=round(sum(r["hours"] for r in rr) / max(1, sum(r["episodes"] for r in rr)), 2))
           for g, rr in groups.items()}
    out = dict(mix=mix, method="difference estimator (model-assisted, cross-fitted classifier), 95% CI = +-1.96 SE",
               n_per_quarter=N_PER_QUARTER, classifier=dict(train_segments=pred["n_train_segments"],
                                                             train_episodes=pred["n_train_episodes"]),
               quarters=res, years=years, before_chatgpt=before, after_chatgpt=after,
               change=dict(diff=round(diff, 4), se=round(dse, 4), z=round(diff / dse, 2)),
               trend_per_year=dict(slope=round(float(beta[1]), 4), se=round(float(np.sqrt(cov[1, 1])), 4)),
               t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (DATA / "estimates.json").write_text(json.dumps(out, indent=1))
    for r in res:
        print(r["quarter"], r.get("share"), r.get("se"), r.get("se_without_classifier"), r["classifier_only"], f"{r['sample_labelled']}/{r['sample_n']}")
    print("before", before, "after", after, "change", out["change"], "trend", out["trend_per_year"])

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("predict", "all"): predict()
    if cmd in ("sample", "all"): sample()
    if cmd in ("label", "all"):
        mb = int(sys.argv[sys.argv.index("--max-batches") + 1]) if "--max-batches" in sys.argv else 10**9
        label_sample(mb)
    if cmd in ("estimate", "all"): estimate()
