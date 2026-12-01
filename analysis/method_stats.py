"""Numbers for the Method tab: how good the free classifier is (held-out episodes) and which words drive it.
Writes data/method.json. No model calls."""
import json
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from corpus import DATA
from local_model import labelled_rows, era

eps, rs = labelled_rows()
rs = [r for r in rs if not r["heur_ad"]]
y = np.array([r["safe"] for r in rs]); groups = [r["ep"] for r in rs]
vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
p = np.zeros(len(rs))
for tr, te in GroupKFold(8).split(rs, y, groups):
    v = vec(); m = LogisticRegression(max_iter=2000, C=4).fit(v.fit_transform([rs[i]["ctx"] for i in tr]), y[tr])
    p[te] = m.predict_proba(v.transform([rs[i]["ctx"] for i in te]))[:, 1]

def prf(mask, th=0.5):
    yy, pp = y[mask], p[mask] >= th
    tp = (yy & pp).sum(); pr = tp / max(1, pp.sum()); rc = tp / max(1, yy.sum())
    return dict(precision=round(float(pr), 3), recall=round(float(rc), 3), f1=round(float(2 * pr * rc / max(1e-9, pr + rc)), 3))

eras = np.array([era(r["q"]) for r in rs])
seg = {"all": prf(np.ones(len(rs), bool)), "before ChatGPT": prf(eras == "before ChatGPT"), "after ChatGPT": prf(eras == "after ChatGPT")}

def agg(unit):
    by = defaultdict(lambda: [0., 0., 0.])
    for r, q in zip(rs, p):
        k = r[unit]; by[k][0] += r["dur"]; by[k][1] += r["dur"] * r["safe"]; by[k][2] += r["dur"] * q
    a = np.array([[v[1] / v[0], v[2] / v[0]] for v in by.values()])
    return dict(n=len(a), corr=round(float(np.corrcoef(a.T)[0, 1]), 3), mae=round(float(np.abs(a[:, 0] - a[:, 1]).mean()), 3),
                bias=round(float((a[:, 1] - a[:, 0]).mean()), 3), points=[[round(x, 3), round(z, 3)] for x, z in a])

v = vec(); m = LogisticRegression(max_iter=2000, C=4).fit(v.fit_transform([r["ctx"] for r in rs]), y)
names = np.array(v.get_feature_names_out()); w = m.coef_[0]
order = np.argsort(w)
top_pos = [[names[i], round(float(w[i]), 2)] for i in order[::-1][:30]]
top_neg = [[names[i], round(float(w[i]), 2)] for i in order[:20]]
out = dict(train=dict(segments=len(rs), episodes=len(set(groups)), safety_share=round(float(y.mean()), 3),
                      features=len(names)),
           segment_level=seg, per_episode=agg("ep"), per_quarter=agg("q"), top_safety_words=top_pos, top_other_words=top_neg)
(DATA / "method.json").write_text(json.dumps(out))
print(json.dumps({k: out[k] for k in ("train", "segment_level")}), {k: {kk: out[k][kk] for kk in ("n", "corr", "mae", "bias")} for k in ("per_episode", "per_quarter")})
print("safety words:", [t for t, _ in top_pos[:30]])
print("other words:", [t for t, _ in top_neg[:20]])
