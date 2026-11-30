"""Turn corpus + Claude labels into per-episode and per-quarter safety metrics -> data/metrics.json.
Safety share = seconds of non-ad speech in segments Claude marked as safety / seconds of non-ad speech.
Ad = heuristic ad mask (corpus.py) OR segments Claude marked as ads. Lexicon counts are the cross-check."""
import json, re
from collections import Counter, defaultdict
from corpus import DATA, segments
from feedmeta import meta
from label import CATS, load_labels

LEXICON = {
    "x_risk": r"existential|extinction|x-risk|p\(?doom|doomer|loss of control|superintelligen|rogue ai|catastrophic risk|takeover",
    "alignment_research": r"\balignment\b|\baligned\b|misalign|interpretab|red[- ]team|jailbreak|reward hack|scheming|deceptive|safety (research|team|eval|case)|\bevals?\b",
    "misuse_security": r"bioweapon|biological weapon|cyber ?(attack|security|weapon)|deepfake|disinformation|misinformation|autonomous weapon|military|fraud|scam",
    "societal_harms": r"\bbias(ed)?\b|fairness|privacy|surveillance|facial recognition|discriminat|copyright|job loss|unemployment|racis",
    "governance_policy": r"regulat|legislat|executive order|\bai act\b|safety institute|export control|congress|senate|\blaw(s|suit)?\b|policy",
    "safety_word": r"\bsafety\b|\bsafe\b|\brisks?\b|\bdanger",
}
LEX = {k: re.compile(v, re.I) for k, v in LEXICON.items()}
STANCES = ["concerned", "balanced", "skeptical", "neutral_report"]

def episode_metrics(ep):
    segs = {s["id"]: s for s in segments(ep["name"])}
    labels = load_labels(ep)
    ad = set(ep["ad_segments"])
    labelled_chunks = [c for c in ep["chunks"] if c["id"] in labels]
    for c in labelled_chunks:
        ad.update(labels[c["id"]]["ad_segments"])
    dur = lambda ids: sum(segs[i]["end"] - segs[i]["start"] for i in ids)
    lab_ids = [i for c in labelled_chunks for i in c["seg_ids"] if i not in ad]
    safe, cat, stance, framing = set(), defaultdict(set), defaultdict(set), defaultdict(set)
    for c in labelled_chunks:
        l = labels[c["id"]]
        s = {i for i in l["safety_segments"] if i not in ad}
        safe |= s
        for k in l["categories"]:
            cat[k] |= s
        if s:
            stance[l["stance"]] |= s
            framing[l["framing"]] |= s
    nonad_all = [i for i in segs if i not in ad]
    text = " ".join(segs[i]["text"] for i in nonad_all)
    nw = max(1, len(text.split()))
    speech = dur(lab_ids)
    return dict(
        name=ep["name"], guid=ep["guid"], title=ep["title"], date=ep["date"], quarter=ep["quarter"],
        format=ep["format"], hosts=ep["hosts"], model=ep["model"],
        minutes=round(ep["duration"] / 60, 1), ad_minutes=round(dur(ad) / 60, 1),
        labelled=round(len(labelled_chunks) / max(1, len(ep["chunks"])), 3),
        speech_minutes=round(speech / 60, 2), safety_minutes=round(dur(safe) / 60, 2),
        safety_share=round(dur(safe) / speech, 4) if speech else None,
        cat_share={k: round(dur(cat[k]) / speech, 4) if speech else None for k in CATS},
        stance_minutes={k: round(dur(stance[k]) / 60, 2) for k in STANCES},
        framing_minutes={k: round(dur(framing[k]) / 60, 2) for k in ("host_opinion", "reported_news", "mixed")},
        lexicon_per_10k={k: round(len(p.findall(text)) * 1e4 / nw, 1) for k, p in LEX.items()},
        topics=Counter(t for c in labelled_chunks for t in labels[c["id"]]["topics"]).most_common(12),
        safety_summaries=[(round(segs[c["seg_ids"][0]]["start"]), labels[c["id"]]["summary"], labels[c["id"]]["stance"],
                           labels[c["id"]]["categories"])
                          for c in labelled_chunks if set(labels[c["id"]]["safety_segments"]) - ad],
        summaries=[(round(segs[c["seg_ids"][0]]["start"]), labels[c["id"]]["summary"]) for c in labelled_chunks])

def quarter_metrics(eps_m):
    allq = Counter(e["quarter"] for e in meta())
    byq = defaultdict(list)
    for e in eps_m:
        byq[e["quarter"]].append(e)
    out = []
    for q in sorted(allq):
        es = [e for e in byq.get(q, []) if e["labelled"] >= 0.95]
        sp = sum(e["speech_minutes"] for e in es)
        sf = sum(e["safety_minutes"] for e in es)
        out.append(dict(
            quarter=q, episodes=allq[q], transcribed=len(byq.get(q, [])), labelled=len(es),
            safety_share=round(sf / sp, 4) if sp else None,
            cat_share={k: round(sum(e["cat_share"][k] * e["speech_minutes"] for e in es) / sp, 4) if sp else None for k in CATS},
            stance_minutes={k: round(sum(e["stance_minutes"][k] for e in es), 1) for k in STANCES},
            safety_minutes_per_episode=round(sf / len(es), 1) if es else None,
            minutes_per_episode=round(sum(e["minutes"] for e in es) / len(es), 1) if es else None,
            lexicon_per_10k={k: round(sum(e["lexicon_per_10k"][k] for e in es) / len(es), 1) if es else None for k in LEX}))
    return out

def build():
    corpus = json.loads((DATA / "corpus.json").read_text())["episodes"]
    eps_m = [episode_metrics(e) for e in corpus]
    res = dict(episodes=eps_m, quarters=quarter_metrics(eps_m))
    tmp = DATA / "metrics.json.tmp"
    tmp.write_text(json.dumps(res))
    tmp.replace(DATA / "metrics.json")
    return res

if __name__ == "__main__":
    r = build()
    for q in r["quarters"]:
        if q["labelled"]:
            print(q["quarter"], q["labelled"], q["safety_share"], q["cat_share"])
