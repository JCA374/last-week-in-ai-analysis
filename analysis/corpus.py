"""Build data/corpus.json from the finished transcripts: per episode the metadata, a heuristic ad mask,
hosts found in the intro, and ~60-90 s chunks (segment ids) that the labeller sends to Claude.
The Claude labels add a second ad mask; the final ad mask is the union of both."""
import json, re
from collections import Counter, defaultdict
from feedmeta import meta, ROOT

TR = ROOT / "transcripts"
DATA = ROOT / "data"
AD_VERSION = 3

AD_PAT = re.compile(
    r"(supported by|sponsored by|brought to you by|thank(s| you)? .{0,30}for sponsoring|our sponsor|"
    r"promo code|free trial|no credit card|sign up (today|now|at)|get started (today|at)|"
    r"(dot|\.) ?com( slash|/)|\bvisit [a-z0-9-]+(\.| dot )(com|ai|io)|terms apply|"
    r"\bad[- ]free\b|ad choices|listener[s]? get|limited time offer)", re.I)
GREETING = re.compile(r"(hello|hi|welcome)\b.{0,40}\b(welcome|last week in ai|skynet today|let's talk ai)|"
                      r"welcome (back )?to (the )?(last week in ai|skynet|let's talk)", re.I)
HOSTS = {"Andrey": r"\bandr[eé]([iy])?\b|kurenkov|krenkov", "Sharon": r"sharon", "Jeremie": r"jerem(ie|y)",
         "Daniel": r"daniel", "Gavin": r"gavin"}

def words(t):
    return re.findall(r"[a-z0-9']+", t.lower())

def shingles(t, n=5):
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

def load_done():
    eps = []
    for e in meta():
        js = TR / f"{e['name']}.json"
        if js.exists() and (TR / f"{e['name']}.txt").exists():
            try:
                rec = json.loads(js.read_text())
            except ValueError:
                continue
            eps.append({**e, "duration": rec["duration"], "segments": rec["segments"], "settings": rec["settings"]})
    return eps

def ad_mask(eps):
    """Segment ids per episode flagged as ads: sponsor phrases, or mostly made of 5-grams that occur in
    3+ other episodes (the same inserted ad in many episodes), then short gaps between ad segments filled."""
    df = Counter()
    sh = {}
    for e in eps:
        sh[e["guid"]] = [shingles(s["text"]) for s in e["segments"]]
        for g in set().union(*sh[e["guid"]]) if sh[e["guid"]] else set():
            df[g] += 1
    masks = {}
    for e in eps:
        segs = e["segments"]
        pat = [bool(AD_PAT.search(s["text"])) for s in segs]
        flag = [p or (len(g) >= 4 and sum(df[x] >= 4 for x in g) / len(g) >= 0.6) for p, g in zip(pat, sh[e["guid"]])]
        # fill gaps of <= 3 segments between flagged segments, if within 45 s
        idx = [i for i, f in enumerate(flag) if f]
        for a, b in zip(idx, idx[1:]):
            if 1 < b - a <= 4 and segs[b]["start"] - segs[a]["end"] < 45:
                for i in range(a, b):
                    flag[i] = True
        # keep runs of >= 2 segments that contain a sponsor phrase: repeated text alone is often the show's own
        # intro/outro, and a lone "dot com" is often the hosts talking
        keep, run = set(), []
        for i, f in enumerate(flag + [False]):
            if f:
                run.append(i)
            else:
                if len(run) >= 2 and any(pat[j] for j in run):
                    keep.update(run)
                run = []
        # pre-roll: if a sponsor phrase comes before the show's greeting (first 10 min), everything before it is ad
        for i, seg in enumerate(segs):
            if seg["start"] > 600:
                break
            if GREETING.search(seg["text"]):
                if any(pat[:i]):
                    keep.update(range(i))
                keep -= set(range(i, i + 1))
                break
        masks[e["guid"]] = sorted(keep)
    return masks

def hosts_of(e, ad):
    """Names said in the first 3 minutes of non-ad speech (the intro)."""
    segs = [s for s in e["segments"] if s["id"] not in ad]
    if not segs:
        return []
    t0 = segs[0]["start"]
    intro = " ".join(s["text"] for s in segs if s["start"] < t0 + 180).lower()
    return [h for h, p in HOSTS.items() if re.search(p, intro)]

def chunks_of(e, lo=60, hi=90):
    out, cur = [], []
    for s in e["segments"]:
        cur.append(s)
        span = cur[-1]["end"] - cur[0]["start"]
        if span >= hi or (span >= lo and s["text"].rstrip().endswith((".", "?", "!"))):
            out.append(cur); cur = []
    if cur:
        if out and cur[-1]["end"] - cur[0]["start"] < 20:
            out[-1] += cur
        else:
            out.append(cur)
    return [dict(id=f"{e['guid']}:{i}", seg_ids=[s["id"] for s in c], start=c[0]["start"], end=c[-1]["end"])
            for i, c in enumerate(out)]

def build():
    eps = load_done()
    masks = ad_mask(eps)
    out = []
    for e in eps:
        ad = set(masks[e["guid"]])
        speech = sum(s["end"] - s["start"] for s in e["segments"])
        out.append(dict(
            {k: e[k] for k in ("name", "guid", "title", "date", "quarter", "format", "number", "feed_seconds", "duration")},
            model=e["settings"]["model"], ad_segments=sorted(ad), hosts=hosts_of(e, ad),
            speech_seconds=round(speech, 1),
            ad_seconds=round(sum(s["end"] - s["start"] for s in e["segments"] if s["id"] in ad), 1),
            words=sum(len(s["text"].split()) for s in e["segments"]),
            chunks=chunks_of(e)))
    DATA.mkdir(exist_ok=True)
    tmp = DATA / "corpus.json.tmp"
    tmp.write_text(json.dumps(dict(ad_version=AD_VERSION, episodes=out)))
    tmp.replace(DATA / "corpus.json")
    return out

def segments(name):
    return json.loads((TR / f"{name}.json").read_text())["segments"]

if __name__ == "__main__":
    eps = build()
    for e in eps:
        print(f"{e['date']} {e['format']:11s} {len(e['chunks']):4d} chunks  ad {e['ad_seconds']/60:4.1f} min "
              f"(feed diff {(e['duration'] - e['feed_seconds'])/60:4.1f})  hosts {e['hosts']}  {e['title'][:50]}")
