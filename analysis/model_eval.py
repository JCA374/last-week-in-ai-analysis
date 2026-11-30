"""Is a cheap labeller good enough? Label one fixed, stratified sample of chunks with several model setups and
compare each against a reference (the strongest model), per era. Also tests whether disagreement between two
cheap runs flags the chunks the cheap model gets wrong (the "unsure" signal for escalating to a better model).

Usage: model_eval.py plan            # show the sample and the calls it would make, no Claude calls
       model_eval.py run [--only NAME]  # run (cached in data/model_eval/<setup>.json), then report
       model_eval.py report          # compare what has run -> data/model_eval/report.json"""
import json, random, sys
from collections import defaultdict
from corpus import DATA, segments
from label import RUBRIC, SCHEMA, call, load_labels

N_PER_CELL = 25          # chunks per (era, Haiku said safety / not) cell -> 100 chunks
BATCH = 25
SETUPS = {               # name: (model, thinking)
    "reference": ("claude-opus-5-5", True),
    "sonnet": ("claude-sonnet-5", False),
    "haiku": ("claude-haiku-4-5-20251001", False),
    "haiku_2": ("claude-haiku-4-5-20251001", False),
    "haiku_think": ("claude-haiku-4-5-20251001", True),
    "gemini_flash_low": ("gemini-3.8-flash-low", False),
    "gemini_flash_low_2": ("gemini-3.8-flash-low", False),
    "gemini_flash_high": ("gemini-3.8-flash-high", False),
    "gemini_hydrogen_low": ("gemini-4-hydrogen-low", False),
}
OUT = DATA / "model_eval"

def era(q):
    return "before ChatGPT" if q < "2022-Q4" else "after ChatGPT"

def sample():
    eps = json.loads((DATA / "corpus.json").read_text())["episodes"]
    frozen = OUT / "sample.json"
    if frozen.exists():  # the sample is fixed once drawn, so every setup is judged on the same chunks
        ids = json.loads(frozen.read_text())
        by = {c["id"]: (e, c) for e in eps for c in e["chunks"]}
        return [by[i] for i in ids if i in by], {}
    cells = defaultdict(list)
    for e in eps:
        L = load_labels(e)
        for c in e["chunks"]:
            if c["id"] in L:
                safe = bool(set(L[c["id"]]["safety_segments"]) - set(L[c["id"]]["ad_segments"]))
                cells[(era(e["quarter"]), safe)].append((e, c))
    rng = random.Random(7)
    out = []
    for k in sorted(cells):
        out += rng.sample(cells[k], min(N_PER_CELL, len(cells[k])))
    OUT.mkdir(parents=True, exist_ok=True)
    frozen.write_text(json.dumps([c["id"] for _, c in out]))
    return out, {f"{k[0]} / {'safety' if k[1] else 'not'}": len(v) for k, v in cells.items()}

def batches(items):
    # chunks may come from different episodes: the header names each chunk's episode
    for i in range(0, len(items), BATCH):
        part = items[i:i + BATCH]
        blocks = []
        for e, c in part:
            segs = {s["id"]: s for s in segments(e["name"])}
            blocks.append(f"=== chunk {c['id']} (episode: {e['title']}, {e['date']}) ===\n"
                          + "\n".join(f"[{j}] {segs[j]['text']}" for j in c["seg_ids"]))
        yield [c for _, c in part], "Chunks from several episodes, in random order.\n\n" + "\n\n".join(blocks)

def run(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    items, _ = sample()
    for name, (model, thinking) in SETUPS.items():
        if only and name != only:
            continue
        path = OUT / f"{name}.json"
        res = json.loads(path.read_text()) if path.exists() else {"labels": {}, "stats": []}
        for attempt in range(3):
            todo = [(e, c) for e, c in items if c["id"] not in res["labels"]]
            for part, text in batches(todo):
                try:
                    out, stats = call(text, part, model=model, thinking=thinking, allow_missing=True)
                except Exception as ex:  # noqa: BLE001 - retried on the next attempt
                    print(f"{name}: batch failed: {ex}", flush=True)
                    continue
                res["labels"].update({c["chunk_id"]: c for c in out})
                res["stats"].append(dict(stats, chunks=len(out)))
                path.write_text(json.dumps(res))
                print(f"{name}: {len(res['labels'])}/{len(items)} chunks, {stats}", flush=True)

def secs(e, ids):
    segs = {s["id"]: s for s in segments(e["name"])}
    return sum(segs[i]["end"] - segs[i]["start"] for i in ids)

def report():
    items, _ = sample()
    runs = {n: json.loads((OUT / f"{n}.json").read_text()) for n in SETUPS if (OUT / f"{n}.json").exists()}
    if "reference" not in runs:
        sys.exit("run the reference first")
    ref = runs["reference"]["labels"]
    rep = {}
    for name, r in runs.items():
        lab = r["labels"]
        by_era = defaultdict(lambda: defaultdict(float))
        for e, c in items:
            if c["id"] not in lab or c["id"] not in ref:
                continue
            a, b = lab[c["id"]], ref[c["id"]]
            sa = set(a["safety_segments"]) - set(a["ad_segments"])
            sb = set(b["safety_segments"]) - set(b["ad_segments"])
            for g in (era(e["quarter"]), "all"):
                d = by_era[g]
                d["n"] += 1
                d["tp_s"] += secs(e, sa & sb); d["fp_s"] += secs(e, sa - sb); d["fn_s"] += secs(e, sb - sa)
                d["chunk_agree"] += bool(sa) == bool(sb)
                if sa and sb:
                    d["both"] += 1
                    d["stance_agree"] += a["stance"] == b["stance"]
                    ca, cb = set(a["categories"]), set(b["categories"])
                    d["cat_jaccard"] += len(ca & cb) / max(1, len(ca | cb))
        res = {}
        for g, d in by_era.items():
            p = d["tp_s"] / max(1e-9, d["tp_s"] + d["fp_s"]); rc = d["tp_s"] / max(1e-9, d["tp_s"] + d["fn_s"])
            res[g] = dict(n=int(d["n"]), chunk_agreement=round(d["chunk_agree"] / d["n"], 3),
                          seconds_precision=round(p, 3), seconds_recall=round(rc, 3),
                          seconds_f1=round(2 * p * rc / max(1e-9, p + rc), 3),
                          safety_seconds_ratio=round((d["tp_s"] + d["fp_s"]) / max(1e-9, d["tp_s"] + d["fn_s"]), 3),
                          stance_agreement=round(d["stance_agree"] / max(1, d["both"]), 3),
                          category_jaccard=round(d["cat_jaccard"] / max(1, d["both"]), 3))
        st = r["stats"]
        res["cost"] = dict(calls=len(st), usd_per_100_chunks=round(sum(s["cost_usd"] or 0 for s in st) * 100 / max(1, len(lab)), 3),
                           out_tokens_per_call=round(sum(s["out_tokens"] for s in st) / max(1, len(st))))
        rep[name] = res
    # does haiku vs haiku_2 disagreement flag haiku's errors against the reference?
    if "haiku" in runs and "haiku_2" in runs:
        h1, h2 = runs["haiku"]["labels"], runs["haiku_2"]["labels"]
        flag = wrong = both = 0
        for _, c in items:
            i = c["id"]
            if i in h1 and i in h2 and i in ref:
                s1, s2, sr = (bool(set(x[i]["safety_segments"]) - set(x[i]["ad_segments"])) for x in (h1, h2, ref))
                f, w = s1 != s2, s1 != sr
                flag += f; wrong += w; both += f and w
        rep["escalation"] = dict(flagged=flag, haiku_wrong=wrong, wrong_and_flagged=both,
                                 note="share of Haiku's errors caught by escalating only the chunks where two Haiku runs disagree")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan":
        items, cells = sample()
        print("labelled chunks per cell:", cells)
        print(f"sample: {len(items)} chunks -> {-(-len(items) // BATCH)} calls per setup, setups: {list(SETUPS)}")
    elif cmd == "run":
        run(sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--only" else None)
        report()
    else:
        report()
