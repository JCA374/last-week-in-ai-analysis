"""Label transcript chunks with headless Claude (claude -p, Haiku, no tools, JSON schema).
Each call gets ~20 consecutive chunks of one episode; results are cached in data/labels/<guid>.jsonl,
one line per batch, keyed by a hash of (input text, ad-mask version, model, rubric, schema), so a
re-run never pays twice. Usage: label.py [--max-batches N] [--jobs 3] [--only NAME]"""
import argparse, hashlib, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from corpus import DATA, segments
from llm import Paused, ask, claude_ok, gemini_ok

MODEL = "claude-haiku-4-5-20251001"
GEMINI = ("gemini-3.8-flash-low", False)   # best agreement with the Opus reference, no Claude usage (model_eval.py)
HAIKU = (MODEL, False)                      # when Gemini is out of quota: cheapest Claude setup that matched
HAIKU_THINK = (MODEL, True)                 # unsure batches (sparse segment marking) and failures
SPARSE_LIMIT = {"gemini": 4, "claude": 2}   # sparse chunks per batch of 20 that count as "unsure" (see model_eval)
BATCH = 20
CATS = ["x_risk", "alignment_research", "misuse_security", "societal_harms", "governance_policy"]
RUBRIC = """You label passages of the AI news podcast "Last Week in AI" (earlier name "Skynet Today") for a study of how the
hosts talk about AI SAFETY AND RISK over time. Each passage (chunk) is ~1 minute; lines are "[segment id] text".
The transcript is automatic speech recognition, so names may be misspelled. No speaker labels.

For EVERY chunk return:
- ad_segments: ids of segments that are advertising / sponsor reads / show promos (not news about companies).
- safety_segments: ids of segments where the talk is about risks, harms or safety of AI, or about governing them:
  * x_risk: catastrophic or existential risk, loss of control, rogue/superintelligent AI, p(doom), AGI risk
  * alignment_research: technical safety work: alignment, RLHF-as-safety, interpretability, evals, red-teaming,
    jailbreaks, reward hacking, deception/scheming, model welfare, safety cases
  * misuse_security: bio/chem/cyber weapons, military AI, deepfakes, fraud, disinformation, model theft, security
  * societal_harms: bias, fairness, privacy, surveillance, facial recognition, jobs, copyright, mental health,
    misinformation effects, self-driving accidents, concentration of power
  * governance_policy: laws, regulation, executive orders, safety institutes, lab safety policies, export controls,
    lawsuits about AI harms, international agreements
  Plain capability/product/business/research news WITHOUT a risk or safety angle is NOT safety. In particular,
  research on what models can or cannot do (reasoning failures, generalization, benchmarks, hallucination as a
  quality issue) is NOT safety unless the hosts frame it as a risk, harm or safety problem. Antitrust and
  business-deal regulation counts as governance_policy only when it concerns AI risks or harms.
- categories: the subset of the five categories above present in safety_segments (empty if none).
- stance (only meaningful if safety_segments is non-empty, else "none"): how the HOSTS position themselves:
  "concerned" (treat the risk as real/important), "balanced", "skeptical" (downplay the risk, call it hype),
  "neutral_report" (just report the news without a view).
- framing: "host_opinion", "reported_news", "mixed" or "none" (no safety content).
- topics: 1-3 short lowercase tags for what the chunk is about (e.g. "gpt-4 launch", "eu ai act", "robotics").
- summary: one sentence (max 25 words) saying what is discussed.
Return exactly one entry per chunk id given, in order."""

SCHEMA = {"type": "object", "properties": {"chunks": {"type": "array", "items": {
    "type": "object", "properties": {
        "chunk_id": {"type": "string"},
        "ad_segments": {"type": "array", "items": {"type": "integer"}},
        "safety_segments": {"type": "array", "items": {"type": "integer"}},
        "categories": {"type": "array", "items": {"type": "string", "enum": CATS}},
        "stance": {"type": "string", "enum": ["concerned", "balanced", "skeptical", "neutral_report", "none"]},
        "framing": {"type": "string", "enum": ["host_opinion", "reported_news", "mixed", "none"]},
        "topics": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"}},
    "required": ["chunk_id", "ad_segments", "safety_segments", "categories", "stance", "framing", "topics", "summary"]}}},
    "required": ["chunks"]}

def text_for(ep, part, segs=None):
    segs = segs or {s["id"]: s for s in segments(ep["name"])}
    return f"Episode: {ep['title']} ({ep['date']})\n\n" + "\n\n".join(
        f"=== chunk {c['id']} ===\n" + "\n".join(f"[{j}] {segs[j]['text']}" for j in c["seg_ids"]) for c in part)

def complete(ep, part, text, model, thinking):
    """Label a batch; chunks the model leaves out are asked for again on their own (up to twice)."""
    out, stats = call(text, part, model=model, thinking=thinking, allow_missing=True)
    for _ in range(2):
        got = {c["chunk_id"] for c in out}
        miss = [c for c in part if c["id"] not in got]
        if not miss:
            break
        more, _ = call(text_for(ep, miss), miss, model=model, thinking=thinking, allow_missing=True)
        out += more
    by = {c["chunk_id"]: c for c in out}
    if len(by) < len(part):
        raise RuntimeError(f"{len(part) - len(by)} chunks still missing")
    return [by[c["id"]] for c in part], stats

def batches(ep):
    segs = {s["id"]: s for s in segments(ep["name"])}
    ch = ep["chunks"]
    for i in range(0, len(ch), BATCH):
        part = ch[i:i + BATCH]
        text = text_for(ep, part, segs)
        key = hashlib.sha1(json.dumps([text, RUBRIC, SCHEMA]).encode()).hexdigest()[:16]
        yield key, part, text

def old_key(text):
    """Cache key used before the model became a per-batch choice (labels made then stay valid)."""
    return hashlib.sha1(json.dumps([text, MODEL, RUBRIC, SCHEMA]).encode()).hexdigest()[:16]

def cache_path(ep):
    return DATA / "labels" / f"{ep['guid'].replace('/', '_')}.jsonl"

def cached_keys(ep):
    p = cache_path(ep)
    return {json.loads(l)["key"] for l in p.read_text().splitlines()} if p.exists() else set()

def call(text, part, model=MODEL, thinking=True, allow_missing=False):
    d, stats = ask(RUBRIC + "\n\n" + text, SCHEMA, model, thinking)
    out = d["chunks"]
    want = [c["id"] for c in part]
    if [c["chunk_id"] for c in out] != want:
        by = {c["chunk_id"]: c for c in out}
        if allow_missing:  # ids the model garbled are dropped and asked for again by complete()
            by = {k: v for k, v in by.items() if k in set(want)}
        if allow_missing and by:
            want = [w for w in want if w in by]
            part = [p for p in part if p["id"] in by]
        elif set(by) != set(want):
            raise RuntimeError(f"chunk ids mismatch: got {len(by)} want {len(want)}")
        out = [by[w] for w in want]
    for c, p in zip(out, part):  # keep only segment ids that belong to the chunk
        ok = set(p["seg_ids"])
        c["ad_segments"] = [i for i in c["ad_segments"] if i in ok]
        c["safety_segments"] = [i for i in c["safety_segments"] if i in ok]
    return out, stats

def todo(episodes, only=None):
    for ep in episodes:
        if only and only not in ep["name"]:
            continue
        have = cached_keys(ep)
        for key, part, text in batches(ep):
            if key not in have and old_key(text) not in have:
                yield ep, key, part, text

def sparse(out, part):
    """Chunks that have safety categories but fewer than a third of their segments marked: the no-thinking
    model sometimes marks one segment per passage instead of all of them (seen in the model eval)."""
    n = {p["id"]: len(p["seg_ids"]) for p in part}
    return sum(1 for c in out if c["categories"] and len(c["safety_segments"]) < n[c["chunk_id"]] / 3)

def run(job):
    ep, key, part, text = job
    err = None
    chain = ([GEMINI] if gemini_ok() else []) + [HAIKU, HAIKU_THINK]
    for model, thinking in chain:
        try:
            out, stats = complete(ep, part, text, model, thinking)
            n = sparse(out, part)
            if n >= SPARSE_LIMIT[model.split("-")[0]] and (model, thinking) != chain[-1]:
                err = f"{model}: {n} sparse chunks"
                continue  # unsure: try the next model
            if (model, thinking) != chain[0]:
                stats["escalated"] = True
            rec = dict(key=key, t=time.strftime("%Y-%m-%dT%H:%M:%S"), **stats, chunks=out)
            with open(cache_path(ep), "a") as f:
                f.write(json.dumps(rec) + "\n")
            return f"ok {ep['name'][:50]} {len(part)} chunks {stats['model']}{' (escalated)' if stats.get('escalated') else ''} {stats['seconds']}s"
        except Paused as ex:
            if model.startswith("gemini"):
                continue
            return f"PAUSED {ex}"
        except Exception as ex:  # noqa: BLE001 - next model, then reported
            err = ex
            time.sleep(5)
    return f"FAIL {ep['name'][:50]}: {err}"

def load_labels(ep):
    """chunk id -> label dict, for the current batching of this episode (stale cache lines ignored)."""
    p = cache_path(ep)
    if not p.exists():
        return {}
    keys = {k for k, _, _ in batches(ep)} | {old_key(t) for _, _, t in batches(ep)}
    out = {}
    for l in p.read_text().splitlines():
        rec = json.loads(l)
        if rec["key"] in keys:
            out.update({c["chunk_id"]: c for c in rec["chunks"]})
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batches", type=int, default=10**9)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only")
    a = ap.parse_args()
    (DATA / "labels").mkdir(parents=True, exist_ok=True)
    eps = json.loads((DATA / "corpus.json").read_text())["episodes"]
    order = [l.strip() for l in (DATA.parent / "order.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    rank = {n: i for i, n in enumerate(order)}
    eps.sort(key=lambda e: rank.get(e["name"], len(rank)))  # same coarse-to-fine order as transcription
    jobs = []
    for j in todo(eps, a.only):
        jobs.append(j)
        if len(jobs) >= a.max_batches:
            break
    print(f"{len(jobs)} batches to label", flush=True)
    if not claude_ok() and not gemini_ok():
        sys.exit(0)
    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)
