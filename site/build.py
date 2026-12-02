"""Write the site's data files (docs/data/*.json) from run.log, worker.log, the journal and data/.
Only aggregates, paraphrased one-line summaries and timestamps are published: no audio, no transcripts."""
import json, re, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from feedmeta import meta  # noqa: E402

DOCS = ROOT / "docs"
OUT = DOCS / "data"
DONE = re.compile(r"\[(\d+)/(\d+)\] done (\S+): (\d+) min audio in ([\d.]+) min \(([\d.]+)x\)")

def jload(p, default):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default

def transcription_status(feed):
    done = {p.stem for p in (ROOT / "transcripts").glob("*.json")}
    by_name = {e["name"]: e for e in feed}
    total_min = sum(e["feed_seconds"] for e in feed) / 60
    done_min = sum(by_name[n]["feed_seconds"] for n in done if n in by_name) / 60
    log = (ROOT / "run.log").read_text().splitlines() if (ROOT / "run.log").exists() else []
    finished = [m for m in map(DONE.search, log) if m]
    speeds = [float(m.group(6)) for m in finished[-10:]]
    speed = sum(speeds) / len(speeds) if speeds else None
    current = None
    for line in reversed(log):
        m = re.search(r"\] start (\S+)", line)
        if m:
            current = m.group(1) if m.group(1) not in done else None
            break
    remaining_min = total_min - done_min
    eta_h = remaining_min / speed / 60 if speed else None
    cur = by_name.get(current) if current else None
    return dict(episodes_total=len(feed), episodes_done=len(done & set(by_name)),
                audio_hours_total=round(total_min / 60, 1), audio_hours_done=round(done_min / 60, 1),
                speed_x=round(speed, 1) if speed else None, eta_hours=round(eta_h, 1) if eta_h else None,
                current=dict(title=cur["title"], date=cur["date"]) if cur else None,
                model=jload(ROOT / "bench" / "chosen.json", {}).get("model", "base.en"))

def events(feed):
    by_name = {e["name"]: e for e in feed}
    out = []
    for p in (ROOT / "transcripts").glob("*.json"):
        try:
            rec = json.loads(p.read_text())
        except ValueError:
            continue
        e = by_name.get(p.stem)
        if e:
            out.append(dict(kind="transcribed", t=rec.get("finished"), title=f"Transcribed: {e['title']}",
                            text=f"{e['date']} ({e['format']}) · {rec['duration'] / 60:.0f} min of audio in "
                                 f"{rec['wall_seconds'] / 60:.1f} min ({rec['duration'] / max(1, rec['wall_seconds']):.1f}x real time)"))
    if (ROOT / "worker.log").exists():
        for line in (ROOT / "worker.log").read_text().splitlines()[-400:]:
            m = re.match(r"(\S+T\S+) (summary|FAIL|ok)\s*(.*)", line)
            if not m:
                continue
            t, kind, rest = m.groups()
            if kind == "summary":
                out.append(dict(kind="insight", t=t, title="New quarter summary", text=rest))
            elif kind == "FAIL":
                out.append(dict(kind="error", t=t, title="Labelling error", text=rest[:200]))
    for line in (ROOT / "journal.jsonl").read_text().splitlines() if (ROOT / "journal.jsonl").exists() else []:
        out.append(json.loads(line))
    out.sort(key=lambda x: x.get("t") or "", reverse=True)
    return out

def labelling_status(metrics):
    eps = metrics.get("episodes", [])
    full = sum(e["labelled"] >= 0.95 for e in eps)
    return dict(episodes_labelled=full, episodes_transcribed=len(eps))

def auto_insights(metrics):
    qs = [q for q in metrics.get("quarters", []) if q["labelled"] and q["safety_share"] is not None]
    if len(qs) < 2:
        return []
    out = []
    top = max(qs, key=lambda q: q["safety_share"])
    low = min(qs, key=lambda q: q["safety_share"])
    out.append(f"Most safety talk so far: {top['quarter']} ({top['safety_share'] * 100:.0f}% of non-ad talk, "
               f"{top['labelled']} of {top['episodes']} episodes labelled).")
    out.append(f"Least so far: {low['quarter']} ({low['safety_share'] * 100:.0f}%).")
    early = [q for q in qs if q["quarter"] < "2022-Q4"]
    late = [q for q in qs if q["quarter"] >= "2022-Q4"]
    if early and late:
        a = sum(q["safety_share"] for q in early) / len(early)
        b = sum(q["safety_share"] for q in late) / len(late)
        out.append(f"Average safety share before ChatGPT (to 2022-Q3): {a * 100:.0f}%; since: {b * 100:.0f}% "
                   f"(quarters labelled: {len(early)} before, {len(late)} after).")
        def mix(qq):
            from label import CATS
            return {k: sum((q["cat_share"][k] or 0) for q in qq) / len(qq) for k in CATS}
        ma, mb = mix(early), mix(late)
        ka, kb = max(ma, key=ma.get), max(mb, key=mb.get)
        out.append(f"Biggest safety category before ChatGPT: {ka.replace('_', ' ')}; since: {kb.replace('_', ' ')}.")
    return out

def main():
    feed = meta()
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = jload(ROOT / "data" / "metrics.json", {})
    quarters = []
    for q in metrics.get("quarters", []):
        s = jload(ROOT / "data" / "quarters" / f"{q['quarter']}.json", None)
        quarters.append(dict(q, summary=s))
    eps = [{k: e[k] for k in ("title", "date", "quarter", "format", "hosts", "minutes", "ad_minutes", "labelled",
                               "speech_minutes", "safety_minutes", "safety_share", "cat_share", "stance_minutes",
                               "framing_minutes", "lexicon_per_10k", "topics", "safety_summaries")}
           for e in metrics.get("episodes", [])]
    status = dict(updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                  transcription=transcription_status(feed), labelling=labelling_status(metrics),
                  quarters_total=len({e["quarter"] for e in feed}),
                  quarters_with_summary=sum(1 for q in quarters if q["summary"]),
                  worker_alive=(ROOT / "worker.log").exists() and time.time() - (ROOT / "worker.log").stat().st_mtime < 900,
                  insights=auto_insights(metrics),
                  podcast=jload(DOCS / "data" / "podcast.json", {}).get("episodes", [])[:1])
    est = jload(ROOT / "data" / "estimates.json", None)
    if est:
        (OUT / "estimates.json").write_text(json.dumps(est))
    method = dict(classifier=jload(ROOT / "data" / "method.json", None), context=jload(ROOT / "data" / "context_effect.json", None),
                  model_eval=jload(ROOT / "data" / "model_eval" / "report.json", None))
    (OUT / "method.json").write_text(json.dumps(method))
    ex = jload(ROOT / "data" / "examples.json", None)
    if ex:
        (OUT / "examples.json").write_text(json.dumps(ex))
    for name, obj in (("status", status), ("quarters", quarters), ("episodes", eps), ("log", events(feed)[:500])):
        (OUT / f"{name}.json").write_text(json.dumps(obj))
    return status

if __name__ == "__main__":
    s = main()
    print(json.dumps(s["transcription"]))
