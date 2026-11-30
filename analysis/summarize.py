"""Write a "where they are at" summary per quarter with headless Claude (Sonnet), from the chunk summaries
and labels of that quarter's labelled episodes. Re-written only when the quarter reaches a new coverage
milestone (1 episode, >= 50 %, 100 %) -> data/quarters/<quarter>.json."""
import json, time
from corpus import DATA
from llm import Paused, ask, gemini_ok

MODEL = "gemini-4-hydrogen-medium"  # Gemini when it has quota (keeps Claude usage free) ...
FALLBACK = "claude-sonnet-5"         # ... else Sonnet without thinking: published prose, ~80 calls in total
SCHEMA = {"type": "object", "properties": {
    "headline": {"type": "string"},
    "where_they_are": {"type": "string"},
    "top_stories": {"type": "array", "items": {"type": "string"}},
    "safety_take": {"type": "string"},
    "change_vs_previous": {"type": "string"},
    "mood": {"type": "string"}},
    "required": ["headline", "where_they_are", "top_stories", "safety_take", "change_vs_previous", "mood"]}
PROMPT = """You write one card of a timeline of the AI news podcast "Last Week in AI" (2020-2026), from machine-made
one-line summaries of every minute of the episodes in one quarter. Coverage: {cov}. If coverage is partial, say
"in the episodes so far" and don't generalise beyond them.
Write in plain English, past tense, no hype. Never quote verbatim; paraphrase. Fields:
- headline: max 12 words, what defined this quarter for the show.
- where_they_are: 3-5 sentences: what the hosts were covering and how they saw the state of AI then.
- top_stories: 3-6 short items.
- safety_take: 2-4 sentences on how they talked about AI safety and risk: how much, which kinds
  (existential, alignment research, misuse, societal harms, policy), and their stance. Use the numbers given.
- change_vs_previous: 1-2 sentences vs the previous quarter's headline (given below, may be empty).
- mood: 2-4 words.

Quarter: {q}. Safety share of non-ad talk: {share}. Category shares: {cats}. Stance minutes: {stance}.
Previous quarter's headline: {prev}

{body}"""

def milestone(q):
    if not q["labelled"]:
        return None
    if q["labelled"] >= q["episodes"]:
        return "complete"
    return "half" if q["labelled"] * 2 >= q["episodes"] else "first"

def run(max_calls=4):
    m = json.loads((DATA / "metrics.json").read_text())
    out_dir = DATA / "quarters"
    out_dir.mkdir(exist_ok=True)
    eps = {}
    for e in m["episodes"]:
        if e["labelled"] >= 0.95:
            eps.setdefault(e["quarter"], []).append(e)
    prev, calls = "", 0
    for q in m["quarters"]:
        ms = milestone(q)
        path = out_dir / f"{q['quarter']}.json"
        old = json.loads(path.read_text()) if path.exists() else None
        if ms and (not old or old["milestone"] != ms or old["labelled"] < q["labelled"] and ms == "complete") and calls < max_calls:
            body = "\n\n".join(
                f"## {e['date']} {e['title']} ({e['format']}; hosts heard: {', '.join(e['hosts']) or 'unknown'})\n"
                + "\n".join(f"- {s}" for _, s in e["summaries"]) for e in sorted(eps[q["quarter"]], key=lambda e: e["date"]))
            cov = f"{q['labelled']} of {q['episodes']} episodes"
            prompt = PROMPT.format(cov=cov, q=q["quarter"], share=q["safety_share"], cats=q["cat_share"],
                                   stance=q["stance_minutes"], prev=prev, body=body)
            calls += 1
            try:
                model = MODEL if gemini_ok() else FALLBACK
                out, stats = ask(prompt, SCHEMA, model, thinking=False, timeout=900)
            except Paused:  # Claude usage at the limit: try again after the window resets
                return
            except Exception as ex:  # noqa: BLE001 - logged, retried next round
                print(f"FAIL summary {q['quarter']}: {str(ex)[:200]}", flush=True)
                continue
            rec = dict(quarter=q["quarter"], milestone=ms, labelled=q["labelled"], episodes=q["episodes"],
                       model=stats["model"], t=time.strftime("%Y-%m-%dT%H:%M:%S"), cost_usd=stats["cost_usd"], **out)
            path.write_text(json.dumps(rec))
            print(f"summary {q['quarter']} ({cov}): {out['headline']}", flush=True)
            old = rec
        if old:
            prev = old["headline"]

if __name__ == "__main__":
    run()
