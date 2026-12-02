# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Every episode of the *Last Week in AI* podcast (RSS `https://rss.art19.com/last-week-in-ai`, 301 episodes,
2020-03 → 2026-11, ~350 h) transcribed locally with faster-whisper, labelled per ~75 s chunk by headless Claude,
and analysed. First analysis: how the hosts talk about AI safety and risk over time. A live site
(https://jca374.github.io/last-week-in-ai-analysis/, repo `JCA374/last-week-in-ai-analysis`, Pages from
`main:/docs`) shows progress, a log, quarter-by-quarter summaries, the safety charts and a podcast.

## Running pieces (systemd user units, started with `systemd-run --user --unit=... --same-dir`)

| unit | command | log |
|---|---|---|
| `lwai-transcribe` | `.venv/bin/python run.py --model base.en --threads 4 --order order.txt` | `run.log` |
| `lwai-worker` | `./worker.sh`: corpus → label (Claude Haiku) → aggregate → quarter summaries (Sonnet), every minute | `worker.log`, `worker.err` |
| `lwai-publish` | `./publish.sh --loop`: `site/build.py` → privacy grep → commit allowlist → push, every 15 min | `publish.log` |

Check: `systemctl --user status lwai-transcribe lwai-worker lwai-publish`. They run as their own units so they
show up under their own names in system monitors.

## Commands

```bash
.venv/bin/python run.py --model base.en --threads 4 --order order.txt   # resumable
.venv/bin/python run.py --limit 1                                       # test
cd analysis && ../.venv/bin/python corpus.py      # rebuild data/corpus.json (ads, hosts, chunks), prints per episode
cd analysis && ../.venv/bin/python label.py --max-batches 2             # label a few batches
.venv/bin/python journal.py insight|decision|note|podcast "title" "text" ["rejected"]   # add to the site log
./publish.sh                                       # publish once (the only git writer)
```

## How it works

- `run.py` reads the local `feed.xml` (`--refresh-feed` re-downloads it atomically), holds `run.lock` (one runner),
  keeps audio (`--delete-audio` to opt in), writes `transcripts/<name>.txt` then `<name>.json` (segments with
  logprob, no_speech_prob, compression_ratio; GUID, audio hash, settings). Done = both files exist and the JSON parses.
- `order.txt` (`analysis/make_order.py`, seed 2026): coarse to fine, one episode per quarter per round, quarters in
  bit-reversed order, weekly news first.
- `analysis/corpus.py`: ad mask = sponsor regex + 5-grams shared by 4+ episodes + everything before the show's
  greeting if ads precede it (pre-roll); Claude's `ad_segments` are added later. Bump `AD_VERSION` on changes.
- `analysis/label.py`: `claude -p --model claude-haiku-4-5-20251001 --tools "" --setting-sources "" --json-schema`,
  20 chunks per call, cache `data/labels/<guid>.jsonl` keyed by hash(text, model, rubric, schema). Changing
  `RUBRIC`/`SCHEMA` invalidates the cache (re-labels everything, ~1000 calls).
- `analysis/aggregate.py`: safety share = seconds of non-ad speech in safety segments / non-ad speech seconds.
- `analysis/summarize.py`: quarter cards, rewritten at coverage milestones first / half / complete.
- `analysis/estimate.py`: the headline numbers. Free TF-IDF classifier on every chunk (cross-fitted) + frozen random
  sample of 50 chunks per quarter labelled by Claude (`data/sample.json`, seed 2026) -> difference estimator with
  SE and 95% CI -> `data/estimates.json` -> tab "The finding" (`docs/trend.html`). Full-episode labelling is paused
  (`PAUSE_CLAUDE`); its labels only train the classifier.
- Site: hand-written pages in `docs/` + `docs/app.js`; data in `docs/data/*.json` from `site/build.py`.
  Podcast: `project-podcast` skill (`podcast.conf`); run its publish.sh under `flock publish.lock` so only one git
  writer runs at a time.

## Gotchas

- Audio is decoded with an `ffmpeg` subprocess, not faster-whisper's PyAV decoder (the pip PyAV fails with
  `open() got an unexpected keyword argument 'metadata_errors'`).
- CPU: i5-8250U, 4 cores / 8 threads, no GPU, 7 GB RAM. 4 threads beats 8. base.en ≈ 14× real time, small.en ≈ 5.4×
  (`bench/results.md`).
- Art19 inserts **current (2026) ads into old episodes**, 3–5 min, full of "guardrails/governance/evals" wording.
  The MP3 is 168–299 s longer than the feed's `itunes:duration`; that gap is a check on the ad mask.
- Never push audio or full transcripts (copyright); `.gitignore` and the `publish.sh` allowlist keep them out.
  `publish.sh` refuses to push if a published file contains `$USER` or `$HOME`.
- `systemd` units have no nvm PATH: `worker.sh` adds the nvm bin dir so `claude` is found.
- Never edit `worker.log`/`run.log` in place (`sed -i`): the running unit keeps writing to the old, deleted file.
  Restart the unit after any such edit.
- Labelling stops at 90% of the 5-hour Claude session usage (`analysis/llm.py`, `data/claude_usage.json`);
  Gemini quota state is in `data/gemini_quota.json`.

## State (2026-12-02)

- All 301 episodes transcribed; the three systemd units are stopped (the site is static now; run `./publish.sh` by
  hand after changes). Claude labelling is paused (`PAUSE_CLAUDE`).
- Hand check: private Artifact https://claude.ai/artifact/LwK3ZUJH3R1WTfWuVWHxFA (db collection `answers`, docs
  `m01`..`m50`, fields `amount` 0/.25/.5/.75/1 and `cats`). The key (which chunk each item is, in-context and
  out-of-context codings) is `data/handcheck_key.json`; 25 items before ChatGPT, 25 after, from the 360
  double-coded minutes. Not in git (transcript text).
- `analysis/examples.py` -> Safety & risk tab (per-quarter paraphrases of sampled risk minutes).
