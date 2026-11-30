# Last Week in AI, analysed

**🌐 Live site: https://jca374.github.io/last-week-in-ai-analysis/**

Every episode of the *Last Week in AI* podcast (301 episodes, 2020–2026, ~350 h) transcribed locally with
faster-whisper, labelled minute by minute with Claude, and analysed. First question: how do the hosts talk about
AI safety and risk, and how has that changed over time? The site updates every 15 minutes while the work runs.

Audio and transcripts are not in this repo; only code, aggregates and paraphrased summaries.

| file | what |
|---|---|
| `run.py` | download + transcribe (resumable, `--order order.txt`) |
| `analysis/corpus.py` | ad removal, hosts, ~75 s chunks |
| `analysis/label.py` | Claude labels per chunk (cached) |
| `analysis/aggregate.py` | safety metrics per episode and quarter |
| `analysis/summarize.py` | "where they were at" card per quarter |
| `site/build.py`, `docs/` | the website |
| `worker.sh`, `publish.sh` | the two background loops |
