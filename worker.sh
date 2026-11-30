#!/bin/bash
# Analysis worker: every minute, rebuild the corpus from finished transcripts, label new chunks with Claude,
# update metrics and quarter summaries. Runs beside Whisper with low priority. Log: worker.log
cd "$(dirname "$0")/analysis" || exit 1
PY=../.venv/bin/python
export PATH="$(dirname "$(ls -d "$HOME"/.nvm/versions/node/*/bin/claude | tail -1)"):$PATH"
exec 9>../worker.lock; flock -n 9 || { echo "worker already running"; exit 1; }
while true; do
  nice -n 10 $PY corpus.py > /dev/null
  # touch PAUSE_CLAUDE to stop all Claude calls (labels, summaries); corpus and metrics keep updating
  [ -e ../PAUSE_CLAUDE ] || $PY label.py --jobs 3 --max-batches 30 | grep --line-buffered -v '^0 batches' | sed -u "s/^/$(date +%FT%T) /"
  nice -n 10 $PY aggregate.py > /dev/null
  [ -e ../PAUSE_CLAUDE ] || $PY summarize.py | sed -u "s/^/$(date +%FT%T) /"
  sleep 60
done
