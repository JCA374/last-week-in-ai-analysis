#!/bin/bash
# Rebuild the site data and push to GitHub Pages. The only git writer: podcasts are committed through it too.
# Usage: ./publish.sh (once) | ./publish.sh --loop (every 15 min). Log: publish.log
cd "$(dirname "$0")" || exit 1
ALLOW=(docs analysis/*.py site/*.py run.py worker.sh publish.sh journal.py journal.jsonl order.txt bench/bench.py
       bench/results.md CLAUDE.md README.md .gitignore podcast)
once() {
  exec 8>publish.lock; flock 8
  nice -n 10 .venv/bin/python site/build.py > /dev/null 2>>publish.log || echo "$(date +%FT%T) build failed" >> publish.log
  if grep -rIl -e "$USER" -e "$HOME" --exclude-dir=.git "${ALLOW[@]}" 2>/dev/null | grep -q .; then
    echo "$(date +%FT%T) privacy check failed: $(grep -rIl -e "$USER" -e "$HOME" "${ALLOW[@]}" 2>/dev/null | head -3 | tr '\n' ' ')" >> publish.log
    return 1
  fi
  git add -- $(ls -d "${ALLOW[@]}" 2>/dev/null)
  git diff --cached --quiet || git commit -qm "Site update $(date +%FT%T)"
  git push -q origin main 2>>publish.log || { git fetch -q origin && git merge -q --no-rebase --no-edit origin/main && git push -q origin main; } 2>>publish.log
  echo "$(date +%FT%T) published" >> publish.log
}
if [ "$1" = "--loop" ]; then
  while true; do (once); sleep 900; done
else
  once
fi
