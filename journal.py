"""Add an entry to the site's log. Usage: journal.py KIND "title" "text" ["rejected alternatives"]
KIND: insight | decision | note | podcast"""
import json, sys, time
from pathlib import Path
kind, title, text = sys.argv[1:4]
rec = dict(kind=kind, t=time.strftime("%Y-%m-%dT%H:%M:%S"), title=title, text=text)
if len(sys.argv) > 4:
    rec["rejected"] = sys.argv[4]
with open(Path(__file__).parent / "journal.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
