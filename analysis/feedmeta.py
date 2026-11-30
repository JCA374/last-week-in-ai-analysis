"""Episode metadata from the local feed.xml: format, quarter, feed duration, show-note text."""
import re, xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
IT = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"

def quarter(date):
    return f"{date[:4]}-Q{(int(date[5:7]) - 1) // 3 + 1}"

def fmt_of(title):
    t = title.lower()
    if t.startswith("mini episode"): return "mini"
    if "deep dive" in t: return "deep dive"
    if re.match(r"#\d+", title) and "interview" not in t: return "weekly news"
    if re.search(r"\bwith\b", t) or "interview" in t: return "interview"
    return "weekly news"

def hms(s):
    s = (s or "0").strip()
    p = [int(x) for x in s.split(":")] if ":" in s else [int(s)]
    sec = 0
    for x in p: sec = sec * 60 + x
    return sec

def meta():
    items = ET.parse(ROOT / "feed.xml").getroot().findall(".//item")
    out = []
    for it in reversed(items):
        date = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%d")
        title = it.findtext("title").strip()
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80]
        num = re.match(r"#(\d+)", title)
        out.append(dict(name=f"{date}_{slug}", guid=it.findtext("guid").strip(), title=title, date=date,
                        quarter=quarter(date), format=fmt_of(title), number=int(num.group(1)) if num else None,
                        feed_seconds=hms(it.findtext(IT + "duration")),
                        description=it.findtext("description") or ""))
    return out
