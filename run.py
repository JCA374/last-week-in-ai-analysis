"""Download every Last Week in AI episode and transcribe it with faster-whisper.
Resumable: an episode is done when transcripts/<name>.txt and a valid <name>.json both exist.
Usage: .venv/bin/python run.py [--model small.en] [--threads 4] [--order order.txt] [--limit N]
                               [--refresh-feed] [--delete-audio] [--download-only]"""
import numpy as np
import argparse, dataclasses, fcntl, hashlib, json, os, re, subprocess, sys, time, urllib.request, xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).parent
FEED = "https://rss.art19.com/last-week-in-ai"
TR = ROOT / "transcripts"

def refresh_feed():
    tmp = ROOT / "feed.xml.tmp"
    urllib.request.urlretrieve(FEED, tmp)
    ET.parse(tmp)  # refuse a broken download
    os.replace(tmp, ROOT / "feed.xml")

def episodes():
    """(name, title, date, url, guid) per feed item, oldest first, from the local feed.xml."""
    items = ET.parse(ROOT / "feed.xml").getroot().findall(".//item")
    out = []
    for it in reversed(items):
        date = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%d")
        title = it.findtext("title").strip()
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80]
        out.append((f"{date}_{slug}", title, date, it.find("enclosure").get("url"), it.findtext("guid").strip()))
    return out

def fmt(t):
    h, r = divmod(int(t), 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def pieces(audio, sr=16000, target=1200, search=30):
    """Cut points every ~target seconds, each at the quietest 0.5 s within +-search s, so long episodes are
    transcribed in pieces (whole-episode feature extraction needs several GB for 2 h audio)."""
    cuts, pos, n = [0], target * sr, len(audio)
    while pos < n - 60 * sr:
        lo, hi = max(cuts[-1] + sr, pos - search * sr), min(n, pos + search * sr)
        win = sr // 2
        e = np.add.reduceat(audio[lo:hi] ** 2, np.arange(0, hi - lo, win))
        cuts.append(lo + int(np.argmin(e)) * win)
        pos = cuts[-1] + target * sr
    return list(zip(cuts, cuts[1:] + [n]))

def is_done(name):
    txt, js = TR / f"{name}.txt", TR / f"{name}.json"
    if not (txt.exists() and js.exists()):
        return False
    try:
        return "segments" in json.loads(js.read_text())
    except ValueError:
        return False

def fetch(url, mp3):
    subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(mp3) + ".part", url], check=True)
    Path(str(mp3) + ".part").rename(mp3)

def download(ep):
    name, url = ep[0], ep[3]
    mp3 = ROOT / "audio" / f"{name}.mp3"
    if mp3.exists() or is_done(name):
        return f"skip {name}"
    fetch(url, mp3)
    return f"got {name}"

def download_all(eps):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        for n, msg in enumerate(pool.map(download, eps), 1):
            print(f"[{n}/{len(eps)}] {msg}", flush=True)

def ordered(eps, order_file):
    by_name = {e[0]: e for e in eps}
    names = [l.strip() for l in Path(order_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    bad = [n for n in names if n not in by_name]
    if bad:
        sys.exit(f"--order: {len(bad)} names not in feed.xml, e.g. {bad[0]}")
    seen = set(names)
    return [by_name[n] for n in names] + [e for e in eps if e[0] not in seen]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small.en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--initial-prompt")
    ap.add_argument("--order", help="file with episode names to do first (rest follow oldest first)")
    ap.add_argument("--limit", type=int, help="transcribe at most N episodes that are not done yet")
    ap.add_argument("--refresh-feed", action="store_true", help="download feed.xml again first")
    ap.add_argument("--delete-audio", action="store_true", help="delete each MP3 once its transcript is written")
    ap.add_argument("--download-only", action="store_true", help="fetch all MP3s (4 in parallel), no transcription")
    a = ap.parse_args()
    lock = open(ROOT / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run.py is running")
    if a.refresh_feed or not (ROOT / "feed.xml").exists():
        refresh_feed()
    eps = episodes()
    if a.order:
        eps = ordered(eps, a.order)
    if a.download_only:
        return download_all(eps)
    todo = [e for e in eps if not is_done(e[0])][: a.limit]
    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=a.threads)
    settings = dict(model=a.model, compute_type="int8", cpu_threads=a.threads, beam_size=1, vad_filter=True,
                    initial_prompt=a.initial_prompt)
    for n, (name, title, date, url, guid) in enumerate(todo, 1):
        txt, js = TR / f"{name}.txt", TR / f"{name}.json"
        mp3 = ROOT / "audio" / f"{name}.mp3"
        print(f"[{n}/{len(todo)}] start {name}", flush=True)
        if not mp3.exists():
            fetch(url, mp3)
        t0 = time.time()
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(pcm, np.int16).astype(np.float32)
        del pcm
        audio /= 32768.0
        segs, duration = [], len(audio) / 16000
        for lo, hi in pieces(audio):
            part, _ = model.transcribe(audio[lo:hi], language="en", vad_filter=True, beam_size=1, initial_prompt=a.initial_prompt)
            off = lo / 16000
            segs += [dataclasses.replace(s, start=s.start + off, end=s.end + off) for s in part]
        del audio
        tmp = txt.with_suffix(".tmp")
        tmp.write_text(f"# {title}\n# {date}\n# {url}\n\n" + "\n".join(f"[{fmt(s.start)}] {s.text.strip()}" for s in segs) + "\n")
        os.replace(tmp, txt)
        dt = time.time() - t0
        rec = dict(name=name, guid=guid, title=title, date=date, url=url, duration=duration,
                   audio_sha1=hashlib.sha1(mp3.read_bytes()).hexdigest(), settings=settings,
                   wall_seconds=round(dt, 1), finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   segments=[dict(id=i, start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip(),
                                  avg_logprob=round(s.avg_logprob, 3), no_speech_prob=round(s.no_speech_prob, 3),
                                  compression_ratio=round(s.compression_ratio, 2), temperature=s.temperature)
                             for i, s in enumerate(segs)])
        tmp = js.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, js)
        print(f"[{n}/{len(todo)}] done {name}: {duration/60:.0f} min audio in {dt/60:.1f} min ({duration/dt:.1f}x)", flush=True)
        if a.delete_audio:
            mp3.unlink()

if __name__ == "__main__":
    main()
