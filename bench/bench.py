"""Time faster-whisper setups on fixed clips. Usage: bench.py MODEL THREADS [--prompt TEXT]"""
import sys, subprocess, time, resource, numpy as np
from pathlib import Path
from faster_whisper import WhisperModel

ROOT = Path(__file__).parent.parent
CLIPS = {  # name: (episode, start second, length)
    "early": ("2020-03-13_hello-world-surveillance-and-new-research-practices", 240, 600),
    "recent": ("2026-10-09_259-dots-sonnet-self-safety-rogue-ai", 1200, 600),
}
model_name, threads = sys.argv[1], int(sys.argv[2])
prompt = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--prompt" else None
model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
for clip, (ep, ss, length) in CLIPS.items():
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(ss), "-t", str(length), "-i",
                          str(ROOT / "audio" / f"{ep}.mp3"), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    t0 = time.time()
    segs = list(model.transcribe(audio, language="en", vad_filter=True, beam_size=1, initial_prompt=prompt)[0])
    dt = time.time() - t0
    tag = f"{model_name}_t{threads}{'_prompt' if prompt else ''}_{clip}"
    (ROOT / "bench" / f"{tag}.txt").write_text("\n".join(f"[{s.start:6.1f}] {s.text.strip()}" for s in segs))
    loops = sum(s.compression_ratio > 2.4 for s in segs)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{tag}: {length/dt:.2f}x realtime, {dt:.0f}s, loops={loops}, maxrss={rss:.0f}MB", flush=True)
