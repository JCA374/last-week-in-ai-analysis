# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single script, `run.py`, that downloads every episode of the *Last Week in AI* podcast (RSS: `https://rss.art19.com/last-week-in-ai`, ~300 episodes, ~330 h of audio, ~19 GB) and transcribes it locally with faster-whisper.

## Commands

```bash
.venv/bin/python run.py                      # full run, model small.en
.venv/bin/python run.py --model base.en      # ~2x faster, less accurate
.venv/bin/python run.py --limit 1 --keep-audio   # test on the oldest episode
nohup .venv/bin/python run.py > run.log 2>&1 &   # long background run
```

Set up the venv with `python3 -m venv .venv && .venv/bin/pip install faster-whisper`.

## How it works

- Each run downloads the feed again to `feed.xml` and handles the episodes oldest first. Every episode is named `YYYY-MM-DD_<title-slug>`.
- The script is resumable. An episode is skipped when `transcripts/<name>.txt` already exists. Downloads go to a `.part` file and transcripts to a `.tmp` file, which are renamed only once complete, so if the script is killed it does not leave half-written outputs.
- Each MP3 in `audio/` is deleted after its transcript is written, unless you pass `--keep-audio`.
- The transcript format is a header (`# title`, `# date`, `# enclosure url`), then one `[HH:MM:SS] text` line per Whisper segment.

## Gotchas

- Audio is decoded with an `ffmpeg` subprocess into a 16 kHz mono float32 numpy array, not with faster-whisper's own PyAV decoder. The PyAV version installed from pip fails with `open() got an unexpected keyword argument 'metadata_errors'`. Keep the ffmpeg path unless that is fixed.
- There is no GPU, so the model runs on CPU (`int8`, 8 threads, `beam_size=1`, VAD filter on). Measured speed for `small.en` is about 3.2× real time (a 44-minute episode in 13.7 minutes). That makes the full archive about 4–5 days of CPU time.
- Disk space is limited (~46 GB free when this was set up). Keeping all the audio costs about 19 GB.
- Transcripts include the spoken sponsor ads.
