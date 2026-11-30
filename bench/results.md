# Whisper benchmark (2026-11-30, i5-8250U, 4 cores / 8 threads, int8, beam 1, VAD)

Two 10-minute clips: early (2020-03-13, 04:00-14:00) and recent (2026-10-09, 20:00-30:00).

| model | threads | early | recent | peak RSS |
|---|---|---|---|---|
| base.en | 4 | 15.5x | 13.1x | 0.98 GB |
| base.en | 8 | 12.1x | 11.0x | 0.98 GB |
| small.en | 4 | 5.6x | 5.1x | 1.26 GB |
| small.en | 8 | 4.3x | 3.9x | 1.26 GB |

8 threads is slower than 4 (hyper-threads on 4 physical cores). No repetition loops in any run.
Quality: small.en is better (base.en: "elite" for "leak", "stock lifting" for "shoplifting"), but base.en keeps the
names and safety terms readable. Full archive (351 h): base.en t4 about 25 h, small.en t4 about 65 h.
**Chosen: base.en, 4 threads**: about 2.6x faster, and results are needed while the run goes on; the labels come from
Claude, which tolerates small ASR errors. small.en can be a second pass later.
