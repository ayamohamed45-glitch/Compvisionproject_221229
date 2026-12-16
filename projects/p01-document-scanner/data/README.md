# Data for P01 — Document & ID Scanner

| Folder | What it is | Committed? |
|---|---|---|
| `synthetic/` | **Synthetic** test photos made by `tools/make_samples.py` (seed 500), one per test condition, each with a `.json` holding the true page corners. Generated, not photographed. | yes (about 2.5 MB) |
| `printables/` | `mock_id_cards_A4.pdf`: specimen ID cards with invented data to print and photograph (no real IDs). Made by `tools/make_printables.py`. | yes |
| `samples/` | **Real phone photos** of documents, a small curated set for the README. | not yet: awaiting capture |
| `raw/batch1/` | Real photos, batch 1: 37 phone photos (cards and a stapled exam page), original WhatsApp file names. Listed with notes and review verdicts in `real_photos_batch1.csv`; evaluated by `python -m tools.evaluate_real`. Development data: it was used to find and fix problems. | no (gitignored) |
| `raw/batch2/` | Real photos, batch 2: the held-out set, to be evaluated once without changing the code. | no: awaiting capture |

## Real photos needed (from the capture checklist)

See `docs/planning/data_capture_checklist.md`, section P01. In short: 30–50 photos of printed pages
(some A4 so the aspect-ratio check works), at varied angles, with shadows, on busy backgrounds,
with one corner cut off or covered, plus a few photos of the printed mock ID cards.

Put the full set in `data/raw/` and copy 5–8 representative, privacy-safe photos into `data/samples/`
(resized so the long side is about 2000 px). Nothing personal: no real ID cards, no private documents.

## Synthetic scenes

`tools/synthetic.py` places an A4 page with generated text in front of a pinhole camera
(f = 1150 px, frame 1200 x 1600 px) and renders it over a generated background, then adds
uneven lighting, a soft or hard shadow, a colour cast, blur, noise and JPEG compression.
Because the true corners, focal length and text are known, corner error, aspect-ratio error,
binarisation F1 and OCR character error rate can be measured exactly.

Seed ranges are kept apart: 0–9 were used while developing and tuning, 500 for the committed
samples, 1000+ for the evaluation in `results/evaluation.md`, and 2000+ in the unit tests.
