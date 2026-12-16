# CLAUDE.md — CSE381/CSE5635 Computer Vision Portfolio

> **Status: approved by the repository owner (Stage 1).** Changes to these rules need the owner's agreement.

## What this repository is

An academic portfolio of 18 independent computer-vision projects for CSE381/CSE5635 at MSA University. The briefs come from the course *Capstone & Portfolio Project Catalog*. The planning documents are in `docs/planning/`. The student must be able to understand, run, explain and defend every line, so clarity beats cleverness.

## Workflow rules (non-negotiable)

- Work on the assigned `claude/...` branch. **Never push to `main`. Never merge without the owner's explicit approval.** Never open a PR unless asked.
- **One project at a time.** Finish, test, document and push, then wait for approval before starting the next.
- Never delete or overwrite existing files without checking them first and asking.
- Never claim something was pushed, tested or verified without evidence (command output, a test run, `git ls-remote`).
- Commit messages: imperative and specific, e.g. `p01: add Hough-line fallback for corner detection`.
- Report project status with exactly these labels: `Planned`, `Implemented`, `Tested`, `Fully verified`, `Awaiting real-world data`, `Awaiting your input`.

## Data and honesty rules

- Data priority: (1) real photos captured for the project → (2) documented public datasets → (3) synthetic samples for controlled tests.
- **Synthetic data always lives in `data/synthetic/` and is labelled as synthetic** in figures and READMEs. Never present it as a real photo.
- No random internet images. Every dataset in a README states its source, licence and citation.
- **Never fabricate results, metrics, timings or experiences.** Every number in a README must come from a script in the repository that can be re-run. If something wasn't measured, say so.
- No personal data: no real ID cards, no identifiable faces or licence plates in committed media (blur them), no API keys or credentials.
- Datasets and raw captures are gitignored. Only small curated samples (< ~5 MB per project) and result figures are committed.

## Computer-vision rules

- Implement the pipeline the catalog specifies. **Classical projects stay classical.** Don't replace a required algorithm with a pretrained model.
- Library functions are fine where the course uses them (e.g. `cv2.findHomography`), but the stages must be visible. Where a lab implemented something from scratch (Harris, bilinear demosaic, Gray World), the project uses our own implementation and compares it with the library version.
- Every pipeline exposes its intermediate stages, so each can be visualised and saved.
- Handle bad inputs explicitly (missing file, wrong channels, nothing detected) with a clear message, never a crash or a silent wrong answer.
- Any creative extension must fix a real weakness of the basic pipeline and be justified in the README.
- Deep-learning projects (P13–P18): TensorFlow/Keras, a frozen pretrained backbone and a new head, train/validation/test splits with the test set used once, and class-imbalance-aware metrics. They must be runnable on CPU, with any GPU/Colab results labelled as such.

## Code style

- Readable Python 3. Natural variable names (`page_corners`, not `pc`). Functions over class hierarchies unless state genuinely needs a class.
- **Algorithm code contains no plotting or UI.** Visualisation lives in separate functions or files. CLIs and apps only call into the algorithm modules.
- Comments explain *why* (a parameter choice, an algorithmic decision), not what the next line does. No comment noise.
- Type hints on public functions; short docstrings with units (px, mm) where relevant.
- No unnecessary abstraction, frameworks or config systems. A CLI (`argparse`) is enough unless an interface truly helps the demo (Streamlit/Gradio).
- Each project is self-contained: its own `requirements.txt` with pinned versions, and no imports from other project folders (copy and credit instead).

## Project folder layout

```
projects/pNN-short-name/
├── README.md          # the 16 sections below
├── requirements.txt   # pinned, tested from a clean venv
├── <package>/         # algorithm modules
├── <entry>.py         # CLI entry point (and app.py only if justified)
├── data/{samples,synthetic}/ + data/README.md
├── results/           # curated figures referenced by the README
└── tests/             # pytest
```

## README contents (per project)

1. Title
2. Overview
3. Real-world problem
4. Objectives
5. Algorithms and CV concepts
6. Methodology (with a stage diagram or figure)
7. Technologies
8. Dataset: description, source and licence
9. Installation
10. Execution
11. Screenshots and genuine outputs
12. Experimental results
13. Evaluation metrics
14. Limitations
15. Possible improvements
16. Technical observations

Also include the key result in one line near the top (Portfolio Guide rule). Write plain technical English: no marketing words ("revolutionary", "cutting-edge"), no copy-paste paragraphs shared between projects, and only claims that match what the code actually does.

## Definition of done (per project)

- [ ] Runs end-to-end on real data (or is explicitly marked `Awaiting real-world data`).
- [ ] `pytest` passes; edge cases are covered (no detection, bad input, extreme conditions).
- [ ] Install and run commands verified from a fresh virtual environment.
- [ ] Figures in `results/` are regenerated by a script in the repository.
- [ ] README numbers match the script output.
- [ ] No large or personal files committed; `.gitignore` is respected.
- [ ] Committed and pushed to the Claude branch; push verified on GitHub.
- [ ] The owner has reviewed and approved it.

## Environment notes

- Cloud session: 4 CPU, no GPU. Kaggle, Hugging Face and Mendeley are blocked by the network policy unless the owner allows them. Google Cloud Storage (Keras weights) is reachable.
- Tesseract OCR is an optional system dependency (`tesseract-ocr`, `tesseract-ocr-ara`). Projects must still run without it.
