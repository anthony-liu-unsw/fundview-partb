# Prompt log 09 — Verification and submission hygiene

## What I wanted
Check the whole Part B submission against the hand-in checker and clean up
anything that would fail or look unprofessional on the marker's machine.

## Prompt(s)
- "run the hand-in checks and fix what fails"
- "make sure everything is reproducible from a clean checkout"

## What the assistant produced
`check_handin.py` run: 19 passed, 2 warnings (pycache present, no compiled
PDF), 2 fails (.DS_Store files, and leftover scoring-cache parquets under
scratch/cache). Word report scaffold re-created at report/report.docx with the
six Part B sections and [REMOVE] placeholders.

## What was wrong or risky
- `.DS_Store` files are macOS noise that should never be submitted.
- The scored-headline parquet cache under `scratch/cache/` is gitignored but
  would bloat a zip and confuse a marker.
- The report scaffold was missing entirely from the Part B folder (only Part A
  had one), so I regenerated it via the repo's setup-paper workflow.

## What I changed and why
- Deleted every `.DS_Store` under the project.
- Confirmed the parquet caches are gitignored and noted they must be deleted
  from any hand-in zip.
- Regenerated report/report.docx with the required title, abstract, TOC and
  section placeholders; prose is written by me (the student), not the AI.
