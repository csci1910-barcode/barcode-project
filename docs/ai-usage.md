# AI usage record

Every use of an AI tool on this project: date, member, tool, what was asked, and what we kept or changed. Rules we
followed: we ran and read all AI-written code before committing it, every number in the report comes from a script
and a file in this repository (never from an AI answer), and the test set and lab shelf were scored once, by a script
we checked on validation first.

Commits with a `Co-Authored-By: Claude` trailer were written with Claude Code.

| Date | Member | Tool | What was asked | What was kept or changed, and how it was checked |
|---|---|---|---|---|
| 2026-11-14 | Qazim Pali | Claude Code | **[Qazim: confirm]** EDA and cleaning notebook, near-duplicate check, SKU-110K downloader | **[Qazim: confirm]** |
| 2026-11-16 | Tahir Zogaj | Claude Code | YOLO11n pilot training run (commit fa7f9f3) | **[Tahir: fill in]** |
| 2026-11-17 | Tahir Zogaj | Claude Code | classical tile baselines compared with YOLO11n (commit 0475e59) | **[Tahir: fill in]** |
| 2026-11-24 | Qazim Pali | Claude Code | split v2 script (grouping by source name and perceptual hash, lab shelf held out), 3-seed tile baselines and MLP, `make checkpoint`, data README and experiment log | **[Qazim: confirm]** kept the split logic and its assertions; thresholds chosen by us from the near-duplicate figure |
| 2026-11-27 to 11-29 | Qazim Pali | Claude Code | training wrappers for YOLO11m, RF-DETR Small, RT-DETR-L; the shared scorer and paired bootstrap; the local demo app | scorer checked against Ultralytics `val()` (within 0.0006 mAP50-95, `check-map`); **[Qazim: confirm]** |
| 2026-12-01 | Qazim Pali | Claude Code | Update 3 slides (python-pptx), speaker notes | **[Qazim: confirm]** wording edited by us; every number checked against `reports/` |
| 2026-12-11 | Tahir Zogaj | Claude Code | validation, interpretability and ablation notebook (commit 82caf56) | **[Tahir: fill in]** |
| 2026-12-13 | Tahir Zogaj | Claude Code | YOLO11n seeds, pretraining and mosaic ablation, `--seed` options (commit d8d3020) | **[Tahir: fill in]** |
| 2026-12-13 to 12-14 | Qazim Pali | Claude Code | queue for seeds 1–2 of YOLO11m, RF-DETR and RT-DETR-L; seed scorer (`score_seeds.py`); demo redesign (PR #1) | seed scorer checked to reproduce the seed-0 numbers of `reports/deep_models_val.csv` |
| 2026-12-14 | Qazim Pali | Claude Code | one-time test and lab-shelf scorer (`final_eval.py`); probes, insertion and randomisation tests (`interpret.py`); training-curve figure | `final_eval.py` checked on validation before the single test run (it reproduced the validation table); `interpret.py` checked to reuse the notebook's exact 124 detections |
| 2026-12-14 | Qazim Pali | Claude Code | drafting and shortening `reports/final_report.md` (to 12 pages) | **[Qazim: confirm]** every number checked against the CSV it cites; team sections written by us |
| **[date]** | Feriha Ozturk | **[tool]** | **[Feriha: fill in, or write "no AI tools used"]** | |
