# barcode-project: finding empty shelf space

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

**Question.** Is one photo of a retail shelf enough for a deep detector to find every empty space (a *gap*) and tell a
grocery store's replenishment manager which shelves to restock? We compare three detector families (YOLO11, RT-DETR,
RF-DETR) with tile classifiers on hand-made features, on a leak-free re-split of the public Roboflow *Retail Shelf
Availability* dataset, and test them once on a lab shelf no model saw.

**Final report:** [reports/final_report.md](reports/final_report.md). Course: CSCI 1910, team Barcode.

## Team and work streams

| Member | Role | Work streams |
|---|---|---|
| Qazim Pali (@qpali) | infrastructure and reproducibility | data engineering and split; deep models 2 and 3 (RF-DETR Small, RT-DETR-L) and YOLO11m; shared scorer and uncertainty; distribution shift; responsible AI; demo |
| Tahir Zogaj (@TahirZogaj) | experimentation | baselines; YOLO11n pilot; ablation and YOLO11n seeds; validation and interpretability notebook |
| Feriha Ozturk (@ferihao) | analysis and documentation | EDA; deep model 1 (YOLO11n fine-tuning); interpretability plan; README and report |

## Main results (test split, 157 photos, mean ± std over 3 seeds)

| Model | mAP50-95 | mAP50 | Tile F1 | Empty-share error |
|---|---|---|---|---|
| SVM (RBF), non-deep baseline | – | – | 0.600 ± 0.003 | 0.083 ± 0.001 |
| MLP 128-64, simple neural baseline | – | – | 0.636 ± 0.006 | 0.040 ± 0.000 |
| YOLO11n | 0.731 ± 0.005 | 0.939 ± 0.003 | 0.914 ± 0.001 | 0.017 ± 0.000 |
| YOLO11m | 0.740 ± 0.005 | 0.944 ± 0.003 | 0.916 ± 0.007 | 0.015 ± 0.000 |
| **RF-DETR Small** | **0.768 ± 0.000** | **0.964 ± 0.003** | **0.921 ± 0.002** | **0.014 ± 0.000** |
| RT-DETR-L | 0.729 ± 0.005 | 0.934 ± 0.003 | 0.907 ± 0.004 | 0.017 ± 0.000 |

This is Table 3 of the report (`reports/final_eval_summary.csv`). On the held-out lab shelf every model drops to
mAP50-95 0.23–0.34; only RF-DETR Small keeps a usable tile F1 (0.79). Test and the lab shelf were scored once, on
2026-12-14, after every choice was fixed on validation.

## Reproduce the main results table

Tested with Python 3.10 on macOS (Apple M-series GPU, `mps`); the code falls back to CUDA or CPU. Run these in order
from a clean clone:

```bash
git clone https://github.com/csci1910-barcode/barcode-project.git
cd barcode-project
python3.10 -m venv .venv
source .venv/bin/activate
make requirements                         # pinned versions from requirements.txt
make data                                 # data-v2.zip from the v2-files release -> data/ (430 MB)
make weights                              # weights-v2.zip: every trained checkpoint -> runs/detect/ (760 MB)
python -m barcode.modeling.final_eval     # ~10 min on an M-series GPU
```

`final_eval` scores the 12 frozen detector runs (seeds 0–2 of each model) and fits the SVM and MLP baselines (seeds
0–2) on the training tiles, then writes `reports/final_eval_summary.csv` (the table above and the lab-shelf Table 6),
`reports/final_eval_pairs.csv` (Table 4) and the per-run and per-photo files. It tunes nothing: each run's tile
confidence is read from the committed validation scores (`reports/deep_models_seeds_val.csv`,
`reports/yolo11n_v2_seeds_val.csv`). `python -m barcode.modeling.final_eval --dry-run` lists the runs and confidences
without scoring.

**The validation table (report Table 2)** from the same downloads: `python -m barcode.modeling.score_seeds` (YOLO11m,
RF-DETR Small, RT-DETR-L), `python -m barcode.modeling.ablation summary` (YOLO11n and the ablation arms) and
`make checkpoint` (split v2 and the tile baselines).

**Everything from scratch** (each detector run takes 2–5 hours on a laptop GPU; one job at a time):

```bash
make checkpoint                                                # split v2 from the raw export + tile baselines (Table 2 baselines)
python -m barcode.modeling.ablation train base --seeds 0,1,2   # YOLO11n; also `train scratch` and `train nomosaic` (Table 5)
python -m barcode.modeling.ablation summary
python -m barcode.modeling.detectors train yolo11m --seed 0    # and --seed 1, --seed 2; the same for rtdetr-l
make rfdetr-env                                                # once: RF-DETR training needs its own environment
.venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small --seed 0   # and --seed 1, --seed 2
python -m barcode.modeling.score_seeds                         # validation, seeds 0-2 (Table 2)
python -m barcode.modeling.final_eval                          # test and lab shelf (Tables 3, 4, 6)
python -m barcode.plots training-curves                        # Figure 3
python -m barcode.modeling.interpret probe                     # Table 8; also `insertion` (Figure 5), `randomization` (Figure 6)
```

Seeds are fixed in every command (split seed 42; training and baseline seeds 0, 1, 2). Training on MPS is not bit-exact,
so retrained runs differ slightly from ours; the downloaded checkpoints reproduce the reported numbers. Every run behind
a reported number is logged in [experiments/README.md](experiments/README.md) (E1–E24).

## Demo: a local website

```bash
make weights    # once
make app        # then open http://127.0.0.1:8000  (add --cpu: python -m barcode.app.server --cpu)
```

Pick a validation photo or drop in your own shelf photo. Each detector draws the gaps it finds, the share of the shelf
that is empty and a restock alert; two matrices compare the models. Everything runs on this computer: no accounts,
nothing uploaded. The page is plain HTML/CSS/JS in `frontend/`, served by `barcode/app/server.py`.

![Demo: RF-DETR Small on a validation photo, the stat tiles and the model matrices](reports/figures/demo/demo-light.jpg)

## Repository layout

The layout is Cookiecutter Data Science v2, with three changes: the source package is `barcode/` (CCDS v2 names it
after the module rather than `src/`), the demo front end lives in `frontend/`, and training runs live in `runs/detect/`
(Ultralytics' default; weights downloaded by `make weights`).

```
├── Makefile             <- requirements, data, weights, checkpoint, train-models, app, ...
├── README.md
├── data/                <- not in git except interim/ (the saved index and frozen split); `make data`. See data/README.md
├── docs/
│   ├── proposal.md                 <- proposal (course format)
│   ├── checkpoint.md               <- checkpoint page
│   ├── interpretability_plan.md    <- the interpretability plan as written in advance, and what was run
│   ├── ai-usage.md                 <- record of AI tool use
│   ├── deep-models.md, finetune-yolo11n.md   <- notes on the deep models and the YOLO11n fine-tune
├── experiments/README.md  <- every run behind a reported number (E1–E24)
├── frontend/            <- the demo page (served by barcode/app/server.py)
├── notebooks/           <- numbered by stage, with author initials
│   ├── eda/1.0-qp-eda-and-cleaning.ipynb, eda/1.1-extra-eda-cleaned-data.ipynb
│   └── experiments/0.1-team-eda.ipynb, experiments/2.0-tz-validation-interpretability-ablation.ipynb
├── reports/
│   ├── final_report.md  <- the final report
│   ├── *.csv            <- every score file the report cites
│   ├── interpretability/, validation/   <- probe, insertion, randomisation and notebook results
│   └── figures/
├── requirements.txt, pyproject.toml   <- pinned dependencies, package metadata
├── runs/detect/         <- one folder per training run (args, per-epoch metrics); weights via `make weights`
└── barcode/             <- source package
    ├── config.py, dataset.py, split.py, plots.py
    ├── app/server.py               <- demo server (FastAPI)
    └── modeling/
        ├── baselines.py            <- tile baselines and the tile metrics
        ├── finetune_yolo11n.py     <- YOLO11n E3 recipe
        ├── ablation.py             <- YOLO11n seeds and the pretraining / mosaic ablation
        ├── detectors.py            <- YOLO11m / RT-DETR-L training, the shared scorer
        ├── train_rfdetr.py         <- RF-DETR training (runs in .venv-rfdetr)
        ├── score_seeds.py          <- validation scores over seeds 0-2
        ├── final_eval.py           <- the one-time test and lab-shelf scoring
        └── interpret.py            <- linear probes, insertion and weight-randomisation tests
```
