# New deep models: YOLO11m, RF-DETR Small and RT-DETR-L

Three COCO-pretrained detectors trained on split v2 and compared with the YOLO11n pilots on the validation split,
all scored by the same code. Test and shift-lab are untouched: they are evaluated once, at the end.

**Result in one line:** RF-DETR Small is the best model on validation (mAP50-95 0.734). It beats our best YOLO11n (E3,
0.714) by +0.020 (paired bootstrap 95% CI +0.002 to +0.038) and wins 6 of the 8 metrics, losing only on speed and
size. Against the size-matched YOLO11m (0.725) its lead of +0.009 (CI −0.006 to +0.026) is a tie within noise on 154
photos. RT-DETR-L (0.695) does not beat YOLO11n. The demo (`make app`) uses RF-DETR Small by default.

## 1. Why these models

The YOLO11n pilots already find the gaps (validation mAP50 about 0.93) but draw them loosely (mAP50-95 about 0.71):
the weak point is box tightness, not detection. Gaps are medium to large dark regions (5-30% of the photo wide) with
soft edges. So the candidates were models with more capacity or better box regression, picked from the three families
in the project plan:

| Model | Family | Parameters | Why |
|---|---|---|---|
| **YOLO11m** | one-stage CNN (the pilot's family) | 20.1M | about 8× YOLO11n, same architecture and schedule, so the difference to YOLO11n is capacity only. The fair YOLO to beat: a new model has to beat this one, not just the 2.6M-parameter YOLO11n |
| **RF-DETR Small** | transformer, DINOv2 vision-transformer backbone (Roboflow, 2025) | 31.8M | built for fine-tuning on small custom datasets; set prediction (no NMS), strong box regression on medium and large objects |
| **RT-DETR-L** | transformer, CNN backbone (Baidu, 2023) | 32.8M | the transformer listed next in `docs/checkpoint.md`; set prediction, no NMS |

Not trained: **Faster R-CNN** (two-stage), the third family. It measured 11.3 min per epoch on the M4 Pro (more than
RT-DETR-L) and needs its own training loop and data pipeline; it stays on the Colab plan. **YOLO26** (Ultralytics'
newest) changes the head, loss and optimiser at once, the same confound `docs/finetune-yolo11n.md` warns about, so
YOLO11m was the cleaner capacity test.

## 2. Setup

All three: COCO-pretrained, `data/processed/retail-gap` (split v2: 2,862 train / 154 val), seed 0, 16 images per
optimiser step, best checkpoint chosen on validation, Apple M4 Pro GPU (MPS), one run each.

| | YOLO11m (E8) | RF-DETR Small (E9) | RT-DETR-L (E10) |
|---|---|---|---|
| Command | `python -m barcode.modeling.detectors train yolo11m` | `.venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small` | `python -m barcode.modeling.detectors train rtdetr-l` |
| Schedule | E3: AdamW, lr0 1e-3, cosine to 5%, 1 warm-up epoch, up to 50 epochs, patience 15 | AdamW, lr 1e-4 (backbone 1.5e-4), cosine to 5%, 1 warm-up epoch, up to 30 epochs, patience 10, EMA | E3 schedule with lr0 1e-4 (the usual DETR fine-tuning rate) |
| Input | 640 px, mosaic on until the last 10 epochs, scale 0.4, hsv_s 0.5, flip 0.5 | 512 px, multi-scale 352-672 px, RF-DETR's default augmentation (flip, resize, crop) | 640 px, same augmentation as YOLO11m |
| Batch | 16 | 4 × 4 gradient-accumulation steps | 16 |
| Epochs run | 50 of 50 (best: epoch 46) | 30 of 30 (best: epoch 21; RF-DETR's log counts from 0 and says 20) | 34 of 50: early stop, no gain for 15 epochs (best: epoch 19) |
| Training time | 3.65 h (median 256 s per epoch) | 4.30 h (median 540 s per epoch) | 3.98 h (median 420 s per epoch) |
| Weights | `runs/detect/yolo11m-v2/weights/best.pt` (39 MB) | `runs/detect/rfdetr-small-v2/checkpoint_best_total.pth` (122 MB) | `runs/detect/rtdetr-l-v2/weights/best.pt` (64 MB) |

The RF-DETR weights are not in git: at 122 MB the file is over GitHub's 100 MB limit. `make weights` downloads
`checkpoint_best_total.pth` from the repo's `weights-v1` release into `runs/detect/rfdetr-small-v2/`. Without it the
demo leaves RF-DETR out, and `make compare-models` would rewrite the reports without it.

RF-DETR trains in its own environment (`make rfdetr-env`): `rfdetr[train]` installs OpenCV 5, which drops the
`HOGDescriptor` the classical baselines need. The project `.venv` only has plain `rfdetr` for inference.

**One job at a time.** Running two trainings side by side on the GPU was tried and dropped: YOLO11m + RT-DETR-L held
about 37.5 GB wired of the 48 GB and started swapping, and YOLO11m + RF-DETR passed 34 GB wired within 3.5 minutes
(RF-DETR alone took about 13 GB and was still growing), so that run was stopped. YOLO11m's two epochs that overlapped
a second job took 349 s (all of it shared with RT-DETR-L and the RF-DETR speed benchmarks) and 328 s
(about 4 of 5.5 minutes shared with RF-DETR), against a median of 256 s solo; RT-DETR-L ran at 4.9 s per batch next to
YOLO11m against 2.3-2.45 s alone. So pairing would not have saved much time either. Every start and stop is logged in
`runs/train-queue.status`.

## 3. How the models are compared

`python -m barcode.modeling.detectors compare` scores every run in `runs/detect` with one scorer:

- **Detection metrics.** Predictions at confidence ≥ 0.001 on the 154 validation photos, matched to the labels with
  Ultralytics' own matching (`match_predictions`) and AP code (`ap_per_class`), so YOLO, RT-DETR and RF-DETR are
  treated identically. On the same predictions this reproduces Ultralytics `val()` to 0.0006 mAP50-95
  (`python -m barcode.modeling.detectors check-map`).
- **Same pre-processing as during training.** Each model is scored on the input it was validated (and its best epoch
  chosen) with: Ultralytics `val()` for YOLO and RT-DETR, RF-DETR's own square resize for RF-DETR. This matters:
  `val()` pads the 416 px photos to 672 × 672 in its rectangular batches, and on `predict()`'s plain 640 × 640 the
  same E3 model scores 0.029 lower (0.685 instead of 0.714). The demo uses `predict()`.
- **Tile metrics** as in `baselines.py` (13 × 13 grid, a tile is "empty" when more than half of it lies inside a box),
  at the confidence that maximises tile F1 on validation.
- **Speed**: median wall-clock time per photo (read, pre-process, model, post-process), batch 1, on the M4 Pro GPU,
  measured when no training was running (concurrent training distorts timings).
- **Uncertainty**: for each pair of models, a paired bootstrap over the 154 photos (1,000 resamples, the same photos for
  both models) gives a 95% interval for the mAP50-95 difference. Differences under 0.01 count as ties, as our earlier
  docs say about sets this size. Also: how many of the 8 metrics each model wins (time within 10% and size within 5%
  count as ties), and on how many photos its tile F1 is higher.

Outputs: `reports/deep_models_val.csv` (one row per model), `reports/deep_models_val_per_image.csv` (per model and
photo), `reports/deep_models_val_pairs.csv` (per pair). The demo shows them as two matrices (`make app`).

## 4. Results (validation split, 154 photos)

Every model scored by `python -m barcode.modeling.detectors compare` (2026-11-28, M4 Pro GPU, nothing else running).
Tile metrics at the confidence tuned on validation (in brackets). Best per column in bold.

| Model | Trained on | Epochs | Params | mAP50-95 | mAP50 | Precision | Recall | Tile F1 | Empty-share error | ms / photo |
|---|---|---|---|---|---|---|---|---|---|---|
| **RF-DETR Small** (E9) | split v2 | 30/30 | 31.8M | **0.734** | **0.944** | **0.915** | 0.873 | **0.917** (0.65) | **0.017** | 22.6 |
| YOLO11m (E8) | split v2 | 50/50 | 20.1M | 0.725 | 0.931 | 0.902 | 0.889 | 0.908 (0.50) | 0.019 | 20.8 |
| YOLO11n fine-tuned (E3) | split v1 | 50 + 10 | **2.6M** | 0.714 | 0.933 | 0.915 | 0.869 | 0.906 (0.65) | 0.018 | 6.8 |
| RT-DETR-L (E10) | split v2 | 34/50 | 32.8M | 0.695 | 0.921 | 0.849 | **0.898** | 0.896 (0.75) | 0.021 | 32.1 |
| YOLO11n pilot (E1) | split v1 | 10 | **2.6M** | 0.680 | 0.911 | 0.834 | 0.858 | 0.878 (0.65) | 0.025 | **6.6** |

(E3's precision is 0.9146 against RF-DETR's 0.9150.)

**Head to head, mAP50-95** (row minus column, paired bootstrap 95% CI over the 154 photos; "metrics" = of the 8 columns
above, won–lost; "photos" = photos where the row model's tile F1 is higher–lower):

| | Difference | 95% CI | Reading | Metrics | Photos |
|---|---|---|---|---|---|
| RF-DETR Small − YOLO11n (E3) | **+0.020** | +0.002 to +0.038 | RF-DETR better | 6–2 | 51–42 |
| RF-DETR Small − YOLO11m | +0.009 | −0.006 to +0.026 | ≈ tie (< 0.01) | 5–2 | 43–41 |
| RF-DETR Small − RT-DETR-L | +0.039 | +0.022 to +0.060 | RF-DETR better | 6–1 | 57–41 |
| YOLO11m − YOLO11n (E3) | +0.012 | −0.008 to +0.027 | not separable | 3–5 | 46–41 |
| YOLO11m − RT-DETR-L | +0.031 | +0.010 to +0.050 | YOLO11m better | 7–1 | 65–43 |
| YOLO11n (E3) − RT-DETR-L | +0.019 | +0.001 to +0.040 | YOLO11n better | 7–1 | 53–45 |

The demo shows the full 5 × 5 matrix.

**How to read it**

- **RF-DETR Small is the best model and the one to carry forward.** It is the only new model whose lead over YOLO11n is
  outside the bootstrap noise, and it leads in mAP50-95, mAP50, precision, tile F1 and empty-share error, the number the
  restock rule uses (0.017: about 1.7 points of shelf share off per photo). Its cost is speed and size: 22.6 ms per
  photo against 6.8 ms, and 12× the parameters. Both are fine for a shelf camera.
- **Capacity alone buys little.** YOLO11m, at 8× YOLO11n's size, gains +0.012 mAP50-95 with an interval that includes 0.
  The YOLO11m-to-RF-DETR step (+0.009) is also within noise, so this validation set cannot rank the two; test will.
- **RT-DETR-L under-performed.** It peaked at epoch 19 and then drifted down until early stopping at epoch 34, with the
  lowest precision of the new models (0.849: many extra boxes). A lower learning rate or a frozen backbone might help,
  but neither was tried.
- **The tile view agrees with mAP**: the same order on tile F1 and empty-share error, and the per-photo counts (RF-DETR
  better than YOLO11n on 51 photos, worse on 42) show the gain is spread over many photos rather than a few.

## 5. Caveats

- **One seed per model.** The bootstrap intervals cover photo sampling, not training noise; a second seed could move a
  model by about 0.01.
- **Validation was used for selection.** Each model's best epoch and tile confidence were chosen on these 154 photos,
  so all numbers here are a little optimistic. The unbiased comparison is test (and shift-lab), scored once at the end.
- **The split-v1 pilots (E1, E3) are slightly optimistic too**: they picked their best epoch on a validation set that
  contained these photos.
- **Different budgets.** RF-DETR got 30 epochs (its epochs are twice as long on this laptop), the Ultralytics models 50.
  Its curve was flat from about epoch 9, so more epochs would probably not change its rank.
- **The source shortcut** (`docs/checkpoint.md`, "Risk") applies to every model here: the full-shelf photos are the only
  non-square ones, so false-alarm rates on full shelves are not trustworthy until the shortcut check is done.
