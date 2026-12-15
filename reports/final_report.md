# Finding Empty Shelf Space: Detecting Out-of-Stock Gaps in Single Shelf Photos with YOLO11, RF-DETR and RT-DETR on a Leak-Free Split, Tested on an Unseen Lab Shelf

**Authors:** Qazim Pali (GitHub: @qpali), Tahir Zogaj (GitHub: @TahirZogaj), Feriha Ozturk (GitHub: @ferihao)
**Date:** December 15, 2026
**Repository:** https://github.com/csci1910-barcode/barcode-project, tag `final`

## Abstract

A store loses sales when a shelf runs empty, and today staff find the gaps by walking the aisles. We ask whether one shelf photo is enough for a deep detector to find every empty space and tell a store operations manager which shelves to restock. We train YOLO11n, YOLO11m, RT-DETR-L and RF-DETR Small on the public Roboflow Retail Shelf Availability dataset plus 57 full SKU-110K shelves, and compare them with tile classifiers on hand-made features. The dataset's 4,588 files are augmented copies of about 1,080 photos, and 88% of its validation and test files have a copy in training, so we re-split by photo. On our test set, RF-DETR Small is the best detector (mAP50-95 0.768, tile F1 0.921, three seeds), and every detector beats the best non-deep baseline by about 0.28 tile F1. On a lab shelf no model saw, every model breaks down: mAP50-95 falls to 0.23–0.34, and only RF-DETR Small keeps a usable tile F1 (0.79). Occlusion maps place 69–78% of each detection's evidence inside the gap box, and the models miss small and thin gaps most. One photo is enough for stores like the training data, but a new site needs its own check.

## 1. Introduction

The input is one photo of a retail shelf. The output is a box around every empty stretch of shelf, a *gap*, and from the boxes the share of the shelf that is empty. A box is correct when it overlaps a labelled gap by at least 50% intersection over union (IoU) for mAP50; mAP50-95 averages over IoU 0.50 to 0.95. For the restock decision we cut the photo into a 13 × 13 grid of tiles. A tile is empty when more than half of it lies inside a box, and a shelf is flagged when the share of empty tiles passes an adjustable level (15% in our demo).

The stakeholder is a grocery store's replenishment manager. Out-of-stocks are common, about 8.3% of items worldwide [1], and the manager decides whether to send an associate to restock a shelf now or at the next round. A gap finder could replace part of the walk through the aisles, but only if it is accurate on the store's own shelves and quiet on full ones.

Deep learning fits because a gap is defined by its context, a dark region bounded by a shelf edge and the facings beside it, while a dark package or a shadow has the same colour. Tile classifiers on hand-made features reach at most 0.64 tile F1 on validation; every detector we trained reaches 0.89–0.91, because it sees the shelf around each tile.

We re-split the leaky public dataset by photo and held out a lab shelf as an unseen site (Section 3). We trained tile baselines and four detectors from three families with three seeds each (Section 4), and scored everything once on test and on the lab shelf (Section 5). Finally, we examined what the detectors rely on (Section 6).

## 2. Related Work

**Out-of-stock detection.** Rosado et al. [2] find out-of-stock regions in shelf panoramas with corner density, colour filters and an SVM. Higa and Iwamoto [3] classify changed shelf regions from a ceiling camera with a CNN. Yilmazer and Birant [4] label five shelf classes, including "empty", on 300 photos (YOLOv4 mAP 0.919). Closest to us, Šikić et al. [5] detect out-of-stock boxes with YOLOv5, YOLOv7 and EfficientDet on 511 private photos from four retailers (85.0% mAP). A follow-up adds segmentation and depth branches to YOLOv8 (+1.8% mAP) [6]. All use private or different data, CNN detectors only and a split within one collection; none tests on an unseen site.

**Public results on our dataset.** The dataset's Roboflow page [7] shows mAP50 98.8% on an unstated split. The best public notebook we found, a YOLOv8s on the original split, reports mAP50 0.991 and mAP50-95 0.855 [8]. StockSense-R2 [9] re-splits a similar dataset at random (test mAP50-95 0.609) without a duplicate check. Since 88% of the original validation and test files copy training files (Section 3), these numbers are partly scored on training photos.

**Detectors.** YOLO11 [10] is Ultralytics' one-stage CNN detector. RT-DETR [11] is a real-time detection transformer on a CNN backbone without non-maximum suppression. RF-DETR [12] puts a DINOv2 [13] vision-transformer backbone into a light DETR-style detector, and its authors report that this backbone helps most on small datasets. Both descend from DETR [14], which cast detection as set prediction with Hungarian matching. We test the small-dataset claim with 679 unique training photos, three seeds and an unseen site.

**Dense shelves and leakage.** SKU-110K [15] provides densely packed shelves, split by shelf display, the rule we apply. Kaufman et al. [16] formalise leakage, and Barz and Denzler [17] found training near-duplicates for 3.3–10% of CIFAR test images; our dataset's overlap is 88%. **What we add:** three detector families compared with seeds and paired intervals on a leak-free split of a public gap dataset, and tested on a site they never saw.

## 3. Data

**Source and license.** The gap labels come from *Retail Shelf Availability* v2 on Roboflow Universe [7] (CC BY 4.0, downloaded 2026-11-14): 4,588 JPEGs stretched to 416 × 416, with 23,015 boxes and three augmented copies of each training image. The fully stocked shelves are 57 SKU-110K images [15] (research use), added with empty labels. Download steps are in `data/README.md`.

**Quality problems found.**
1. *Fewer photos than files.* The 4,588 files are only 1,082 copy clusters; most photos appear 3–6 times, often mirrored (Figure 1).
2. *The original split leaks.* 796 of the 906 original validation and test files (88%) share a copy cluster with a training file.
3. *Label noise.* The 896 boxes of class `"0"` are gaps under another name (checked by eye), so we merged them into `gap`; the empty class `UROP` was dropped.
4. *No full shelves, and a source shortcut.* Every Roboflow image has a gap, so we added SKU-110K shelves. Gap photos are 416 × 416 and SKU-110K shelves are not, so shape identifies the source; we stretch every input to a square and probe the shortcut in Section 6.4.
5. *Two kinds of scene.* 573 files (12.5%) show one lab shelf with its products rearranged. It becomes our distribution-shift set.

<p align="center"><img src="figures/eda/near_duplicate_pairs_store.jpg" width="34%"></p>

*Figure 1. Store photos with different Roboflow source names at increasing perceptual-hash distance d: the same shelf up to d ≈ 12, different photos from d = 14.*

**Splits and preprocessing.** Two files share a group if they share a Roboflow source name or their flip-aware perceptual-hash distance is at most 12 (store) or 4 (lab), thresholds read off Figure 1 (`python -m barcode.split`). Whole groups go to one set, 70/15/15 by unique photo with seed 42. Training keeps every augmented copy; the evaluation sets keep one file per copy cluster. The script asserts that no name, cluster or group crosses sets, and the split was frozen on 2026-11-24. The detectors resize images internally (640 pixels for YOLO11 and RT-DETR-L, 512 with ImageNet normalisation for RF-DETR). The tile baselines standardise features with a scaler fit on training tiles only.

*Table 1. Split v2. Unique photos count one per copy cluster; empty tiles are over the 13 × 13 grid.*

| Set | Images | Full shelves | Unique photos | Gap boxes | Gaps per photo (median) | Box width (median share) | Empty tiles |
|---|---|---|---|---|---|---|---|
| Train | 2,862 | 40 | 679 | 10,874 | 3 | 0.131 | 15.3% |
| Validation | 154 | 8 | 146 | 530 | 3 | 0.125 | 13.9% |
| Test | 157 | 9 | 148 | 568 | 3 | 0.119 | 13.1% |
| Lab shelf | 109 | 0 | 109 | 1,399 | 9 | 0.037 | 9.2% |

**Statistics.** Only 13.9% of validation tiles are empty, so always answering "no gap" is 86.1% accurate and accuracy is useless as a metric. Store gaps are medium to large; lab gaps are many and thin, set against a white wall (Table 1, Figure 2). Store photos vary widely in brightness, so we cut them into dark, medium and bright groups (mean grey level 74.5 and 98.5) for a subgroup check. No lab photo was used for training, selection or tuning.

![Figure 2](figures/eda/scene_examples.jpg)

*Figure 2. Random store photos (top) and lab-shelf photos (bottom) with their labelled gaps.*

## 4. Methods

All models train on the 2,862 training images, pick their best epoch on validation and are scored by the same code. Every detector starts from COCO-pretrained weights (except the ablation's scratch arm). Training ran on Apple M-series laptop GPUs.

**Baselines.** The baselines classify tiles directly (`barcode/modeling/baselines.py`). Each 32 × 32 tile has 345 hand-made features: colour (BGR, HSV, grey), gradient and Laplacian statistics, edge share, HOG and position. The **non-deep baselines** are Naive Bayes, logistic regression, a decision tree, a random forest and an RBF SVM (20,000 tiles), all class-balanced; the SVM is best and represents them. The **simple neural baseline** is an MLP with hidden layers of 128 and 64 ReLU units. Each seed draws its own 150,000 training tiles.

**Deep model 1: YOLO11n and YOLO11m.** YOLO11 [10] is a one-stage CNN: a convolutional backbone ending in an SPPF block, a feature-pyramid neck and an anchor-free head at three strides. YOLO11n (2.6 M parameters) and YOLO11m (20.1 M) share the architecture, so they differ in capacity alone. Recipe "E3" (tuned on the pilot by Feriha Ozturk) uses AdamW with learning rate 1e-3 and cosine decay, weight decay 5e-4, batch 16, 640-pixel input and up to 50 epochs with patience 15. The loss is CIoU plus distribution focal loss and binary cross-entropy. Augmentation is mosaic (off for the last 10 epochs), scale ±40%, translation, HSV jitter and horizontal flips.

**Deep model 2: RF-DETR Small.** RF-DETR [12] (31.8 M parameters) uses a DINOv2 [13] ViT backbone pretrained by self-supervision on 142 million images, a projector, and a 3-layer deformable-attention decoder with 300 queries. It differs from YOLO11 in kind: global self-attention instead of local convolutions, label-free pretraining on more varied images, and set prediction with Hungarian matching instead of non-maximum suppression. It uses AdamW at 1e-4 (backbone 1.5e-4), weight decay 1e-4 and 16 images per step, for 30 epochs with patience 10. The best checkpoint comes from an exponential moving average of the weights. The loss is classification plus L1 and GIoU box terms with auxiliary decoder losses, and augmentation is flip, random resize-crop and multi-scale 352–672 pixels. Its epochs take twice as long as YOLO11m's, hence 30 epochs instead of 50.

**Deep model 3: RT-DETR-L.** RT-DETR-L [11] (32.8 M) has an ImageNet-pretrained CNN backbone (HGNetv2), a hybrid encoder and a 6-layer decoder. Its set-prediction head is like RF-DETR's, so the pair isolates the backbone and its pretraining. It uses the E3 recipe at learning rate 1e-4, with varifocal classification and L1/GIoU box losses.

**Model selection.** We tuned little on purpose, because a broad search would fit 146 validation photos. The only choices made on validation were the YOLO11n recipe (E3 beat the 10-epoch pilot E1 by +0.034 mAP50-95, CI +0.018 to +0.053, and was reused for YOLO11m and RT-DETR-L), each run's best epoch (validation fitness, or EMA mAP50-95 for RF-DETR), and each run's tile-metric confidence (best validation tile F1 over 0.10–0.75 in steps of 0.05, then fixed). Faster R-CNN was dropped as too slow (11.3 minutes per epoch).

## 5. Experiments and Results

### 5.1 Evaluation protocol

The primary detector metric is **mAP50-95**: the pilot already found almost every gap (mAP50 ≈ 0.93), so models differ mainly in box tightness, which also sets the empty share. **Tile F1**, the precision and recall of empty tiles pooled over a set at the validation-tuned confidence, is the one metric every model has. The **empty-share error** is the mean absolute difference between predicted and labelled empty share per photo (0.02 means 2 points of shelf). One scorer (`barcode.modeling.detectors`) scores every detector and reproduces Ultralytics `val()` within 0.0006 mAP50-95. Every model has seeds 0–2; we report mean ± standard deviation. Models are compared with a paired bootstrap over photos, with tile counts pooled over seeds (10,000 resamples; 1,000 for mAP50-95). A difference whose 95% interval excludes zero is called real. Test and the lab shelf were scored once, on December 14, 2026, after every choice was fixed (`python -m barcode.modeling.final_eval`); on validation the same script reproduces Table 2.

### 5.2 Main results

*Table 2. Validation (154 images), mean ± std over 3 seeds. Speed: median ms per photo on an M4 Pro GPU.*

| Model | Params | mAP50-95 | mAP50 | Tile F1 | Empty-share error | ms / photo |
|---|---|---|---|---|---|---|
| SVM (RBF), non-deep baseline | – | – | – | 0.608 ± 0.007 | 0.089 ± 0.003 | – |
| MLP 128-64, simple neural baseline | – | – | – | 0.634 ± 0.009 | 0.048 ± 0.000 | – |
| YOLO11n | 2.6M | 0.718 ± 0.005 | 0.930 ± 0.007 | 0.900 ± 0.008 | 0.020 ± 0.002 | 6.8 |
| YOLO11m | 20.1M | 0.722 ± 0.004 | 0.922 ± 0.008 | 0.905 ± 0.004 | 0.018 ± 0.000 | 20.8 |
| RF-DETR Small | 31.8M | **0.737 ± 0.004** | **0.946 ± 0.003** | **0.914 ± 0.003** | **0.017 ± 0.000** | 22.6 |
| RT-DETR-L | 32.8M | 0.693 ± 0.002 | 0.907 ± 0.012 | 0.894 ± 0.004 | 0.022 ± 0.001 | 32.1 |

On validation, RF-DETR Small ties YOLO11m in tile F1 (+0.009, CI −0.002 to +0.022) and is reliably ahead of RT-DETR-L (+0.020, +0.010 to +0.033). The other non-deep baselines score below the SVM (Naive Bayes 0.354, decision tree 0.547, random forest 0.553, logistic regression 0.554).

*Table 3. Test (157 images, 568 gaps), mean ± std over 3 seeds. Last column: full test shelves (of 9) with a false gap box, mean over seeds.*

| Model | mAP50-95 | mAP50 | Tile F1 | Empty-share error | False-box shelves |
|---|---|---|---|---|---|
| SVM (RBF), non-deep baseline | – | – | 0.600 ± 0.003 | 0.083 ± 0.001 | – |
| MLP 128-64, simple neural baseline | – | – | 0.636 ± 0.006 | 0.040 ± 0.000 | – |
| YOLO11n | 0.731 ± 0.005 | 0.939 ± 0.003 | 0.914 ± 0.001 | 0.017 ± 0.000 | 0.3 |
| YOLO11m | 0.740 ± 0.005 | 0.944 ± 0.003 | 0.916 ± 0.007 | 0.015 ± 0.000 | 1.0 |
| RF-DETR Small | **0.768 ± 0.000** | **0.964 ± 0.003** | **0.921 ± 0.002** | **0.014 ± 0.000** | 1.0 |
| RT-DETR-L | 0.729 ± 0.005 | 0.934 ± 0.003 | 0.907 ± 0.004 | 0.017 ± 0.000 | 0.0 |

*Table 4. Paired differences, seed-averaged, bootstrap 95% intervals over photos; "tie": the interval includes zero. Lab columns: Section 5.5.*

| Pair | Test tile F1 | Test mAP50-95 | Lab tile F1 | Lab mAP50-95 |
|---|---|---|---|---|
| RF-DETR Small − YOLO11m | +0.005 (−0.002, +0.012) tie | +0.028 (+0.015, +0.040) | +0.468 (+0.406, +0.527) | +0.081 (+0.056, +0.110) |
| RF-DETR Small − RT-DETR-L | +0.014 (+0.006, +0.023) | +0.039 (+0.026, +0.051) | +0.242 (+0.183, +0.304) | +0.072 (+0.052, +0.094) |
| YOLO11m − RT-DETR-L | +0.009 (+0.002, +0.017) | +0.011 (+0.000, +0.022) | −0.226 (−0.276, −0.174) | −0.009 (−0.029, +0.010) tie |
| RF-DETR Small − YOLO11n | +0.007 (−0.000, +0.015) tie | +0.037 (+0.023, +0.048) | +0.426 (+0.362, +0.490) | +0.108 (+0.082, +0.139) |
| YOLO11m − YOLO11n | +0.002 (−0.004, +0.009) tie | +0.009 (−0.002, +0.019) tie | −0.041 (−0.078, −0.004) | +0.027 (+0.016, +0.039) |
| RF-DETR Small − MLP | +0.284 (+0.258, +0.313) | – | +0.587 (+0.545, +0.624) | – |

**Which differences are real.** On test (Tables 3 and 4), RF-DETR Small fits the tightest boxes. Its mAP50-95 lead over every other detector is real (+0.028 to +0.039), and its seeds agree to within 0.001. In tile F1, which drives the restock decision, the four detectors are within 0.014: RF-DETR's lead over the YOLO models is noise, and only RT-DETR-L is reliably behind. YOLO11m ties YOLO11n on both metrics, so eight times the parameters buys nothing a store would notice. Every detector is 0.27–0.29 tile F1 above the MLP and 0.31–0.32 above the SVM. All models score 0.01–0.04 higher on test than on validation, with the same ranking. False alarms on full shelves are rare, but flattered by the source shortcut (Section 6.4).

### 5.3 Training curves

<p align="center"><img src="figures/final/training_curves.png" width="90%"></p>

*Figure 3. Training and validation loss (top; each model's own loss) and validation mAP50-95 (bottom) per epoch; seed 0 solid with its best epoch marked, seeds 1–2 thin. RF-DETR logs no validation loss.*

Figure 3 shows three behaviours:

- **The YOLO models are still learning at epoch 50.** Validation loss falls to the end, and the best epochs are 44–50; the step at epoch 40 is mosaic switching off. They are limited by budget, not overfitting.
- **RF-DETR Small converges fastest.** It reaches about 0.70 mAP50-95 after 5 epochs and is nearly flat from epoch 9. Plausibly its self-supervised backbone already separates shelf, product and empty space.
- **RT-DETR-L overfits.** Validation loss bottoms out at epochs 6–9 and then rises, while mAP50-95 peaks at epochs 18–25. With about 680 unique photos, a 32.8 M-parameter model with an ImageNet CNN backbone memorises the training shelves.

For every model the seeds' best validation mAP50-95 spans at most 0.010.

### 5.4 Ablation

Tahir Zogaj varied two factors, one at a time, on YOLO11n (E3 recipe, three seeds per arm, `barcode/modeling/ablation.py`). He used YOLO11n because a run takes 2 hours, against 4.3 for RF-DETR. Table 5 gives the results; our expectations (`docs/proposal.md` §6) predate the runs.

*Table 5. Ablation on YOLO11n, validation, mean ± std over 3 seeds.*

| Arm | mAP50-95 | mAP50 | Tile F1 | Empty-share error |
|---|---|---|---|---|
| Base: COCO-pretrained, mosaic on | **0.718 ± 0.005** | **0.930 ± 0.007** | **0.900 ± 0.008** | **0.020 ± 0.002** |
| From scratch (random initialisation) | 0.674 ± 0.003 | 0.912 ± 0.006 | 0.882 ± 0.003 | 0.024 ± 0.001 |
| No mosaic augmentation | 0.709 ± 0.007 | 0.926 ± 0.004 | 0.892 ± 0.004 | 0.022 ± 0.001 |

**Pretraining is worth +0.045 mAP50-95**, about ten times the seed spread, but less than the drop of more than 0.10 we expected. 679 unique photos in several augmented copies are enough for a small model to learn the pattern, and the scratch arm was still improving at epoch 50. Pretraining helps box tightness most: scratch loses 0.019 at mAP50 but 0.045 at mAP50-95. **Mosaic is worth +0.009 mAP50-95**, at the low end of the +0.01 to +0.02 we expected and only about 1.5 times the seed spread: a small, likely real gain. Without mosaic the runs peaked earlier (epochs 27–40), so mosaic also acts as a regulariser.

### 5.5 Distribution shift

*Table 6. The lab shelf (109 photos, 1,399 gaps), mean ± std over 3 seeds, beside each model's test score.*

| Model | mAP50-95, test → lab | Tile F1, test → lab | Lab empty-share error |
|---|---|---|---|
| SVM (RBF) | – | 0.600 → 0.167 ± 0.011 | 0.192 ± 0.003 |
| MLP 128-64 | – | 0.636 → 0.200 ± 0.015 | 0.054 ± 0.003 |
| YOLO11n | 0.731 → 0.227 ± 0.007 | 0.914 → 0.376 ± 0.106 | 0.079 ± 0.023 |
| YOLO11m | 0.740 → 0.254 ± 0.015 | 0.916 → 0.322 ± 0.033 | 0.096 ± 0.016 |
| RF-DETR Small | 0.768 → **0.335 ± 0.011** | 0.921 → **0.788 ± 0.019** | **0.029 ± 0.004** |
| RT-DETR-L | 0.729 → 0.263 ± 0.023 | 0.907 → 0.543 ± 0.037 | 0.057 ± 0.002 |

Since the lab gaps are thin and numerous, and thin gaps were already the weak spot on validation (Section 6.5), we expected every detector to lose most of its recall, and mAP50-95 to drop more than mAP50. The drop (Table 6) is larger than we expected and dwarfs every difference between models on test. mAP50-95 fell from 0.73–0.77 to 0.23–0.34, mAP50 from 0.93–0.96 to 0.39–0.54, and box recall from about 0.90 to 0.38–0.48: the detectors find fewer than half of the lab gaps. Box tightness drops more in relative terms (31–44% of test mAP50-95 kept, against 41–56% of mAP50).

RF-DETR Small is the exception at the tile level: tile F1 0.788, against 0.32–0.38 for the YOLO models and 0.54 for RT-DETR-L, and all its lab differences are real (Table 4). Its box recall still falls to 0.39, so it covers the empty area without one box per labelled gap, perhaps with single boxes spanning neighbouring thin gaps (not checked photo by photo). Its less local evidence (Table 7) and its broader label-free pretraining are two candidate reasons; we did not test which matters. RT-DETR-L, behind on test, beats both YOLO models here by 0.18–0.23 tile F1. The YOLO models also vary most between seeds (YOLO11n 0.26–0.46): a confidence tuned on store photos does not carry over.

## 6. Interpretability and Error Analysis

All analyses use validation photos and the seed-0 models. Occlusion, deletion, shortcut and perturbation results come from Tahir Zogaj's notebook `2.0-tz-validation-interpretability-ablation.ipynb` (commit 82caf56). The probes, insertion and randomisation tests come from `barcode/modeling/interpret.py`, which reuses the notebook's photos, patches and detections exactly.

### 6.1 Expectations

Our expectations are in `docs/proposal.md` §7 (commit 797854f, 2026-12-01), ten days before the first result (82caf56): the models should rely on the dark region between a shelf edge and the products above it and, for thin gaps, on the neighbouring facings. Possible shortcuts: image shape or JPEG signature (source), darkness, the lab's white wall, a position prior.

### 6.2 Input-level explanations

We use occlusion sensitivity [18]. Each cell of the 13 × 13 grid is covered by a 32 × 32 noise patch (black would look like a gap), and we record the drop in a detected gap's confidence. Occlusion treats every model as a black box, so CNN and transformer maps are comparable. We map up to 3 correct detections on each of 12 random validation store photos (30–32 per model).

*Table 7. Share of the confidence drop from patches inside the box, in a 32-pixel ring around it, and elsewhere. The box covers about 5% of the photo, the ring 8.5%.*

| Model | Inside the box | Ring | Rest of the photo |
|---|---|---|---|
| YOLO11n fine-tuned (E3) | 0.783 | 0.186 | 0.031 |
| YOLO11m | 0.762 | 0.214 | 0.024 |
| RT-DETR-L | 0.727 | 0.221 | 0.052 |
| RF-DETR Small | 0.690 | 0.161 | 0.148 |

<p align="center"><img src="figures/validation/occlusion_examples.png" width="46%"></p>

*Figure 4. Occlusion maps on three validation photos (columns: YOLO11n E3, YOLO11m, RT-DETR-L, RF-DETR Small). Orange patches cost the detected gap (blue box) the most confidence.*

The expectation held for the core of the gap and partly for the context (Table 7, Figure 4). 69–78% of the evidence lies inside the box and 16–22% in the ring, which holds the shelf edge and the neighbouring facings. The CNNs are the most local. RF-DETR draws 15% from the rest of the photo, five times YOLO11n's share, consistent with global self-attention. We saw no position prior. The maps cover correct detections only, on 12 photos instead of the 40 we planned.

### 6.3 Representation-level analysis

We fit linear probes [22] on per-tile features, averaging each feature map over each tile's footprint (26,026 tiles). The layers are YOLO11m's SPPF output (backbone layer 9, 512 channels), its layers 2, 4 and 6, and RF-DETR's last ViT encoder output (384 channels). A logistic regression with 5-fold cross-validation, whole photos per fold, decodes three things: whether the tile is empty, the source (SKU-110K or Roboflow) and the lighting group. Controls are the same layers with random weights and the baselines' hand-made features.

*Table 8. Linear probes on validation tiles. AP: average precision (chance 0.139). Lighting: balanced accuracy (chance 0.333).*

| Features | Empty: AUC | Empty: AP | Source: AUC | Lighting |
|---|---|---|---|---|
| Hand-made tile features (baselines) | 0.887 | 0.542 | 0.937 | 0.676 |
| YOLO11m, layer 6 | 0.963 | 0.828 | 0.982 | 0.517 |
| YOLO11m, SPPF output (layer 9) | 0.946 | 0.776 | 0.997 | 0.443 |
| YOLO11m, SPPF output, random weights | 0.813 | 0.444 | 0.988 | 0.793 |
| RF-DETR Small, last encoder output | **0.978** | **0.909** | 1.000 | 0.555 |
| RF-DETR Small, random weights | 0.840 | 0.495 | 0.996 | 0.925 |

**Emptiness is linearly readable, and training put it there** (Table 8). Probe AUC is 0.95 for YOLO11m and 0.98 for RF-DETR, against 0.81–0.84 with random weights and 0.89 for hand-made features. RF-DETR separates empty tiles best (AP 0.91 against 0.78). **Training removes lighting.** Random features give the lighting group away (0.79 and 0.93), whereas trained YOLO11m loses it layer by layer (0.74 at layer 2 to 0.44 at the SPPF), consistent with its robustness to brightness (Section 6.4). **Source is readable from everything**, random features included (AUC 0.94–1.00), because full shelves look different, so the probe cannot tell whether a model uses it.

**Intervention.** We removed the probe's "empty" direction from YOLO11m's SPPF output during inference, then the next 7 directions found by refitting on the residual, as in iterative nullspace projection [23], and compared with as many random directions. Nothing changed. Tile F1 stayed at 0.886–0.887 (random directions: 0.886), mAP50-95 at 0.695–0.696, and the probe still decodes emptiness at AUC 0.89. Emptiness is encoded redundantly: a probe shows what is present, not the route the detector takes. We did not train a sparse autoencoder.

### 6.4 Sanity checks

**Deletion and insertion.** Covering the 4 highest-ranked patches cuts a detection to 0.00–0.02 of its confidence for YOLO11n, YOLO11m and RT-DETR-L and to 0.22 for RF-DETR, against 0.88–0.97 for 4 random patches. That ranking comes from the same single-patch drops, so we added the reverse test, which is not circular. Starting from a fully covered photo, we uncover the k highest-ranked patches (Figure 5). With 8 patches (5% of the photo) the detection returns at 0.62, 0.64, 0.47 and 0.28 of its confidence for YOLO11n, YOLO11m, RT-DETR-L and RF-DETR; with 8 random patches it returns at most 0.004.

![Figure 5](figures/final/insertion_test.png)

*Figure 5. Insertion test: confidence relative to the intact photo when only the k highest-ranked (solid) or k random (dashed) patches are uncovered; mean over 30–32 detections.*

**Weight randomisation.** Following Adebayo et al. [19], we re-initialised YOLO11m and RF-DETR cumulatively from the output back and recomputed every map. A random model may output no box, so these maps use the raw score: the highest gap probability among outputs centred in the detected box, before non-maximum suppression. For the trained models this matches the standard map (rank correlation 0.98 and 1.00). The maps pass: once the head is randomised, the rank correlation with the trained map stays between −0.12 and +0.08 (Figure 6). One caveat concerns YOLO11m. The correlation of absolute values falls slowly (0.65 after the head) and reaches 0 only once every layer is random, because its outputs sit on a fixed grid and a patch inside the box always disturbs the outputs centred there. Part of the CNNs' locality in Table 7 is architecture, not learning.

<p align="center"><img src="figures/final/randomization_test.png" width="70%"></p>

*Figure 6. Cascading weight randomisation: rank correlation between the trained map and the map after the named layers and all layers after them are re-initialised (solid: signed; dashed: absolute values).*

**Shortcut probe and perturbations.** We re-encoded the SKU-110K full shelves to look like gap photos (416 × 416, Roboflow's JPEG rate). On the 40 training shelves, YOLO11n (E3) and YOLO11m each went from 1 shelf with a false box to 7, RT-DETR-L from 1 to 2, and RF-DETR stayed at 1. On the 8 validation shelves the changes were within one shelf. The YOLO models partly learned "a full shelf is not 416 × 416", which flatters their false-alarm rate. Scaling brightness by 0.6 or 1.4 changes mAP50-95 by at most 0.012, so no model relies on darkness as such. Blur (σ = 2) hurts most (−0.076 to −0.155), and mirroring changes at most 0.014.

### 6.5 Errors

With one class, every error is a missed gap, an extra box or a box that fits badly. Table 9 gives recall by gap type.

*Table 9. Recall of labelled gaps on validation at the tuned confidence (IoU ≥ 0.5). Small and large: thirds of box area; thin: width/height < 0.5. Spread: largest minus smallest lighting group, in points.*

| Model | Small | Large | Thin | Other | Dark | Medium | Bright | Spread |
|---|---|---|---|---|---|---|---|---|
| YOLO11n pilot (E1) | 0.729 | 0.938 | 0.762 | 0.909 | 0.832 | 0.865 | 0.859 | 3.3 |
| YOLO11n fine-tuned (E3) | 0.831 | 0.955 | 0.871 | 0.934 | 0.898 | 0.939 | 0.894 | 4.5 |
| YOLO11m | 0.814 | 0.938 | 0.833 | 0.922 | 0.873 | 0.896 | 0.894 | 2.3 |
| RT-DETR-L | 0.785 | 0.944 | 0.838 | 0.928 | 0.873 | 0.945 | 0.865 | 8.0 |
| RF-DETR Small | 0.768 | 0.944 | 0.848 | 0.903 | 0.858 | 0.908 | 0.882 | 5.0 |

The models miss small and thin gaps: recall is 0.73–0.83 on the smallest third against 0.94–0.96 on the largest, and 0.76–0.87 on thin gaps against 0.90–0.93 for the rest. A thin gap is a narrow dark stripe between two facings. Our reading, not yet checked on the missed gaps themselves, is that the models confuse it with spaces between products and with dark packaging. For the pilot, RT-DETR-L and RF-DETR, 82–89% of misses are near-misses (a box with IoU 0.3–0.5 exists), against 55–56% for the fine-tuned YOLO models, so the transformers' misses are mostly box-fit errors. Calibration is reasonable (expected calibration error 0.04–0.07) except for the over-confident RT-DETR-L (0.093). The maps explain this only in part: a 15-pixel gap has little evidence of its own inside its box and ring, and the lab shelf is made of such gaps, but the maps predict neither the size of the lab drop nor why RF-DETR holds up.

## 7. Responsible AI

This section follows UDL Chapter 21 [20] and D2L §4.7 [21], as in our December 1 post (**[team: add the link]**).

**Distribution shift.** A deployed model would meet other stores, coolers, camera heights, lighting and packaging. On our lab shelf, the best model's tile F1 falls from 0.921 to 0.788, the others' fall to 0.32–0.54, and every model finds fewer than half of the gaps. A store that trusted our test numbers would miss most of its gaps without knowing it. Before deployment we would score the model on a few hundred labelled photos from the target store, set the alert level there, monitor how often flagged shelves turn out to be full, and retrain when the score drops.

**Lighting subgroups.** We fixed a criterion in advance: recall within 5 points across dark, medium and bright photos (`docs/checkpoint.md`). The YOLO models pass (2.3–4.5 points), RF-DETR is at the limit (5.0) and RT-DETR-L fails (8.0), so a store with dim aisles would get more missed gaps from it.

**Foreseeable misuse.** Gap counts could become scores that blame staff, a way to monitor workers in the photos, or a way to track competitors' stock. Shelf-level alerts instead of per-person scores, blurring people and keeping photos local reduce the risk; our demo runs on one computer and stores nothing.

**Data terms.** The Roboflow data is CC BY 4.0, credited here and in `data/README.md`. SKU-110K is for "academic and non-commercial purposes" only [15], and we use 57 of its images for coursework (**[team: make the repository private or remove these images before the final tag]**). The photos carry no personal labels, but we have not screened every image for bystanders.

**What changed because of the post** (**[team: confirm]**): the lighting audit with a pre-set criterion, the shortcut probe, and a local-only demo.

## 8. Discussion

**What worked.** Fixing the split mattered more than any model choice; without it, every number would be inflated by copies of test photos. Pretraining came next (+0.045 mAP50-95 even with 679 unique photos). RF-DETR Small was best throughout. Its lead is 0.005–0.014 tile F1 on store photos like the training data but 0.24–0.47 on the new site: the backbone matters most where the data is new.

**What did not work.** Capacity alone did not help: YOLO11m ties YOLO11n with eight times the parameters. RT-DETR-L overfits within 10–20 epochs, has the lowest precision and the worst calibration, and fails the lighting criterion; with an ImageNet CNN backbone and a 6-layer decoder, it has the most to learn from the least data. Faster R-CNN was too slow on our laptops to train (11.3 minutes per epoch).

**Limitations.**
- *Small evaluation sets.* About 150 test photos cannot separate tile-F1 differences under about 0.01, so we rank the detectors by box tightness, not by the restock metric.
- *One store dataset and one lab shelf.* Neither tells us how a model would do in a new store.
- *The source shortcut is still open.* We did not retrain with re-encoded full shelves or test on real full-shelf photos.
- *Unequal budgets and thin interpretability evidence.* RF-DETR trained 30 epochs and the others 50, while the YOLO models were still improving. The maps cover correct detections on 12 photos only.

## 9. Teamwork

*Table 10. Roles and contributions (roles from `docs/proposal.md`; links go to commits).*

| Member | Declared role | Work streams owned | Main contributions |
|---|---|---|---|
| Qazim Pali (@qpali) | infrastructure and reproducibility | data engineering; deep models 2 and 3; shared scorer; distribution shift; responsible AI; demo | repository skeleton ([a233972](https://github.com/csci1910-barcode/barcode-project/commit/a233972)); EDA and cleaning ([fa92108](https://github.com/csci1910-barcode/barcode-project/commit/fa92108), [f2b340f](https://github.com/csci1910-barcode/barcode-project/commit/f2b340f)); split v2 and lab shelf ([78357ff](https://github.com/csci1910-barcode/barcode-project/commit/78357ff)); tile baselines and MLP ([dadec3f](https://github.com/csci1910-barcode/barcode-project/commit/dadec3f)); data README and experiment log ([ca96436](https://github.com/csci1910-barcode/barcode-project/commit/ca96436)); YOLO11m, RF-DETR, RT-DETR-L, scorer and demo ([e2526ee](https://github.com/csci1910-barcode/barcode-project/commit/e2526ee)); demo redesign ([PR #1](https://github.com/csci1910-barcode/barcode-project/pull/1)); extra seeds, test and lab scoring, probes and sanity checks, this report |
| Tahir Zogaj (@TahirZogaj) | experimentation | baselines; ablation | YOLO11n pilot E1 ([fa7f9f3](https://github.com/csci1910-barcode/barcode-project/commit/fa7f9f3)); classical tile baselines ([0475e59](https://github.com/csci1910-barcode/barcode-project/commit/0475e59)); validation and interpretability notebook ([82caf56](https://github.com/csci1910-barcode/barcode-project/commit/82caf56)); YOLO11n seeds, ablation and seed options ([d8d3020](https://github.com/csci1910-barcode/barcode-project/commit/d8d3020)) |
| Feriha Ozturk (@ferihao) | analysis and documentation | EDA; deep model 1 (YOLO11n); interpretability; README and report | EDA notebook and figures ([a01ac65](https://github.com/csci1910-barcode/barcode-project/commit/a01ac65), [1dc2b7a](https://github.com/csci1910-barcode/barcode-project/commit/1dc2b7a)); YOLO11n fine-tuning E3 ([6758cf6](https://github.com/csci1910-barcode/barcode-project/commit/6758cf6), [2a259ab](https://github.com/csci1910-barcode/barcode-project/commit/2a259ab)); README and reproduction steps ([9d3fa22](https://github.com/csci1910-barcode/barcode-project/commit/9d3fa22), [429a175](https://github.com/csci1910-barcode/barcode-project/commit/429a175), [d42a893](https://github.com/csci1910-barcode/barcode-project/commit/d42a893)); progress update ([91ccb5c](https://github.com/csci1910-barcode/barcode-project/commit/91ccb5c)); proposal ([797854f](https://github.com/csci1910-barcode/barcode-project/commit/797854f)) |

**How we worked.** **[Team to write: meetings, how decisions were made, one disagreement and its resolution, what we would change, whether the workload was even.]** Work was split by stream (Table 10), long runs were queued one at a time on whichever laptop was free (`runs/train-queue.status`), and decisions such as moving to split v2 are recorded in `docs/`.

**Reproducibility test.** **[Team: name and date.]** A fresh clone ran `make checkpoint` and reproduced the MLP baseline (tile F1 0.639 ± 0.014 against 0.634 ± 0.009).

## 10. Conclusion

We asked whether one shelf photo is enough for a deep detector to find the empty spaces a store manager needs to restock. For store photos like our training data, it is: on our test set RF-DETR Small reaches tile F1 0.921 and mAP50-95 0.768, with the empty share off by 1.4 points, and the other detectors are within 0.014 tile F1 of it. The main limitation is distribution shift: on a lab shelf no model saw, every model finds fewer than half of the gaps (mAP50-95 0.23–0.34), and only RF-DETR Small keeps a usable tile F1 (0.79). Next, we would label about 200 photos from a second store, for testing and fine-tuning, since the site, not the model, is now the largest source of error.

## AI-Use Statement

We used Claude Code (Anthropic) for code drafts, debugging and editing this report; we ran and read all AI-written code, and every number comes from a script and a file in the repository. The full record is in `docs/ai-usage.md`.

## References

[1] T. W. Gruen, D. S. Corsten, and S. Bharadwaj, *Retail Out-of-Stocks: A Worldwide Examination of Extent, Causes and Consumer Responses*. Washington, DC, USA: Grocery Manufacturers of America, 2002. [Online]. Available: https://www.supplychain247.com/images/pdfs/GMA_2002_Worldwide_OOS_Study.pdf

[2] L. Rosado, J. Gonçalves, J. Costa, D. Ribeiro, and F. Soares, "Supervised learning for out-of-stock detection in panoramas of retail shelves," in *Proc. IEEE Int. Conf. Imaging Syst. Techn. (IST)*, 2016, pp. 406–411, doi: 10.1109/IST.2016.7738260.

[3] K. Higa and K. Iwamoto, "Robust shelf monitoring using supervised learning for improving on-shelf availability in retail stores," *Sensors*, vol. 19, no. 12, Art. no. 2722, 2019, doi: 10.3390/s19122722.

[4] R. Yilmazer and D. Birant, "Shelf auditing based on image classification using semi-supervised deep learning to increase on-shelf availability in grocery stores," *Sensors*, vol. 21, no. 2, Art. no. 327, 2021, doi: 10.3390/s21020327.

[5] F. Šikić, Z. Kalafatić, M. Subašić, and S. Lončarić, "Enhanced out-of-stock detection in retail shelf images based on deep learning," *Sensors*, vol. 24, no. 2, Art. no. 693, 2024, doi: 10.3390/s24020693.

[6] F. Šikić and S. Lončarić, "OOS-DSD: Improving out-of-stock detection in retail images using auxiliary tasks," arXiv:2510.16508, 2025. [Online]. Available: https://arxiv.org/abs/2510.16508

[7] SRM University, "Retail shelf availability" (version 2), Roboflow Universe, 2023, license CC BY 4.0. [Online]. Available: https://universe.roboflow.com/srm-university-52jqz/retail-shelf-avialability

[8] J-RohithKumar, "On-Shelf-Availability-Detection," GitHub repository, accessed Dec. 14, 2026. [Online]. Available: https://github.com/J-RohithKumar/On-Shelf-Availability-Detection

[9] S. Fatima *et al.*, "StockSense-R2: Robust and cost-aware deep learning for retail shelf-void detection," *Eng. Technol. Appl. Sci. Res.*, vol. 16, no. 5, pp. 40215–40221, 2026, doi: 10.48084/etasr.20966.

[10] G. Jocher and J. Qiu, *Ultralytics YOLO11*, version 11.0.0, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics

[11] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs beat YOLOs on real-time object detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 16965–16974, doi: 10.1109/CVPR52733.2024.01605.

[12] I. Robinson, P. Robicheaux, M. Popov, D. Ramanan, and N. Peri, "RF-DETR: Neural architecture search for real-time detection transformers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2026, arXiv:2511.09554.

[13] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Trans. Mach. Learn. Res.*, 2024, arXiv:2304.07193.

[14] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020, pp. 213–229, doi: 10.1007/978-3-030-58452-8_13.

[15] E. Goldman, R. Herzig, A. Eisenschtat, J. Goldberger, and T. Hassner, "Precise detection in densely packed scenes," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 5222–5231, doi: 10.1109/CVPR.2019.00537. Dataset: https://github.com/eg4000/SKU110K_CVPR19

[16] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, pp. 1–21, 2012, doi: 10.1145/2382577.2382579.

[17] B. Barz and J. Denzler, "Do we train on test data? Purging CIFAR of near-duplicates," *J. Imaging*, vol. 6, no. 6, Art. no. 41, 2020, doi: 10.3390/jimaging6060041.

[18] M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional networks," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2014, pp. 818–833, doi: 10.1007/978-3-319-10590-1_53.

[19] J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, 2018, pp. 9505–9515.

[20] S. J. D. Prince, *Understanding Deep Learning*. Cambridge, MA, USA: MIT Press, 2023, ch. 21, "Deep learning and ethics." [Online]. Available: https://udlbook.github.io/udlbook/

[21] A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into Deep Learning*. Cambridge, U.K.: Cambridge Univ. Press, 2024, §4.7, "Environment and distribution shift," doi: 10.1017/9781009389426.

[22] G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," in *Proc. Int. Conf. Learn. Represent. (ICLR) Workshop*, 2017, arXiv:1610.01644.

[23] S. Ravfogel, Y. Elazar, H. Gonen, M. Twiton, and Y. Goldberg, "Null it out: Guarding protected attributes by iterative nullspace projection," in *Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2020, pp. 7237–7256.

## Appendix: How to reproduce

`README.md` gives the exact commands; `experiments/README.md` lists every run behind a number in this report (E1–E24),
with its command, settings, seed, split and output folder.

```bash
make requirements && make data && make weights     # pinned environment, data and every checkpoint (v2-files release)
python -m barcode.modeling.final_eval              # Tables 3, 4 and 6 from the downloaded checkpoints
python -m barcode.modeling.score_seeds             # Table 2 (YOLO11m, RF-DETR Small, RT-DETR-L)
python -m barcode.modeling.ablation summary        # Table 2 (YOLO11n) and Table 5
make checkpoint                                    # split v2 and the tile baselines
python -m barcode.plots training-curves            # Figure 3
python -m barcode.modeling.interpret probe         # Table 8; `insertion` -> Figure 5, `randomization` -> Figure 6
```

Training from scratch: `python -m barcode.modeling.ablation train {base,scratch,nomosaic} --seeds 0,1,2`,
`python -m barcode.modeling.detectors train {yolo11m,rtdetr-l} --seed N` and
`.venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small --seed N` (after `make rfdetr-env`), for N = 0, 1, 2.
