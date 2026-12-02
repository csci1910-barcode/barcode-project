# Finding Empty Shelf Space: detecting out-of-stock gaps on retail shelf photos with YOLO11, RF-DETR and RT-DETR, tested on a held-out shelf

**Team:** Barcode (GitHub organization `csci1910-barcode`)  
**Repository:** https://github.com/csci1910-barcode/barcode-project  
**Date:** 2026-11-30

| Member | GitHub handle | Primary role | Work streams owned |
|---|---|---|---|
| Qazim Pali | @qpali | infrastructure and reproducibility | EDA, data engineering (split v2, `make checkpoint`); deep model 2 (RF-DETR) and deep model 3 (RT-DETR-L); shared scorer, uncertainty (seeds, paired bootstrap); distribution-shift evaluation; responsible-AI audit; demo app |
| Tahir Zogaj | @TahirZogaj | experimentation | baselines (classical and MLP); ablation (pretraining, mosaic augmentation) |
| Feriha Ozturk | @ferihao | analysis and documentation | EDA, deep model 1 (YOLO11n, 3 seeds); interpretability; README, experiment log and final report |

---

## 1. Question and stakeholder

- **Task:** input is one retail shelf photo; output is a box around every empty shelf space (`gap`), from which we compute the share of the shelf that is empty. A prediction is correct when its box overlaps a labelled gap with IoU ≥ 0.5 (mAP50-95 averages IoU 0.50 to 0.95). Example: validation photo `DSC02744` has 4 labelled gaps covering 45% of the shelf; RF-DETR Small finds 4 boxes covering 44.4%.
- **Stakeholder:** a grocery store's operations or replenishment manager. The decision is whether to send an associate to restock a shelf now or at the next scheduled round; our demo flags a shelf when the empty share passes an adjustable level (default 15%).
- **Why deep learning:** a gap is a medium to large dark region (5-30% of the photo wide) with soft edges, recognised by its context (shelf edge, price rail, neighbouring facings). Classical tile classifiers on hand-made colour, edge and HOG features reach gap F1 0.61-0.64 on validation; the detectors reach 0.88-0.92 on the same tiles.

## 2. Prior work

| Source (with link) | Data | Method | Reported result |
|---|---|---|---|
| Goldman et al., CVPR 2019, [arXiv:1904.00853](https://arxiv.org/abs/1904.00853) | SKU-110K: 11,762 dense retail shelf images | Soft-IoU layer and EM-Merger on a RetinaNet-style detector (detects products, not gaps) | AP 0.492 (IoU .50:.95); RetinaNet 0.455, Faster R-CNN 0.045 |
| Šikić et al., Sensors 2024, [Enhanced Out-of-Stock Detection in Retail Shelf Images](https://pmc.ncbi.nlm.nih.gov/articles/PMC10819825) | 511 in-house shelf images, 4 retailers, 1,210 out-of-stock instances | detector pre-trained on augmented shelf images, then fine-tuned | AP 86.3% (fully empty), 83.7% (frontal out-of-stock) |
| Šikić and Lončarić 2025, [OOS-DSD, arXiv:2510.16508](https://arxiv.org/abs/2510.16508) | out-of-stock shelf images (see paper) | YOLOv8 with auxiliary segmentation and depth branches | +1.8 mAP over earlier out-of-stock methods |
| Zhao et al., CVPR 2024, [RT-DETR, arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | COCO | hybrid CNN/transformer encoder, set prediction, no NMS | RT-DETR-L 53.0 AP at 114 FPS (paper v1; later versions rename it R50: 53.1 AP) |
| Robinson et al., 2025, [RF-DETR, arXiv:2511.09554](https://arxiv.org/abs/2511.09554) | COCO | DINOv2 ViT backbone, architecture search, set prediction | RF-DETR Small 53.0 AP at 3.5 ms (project README) |
| Ultralytics [YOLO11](https://docs.ultralytics.com/models/yolo11/) | COCO | one-stage CNN | mAP50-95 39.5 (n, 2.6M parameters), 51.5 (m, 20.1M) |

We found no published benchmark on the Roboflow shelf-gap set we use. Our project adds a leak-free, group-aware split (88% of the original validation and test images had a copy in train), three detector families compared with seeds and paired bootstrap intervals, and a test on a different site that the cited work does not report.

## 3. Data

- **Source and license:** Retail shelf availability, Roboflow Universe, version 2 (exported 2024-01-09), https://universe.roboflow.com/srm-university-52jqz/retail-shelf-avialability, CC BY 4.0. Fully stocked shelves from SKU-110K (https://github.com/eg4000/SKU110K_CVPR19, Ultralytics Platform export 2026-10-23), listed as "Research"; we use 57 of its 11,739 images as "no gap" examples.
- **Downloaded:** yes, 2026-11-14 by Qazim Pali. Roboflow export 146 MB, processed split 125 MB, the 57 SKU-110K images 9.4 MB; all in git, so every member has them (the raw export is removed from git before final submission; see `data/README.md`).
- **Size and format:** 3,173 train/val/test images plus 109 shift images, 416×416 JPEG with YOLO-format boxes, one class `gap`. Models read 640 px (YOLO11, RT-DETR-L) or 512 px (RF-DETR).
- **Labels:** 10,874 / 530 / 568 gap boxes in train / val / test and 1,399 in the shift set (median 4 per photo). 13.9% of validation tiles are gap (about 1 to 6.2); 57 of 3,173 images (1.8%) are fully stocked shelves.
- **Known problems:** (1) The 4,588 Roboflow images are only about 1,080 unique photos (3-6 augmented, often mirrored copies each); we group copies with flip-aware perceptual hashes and keep each group in one set. (2) 896 boxes labelled `0` were gaps under another name (merged); the empty `UROP` class was dropped. (3) Source shortcut: every gap photo is 416×416 and no SKU-110K full shelf is, so image size separates the sources (AUC 1.0); we audit this in section 9. (4) 12% of the photos show one lab shelf; it is held out as the shift set.

## 4. Evaluation plan

- **Splits:** train 2,862 / val 154 / test 157 images, about 70/15/15 by unique photo (train keeps augmented copies; val and test keep one file per copy cluster). Group rule: same Roboflow source name or perceptual-hash distance ≤ 12. Fixed by `python -m barcode.split` from the saved index `data/interim/retail-gap/manifest.csv`, seed 42, with assertions that no group sits in two sets.
- **Held-out distribution-shift setting:** the lab shelf, 109 photos and 1,399 gap boxes, photographed repeatedly with products rearranged, at a different site, camera and lighting from the store photos. It is used for no training or model choice, and is scored once, with test, after the models are frozen.
- **Primary metric:** mAP50-95 on boxes. The restock rule thresholds the empty share, which depends on how tightly boxes fit; the pilot already found gaps (mAP50 about 0.93) and the models differ mostly in box tightness.
- **Secondary metrics:** mAP50, precision, recall; tile F1 and empty-share error on a 13×13 grid (confidence chosen on validation only); false-alarm rate on full shelves; recall per lighting group (dark, medium, bright) and on the shift set; milliseconds per photo and parameters.
- **Uncertainty:** 3 seeds (0, 1, 2) for every model in the final table, reported as mean ± standard deviation; model differences use a paired bootstrap over photos (1,000 resamples), and a difference under 0.01 mAP50-95 counts as a tie. So far each large detector has one seed.

## 5. Baselines

| Baseline | Model | Input features or representation | Owner |
|---|---|---|---|
| Non-deep | Naive Bayes, logistic regression, decision tree, random forest, SVM (RBF). Best: SVM, gap F1 0.608 ± 0.007 | 32×32 tiles (13×13 grid): colour, brightness, edges, HOG, position | Tahir Zogaj |
| Simple neural | MLP 128-64, gap F1 0.634 ± 0.009 (a fresh-clone rerun gave 0.639 ± 0.014) | same tile features | Tahir Zogaj |

A trivial predictor that always answers "no gap" scores gap F1 0.000 (accuracy 0.861, empty-share error 0.139); a uniform random class scores 0.216. Baselines cannot output boxes, so they are scored on tiles; the detectors are scored on the same tiles (3 seeds, validation split v2).

## 6. Planned deep models and ablation

All three are COCO-pretrained, trained on split v2 with the best epoch chosen on validation. Validation mAP50-95 so far, one seed each, is in brackets.

| Model | Architecture and input | Pretrained? (which checkpoint) | Why it suits this data | Owner |
|---|---|---|---|---|
| Deep model 1 | YOLO11n (2.6M) and YOLO11m (20.1M): one-stage CNN, 640 px | COCO `yolo11n.pt`, `yolo11m.pt` (n 0.714 on split v1, m 0.725) | fast, strong default for medium to large regions; n is cheap enough for seeds and ablations | Feriha Ozturk|
| Deep model 2 | RF-DETR Small (31.8M): DINOv2 ViT backbone, set prediction without NMS, 512 px multi-scale | COCO RF-DETR Small (0.734) | built for fine-tuning on small datasets; strong box regression on medium to large objects | Qazim Pali |
| Deep model 3 | RT-DETR-L (32.8M): CNN backbone with hybrid transformer encoder and decoder, 640 px | COCO RT-DETR-L (0.695) | transformer detector with a CNN backbone, so it separates backbone type from the DETR head | Qazim Pali |

Models 2 and 3 share the DETR-style head but differ in backbone and pretraining. A fourth, Faster R-CNN (two-stage), runs on Colab only if the seed runs finish by Dec 6; it is not counted above.

**Ablation:** two factors, varied one at a time on the YOLO11n E3 recipe (AdamW, cosine learning rate, 50 epochs, 3 seeds per setting). We use YOLO11n rather than our best model because one run takes about 2 h against 4.3 h for RF-DETR, and the ablation needs 6 new runs.

| Factor | Settings compared | Expected effect | Owner |
|---|---|---|---|
| Pretraining | COCO-pretrained vs. random initialisation | large drop without pretraining (more than 0.10 mAP50-95): only about 680 unique training photos | Tahir Zogaj |
| Mosaic augmentation | on until the last 10 epochs vs. off | small gain from mosaic (+0.01 to +0.02), because it adds scene variety to few unique photos | Tahir Zogaj |

## 7. Interpretability plan

- **Expectation (written before any results):** the models should rely on the dark, empty region between a shelf edge and the products above, and on the neighbouring product facings for thin vertical gaps (the pilot scored these only 0.3-0.5). Shortcuts or spurious features would be: image shape or JPEG signature (source), overall darkness, the lab shelf's wall background, and a position prior (gaps on the bottom shelf).
- **Input-level method:** occlusion sensitivity (sliding patch, change in the confidence of each detected gap) on 40 validation photos, run identically on all three detectors so the maps are comparable.
- **Representation-level method:** linear probes on a named hidden layer (YOLO11m backbone layer 9, the SPPF output, and the last encoder output of RF-DETR), pooled per tile. We probe for "tile is gap", and for the shortcut variables: source (SKU-110K vs. Roboflow, after re-encoding to 416×416), site (lab vs. store) and lighting group.
- **Sanity checks:** weight-randomization test (re-initialise layers from the head backwards; map similarity to the trained model's map should fall towards zero) and a deletion/insertion test (remove the most important pixels first; confidence should fall faster than for random order).
- **Link to errors:** compare maps on missed thin gaps, on false alarms on full shelves, and on shift-set photos where recall drops; check whether the probes decode source, site or lighting well enough to explain those errors.
- **Owner:** Feriha Ozturk.

## 8. Responsible use

- **Distribution-shift risk:** a deployed model would meet new store layouts, lighting, camera heights and angles, glass-door coolers and other packaging. The lab shelf (one site, one camera) is our test of this, and the 88% leakage we found shows that a random split would have hidden it.
- **Foreseeable misuse:** gap counts could be turned into a score to blame store staff or suppliers, or used to monitor workers, instead of triggering restocking. Photographing competitors' shelves at scale is another use. Our demo runs on one computer, stores nothing and has no accounts.
- **Data terms and privacy:** the Roboflow data is CC BY 4.0 (attribution required); SKU-110K is listed as "Research" and we only use 57 images for coursework. The photos are of shelves and carry no personal labels, but we have not screened every image for bystanders.

## 9. Compute, risks and fallback

- **Compute:** training runs on Apple laptops (an M4 Pro GPU with 48 GB for the large models, M-series laptops for YOLO11n). Largest run: RF-DETR Small, 4.3 h for 30 epochs; two extra seeds for all three detectors is about 24 h, run one job at a time (two at once exhausted memory).
- **Biggest risk:** the source shortcut: a low false-alarm rate on full shelves may come from recognising SKU-110K rather than an intact shelf. We will know by Fri Dec 4: retrain with the SKU-110K shelves re-encoded to 416×416 at matching JPEG quality and compare false alarms (pass: ≤ 10%), and score about 50 of our own full-shelf phone photos. Fallback: report full-shelf false alarms only on our own photos and make no full-shelf claim from the SKU-110K images; the gap detection results do not depend on it. If the seed queue is not finished by Dec 6, we report the unfinished model with one seed and say so.

## 10. Timeline

| Date | Milestone | Owner |
|---|---|---|
| Tue Nov 24 | Done: split v2 frozen, shift set held out, `make checkpoint`, 3-seed baselines on validation | Qazim Pali, Tahir Zogaj,Feriha Ozturk |
| Sat Nov 28 | Done: YOLO11m, RF-DETR Small and RT-DETR-L trained (1 seed), shared scorer, bootstrap, demo app | Qazim Pali, Feriha Ozturk |
| Mon Nov 30 | Proposal brought into the course format | Feriha Ozturk |
| Tue Dec 1 | Responsible-AI post; start the shortcut check and YOLO11n seeds 1-2; `docs/ai-usage.md` created | Qazim Pali, Feriha Ozturk |
| Fri Dec 4 | Shortcut check done (re-encoded retrain, phone photos); ablation arms (scratch, mosaic off) trained | Tahir Zogaj |
| Sun Dec 6 | Seeds 1-2 for YOLO11m, RF-DETR Small, RT-DETR-L finished; interpretability run on validation | Qazim Pali, Feriha Ozturk |
| Mon Dec 7 | Models frozen on validation; test and shift set scored once | Qazim Pali |
| Tue Dec 8 | All models and ablations run; full draft deck for rehearsal | all |
| Tue Dec 15 | Report, repository and presentation | all |

## 11. AI use and references

- **Planned AI use:** Claude Code (Anthropic) for code drafts, debugging and editing documents. Every use is logged in `docs/ai-usage.md` (date, member, tool, what was asked, what we kept or changed). AI-written code is run and read before use, and every reported number comes from a script in the repository, not from an AI answer.
- **References:**
  - Goldman, E., Herzig, R., Eisenschtat, A., Goldberger, J., Hassner, T. *Precise Detection in Densely Packed Scenes.* CVPR 2019. https://arxiv.org/abs/1904.00853
  - Šikić, F., et al. *Enhanced Out-of-Stock Detection in Retail Shelf Images Based on Deep Learning.* Sensors 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC10819825
  - Šikić, F., Lončarić, S. *OOS-DSD.* arXiv:2510.16508, 2025. https://arxiv.org/abs/2510.16508
  - Zhao, Y., et al. *DETRs Beat YOLOs on Real-time Object Detection.* CVPR 2024. https://arxiv.org/abs/2304.08069
  - Robinson, I., et al. *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers.* arXiv:2511.09554, 2025. https://arxiv.org/abs/2511.09554
  - Oquab, M., et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. https://arxiv.org/abs/2304.07193
  - Ultralytics. *YOLO11.* https://docs.ultralytics.com/models/yolo11/
  - Adebayo, J., et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018. https://arxiv.org/abs/1810.03292
  - Petsiuk, V., Das, A., Saenko, K. *RISE: Randomized Input Sampling for Explanation of Black-box Models.* BMVC 2018. https://arxiv.org/abs/1806.07421
  - Zeiler, M., Fergus, R. *Visualizing and Understanding Convolutional Networks.* ECCV 2014. https://arxiv.org/abs/1311.2901
  - Roboflow Universe, *Retail shelf availability* (v2). https://universe.roboflow.com/srm-university-52jqz/retail-shelf-avialability
