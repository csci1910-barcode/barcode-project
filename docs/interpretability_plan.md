# Interpretability plan

Owner: Feriha Ozturk. The plan below is §7 of `docs/proposal.md`, copied unchanged from commit
[797854f](https://github.com/csci1910-barcode/barcode-project/commit/797854f) (2026-12-01), ten days before the
first interpretability result (commit [82caf56](https://github.com/csci1910-barcode/barcode-project/commit/82caf56),
2026-12-11). The second part records what was run against it; results are in Section 6 of
`reports/final_report.md`.

## Plan (as written on 2026-12-01)

- **Expectation (written before any results):** the models should rely on the dark, empty region between a shelf edge and the products above, and on the neighbouring product facings for thin vertical gaps (the pilot scored these only 0.3-0.5). Shortcuts or spurious features would be: image shape or JPEG signature (source), overall darkness, the lab shelf's wall background, and a position prior (gaps on the bottom shelf).
- **Input-level method:** occlusion sensitivity (sliding patch, change in the confidence of each detected gap) on 40 validation photos, run identically on all three detectors so the maps are comparable.
- **Representation-level method:** linear probes on a named hidden layer (YOLO11m backbone layer 9, the SPPF output, and the last encoder output of RF-DETR), pooled per tile. We probe for "tile is gap", and for the shortcut variables: source (SKU-110K vs. Roboflow, after re-encoding to 416×416), site (lab vs. store) and lighting group.
- **Sanity checks:** weight-randomization test (re-initialise layers from the head backwards; map similarity to the trained model's map should fall towards zero) and a deletion/insertion test (remove the most important pixels first; confidence should fall faster than for random order).
- **Link to errors:** compare maps on missed thin gaps, on false alarms on full shelves, and on shift-set photos where recall drops; check whether the probes decode source, site or lighting well enough to explain those errors.

## What was run

| Planned | Done | Where | Differences from the plan |
|---|---|---|---|
| Occlusion sensitivity, all detectors | yes: YOLO11n (E3), YOLO11m, RT-DETR-L, RF-DETR Small | notebook `2.0-tz-...` → `reports/validation/occlusion_shares.csv` | 12 validation photos (30–32 correct detections per model) instead of 40 |
| Linear probes, YOLO11m layer 9 and RF-DETR last encoder | yes, plus YOLO11m layers 2, 4, 6, random-weight controls and the hand-made tile features | `python -m barcode.modeling.interpret probe` → `reports/interpretability/probes.csv` | source probed on the saved images, not re-encoded; **site not probed** (the lab shelf is held out of validation); an intervention (removing the probe directions, INLP-style) was added |
| Weight randomisation from the head back | yes: YOLO11m and RF-DETR Small | `interpret randomization` → `reports/interpretability/randomization*.csv` | maps use the raw pre-NMS score so they are defined for a random model |
| Deletion / insertion | yes, both | deletion: notebook; insertion: `interpret insertion` → `reports/interpretability/insertion*.csv` | 32 px patches instead of pixels |
| Maps on missed thin gaps, false alarms, shift photos | **no** | – | listed as a limitation in the report (Section 8) |
| Shortcut checks | yes: re-encoded full-shelf probe, brightness and other perturbations | notebook → `reports/validation/shortcut_probe_summary.csv`, `perturbation_delta_map5095.csv` | – |
