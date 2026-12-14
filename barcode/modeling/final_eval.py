"""The one-time final evaluation: every frozen model on the test split and on the lab shelf.

    python -m barcode.modeling.final_eval --dry-run   # lists the runs and their confidences, scores nothing
    python -m barcode.modeling.final_eval             # scores test and shift-lab, once

Every choice was fixed on validation before this runs: the runs (seeds 0-2 of YOLO11n, YOLO11m, RF-DETR Small and
RT-DETR-L; the SVM and MLP tile baselines with seeds 0-2), each run's best epoch, and the confidence for the tile
metrics, each run's own as tuned on validation (reports/deep_models_seeds_val.csv,
reports/yolo11n_v2_seeds_val.csv). Nothing is tuned here. Detections come from the same pre-processing as the
validation scores (Ultralytics val() batches for YOLO and RT-DETR, RF-DETR's own resize) and are matched by the
shared scorer's code, so test, shift and validation numbers are comparable.

Writes reports/final_eval.csv (one row per run and set), final_eval_summary.csv (mean and std over seeds),
final_eval_per_image.csv (tile counts per photo) and final_eval_pairs.csv (paired bootstrap over photos).
"""

import shutil

from loguru import logger
import numpy as np
import pandas as pd
import typer

from barcode.config import PROCESSED_DATA_DIR, REPORTS_DIR
from barcode.modeling.baselines import build, image_paths, make_models, score, true_boxes, true_tiles
from barcode.modeling.detectors import Detector, ap_scores, match
from barcode.modeling.finetune_yolo11n import DATA_YAML, IMGSZ, RUNS_DIR, load_detector, tiles_at

app = typer.Typer()

SETS = {  # name -> (data dir, label split, Ultralytics data.yaml; its "test" key points at the set)
    "test": (PROCESSED_DATA_DIR / "retail-gap", "test", DATA_YAML),
    "shift": (PROCESSED_DATA_DIR / "shift-lab", "shift", PROCESSED_DATA_DIR / "shift-lab" / "data.yaml"),
}
FAMILIES = {"YOLO11n": "yolo11n", "YOLO11m": "yolo11m", "RF-DETR Small": "rfdetr-small", "RT-DETR-L": "rtdetr-l"}
BASELINES = {"SVM (RBF)": "SVM (RBF)", "MLP 128-64": "MLP (2 hidden layers, simple neural)"}  # label -> make_models key
PAIRS = [("RF-DETR Small", "YOLO11m"), ("RF-DETR Small", "RT-DETR-L"), ("YOLO11m", "RT-DETR-L"),
         ("RF-DETR Small", "YOLO11n"), ("YOLO11m", "YOLO11n"), ("RT-DETR-L", "YOLO11n"),
         ("RF-DETR Small", "MLP 128-64"), ("YOLO11n", "MLP 128-64")]
SEEDS = (0, 1, 2)


def run_name(stem: str, seed: int) -> str:
    """seed 0 of YOLO11m, RF-DETR and RT-DETR-L is the original run; YOLO11n's seeds all carry -s<seed>."""
    return f"{stem}-v2" if seed == 0 and stem != "yolo11n" else f"{stem}-s{seed}-v2"


def weights(run: str):
    d = RUNS_DIR / run
    return d / "checkpoint_best_total.pth" if run.startswith("rfdetr") else d / "weights" / "best.pt"


def val_confidences() -> dict:
    """Run name -> the tile-metric confidence it was tuned to on validation."""
    seeds = pd.read_csv(REPORTS_DIR / "deep_models_seeds_val.csv")
    yolo11n = pd.read_csv(REPORTS_DIR / "yolo11n_v2_seeds_val.csv").query("arm == 'base'")
    conf = dict(zip(seeds["model"], seeds["tuned_conf"]))
    conf.update(dict(zip(yolo11n["model"], yolo11n["tuned_conf"])))
    return conf


def predictions(det: Detector, run: str, set_name: str, imgs: list) -> list[tuple]:
    """Detections at confidence >= 0.001, with each framework's validation pre-processing."""
    if det.is_rfdetr:
        return det.boxes(imgs)
    out = RUNS_DIR / "_compare" / f"{run}-{set_name}-preds"
    shutil.rmtree(out, ignore_errors=True)
    load_detector(det.weights).val(data=str(SETS[set_name][2]), split="test", imgsz=IMGSZ, conf=0.001,
                                   device=det.device, plots=False, verbose=False, save_txt=True,
                                   save_conf=True, project=str(out.parent), name=out.name, exist_ok=True)
    preds = []
    for p in imgs:
        f = out / "labels" / f"{p.stem}.txt"
        rows = np.loadtxt(f, ndmin=2) if f.exists() else np.zeros((0, 6))
        cx, cy, w, h, c = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
        b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        preds.append((b[np.argsort(-c, kind="stable")], np.sort(c)[::-1]))
    return preds


def tile_rows(pred: np.ndarray, truth: np.ndarray, imgs: list) -> tuple[dict, pd.DataFrame]:
    """Pooled tile metrics and per-photo tile counts for flat (photos * 169) boolean arrays."""
    s = score("", truth, pred, len(imgs), 0)
    p, t = pred.reshape(len(imgs), -1), truth.reshape(len(imgs), -1)
    per_image = pd.DataFrame({"image": [x.name for x in imgs], "tile_tp": (p & t).sum(1),
                              "tile_fp": (p & ~t).sum(1), "tile_fn": (~p & t).sum(1)})
    row = {"tile_f1": s["gap_f1"], "tile_precision": s["gap_precision"], "tile_recall": s["gap_recall"],
           "empty_share_MAE": s["empty_share_MAE"]}
    return row, per_image


def f1(c: np.ndarray) -> np.ndarray:
    return 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def pairs_table(per_image: pd.DataFrame, stats: dict, n_boot_tiles: int = 10_000, n_boot_map: int = 1_000):
    """Per set and pair: seed-averaged tile F1 (tile counts pooled over seeds) and mean mAP50-95 over seeds,
    with 95% intervals from a paired bootstrap over photos (the same resampled photos for both models)."""
    rows = []
    for set_name, pi in per_image.groupby("set"):
        counts = {lab: g.groupby("image")[["tile_tp", "tile_fp", "tile_fn"]].sum().sort_index().to_numpy()
                  for lab, g in pi.groupby("model_family")}
        n = len(next(iter(counts.values())))
        idx_t = np.random.default_rng(0).integers(0, n, (n_boot_tiles, n))
        idx_m = np.random.default_rng(1).integers(0, n, (n_boot_map, n))
        boot_map = {}  # family -> mean mAP50-95 over seeds, per resample
        for fam in FAMILIES:
            runs = [stats[(set_name, fam, s)] for s in SEEDS if (set_name, fam, s) in stats]
            if runs:
                boot_map[fam] = np.array([np.mean([ap_scores([r[i] for i in ix])["mAP50-95"] for r in runs])
                                          for ix in idx_m])
        for a, b in PAIRS:
            if a not in counts or b not in counts:
                continue
            ca, cb = counts[a], counts[b]
            diff = f1(ca.sum(0)) - f1(cb.sum(0))
            lo, hi = np.percentile(f1(ca[idx_t].sum(1)) - f1(cb[idx_t].sum(1)), [2.5, 97.5])
            row = {"set": set_name, "a": a, "b": b, "tile_f1_diff": diff, "tile_f1_ci_low": lo,
                   "tile_f1_ci_high": hi, "tile_f1_real": bool(lo > 0 or hi < 0)}
            if a in boot_map and b in boot_map:
                ma = np.mean([ap_scores(stats[(set_name, a, s)])["mAP50-95"] for s in SEEDS if (set_name, a, s) in stats])
                mb = np.mean([ap_scores(stats[(set_name, b, s)])["mAP50-95"] for s in SEEDS if (set_name, b, s) in stats])
                mlo, mhi = np.percentile(boot_map[a] - boot_map[b], [2.5, 97.5])
                row.update({"map_diff": ma - mb, "map_ci_low": mlo, "map_ci_high": mhi,
                            "map_real": bool(mlo > 0 or mhi < 0)})
            rows.append(row)
    return pd.DataFrame(rows)


@app.command()
def main(dry_run: bool = typer.Option(False, help="List the runs and confidences; score nothing.")):
    conf = val_confidences()
    runs = []
    for fam, stem in FAMILIES.items():
        for seed in SEEDS:
            run = run_name(stem, seed)
            if not weights(run).exists() or run not in conf:
                raise SystemExit(f"{run}: missing weights or validation confidence; finish and score it first")
            runs.append((fam, seed, run))
            logger.info(f"{fam} seed {seed}: {weights(run)}, tile confidence {conf[run]:.2f} (from validation)")
    if dry_run:
        return

    rows, per_image, stats = [], [], {}
    for set_name, (data_dir, split, _) in SETS.items():
        imgs = image_paths(data_dir, split)
        gts = [true_boxes(p) for p in imgs]
        truth = np.concatenate([true_tiles(p) for p in imgs])
        empty = np.array([len(g) == 0 for g in gts])
        logger.info(f"{set_name}: {len(imgs)} photos, {sum(map(len, gts))} gaps, {empty.sum()} full shelves")
        for fam, seed, run in runs:
            det = Detector(weights(run))
            preds = predictions(det, run, set_name, imgs)
            st = [{"tp": match(b, gt), "conf": c, "n_gt": len(gt)} for (b, c), gt in zip(preds, gts)]
            stats[(set_name, fam, seed)] = st
            tiles, pi = tile_rows(tiles_at(preds, conf[run]), truth, imgs)
            flagged = int(sum((c >= conf[run]).any() for (_, c), e in zip(preds, empty) if e))
            rows.append({"set": set_name, "model_family": fam, "seed": seed, "model": run, **ap_scores(st),
                         **tiles, "full_shelves_with_a_box": flagged, "full_shelves": int(empty.sum()),
                         "conf": conf[run]})
            per_image.append(pi.assign(set=set_name, model_family=fam, seed=seed))
            logger.info(f"{set_name} {run}: mAP50-95 {rows[-1]['mAP50-95']:.3f}, tile F1 {tiles['tile_f1']:.3f}")

    X_tr, y_tr, _ = build(SETS["test"][0], "train")  # baselines: fit on train tiles, as on validation
    evals = {name: build(d, split) for name, (d, split, _) in SETS.items()}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)  # the same tile sample per seed as baselines.main
        idx = rng.choice(len(y_tr), size=min(150_000, len(y_tr)), replace=False)
        models = make_models(seed, idx, idx[:20_000])
        for label, key in BASELINES.items():
            model, rows_idx = models[key]
            model.fit(X_tr[rows_idx], y_tr[rows_idx])
            for set_name, (X_ev, y_ev, imgs) in evals.items():
                tiles, pi = tile_rows(model.predict(X_ev).astype(bool), y_ev.astype(bool), imgs)
                rows.append({"set": set_name, "model_family": label, "seed": seed, "model": label, **tiles})
                per_image.append(pi.assign(set=set_name, model_family=label, seed=seed))
                logger.info(f"{set_name} {label} seed {seed}: tile F1 {tiles['tile_f1']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "final_eval.csv", index=False)
    pi = pd.concat(per_image)
    pi.to_csv(REPORTS_DIR / "final_eval_per_image.csv", index=False)
    cols = [c for c in ("mAP50-95", "mAP50", "precision", "recall", "tile_f1", "tile_precision", "tile_recall",
                        "empty_share_MAE", "full_shelves_with_a_box") if c in df.columns]
    summary = df.groupby(["set", "model_family"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "seeds", df.groupby(["set", "model_family"], sort=False).size())
    summary.to_csv(REPORTS_DIR / "final_eval_summary.csv")
    pairs = pairs_table(pi, stats)
    pairs.to_csv(REPORTS_DIR / "final_eval_pairs.csv", index=False)
    print(summary.round(3).to_string())
    print(pairs.round(3).to_string(index=False))
    logger.success("saved reports/final_eval{,_summary,_per_image,_pairs}.csv")


if __name__ == "__main__":
    app()
