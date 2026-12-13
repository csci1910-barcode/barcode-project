"""Train larger detectors on split v2 and compare every detector on validation with one scorer.

New models next to the YOLO11n pilot, all COCO-pretrained, trained on data/processed/retail-gap
(split v2), seed 0, best checkpoint chosen on validation:

  * YOLO11m: the pilot's one-stage family at about 8x the parameters, so the difference to
    YOLO11n is model capacity only (the fair YOLO to beat)
  * RT-DETR-L: transformer detector (CNN backbone, set prediction, no NMS); lr0 1e-4 instead of
    1e-3, the usual fine-tuning rate for DETR-style models
  * RF-DETR: transformer detector with a DINOv2 vision-transformer backbone, trained by
    barcode/modeling/train_rfdetr.py in its own environment (.venv-rfdetr)

The two Ultralytics models use the E3 schedule from finetune_yolo11n.py (AdamW, cosine LR to 5%,
1 warm-up epoch, up to 50 epochs, patience 15, imgsz 640).

    python -m barcode.modeling.detectors train yolo11m
    python -m barcode.modeling.detectors train rtdetr-l
    .venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small
    python -m barcode.modeling.detectors check-map    # the scorer reproduces Ultralytics val()
    python -m barcode.modeling.detectors compare      # every run in runs/detect, validation only

`compare` scores every model with the same code: predictions at confidence >= 0.001 on the 154
validation photos, matched to the labels with Ultralytics' own matching and AP functions (so
YOLO, RT-DETR and RF-DETR are treated identically), plus the tile metrics of baselines.py at a
confidence tuned on validation, model size and time per photo. It writes
  reports/deep_models_val.csv             one row per model
  reports/deep_models_val_per_image.csv   per model and photo: empty tiles found, F1, shares
  reports/deep_models_val_pairs.csv       per pair of models: mAP50-95 difference with a paired
                                          bootstrap 95% CI over photos, metrics won, photos won
Test and shift-lab are not scored here: they are evaluated once, at the end.
"""

from itertools import combinations
import json
from pathlib import Path
import shutil
import statistics
import time
from types import SimpleNamespace

import cv2
from loguru import logger
import numpy as np
import pandas as pd
from tqdm import tqdm
import typer

from barcode.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from barcode.modeling.baselines import image_paths, score, true_boxes, true_tiles
from barcode.modeling.finetune_yolo11n import (
    CONF_GRID,
    DATA_YAML,
    IMGSZ,
    RUNS_DIR,
    load_detector,
    pick_device,
    tiles_at,
)
from barcode.modeling.finetune_yolo11n import train as train_e3

app = typer.Typer()

PRETRAINED_DIR = MODELS_DIR / "pretrained"  # COCO weights, downloaded on first use
LR0 = {"rtdetr-l": 1e-4}  # everything else: the E3 rate, 1e-3
SPLIT_V1_RUNS = {"baseline-yolo11n", "finetune-yolo11n"}  # trained before split v2 was frozen
REFERENCE = "finetune-yolo11n"  # the YOLO11n every new model is compared with (E3, best so far)
OUT = REPORTS_DIR / "deep_models_val.csv"
OUT_PER_IMAGE = REPORTS_DIR / "deep_models_val_per_image.csv"
OUT_PAIRS = REPORTS_DIR / "deep_models_val_pairs.csv"
BOOTSTRAP = 1000
# the matrix metrics and their direction (+1: higher is better)
METRICS = {"mAP50-95": 1, "mAP50": 1, "precision": 1, "recall": 1, "tile_f1@tuned": 1,
           "empty_share_MAE@tuned": -1, "ms_per_image": -1, "params_M": -1}
TIES = 0.01  # |mAP50-95 difference| below this is within noise on 154 photos
SAME_WITHIN = {"ms_per_image": 0.10, "params_M": 0.05}  # relative: timing noise, same architecture


def rfdetr_best(run: Path) -> Path | None:
    """checkpoint_best_total.pth once an RF-DETR run has finished; for a run that stopped early,
    the better of its best-EMA and best-regular checkpoints by validation mAP50-95."""
    if (run / "checkpoint_best_total.pth").exists():
        return run / "checkpoint_best_total.pth"
    m = pd.read_csv(run / "metrics.csv")
    best = {"checkpoint_best_ema.pth": m["val/ema_mAP_50_95"].max(),
            "checkpoint_best_regular.pth": m["val/mAP_50_95"].max()}
    best = {f: v for f, v in best.items() if (run / f).exists()}
    return run / max(best, key=best.get) if best else None


def run_weights() -> dict[str, Path]:
    """Run name -> best checkpoint: Ultralytics weights/best.pt or RF-DETR (see rfdetr_best)."""
    found = {p.parents[1].name: p for p in RUNS_DIR.glob("*/weights/best.pt")}
    for metrics in RUNS_DIR.glob("*/metrics.csv"):  # RF-DETR runs
        if (best := rfdetr_best(metrics.parent)) is not None:
            found[metrics.parent.name] = best
    return {name: found[name] for name in sorted(found) if not name.startswith("_")}


def epochs(weights: Path) -> tuple[int, int]:
    """(epochs completed, epochs planned) of a run; fewer completed means early stopping or a
    run that was stopped (the docs say which)."""
    run = weights.parents[1] if weights.suffix == ".pt" else weights.parent
    if weights.suffix == ".pt":
        done = len(pd.read_csv(run / "results.csv"))
        planned = int(next(line.split(":")[1] for line in (run / "args.yaml").read_text().splitlines()
                           if line.startswith("epochs:")))
    else:
        m = pd.read_csv(run / "metrics.csv")
        done = int(m.loc[m["val/mAP_50_95"].notna(), "epoch"].max()) + 1
        planned = json.loads((run / "training_config.json").read_text())["train_config"]["epochs"]
    return done, planned


class Detector:
    """One interface over Ultralytics checkpoints (YOLO, RT-DETR) and RF-DETR checkpoints."""

    def __init__(self, weights: Path, device: str | None = None):
        device = device or pick_device()
        self.device = {"0": "cuda"}.get(device, device)
        self.weights = weights
        self.is_rfdetr = weights.suffix == ".pth"
        if self.is_rfdetr:
            import rfdetr

            self.model = rfdetr.from_checkpoint(str(weights), device=self.device)
            net = self.model.model.model
            # RF-DETR's optimised predictor: the same boxes, a little faster
            self.predictor = self.model.inference(compile=False)
        else:
            self.model = load_detector(weights)
            net = self.model.model
        self.params_M = sum(p.numel() for p in net.parameters()) / 1e6

    def boxes(self, images: list, conf: float = 0.001, batch: int = 8) -> list[tuple]:
        """Image paths or BGR arrays -> per image (normalised xyxy boxes, confidences), most
        confident first."""
        out = []
        for i in range(0, len(images), batch):
            chunk = [cv2.imread(str(im)) if isinstance(im, (str, Path)) else im
                     for im in images[i:i + batch]]
            out += self._rfdetr(chunk, conf) if self.is_rfdetr else self._ultralytics(chunk, conf)
        return [(b[np.argsort(-c, kind="stable")], np.sort(c)[::-1]) for b, c in out]

    def _ultralytics(self, bgr: list, conf: float) -> list[tuple]:
        return [(r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in
                self.model.predict(bgr, imgsz=IMGSZ, conf=conf, device=self.device, verbose=False)]

    def _rfdetr(self, bgr: list, conf: float) -> list[tuple]:
        # RGB input; antialias=True matches training without rfdetr[augment] (torchvision resize)
        dets = self.predictor.predict([im[:, :, ::-1].copy() for im in bgr], threshold=conf,
                                      antialias=True, include_source_image=False)
        dets = dets if isinstance(dets, list) else [dets]
        return [(d.xyxy / np.array([im.shape[1], im.shape[0]] * 2), d.confidence)
                for d, im in zip(dets, bgr)]

    def val_boxes(self, name: str, imgs: list[Path]) -> list[tuple]:
        """Predictions on the validation photos with the pre-processing each framework validates
        (and picks its best epoch) with: Ultralytics val() for YOLO and RT-DETR, whose rectangular
        batches pad the 416 px photos to 672 x 672 rather than predict()'s 640 x 640 and score
        about 0.03 mAP50-95 higher; RF-DETR's own square resize for RF-DETR."""
        if self.is_rfdetr:
            return self.boxes(imgs)
        out = RUNS_DIR / "_compare" / f"{name}-val-preds"
        shutil.rmtree(out, ignore_errors=True)
        load_detector(self.weights).val(data=str(DATA_YAML), split="val", imgsz=IMGSZ, conf=0.001,
                                        device=self.device, plots=False, verbose=False,
                                        save_txt=True, save_conf=True, project=str(out.parent),
                                        name=out.name, exist_ok=True)
        preds = []
        for p in imgs:
            f = out / "labels" / f"{p.stem}.txt"
            rows = np.loadtxt(f, ndmin=2) if f.exists() else np.zeros((0, 6))
            cx, cy, w, h, c = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
            b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            preds.append((b[np.argsort(-c, kind="stable")], np.sort(c)[::-1]))
        return preds

    def ms_per_image(self, imgs: list[Path], n: int = 60) -> float:
        """Median wall-clock time per photo (read, pre-process, model, post-process), batch 1."""
        times = []
        for p in imgs[:n]:
            t = time.perf_counter()
            self.boxes([p], conf=0.25)
            times.append((time.perf_counter() - t) * 1000)
        return statistics.median(times[5:])  # the first calls include warm-up


def match(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """(n_pred, 10) bool: prediction is a true positive at IoU 0.50, 0.55, ..., 0.95, with
    Ultralytics' own greedy matching. IoU does not change when x and y are scaled, so normalised
    boxes give the same matches as pixel boxes."""
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou

    if not len(boxes) or not len(gt):
        return np.zeros((len(boxes), 10), dtype=bool)
    iou = box_iou(torch.tensor(gt, dtype=torch.float32), torch.tensor(boxes, dtype=torch.float32))
    cls_pred, cls_gt = torch.zeros(len(boxes)), torch.zeros(len(gt))
    return BaseValidator.match_predictions(SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10)),
                                           cls_pred, cls_gt, iou).numpy()


def ap_scores(stats: list[dict]) -> dict:
    """Per-image matches -> precision and recall (at the max-F1 confidence), mAP50, mAP50-95,
    computed by Ultralytics' ap_per_class exactly as in val()."""
    from ultralytics.utils.metrics import ap_per_class

    tp = np.concatenate([s["tp"] for s in stats])
    conf = np.concatenate([s["conf"] for s in stats])
    n_gt = sum(s["n_gt"] for s in stats)
    if not len(conf) or not n_gt:
        return {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50-95": 0.0}
    _, _, p, r, _, ap, *_ = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(n_gt))
    return {"precision": float(p.mean()), "recall": float(r.mean()), "mAP50": float(ap[:, 0].mean()),
            "mAP50-95": float(ap.mean())}


def tile_f1(pred: np.ndarray, true: np.ndarray) -> float:
    """Per-photo tile F1; a photo with no labelled and no predicted empty tile scores 1."""
    tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def score_model(name: str, weights: Path, imgs: list[Path]) -> tuple[dict, pd.DataFrame, list]:
    det = Detector(weights)
    preds = det.val_boxes(name, imgs)
    gts = [true_boxes(p) for p in imgs]
    stats = [{"tp": match(b, gt), "conf": c, "n_gt": len(gt)} for (b, c), gt in zip(preds, gts)]
    truth = np.concatenate([true_tiles(p) for p in imgs])

    # confidence for the tile metric chosen on validation, as in finetune_yolo11n.evaluate
    val_f1 = {c: score("", truth, tiles_at(preds, c), len(imgs), 0)["gap_f1"] for c in CONF_GRID}
    conf = float(max(val_f1, key=val_f1.get))
    row = {"model": name, "trained_on": "split v1" if name in SPLIT_V1_RUNS else "split v2",
           **ap_scores(stats)}
    for tag, c in (("conf0.25", 0.25), ("tuned", conf)):
        s = score("", truth, tiles_at(preds, c), len(imgs), 0)
        row.update({f"tile_f1@{tag}": s["gap_f1"], f"tile_prec@{tag}": s["gap_precision"],
                    f"tile_rec@{tag}": s["gap_recall"], f"empty_share_MAE@{tag}": s["empty_share_MAE"]})
    done, planned = epochs(weights)
    row.update({"tuned_conf": conf, "params_M": det.params_M,
                "ms_per_image": det.ms_per_image(imgs), "device": det.device,
                "epochs_done": done, "epochs_planned": planned, "checkpoint": weights.name})

    pred_tiles = tiles_at(preds, conf).reshape(len(imgs), -1)
    true_t = truth.reshape(len(imgs), -1)
    per_image = pd.DataFrame({
        "model": name, "image": [p.name for p in imgs],
        "labelled_gaps": [len(g) for g in gts],
        "gaps_found": [int((c >= conf).sum()) for _, c in preds],
        "tile_tp": (pred_tiles & true_t).sum(1), "tile_fp": (pred_tiles & ~true_t).sum(1),
        "tile_fn": (~pred_tiles & true_t).sum(1),
        "tile_f1": [tile_f1(p, t) for p, t in zip(pred_tiles, true_t)],
        "empty_share": pred_tiles.mean(1), "labelled_share": true_t.mean(1),
    })
    return row, per_image, stats


def pairs(rows: pd.DataFrame, per_image: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Every pair of models: mAP50-95 difference (a - b) with a paired bootstrap 95% CI over the
    validation photos (the same resampled photos for both models), metrics won, photos won."""
    n = len(next(iter(stats.values())))
    idx = np.random.default_rng(0).integers(0, n, size=(BOOTSTRAP, n))
    boot = {m: np.array([ap_scores([s[i] for i in sample])["mAP50-95"] for sample in idx])
            for m, s in tqdm(stats.items(), desc="bootstrap")}
    rows = rows.set_index("model")
    f1 = per_image.pivot(index="image", columns="model", values="tile_f1")
    out = []
    for a, b in combinations(rows.index, 2):
        diff = boot[a] - boot[b]
        better = {}
        for m, d in METRICS.items():
            va, vb = rows.at[a, m], rows.at[b, m]
            same = abs(va - vb) <= SAME_WITHIN.get(m, 0) * max(abs(va), abs(vb))
            better[m] = 0 if same else d * (va - vb)
        out.append({
            "model_a": a, "model_b": b,
            "d_mAP50-95": rows.at[a, "mAP50-95"] - rows.at[b, "mAP50-95"],
            "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
            "metrics_a_better": sum(v > 0 for v in better.values()),
            "metrics_b_better": sum(v < 0 for v in better.values()), "n_metrics": len(METRICS),
            "photos_a_better": int((f1[a] > f1[b]).sum()), "photos_b_better": int((f1[a] < f1[b]).sum()),
            "photos_tied": int((f1[a] == f1[b]).sum()),
        })
    return pd.DataFrame(out)


@app.command()
def train(model: str, epochs: int = 50, name: str = "", seed: int = 0, batch: int = 16):
    """Seed 0 is the original run (<model>-v2); extra seeds go to <model>-s<seed>-v2."""
    from ultralytics.utils.downloads import attempt_download_asset

    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    weights = Path(attempt_download_asset(str(PRETRAINED_DIR / f"{model}.pt")))
    default = f"{model}-v2" if seed == 0 else f"{model}-s{seed}-v2"
    train_e3(weights=weights, data=DATA_YAML, name=name or default, epochs=epochs,
             lr0=LR0.get(model, 1e-3), seed=seed, batch=batch, run_compare=False)


@app.command()
def check_map(run: str = REFERENCE):
    """Score one Ultralytics run with this module's matching and AP code and with Ultralytics
    val() on the validation split; the two should agree to within about 0.005. Also shows what
    the same model scores on predict()'s 640 x 640 input, as the demo runs it."""
    weights = run_weights()[run]
    m = load_detector(weights).val(data=str(DATA_YAML), split="val", imgsz=IMGSZ, conf=0.001,
                                   device=pick_device(), plots=False, verbose=False,
                                   project=str(RUNS_DIR / "_compare"), name=f"{run}-val",
                                   exist_ok=True).box
    imgs = image_paths(PROCESSED_DATA_DIR / "retail-gap", "val")
    det, gts = Detector(weights), [true_boxes(p) for p in imgs]
    ref = {"precision": m.mp, "recall": m.mr, "mAP50": m.map50, "mAP50-95": m.map}
    for label, preds in (("val() input", det.val_boxes(run, imgs)), ("predict() input", det.boxes(imgs))):
        ours = ap_scores([{"tp": match(b, g), "conf": c, "n_gt": len(g)} for (b, c), g in zip(preds, gts)])
        for k, v in ref.items():
            print(f"{label:16s} {k:10s} val() {v:.4f}  this scorer {ours[k]:.4f}  "
                  f"difference {ours[k] - v:+.4f}")


@app.command()
def compare(runs: str = ""):
    """Comma-separated run names (default: every run with a best checkpoint)."""
    found = run_weights()
    names = [r for r in runs.split(",") if r] or list(found)
    imgs = image_paths(PROCESSED_DATA_DIR / "retail-gap", "val")
    rows, per_image, stats = [], [], {}
    for name in names:
        row, pim, stats[name] = score_model(name, found[name], imgs)
        rows.append(row)
        per_image.append(pim)
        logger.info(f"{name}: mAP50-95 {row['mAP50-95']:.3f}, tile F1 {row['tile_f1@tuned']:.3f}")

    df = pd.DataFrame(rows).sort_values("mAP50-95", ascending=False)
    per_image = pd.concat(per_image, ignore_index=True)
    df.to_csv(OUT, index=False)
    per_image.to_csv(OUT_PER_IMAGE, index=False)
    pairs(df, per_image, stats).to_csv(OUT_PAIRS, index=False)
    cols = ["model", "trained_on", "params_M", "precision", "recall", "mAP50", "mAP50-95",
            "tile_f1@tuned", "tuned_conf", "empty_share_MAE@tuned", "ms_per_image"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    logger.success(f"saved {OUT}, {OUT_PER_IMAGE.name} and {OUT_PAIRS.name}")


if __name__ == "__main__":
    app()
