"""YOLO11n on split v2 over three seeds, and the two-factor ablation from docs/proposal.md.

Why: E1 and E3 were trained on split v1, which still contained the lab shelf, so they cannot be
scored on the held-out shift set and they are single runs. This module retrains the E3 recipe
(finetune_yolo11n.train: AdamW, lr0 1e-3, cosine to 5%, 1 warm-up epoch, up to 50 epochs,
patience 15, imgsz 640, mosaic off for the last 10 epochs) on split v2 from the COCO checkpoint,
once per seed. The ablation arms change exactly one factor against that configuration:

  base      COCO-pretrained yolo11n.pt, mosaic on       (reference configuration)
  scratch   random initialisation (yolo11n.yaml)        factor 1: pretraining
  nomosaic  COCO-pretrained, mosaic off for all epochs  factor 2: mosaic augmentation

    python -m barcode.modeling.ablation train base --seeds 0,1,2
    python -m barcode.modeling.ablation train scratch --seeds 0,1,2
    python -m barcode.modeling.ablation train nomosaic --seeds 0,1,2
    python -m barcode.modeling.ablation summary      # validation only, mean +- std per arm

Runs are saved as runs/detect/yolo11n-<arm>-s<seed>-v2 (base: yolo11n-s<seed>-v2). A run whose
weights/best.pt already exists and that reached its last or early-stopping epoch is skipped, so
the queue can be restarted after an interruption. Every run is scored with the shared scorer
(detectors.score_model), so its numbers are comparable with E8-E11. Test and shift-lab are not
used here.

Drafted with Claude Code, checked and run by Tahir Zogaj.
"""

from pathlib import Path
import re

from loguru import logger
import pandas as pd
import typer

from barcode.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from barcode.modeling.baselines import image_paths
from barcode.modeling.detectors import epochs, score_model
from barcode.modeling.finetune_yolo11n import DATA_YAML, RUNS_DIR
from barcode.modeling.finetune_yolo11n import train as train_e3

app = typer.Typer()

ARMS = {  # arm -> (initial weights, mosaic probability)
    "base": ("yolo11n.pt", 1.0),
    "scratch": ("yolo11n.yaml", 1.0),
    "nomosaic": ("yolo11n.pt", 0.0),
}
RUN_RE = re.compile(r"yolo11n-(?:(scratch|nomosaic)-)?s(\d+)-v2")
OUT = REPORTS_DIR / "yolo11n_v2_seeds_val.csv"
OUT_SUMMARY = REPORTS_DIR / "yolo11n_v2_seeds_val_summary.csv"
SUMMARY_COLS = ["precision", "recall", "mAP50", "mAP50-95", "tile_f1@tuned",
                "empty_share_MAE@tuned", "tuned_conf"]


def run_name(arm: str, seed: int) -> str:
    return f"yolo11n-s{seed}-v2" if arm == "base" else f"yolo11n-{arm}-s{seed}-v2"


def finished(run: Path) -> bool:
    best = run / "weights" / "best.pt"
    if not best.exists() or not (run / "results.csv").exists():
        return False
    done, planned = epochs(best)
    if done >= planned:
        return True
    res = pd.read_csv(run / "results.csv")  # early stopping: 15 epochs without a new best
    best_epoch = int(res["metrics/mAP50-95(B)"].idxmax())
    return done - 1 - best_epoch >= 15


def initial_weights(arm: str) -> Path:
    name = ARMS[arm][0]
    if name.endswith(".yaml"):
        return Path(name)  # Ultralytics builds the architecture with random weights
    from ultralytics.utils.downloads import attempt_download_asset

    pretrained = MODELS_DIR / "pretrained"
    pretrained.mkdir(parents=True, exist_ok=True)
    return Path(attempt_download_asset(str(pretrained / name)))


@app.command()
def train(arm: str, seeds: str = "0,1,2", epochs_: int = typer.Option(50, "--epochs")):
    if arm not in ARMS:
        raise typer.BadParameter(f"arm must be one of {list(ARMS)}")
    for seed in [int(s) for s in seeds.split(",")]:
        name = run_name(arm, seed)
        if finished(RUNS_DIR / name):
            logger.info(f"{name}: already finished, skipped")
            continue
        if (RUNS_DIR / name).exists():
            raise SystemExit(f"{RUNS_DIR / name} exists but is unfinished: delete it, then rerun")
        logger.info(f"{name}: training (arm {arm}, seed {seed})")
        train_e3(weights=initial_weights(arm), data=DATA_YAML, name=name, epochs=epochs_,
                 mosaic=ARMS[arm][1], seed=seed, run_compare=False)


@app.command()
def summary():
    """Score every finished run on validation with the shared scorer; mean and std per arm."""
    imgs = image_paths(PROCESSED_DATA_DIR / "retail-gap", "val")
    rows = []
    for run in sorted(RUNS_DIR.glob("yolo11n-*-v2")):
        if not (m := RUN_RE.fullmatch(run.name)):
            continue
        if not finished(run):
            logger.warning(f"{run.name}: not finished, left out")
            continue
        arm, seed = m.group(1) or "base", int(m.group(2))
        row, _, _ = score_model(run.name, run / "weights" / "best.pt", imgs)
        rows.append({"arm": arm, "seed": seed, **row})
        logger.info(f"{run.name}: mAP50-95 {row['mAP50-95']:.3f}, tile F1 {row['tile_f1@tuned']:.3f}")
    if not rows:
        raise SystemExit("no finished runs yet")
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    agg = df.groupby("arm")[SUMMARY_COLS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "seeds", df.groupby("arm").size())
    agg = agg.reindex([a for a in ARMS if a in agg.index])
    agg.to_csv(OUT_SUMMARY)
    for arm, r in agg.iterrows():
        print(f"{arm:9s} n={int(r['seeds'])}  mAP50-95 {r['mAP50-95_mean']:.3f} ± {r['mAP50-95_std']:.3f}"
              f"  tile F1 {r['tile_f1@tuned_mean']:.3f} ± {r['tile_f1@tuned_std']:.3f}")
    logger.success(f"saved {OUT} and {OUT_SUMMARY}")


if __name__ == "__main__":
    app()
