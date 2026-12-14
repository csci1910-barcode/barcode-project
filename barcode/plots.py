"""Figures for the final report.

    python -m barcode.plots training-curves   # -> reports/figures/final/training_curves.png

Training curves: for each deep model, the training and validation loss per epoch (top row; each model's own loss,
so the scales differ between columns) and validation mAP50-95 per epoch (bottom row, one shared scale). Seed 0 is
drawn solid with its best epoch marked; extra seeds, where trained, are drawn thin.
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from barcode.config import FIGURES_DIR, PROJ_ROOT

app = typer.Typer()


@app.callback()
def main():
    """Figures for the final report (one command per figure)."""


# (title, run name of each seed, loss columns summed for the curve)
MODELS = [
    ("YOLO11n", ["yolo11n-s0-v2", "yolo11n-s1-v2", "yolo11n-s2-v2"], ("box_loss", "cls_loss", "dfl_loss")),
    ("YOLO11m", ["yolo11m-v2", "yolo11m-s1-v2", "yolo11m-s2-v2"], ("box_loss", "cls_loss", "dfl_loss")),
    ("RF-DETR Small", ["rfdetr-small-v2", "rfdetr-small-s1-v2", "rfdetr-small-s2-v2"], ("loss",)),
    ("RT-DETR-L", ["rtdetr-l-v2", "rtdetr-l-s1-v2", "rtdetr-l-s2-v2"], ("giou_loss", "cls_loss", "l1_loss")),
]
TRAIN, VAL = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 of the demo's validated palette


def curves(run: Path, parts: tuple[str, ...]) -> pd.DataFrame | None:
    """Per-epoch train loss, validation loss (None for RF-DETR, which logs no validation loss) and mAP50-95."""
    if (run / "results.csv").exists():  # Ultralytics: one row per epoch, epochs from 1
        r = pd.read_csv(run / "results.csv")
        r.columns = r.columns.str.strip()
        return pd.DataFrame({"epoch": r["epoch"],
                             "train": sum(r[f"train/{p}"] for p in parts),
                             "val": sum(r[f"val/{p}"] for p in parts),
                             "map": r["metrics/mAP50-95(B)"]})
    if (run / "metrics.csv").exists():  # RF-DETR: training rows and validation rows, epochs from 0
        m = pd.read_csv(run / "metrics.csv")
        train = m.dropna(subset=["train/loss"]).groupby("epoch")["train/loss"].mean()
        val = m.dropna(subset=["val/ema_mAP_50_95"]).groupby("epoch")["val/ema_mAP_50_95"].last()
        out = pd.DataFrame({"train": train, "map": val}).reset_index()
        out["epoch"] += 1
        out["val"] = None
        return out
    return None


@app.command()
def training_curves(runs_dir: Path = PROJ_ROOT / "runs" / "detect",
                    out: Path = FIGURES_DIR / "final" / "training_curves.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(MODELS), figsize=(4 * len(MODELS), 6.4), sharex="col")
    for col, (title, runs, parts) in enumerate(MODELS):
        top, bottom = axes[0, col], axes[1, col]
        n_seeds = 0
        for seed, name in enumerate(runs):
            c = curves(runs_dir / name, parts)
            if c is None:
                continue
            n_seeds += 1
            lw, alpha = (2, 1.0) if seed == 0 else (1, 0.45)
            lab = seed == 0
            top.plot(c["epoch"], c["train"], color=TRAIN, lw=lw, alpha=alpha, label="training loss" if lab else None)
            if c["val"].notna().any():
                top.plot(c["epoch"], c["val"], color=VAL, lw=lw, alpha=alpha,
                         label="validation loss" if lab else None)
            bottom.plot(c["epoch"], c["map"], color=VAL, lw=lw, alpha=alpha,
                        label="validation mAP50-95" if lab else None)
            if seed == 0:
                best = c.loc[c["map"].idxmax()]
                bottom.plot(best["epoch"], best["map"], "o", ms=7, color=VAL, mec="white", mew=2, zorder=3)
                bottom.annotate(f"best: epoch {int(best['epoch'])}, {best['map']:.3f}", (best["epoch"], best["map"]),
                                xytext=(0, -18), textcoords="offset points", ha="center", fontsize=9)
        top.set_title(f"{title} ({n_seeds} seed{'s' if n_seeds != 1 else ''})", fontsize=11)
        bottom.set_xlabel("epoch")
        bottom.set_ylim(0.3, 0.8)
        for ax in (top, bottom):
            ax.grid(color="#e1e0d9", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            top.set_ylabel("loss (each model's own)")
            bottom.set_ylabel("validation mAP50-95")
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(0.01, 0.005, "RF-DETR logs no validation loss; its mAP50-95 is the EMA model the best checkpoint "
             "is taken from. Thin lines: seeds 1 and 2.", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    logger.success(f"saved {out}")


if __name__ == "__main__":
    app()
