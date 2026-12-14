"""Score seeds 0-2 of RF-DETR Small, YOLO11m and RT-DETR-L on validation with the shared scorer.

Writes, in the format of ablation.summary:
  reports/deep_models_seeds_val.csv            one row per run
  reports/deep_models_seeds_val_summary.csv    mean and std over seeds per model
  reports/deep_models_seeds_val_per_image.csv  per-photo tile counts of every run
  reports/deep_models_seeds_val_pairs.csv      seed-averaged tile F1 differences, bootstrap CI
Validation only: test and shift-lab stay unseen.

    python -m barcode.modeling.score_seeds [--dry-run]
"""

import sys

import numpy as np
import pandas as pd

MODELS = {"RF-DETR Small": "rfdetr-small", "YOLO11m": "yolo11m", "RT-DETR-L": "rtdetr-l"}
PAIRS = [("RF-DETR Small", "YOLO11m"), ("RF-DETR Small", "RT-DETR-L"), ("YOLO11m", "RT-DETR-L")]
COLS = ["precision", "recall", "mAP50", "mAP50-95", "tile_f1@tuned", "empty_share_MAE@tuned", "tuned_conf"]


def f1(c):
    """Pooled tile F1 from [..., (tp, fp, fn)] counts."""
    return 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def pairs_table(pi: pd.DataFrame, n_boot: int = 10_000) -> pd.DataFrame:
    """Seed-averaged tile F1 (tile counts summed over a model's seeds) and paired differences,
    95% CI from a bootstrap over photos (seed 0, the same resampling as the deck)."""
    counts = {lab: g.groupby("image")[["tile_tp", "tile_fp", "tile_fn"]].sum().sort_index()
              for lab, g in pi.groupby("model_family", sort=False)}
    n = len(next(iter(counts.values())))
    idx = np.random.default_rng(0).integers(0, n, (n_boot, n))
    rows = []
    for a, b in PAIRS:
        if a not in counts or b not in counts:
            continue
        assert (counts[a].index == counts[b].index).all()
        ca, cb = counts[a].to_numpy(), counts[b].to_numpy()
        fa, fb = f1(ca.sum(0)), f1(cb.sum(0))
        lo, hi = np.percentile(f1(ca[idx].sum(1)) - f1(cb[idx].sum(1)), [2.5, 97.5])
        rows.append({"a": a, "b": b, "seeds_a": pi[pi.model_family == a].seed.nunique(),
                     "seeds_b": pi[pi.model_family == b].seed.nunique(), "tile_f1_a": fa, "tile_f1_b": fb,
                     "diff": fa - fb, "ci_low": lo, "ci_high": hi, "real": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def weights(run):
    return run / "checkpoint_best_total.pth" if run.name.startswith("rfdetr") else run / "weights" / "best.pt"


def main():
    from loguru import logger

    from barcode.config import PROCESSED_DATA_DIR, REPORTS_DIR
    from barcode.modeling.baselines import image_paths
    from barcode.modeling.detectors import score_model
    from barcode.modeling.finetune_yolo11n import RUNS_DIR

    out = {k: REPORTS_DIR / f"deep_models_seeds_val{k}.csv" for k in ("", "_summary", "_per_image", "_pairs")}
    runs = []
    for label, stem in MODELS.items():
        for seed in (0, 1, 2):
            run = RUNS_DIR / (f"{stem}-v2" if seed == 0 else f"{stem}-s{seed}-v2")
            if weights(run).exists():
                runs.append((label, seed, run))
            else:
                logger.warning(f"{run.name}: no weights, left out")
    for label, seed, run in runs:
        logger.info(f"{label} seed {seed}: {weights(run)}")
    if "--dry-run" in sys.argv:
        return

    imgs = image_paths(PROCESSED_DATA_DIR / "retail-gap", "val")
    rows, per_image = [], []
    for label, seed, run in runs:
        row, pi, _ = score_model(run.name, weights(run), imgs)
        rows.append({"model_family": label, "seed": seed, **row})
        per_image.append(pi.assign(model_family=label, seed=seed))
        logger.info(f"{run.name}: mAP50-95 {row['mAP50-95']:.3f}, tile F1 {row['tile_f1@tuned']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out[""], index=False)
    pi = pd.concat(per_image)
    pi.to_csv(out["_per_image"], index=False)

    agg = df.groupby("model_family", sort=False)[COLS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "seeds", df.groupby("model_family", sort=False).size())
    agg.to_csv(out["_summary"])
    for label, r in agg.iterrows():
        print(f"{label:14s} n={int(r['seeds'])}  mAP50-95 {r['mAP50-95_mean']:.3f} ± {r['mAP50-95_std']:.3f}"
              f"  tile F1 {r['tile_f1@tuned_mean']:.3f} ± {r['tile_f1@tuned_std']:.3f}")

    pairs = pairs_table(pi)
    pairs.to_csv(out["_pairs"], index=False)
    for _, p in pairs.iterrows():
        print(f"{p.a} - {p.b} (seed-averaged tile F1): {p['diff']:+.3f}  95% CI {p.ci_low:+.3f} to "
              f"{p.ci_high:+.3f}  -> {'real' if p.real else 'inside the noise'}")
    logger.success("saved " + ", ".join(str(p) for p in out.values()))


if __name__ == "__main__":
    main()
