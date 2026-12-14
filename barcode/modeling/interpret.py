"""Representation probes and the two missing sanity checks of the explanations, on validation only.

    python -m barcode.modeling.interpret probe          # linear probes + removing the probe direction
    python -m barcode.modeling.interpret insertion      # insertion test of the occlusion maps
    python -m barcode.modeling.interpret randomization  # cascading weight randomisation of the maps

The occlusion set-up is the one of notebooks/experiments/2.0-tz-validation-interpretability-ablation.ipynb
(12 store photos drawn with seed 0, up to 3 correct detections each, 32 px noise patches on the 13 x 13 tile
grid, predict() at 640 px), so the maps here are the maps of Section 6.2. Results go to reports/interpretability/,
figures to reports/figures/final/. Test and shift-lab are not touched.
"""

from pathlib import Path

import cv2
from loguru import logger
import numpy as np
import pandas as pd
import typer

from barcode.config import FIGURES_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from barcode.modeling.baselines import boxes_to_tiles, build, image_paths, score, true_boxes, true_tiles
from barcode.modeling.detectors import Detector, run_weights
from barcode.modeling.finetune_yolo11n import CONF_GRID, IMGSZ, tiles_at

app = typer.Typer()
OUT = REPORTS_DIR / "interpretability"
FIG = FIGURES_DIR / "final"
SEED, SIZE, PATCH, G = 0, 416, 32, 13
COORDS = [(y, x) for y in range(0, SIZE, PATCH) for x in range(0, SIZE, PATCH)]
MODELS = {"finetune-yolo11n": "YOLO11n fine-tuned", "yolo11m-v2": "YOLO11m", "rtdetr-l-v2": "RT-DETR-L",
          "rfdetr-small-v2": "RF-DETR Small"}  # the four models of the occlusion maps
COLORS = {"YOLO11n fine-tuned": "#2a78d6", "YOLO11m": "#eb6834", "RT-DETR-L": "#1baa8a", "RF-DETR Small": "#7a5ccc"}
MUTED = "#898781"


@app.callback()
def main():
    """Probes and sanity checks of the explanations (validation only)."""


# ---------------------------------------------------------------- shared set-up (the notebook's, unchanged)

def validation():
    val = image_paths(PROCESSED_DATA_DIR / "retail-gap", "val")
    manifest = pd.read_csv(INTERIM_DATA_DIR / "retail-gap" / "manifest.csv").drop_duplicates("file").set_index("file")
    is_full = np.array([p.name not in manifest.index for p in val])  # SKU-110K full shelves
    light = np.array(["full shelf" if f else "dark" if manifest.at[p.name, "brightness"] < 74.5 else
                      "medium" if manifest.at[p.name, "brightness"] < 98.5 else "bright" for p, f in zip(val, is_full)])
    return val, is_full, light, [true_boxes(p) for p in val], [cv2.imread(str(p)) for p in val]


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def gt_hits(gt, boxes, confs, conf, thr=0.5):
    keep = np.where(confs >= conf)[0]
    m = iou(boxes[keep], gt)
    used, tp = np.zeros(len(gt), bool), np.zeros(len(keep), bool)
    for k in range(len(keep)):
        cand = np.where(~used & (m[k] >= thr))[0] if len(gt) else []
        if len(cand):
            j = cand[np.argmax(m[k, cand])]
            used[j] = tp[k] = True
    return used, tp


def tuned_conf(preds, gts) -> float:
    truth = np.concatenate([boxes_to_tiles(g) for g in gts])
    f1 = {c: score("", truth, tiles_at(preds, c), len(gts), 0)["gap_f1"] for c in CONF_GRID}
    return float(max(f1, key=f1.get))


def target_score(targets, b, c):
    m = iou(targets, b)
    return np.where(m >= 0.5, c[None, :], 0).max(axis=1) if len(b) else np.zeros(len(targets))


class Occlusion:
    """The notebook's photos, noise patches and detections, and its occlusion maps."""

    def __init__(self, is_full, bgr):
        rng = np.random.default_rng(SEED)
        store = [i for i in range(len(bgr)) if not is_full[i]]
        self.idx = sorted(rng.choice(store, size=12, replace=False))
        self.noise = [rng.integers(0, 256, (PATCH, PATCH, 3), dtype=np.uint8) for _ in COORDS]
        self.bgr = bgr

    def occlude(self, img, patches):
        o = img.copy()
        for k in patches:
            y, x = COORDS[k]
            o[y:y + PATCH, x:x + PATCH] = self.noise[k]
        return o

    def targets(self, preds, gts, conf):
        """Photo index -> (up to 3 correctly detected gap boxes, their confidences)."""
        out = {}
        for i in self.idx:
            b, c = preds[i]
            _, tp = gt_hits(gts[i], b, c, conf)
            keep = np.where(c >= conf)[0][tp][:3]
            if len(keep):
                out[i] = (b[keep], c[keep])
        return out

    def maps(self, det, targets):
        """Photo index -> (targets, 169) confidence drops when each patch is covered."""
        out = {}
        for i, (t, base) in targets.items():
            res = det.boxes([self.occlude(self.bgr[i], [k]) for k in range(len(COORDS))], conf=0.01, batch=16)
            out[i] = np.stack([base - target_score(t, bb, cc) for bb, cc in res], axis=1)
        return out


def load(run: str, device: str = "mps") -> Detector:
    return Detector(run_weights()[run], device=device)


# ---------------------------------------------------------------- insertion test

@app.command()
def insertion(ks: str = "0,1,2,4,8,16,32", replot: bool = typer.Option(False, help="Only redraw the figure.")):
    """Start from a photo fully covered by the noise patches and uncover the k most important patches of the
    occlusion map, against k random patches: if the map is right, the gap's confidence comes back fast."""
    if replot:
        return plot_insertion(pd.read_csv(OUT / "insertion.csv"))
    ks = [int(k) for k in ks.split(",")]
    val, is_full, _, gts, bgr = validation()
    occ = Occlusion(is_full, bgr)
    rows, shares = [], []
    for run, name in MODELS.items():
        det = load(run)
        preds = det.boxes(bgr, conf=0.001, batch=16)
        conf = tuned_conf(preds, gts)
        targets = occ.targets(preds, gts, conf)
        maps = occ.maps(det, targets)
        r_rng = np.random.default_rng(SEED + 1)
        for i, (t, base) in targets.items():
            for j, (box, b0, d) in enumerate(zip(t, base, maps[i])):
                shares.append({"model": name, "image": val[i].name, "target": j, "base_conf": b0})
                orders = {"most important first": np.argsort(-d), "random order": r_rng.permutation(len(COORDS))}
                for order_name, order in orders.items():
                    imgs = [occ.occlude(bgr[i], order[k:]) for k in ks]  # everything covered except order[:k]
                    for k, (bb, cc) in zip(ks, det.boxes(imgs, conf=0.01, batch=16)):
                        rows.append({"model": name, "image": val[i].name, "target": j, "order": order_name, "k": k,
                                     "rel_conf": target_score(box[None], bb, cc)[0] / b0})
        logger.info(f"{name}: {sum(len(t) for t, _ in targets.values())} detections, tile confidence {conf:.2f}")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "insertion.csv", index=False)
    pd.DataFrame(shares).to_csv(OUT / "insertion_detections.csv", index=False)
    summary = df.groupby(["model", "order", "k"], sort=False)["rel_conf"].mean().unstack("k")
    summary["mean over k (AUC)"] = summary.mean(axis=1)
    summary.to_csv(OUT / "insertion_summary.csv")
    print(summary.round(2).to_string())
    plot_insertion(df)


def plot_insertion(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.4 * len(MODELS), 3.2), sharey=True)
    for ax, name in zip(axes, MODELS.values()):
        g = df[df["model"] == name].groupby(["order", "k"])["rel_conf"].mean().unstack(0)
        ax.plot(g.index, g["most important first"], "o-", color=COLORS[name], lw=2, ms=6,
                label="most important first")
        ax.plot(g.index, g["random order"], "o--", color=MUTED, lw=2, ms=6, label="random order")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("patches uncovered (of 169)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(g.index, [str(k) for k in g.index], fontsize=8)
        ax.minorticks_off()
        ax.grid(color="#e1e0d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("confidence / original")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "insertion_test.png", dpi=200)
    logger.success(f"saved {OUT / 'insertion_summary.csv'}, {FIG / 'insertion_test.png'}")


# ---------------------------------------------------------------- cascading randomisation

def raw_scorer(det: Detector):
    """Images -> per image (box centres normalised, gap probability) of every raw output before
    non-maximum suppression: defined for a randomised model too, which may produce no boxes at all."""
    import torch

    dev = det.device
    if det.is_rfdetr:
        from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
        import torchvision.transforms.functional as TF

        net = det.model.model.model.to(dev).eval()
        res = det.model.model.resolution
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

        def run(imgs):
            x = [TF.resize(torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().to(dev) / 255,
                           [res, res], antialias=True) for im in imgs]
            with torch.no_grad():
                out = net(nested_tensor_from_tensor_list([(t - mean) / std for t in x]))
            p = out["pred_logits"].sigmoid().max(-1).values
            return [(b[:, :2].cpu().numpy(), q.cpu().numpy()) for b, q in zip(out["pred_boxes"], p)]
    else:
        net = det.model.model.to(dev).eval()

        def run(imgs):
            x = np.stack([cv2.resize(im, (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for im in imgs])
            x = torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float().to(dev) / 255
            with torch.no_grad():
                y = net(x)
            y = y[0] if isinstance(y, (list, tuple)) else y  # (B, 4 + classes, outputs), xywh in pixels
            if y.shape[1] > y.shape[2]:  # RT-DETR: (B, queries, 4 + classes), xywh normalised
                return [(q[:, :2].cpu().numpy(), q[:, 4:].max(-1).values.cpu().numpy()) for q in y]
            return [((q[:2].T / IMGSZ).cpu().numpy(), q[4:].max(0).values.cpu().numpy()) for q in y]
    return run


def raw_target_score(targets, centres, probs):
    """Highest gap probability among the outputs whose box centre lies inside each target box."""
    inside = ((centres[None, :, 0] >= targets[:, None, 0]) & (centres[None, :, 0] <= targets[:, None, 2]) &
              (centres[None, :, 1] >= targets[:, None, 1]) & (centres[None, :, 1] <= targets[:, None, 3]))
    return np.where(inside, probs[None, :], 0).max(axis=1)


def stages(det: Detector) -> list[tuple[str, list]]:
    """Cumulative groups of modules, randomised from the output back to the input."""
    if det.is_rfdetr:
        net = det.model.model.model
        enc = net.backbone[0].encoder
        blocks = next(m for n, m in enc.named_modules() if n.endswith("encoder.layer"))
        half = len(blocks) // 2
        heads = [net.class_embed, net.bbox_embed] + [m for n, m in net.transformer.named_modules()
                                                     if "enc_out" in n and not any(c for c in m.children())]
        groups = [("prediction heads", heads), ("decoder", [net.transformer, net.query_feat, net.refpoint_embed]),
                  ("projector", [net.backbone[0].projector]), (f"ViT blocks {half + 1}-{len(blocks)}", list(blocks[half:])),
                  (f"ViT blocks 1-{half} + patch embedding", list(blocks[:half]) + [enc])]
    else:
        layers = list(det.model.model.model)
        groups = [("detection head", layers[-1:]), ("neck", layers[11:-1]), ("backbone 9-10", layers[9:11]),
                  ("backbone 5-8", layers[5:9]), ("backbone 0-4", layers[:5])]
    out, acc = [], []
    for name, mods in groups:
        acc = acc + mods
        out.append((name, list(acc)))
    return out


def randomise(modules: list, seed: int = SEED):
    import torch

    torch.manual_seed(seed)
    for top in modules:
        for m in top.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                m.reset_parameters()


@app.command()
def randomization(runs: str = "yolo11m-v2,rfdetr-small-v2",
                  replot: bool = typer.Option(False, help="Only redraw the figure.")):
    """Occlusion maps of the raw gap score, trained model vs the model with its layers re-initialised
    cumulatively from the output back (Adebayo et al.): a map that does not change is not explaining the model."""
    from scipy.stats import spearmanr

    if replot:
        return plot_randomization(pd.read_csv(OUT / "randomization.csv"))

    val, is_full, _, gts, bgr = validation()
    occ = Occlusion(is_full, bgr)
    rows = []
    for run in runs.split(","):
        name = MODELS[run]
        det = load(run)
        preds = det.boxes(bgr, conf=0.001, batch=16)
        targets = occ.targets(preds, gts, tuned_conf(preds, gts))
        standard = occ.maps(det, targets)  # the map of Section 6.2, for the proxy check
        names = ["none (trained)"] + [n for n, _ in stages(det)]
        trained = None
        for s_i, stage in enumerate(names):
            d = load(run)
            if s_i:
                randomise(stages(d)[s_i - 1][1])
            scorer = raw_scorer(d)
            maps = {}
            for i, (t, _) in targets.items():
                base = raw_target_score(t, *scorer([bgr[i]])[0])
                occluded = [occ.occlude(bgr[i], [k]) for k in range(len(COORDS))]
                res = [r for s in range(0, len(occluded), 16) for r in scorer(occluded[s:s + 16])]
                maps[i] = (base, np.stack([base - raw_target_score(t, c, p) for c, p in res], axis=1))
            if trained is None:
                trained = maps
            for i in targets:
                for j in range(len(targets[i][0])):
                    m, m0 = maps[i][1][j], trained[i][1][j]
                    flat = np.ptp(m) < 1e-6
                    rows.append({"model": name, "stage": stage, "image": val[i].name, "target": j,
                                 "base_score": maps[i][0][j], "flat_map": flat,
                                 "spearman": 0.0 if flat else spearmanr(m, m0).statistic,
                                 "spearman_abs": 0.0 if flat else spearmanr(np.abs(m), np.abs(m0)).statistic,
                                 "spearman_vs_standard_map": spearmanr(m, standard[i][j]).statistic
                                 if stage.startswith("none") else np.nan})
            last = pd.DataFrame(rows).query("model == @name and stage == @stage")
            logger.info(f"{name}, randomised: {stage}: Spearman {last['spearman'].mean():+.2f}, "
                        f"base score {last['base_score'].mean():.3f}, flat maps {int(last['flat_map'].sum())}")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "randomization.csv", index=False)
    summary = df.groupby(["model", "stage"], sort=False).agg(
        detections=("spearman", "size"), spearman=("spearman", "mean"), spearman_abs=("spearman_abs", "mean"),
        base_score=("base_score", "mean"), flat_maps=("flat_map", "sum"),
        proxy_vs_standard=("spearman_vs_standard_map", "mean"))
    summary.to_csv(OUT / "randomization_summary.csv")
    print(summary.round(3).to_string())
    plot_randomization(df)


def plot_randomization(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, df["model"].nunique(), figsize=(5.2 * df["model"].nunique(), 3.6), sharey=True)
    for ax, (name, g) in zip(np.atleast_1d(axes), df.groupby("model", sort=False)):
        s = g.groupby("stage", sort=False)[["spearman", "spearman_abs"]].mean()
        x = np.arange(len(s))
        ax.plot(x, s["spearman"], "o-", color=COLORS[name], lw=2, ms=7, label="rank correlation")
        ax.plot(x, s["spearman_abs"], "o--", color=MUTED, lw=2, ms=6, label="of absolute values")
        ax.axhline(0, color="#52514e", lw=1)
        ax.set_xticks(x, ["trained"] + [f"+ {n}" for n in s.index[1:]], rotation=30, ha="right", fontsize=8)
        ax.set_title(name, fontsize=11)
        ax.set_ylim(-0.3, 1.05)
        ax.grid(color="#e1e0d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("similarity to the trained map")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "randomization_test.png", dpi=200)
    logger.success(f"saved {OUT / 'randomization_summary.csv'}, {FIG / 'randomization_test.png'}")


# ---------------------------------------------------------------- linear probes

def tile_features(det: Detector, bgr: list, module) -> np.ndarray:
    """(photos * 169, channels): the module's output averaged over each 32 px tile's footprint."""
    import torch
    import torch.nn.functional as F

    feats = []

    def hook(_, __, out):
        out = out[-1] if isinstance(out, (list, tuple)) else out
        feats.append(F.adaptive_avg_pool2d(out.float().cpu(), G).flatten(2).transpose(1, 2))

    h = module.register_forward_hook(hook)
    try:
        scorer = raw_scorer(det)
        for s in range(0, len(bgr), 16):
            scorer(bgr[s:s + 16])
    finally:
        h.remove()
    return torch.cat(feats).reshape(-1, feats[0].shape[-1]).numpy()


def probe_scores(X, y, groups, kind: str) -> dict:
    """5-fold cross-validated linear probe, folds by photo (no photo in both fit and score)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    p = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")
    if kind == "binary":
        return {"AUC": roc_auc_score(y, p[:, 1]), "average precision": average_precision_score(y, p[:, 1]),
                "chance AP": y.mean()}
    classes = np.unique(y)
    return {"balanced accuracy": balanced_accuracy_score(y, classes[p.argmax(1)]), "chance": 1 / len(classes)}


def probe_direction(X, y):
    """Unit direction in the raw feature space that the 'tile is empty' probe reads, and the feature mean."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    w = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X), y).coef_[0] / sc.scale_
    return w / np.linalg.norm(w), sc.mean_


def remove_directions(X, U, mu):
    """Project the features onto the complement of the directions U (k, C), keeping their mean."""
    return X - ((X - mu) @ U.T) @ U


@app.command()
def probe(n_dirs: int = 8, n_random: int = 5):
    """Linear probes on YOLO11m's SPPF output (layer 9, plus layers 2, 4, 6) and RF-DETR's last ViT
    encoder output, per tile, for 'tile is empty', lighting group and source; the same on randomly
    initialised networks as a control; then remove the probe's directions from YOLO11m layer 9
    during inference and measure what the detector loses, against as many random directions."""
    import torch

    val, is_full, light, gts, bgr = validation()
    y_empty = np.concatenate([true_tiles(p) for p in val]).astype(int)
    groups = np.repeat(np.arange(len(val)), G * G)
    y_source = np.repeat(is_full, G * G).astype(int)
    y_light = np.repeat(light, G * G)
    store = y_light != "full shelf"

    X_hand, y_hand, _ = build(PROCESSED_DATA_DIR / "retail-gap", "val")
    assert (y_hand.astype(int) == y_empty).all(), "hand-made tile features are not in the same tile order"

    sets = {("hand-made tile features (baselines)", "-"): X_hand}
    for run in ("yolo11m-v2", "rfdetr-small-v2"):
        for init in ("trained", "random init"):
            det = load(run)
            if init == "random init":
                randomise([det.model.model.model])
            if det.is_rfdetr:
                enc = det.model.model.model.backbone[0].encoder
                sets[(f"{MODELS[run]}, last ViT encoder output", init)] = tile_features(det, bgr, enc)
            else:
                layers = det.model.model.model
                for k in ((2, 4, 6, 9) if init == "trained" else (9,)):
                    label = "SPPF output (layer 9)" if k == 9 else f"layer {k}"
                    sets[(f"{MODELS[run]}, {label}", init)] = tile_features(det, bgr, layers[k])
    rows = []
    for (feat, init), X in sets.items():
        r = {"features": feat, "network": init, "dims": X.shape[1]}
        e = probe_scores(X, y_empty, groups, "binary")
        r.update({"empty AUC": e["AUC"], "empty AP": e["average precision"], "empty chance AP": e["chance AP"]})
        s = probe_scores(X, y_source, groups, "binary")
        r["source AUC"] = s["AUC"]
        li = probe_scores(X[store], y_light[store], groups[store], "multi")
        r.update({"lighting balanced acc": li["balanced accuracy"], "lighting chance": li["chance"]})
        rows.append(r)
        logger.info(f"{feat} ({init}): empty AUC {r['empty AUC']:.3f}, source AUC {r['source AUC']:.3f}, "
                    f"lighting {r['lighting balanced acc']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    probes = pd.DataFrame(rows)
    probes.to_csv(OUT / "probes.csv", index=False)
    print(probes.round(3).to_string(index=False))

    # Intervention: remove the 'empty' probe's directions from layer 9 (iteratively, as in INLP: fit,
    # remove, refit) and run the detector with the projection applied at every position of the map.
    X9 = sets[("YOLO11m, SPPF output (layer 9)", "trained")]
    U, mu, after = [], X9.mean(0), []
    Xr = X9.copy()
    for _ in range(n_dirs):
        u, _ = probe_direction(Xr, y_empty)
        U.append(u)
        Ua = np.linalg.qr(np.array(U).T)[0].T
        Xr = remove_directions(X9, Ua, mu)
        after.append(probe_scores(Xr, y_empty, groups, "binary")["AUC"])
    U_probe = np.linalg.qr(np.array(U).T)[0].T
    rng = np.random.default_rng(SEED)

    def evaluate(U_rm):
        det = load("yolo11m-v2")
        layer = det.model.model.model[9]
        handle = None
        if U_rm is not None:
            Ut = torch.tensor(U_rm, dtype=torch.float32, device=det.device)
            mt = torch.tensor(mu, dtype=torch.float32, device=det.device)

            def hook(_, __, out):
                f = out.permute(0, 2, 3, 1)
                f = f - ((f - mt) @ Ut.T) @ Ut
                return f.permute(0, 3, 1, 2).to(out.dtype)
            handle = layer.register_forward_hook(hook)
        preds = det.boxes(bgr, conf=0.001, batch=16)
        if handle:
            handle.remove()
        from barcode.modeling.detectors import ap_scores, match
        st = [{"tp": match(b, g), "conf": c, "n_gt": len(g)} for (b, c), g in zip(preds, gts)]
        truth = np.concatenate([boxes_to_tiles(g) for g in gts])
        conf = 0.5  # YOLO11m seed 0's tuned confidence, held fixed
        t = score("", truth, tiles_at(preds, conf), len(gts), 0)
        return {"mAP50-95": ap_scores(st)["mAP50-95"], "tile F1": t["gap_f1"], "tile recall": t["gap_recall"],
                "boxes": int(sum((c >= conf).sum() for _, c in preds))}

    rows = [{"removed": "nothing", "k": 0, **evaluate(None)}]
    for k in (1, n_dirs):
        rows.append({"removed": "probe directions", "k": k, "probe AUC after": after[k - 1],
                     **evaluate(U_probe[:k])})
        rand = []
        for _ in range(n_random):
            R = np.linalg.qr(rng.standard_normal((X9.shape[1], k)))[0].T
            rand.append(evaluate(R))
        rows.append({"removed": "random directions", "k": k,
                     **{m: np.mean([r[m] for r in rand]) for m in rand[0]}})
        logger.info(f"k={k}: probe {rows[-2]['tile F1']:.3f} tile F1, random {rows[-1]['tile F1']:.3f}")
    inter = pd.DataFrame(rows)
    inter.to_csv(OUT / "probe_intervention.csv", index=False)
    print(inter.round(3).to_string(index=False))
    logger.success(f"saved {OUT / 'probes.csv'}, {OUT / 'probe_intervention.csv'}")


if __name__ == "__main__":
    app()
