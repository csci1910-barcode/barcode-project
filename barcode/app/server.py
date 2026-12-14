"""Local web demo of the gap detectors: pick a validation photo or upload a shelf photo.

    python -m barcode.app.server        # or `make app`, then open http://127.0.0.1:8000
    python -m barcode.app.server --cpu  # while a training run has the GPU

The page itself is the plain HTML/CSS/JS in frontend/ (no build step). The five detectors we
report (LABELS) can be picked: YOLO and RT-DETR (weights/best.pt) and RF-DETR
(checkpoint_best_total.pth), all through barcode.modeling.detectors.Detector. The other runs in
runs/detect (extra seeds, ablations) are left out of the demo. Boxes are turned
into the same 13x13 tile grid as barcode/modeling/baselines.py, so the empty share shown is the
number the restock rule and the reported metrics use. Model metrics and the comparison matrices
come from `python -m barcode.modeling.detectors compare` (reports/deep_models_val*.csv).

The demo runs each model the way it would be deployed (Ultralytics predict() at 640 x 640), not
through val()'s padded batches, so a box can differ slightly from the ones the metrics used.

Uploads are stretched to 416x416 by default, like the Roboflow training photos: every gap photo
is square and the SKU-110K full shelves are not, so letting the model see a photo's shape would
let it use the source shortcut (docs/checkpoint.md, "Risk").

Only validation photos are offered as samples: test and shift-lab stay unseen until the final
evaluation. Nothing leaves the laptop; there are no accounts and nothing is stored.
"""

import hashlib
import io
import os
import threading
import time
from typing import Annotated

# Ultralytics retries unreadable images as HEIC and pip-installs a plugin for that; a web
# request must never install packages, so a bad upload just gets a 400
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import typer

from barcode.config import PROCESSED_DATA_DIR, PROJ_ROOT
from barcode.modeling.baselines import SIZE, boxes_to_tiles, image_paths, true_boxes, true_tiles
from barcode.modeling.detectors import (
    METRICS,
    OUT,
    OUT_PAIRS,
    REFERENCE,
    SPLIT_V1_RUNS,
    TIES,
    Detector,
    run_weights,
)
from barcode.modeling.finetune_yolo11n import pick_device

FRONTEND_DIR = PROJ_ROOT / "frontend"
DATA_DIR = PROCESSED_DATA_DIR / "retail-gap"
SAMPLES = {p.name: p for p in image_paths(DATA_DIR, "val")}
CONF_STEPS = np.round(np.arange(0.05, 0.96, 0.05), 2)  # the UI slider snaps to these
LABELS = {  # run name -> name shown in the UI (anything else shows its run name)
    "baseline-yolo11n": "YOLO11n pilot (E1)",
    "finetune-yolo11n": "YOLO11n fine-tuned (E3)",
    "yolo11m-v2": "YOLO11m",
    "rtdetr-l-v2": "RT-DETR-L",
    "rfdetr-small-v2": "RF-DETR Small",
}

api = FastAPI(title="Barcode: empty shelf finder")
cli = typer.Typer()
_device = {"name": None}  # set by main(); None = best available
_gpu = threading.Lock()  # one model call at a time on the GPU
_models: dict = {}
_results: dict = {}  # (model, image hash, stretch) -> detections, so switching back is instant


def demo_runs() -> dict:
    """Run name -> weights of the detectors the demo offers (the ones in LABELS that are trained)."""
    return {name: path for name, path in run_weights().items() if name in LABELS}


def tile_string(tiles: np.ndarray) -> str:
    return "".join("1" if t else "0" for t in tiles)


def get_model(name: str) -> Detector:
    if name not in _models:
        det = Detector(demo_runs()[name], device=_device["name"])
        det.boxes([np.zeros((SIZE, SIZE, 3), np.uint8)])  # warm-up: keep GPU start-up out of the timing
        _models[name] = det
    return _models[name]


def decode(data: bytes) -> np.ndarray:
    """Image bytes -> BGR array, rotated the way the photo was taken (EXIF), as browsers show it."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, ModuleNotFoundError):  # the second from Ultralytics' HEIC retry
        raise HTTPException(400, "Not an image the server can read (use JPEG or PNG).")
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def detect(name: str, bgr: np.ndarray, stretch: bool) -> dict:
    img = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA) if stretch else bgr
    with _gpu:
        det = get_model(name)
        t = time.perf_counter()
        ((boxes, conf),) = det.boxes([img], conf=float(CONF_STEPS[0]))
        ms = (time.perf_counter() - t) * 1000
    return {
        # confidence unrounded, so the browser's `conf >= step` matches the tiles below
        "boxes": [[*np.round(b, 4).tolist(), float(c)] for b, c in zip(boxes, conf)],
        # tiles per confidence step: normalised boxes map onto the grid whatever the photo shape
        "tiles": {f"{c:.2f}": tile_string(boxes_to_tiles(boxes[conf >= c])) for c in CONF_STEPS},
        "ms": round(ms, 1),
    }


def scored() -> pd.DataFrame | None:
    return pd.read_csv(OUT).set_index("model") if OUT.exists() else None


@api.get("/api/models")
def models():
    table = scored()
    rows = []
    for name in demo_runs():
        m = table.loc[name] if table is not None and name in table.index else None
        rows.append({
            "name": name,
            "label": LABELS.get(name, name),
            "trained_on": "split v1" if name in SPLIT_V1_RUNS else "split v2",
            "metrics": None if m is None else {k: float(m[k]) for k in METRICS},
            "tuned_conf": 0.25 if m is None else float(m["tuned_conf"]),
        })
    # best on validation first (mAP50-95, then tile F1); that one is the default in the UI
    rows.sort(key=lambda r: (-(r["metrics"] or {"mAP50-95": -1})["mAP50-95"],
                             -(r["metrics"] or {"tile_f1@tuned": -1})["tile_f1@tuned"]))
    return {"models": rows, "device": _device["name"] or pick_device(),
            "conf_steps": CONF_STEPS.tolist()}


@api.get("/api/comparison")
def comparison():
    """The metric matrix and the head-to-head matrix: every model on the same validation photos."""
    table = scored()
    if table is None or not OUT_PAIRS.exists():
        return {"available": False}
    names = [n for n in table.index if n in demo_runs()]
    pairs = pd.read_csv(OUT_PAIRS)
    pairs = pairs[pairs["model_a"].isin(names) & pairs["model_b"].isin(names)]
    return {
        "available": True,
        "reference": REFERENCE if REFERENCE in names else None,
        "metrics": [{"key": k, "better": "higher" if d > 0 else "lower"} for k, d in METRICS.items()],
        "models": [{"name": n, "label": LABELS.get(n, n), "trained_on": table.at[n, "trained_on"],
                    "tuned_conf": float(table.at[n, "tuned_conf"]),
                    **{k: int(table.at[n, k]) for k in ("epochs_done", "epochs_planned")
                       if k in table.columns},
                    **{k: float(table.at[n, k]) for k in METRICS}} for n in names],
        "pairs": pairs.to_dict("records"),
        "ties": TIES,
        "n_photos": len(SAMPLES),
    }


@api.get("/api/samples")
def samples():
    return [{"name": n, "source": "sku110k" if n.startswith("sku110k") else "store",
             "gaps": len(true_boxes(p))} for n, p in SAMPLES.items()]


@api.post("/api/predict")
def predict(model: Annotated[str, Form()], stretch: Annotated[bool, Form()] = True,
            sample: Annotated[str, Form()] = "", file: Annotated[UploadFile | None, File()] = None):
    if model not in demo_runs():
        raise HTTPException(404, f"Unknown model {model!r}.")
    if sample:
        if sample not in SAMPLES:
            raise HTTPException(404, f"Unknown sample {sample!r}.")
        data = SAMPLES[sample].read_bytes()
    elif file is not None:
        data = file.file.read()
    else:
        raise HTTPException(400, "Send a sample name or an image file.")

    key = (model, hashlib.sha1(data).hexdigest(), stretch)
    if key not in _results:
        bgr = decode(data)
        _results[key] = {"width": bgr.shape[1], "height": bgr.shape[0],
                         **detect(model, bgr, stretch)}
    out = {"model": model, "stretched": stretch, **_results[key], "truth": None}
    if sample:  # labelled boxes, to show what the model missed or added
        path = SAMPLES[sample]
        out["truth"] = {"boxes": np.round(true_boxes(path), 4).tolist(),
                        "tiles": tile_string(true_tiles(path))}
    return out


api.mount("/samples", StaticFiles(directory=DATA_DIR / "images" / "val"), name="samples")
api.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


@cli.command()
def main(host: str = "127.0.0.1", port: int = 8000,
         cpu: bool = typer.Option(False, help="Run the models on the CPU (e.g. while training).")):
    import uvicorn

    _device["name"] = "cpu" if cpu else None
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    cli()
