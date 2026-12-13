"""Fine-tune RF-DETR (transformer detector with a DINOv2 backbone) on split v2.

RF-DETR (Roboflow, 2025) was built for fine-tuning on small custom datasets: a pretrained
DINOv2 vision transformer as backbone, a DETR decoder (set prediction, no NMS), COCO-pretrained
weights. It reads the YOLO-format split directly (data/processed/retail-gap/data.yaml).

Training runs in its own environment, because rfdetr[train] installs OpenCV 5, which drops the
HOGDescriptor that baselines.py needs. The project .venv only has plain `rfdetr` (inference),
which `detectors compare` and the demo use.

    uv venv .venv-rfdetr --python 3.10
    uv pip install --python .venv-rfdetr/bin/python "rfdetr[train]==1.12.1" \
        "torch==2.14.1" "torchvision==0.29.2" -e . loguru typer python-dotenv
    .venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small

Settings: RF-DETR Small (31.8M parameters, 512 px, multi-scale 352-672 px) with its fine-tuning
defaults (AdamW, lr 1e-4, backbone lr 1.5e-4, weight decay 1e-4, EMA) and batch 4 x 4
gradient-accumulation steps = 16 images per step, the batch size of the YOLO runs. As in the E3
schedule: cosine LR decay to 5% and 1 warm-up epoch (RF-DETR's default only drops the LR after
100 epochs). Up to 30 epochs, early stopping after 10 epochs without validation mAP gain
(RF-DETR's default patience), seed 0. On the M4 Pro an RF-DETR epoch takes about 4x as long as a
YOLO11m epoch, so 30 epochs (~8 h) is the laptop budget; Small instead of Medium for the same
reason. The best checkpoint is chosen on validation (checkpoint_best_total.pth); the test split
is not used.
"""

import os

from loguru import logger
import typer

from barcode.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT

app = typer.Typer()

RUNS_DIR = PROJ_ROOT / "runs" / "detect"
os.environ.setdefault("RF_HOME", str(MODELS_DIR / "pretrained" / "rfdetr"))  # COCO weights


@app.command()
def main(
    variant: str = typer.Argument("small", help="nano, small, medium or base"),
    epochs: int = 30,
    patience: int = 10,
    batch: int = 4,
    grad_accum: int = 4,
    name: str = "",
    seed: int = typer.Option(0, help="0 is the original run; extra seeds go to rfdetr-<variant>-s<seed>-v2"),
):
    import rfdetr
    import torch

    model = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall,
             "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[variant]()
    default = f"rfdetr-{variant}-v2" if seed == 0 else f"rfdetr-{variant}-s{seed}-v2"
    out = RUNS_DIR / (name or default)
    model.train(
        dataset_dir=str(PROCESSED_DATA_DIR / "retail-gap"),
        output_dir=str(out),
        epochs=epochs,
        batch_size=batch,
        grad_accum_steps=grad_accum,
        lr_scheduler="cosine",
        lr_scheduler_kwargs={"min_factor": 0.05},
        warmup_epochs=1,
        early_stopping=True,
        early_stopping_patience=patience,
        seed=seed,
        device="mps" if torch.backends.mps.is_available() else "cpu",
        run_test=False,  # test stays unseen until the end
        tensorboard=False,
        num_workers=4,
    )
    logger.success(f"best checkpoint (chosen on val): {out / 'checkpoint_best_total.pth'}")


if __name__ == "__main__":
    app()
