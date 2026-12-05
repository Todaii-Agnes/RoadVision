"""Fine-tune YOLO26n on the local road-object dataset."""

import argparse
from pathlib import Path


TRAINING_DIR = Path(__file__).resolve().parent
DATA_YAML = TRAINING_DIR / "HKU_1.v5i.yolo26" / "data.yaml"
BASE_WEIGHTS = TRAINING_DIR / "runs" / "yolo26n_hku_1_v3_finetune-3" / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30, help="Epochs without validation improvement before stopping")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu'")
    parser.add_argument("--name", default="yolo26n_hku_1_v5_finetune")
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        parser.error(f"Dataset configuration not found: {DATA_YAML}")
    if not BASE_WEIGHTS.is_file():
        parser.error(f"Fine-tuning checkpoint not found: {BASE_WEIGHTS}")

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check nvidia-smi or pass --device cpu.")

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(DATA_YAML),
        resume=False,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache="ram",
        device=args.device,
        project=str(TRAINING_DIR / "runs"),
        name=args.name,
        plots=True,
    )

    best_checkpoint = model.trainer.best
    test_dir = model.trainer.save_dir / "test"
    best_model = YOLO(str(best_checkpoint))
    best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        save_dir=str(test_dir),
        plots=True,
    )

    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Training plots: {model.trainer.save_dir}")
    print(f"Test plots: {test_dir}")


if __name__ == "__main__":
    main()
