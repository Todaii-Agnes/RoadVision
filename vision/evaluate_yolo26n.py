"""Evaluate YOLO26n and export Ultralytics plots and every test prediction."""

import argparse
import json
from pathlib import Path

from train_yolo26n import DATA_YAML, TRAINING_DIR


DEFAULT_WEIGHTS = TRAINING_DIR / "runs" / "yolo26n_hku_1-3" / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="auto", help="Auto-select CUDA or CPU, or specify a device")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for exported images")
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")

    import torch
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.files import increment_path

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    dataset = check_det_dataset(DATA_YAML, autodownload=False)
    test_images = Path(dataset["test"])
    if not test_images.is_dir():
        parser.error(f"Test image directory not found: {test_images}")

    output = increment_path(
        TRAINING_DIR / "evaluations" / f"{args.weights.parent.parent.name}_test",
        mkdir=True,
    )
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        save_dir=str(output),
        plots=True,
    )
    (output / "metrics_by_class.csv").write_text(metrics.to_csv(), encoding="utf-8")
    summary = {
        "checkpoint": str(args.weights.resolve()),
        "device": device,
        "imgsz": args.imgsz,
        "metrics": {name: float(value) for name, value in metrics.results_dict.items()},
        "speed_ms_per_image": metrics.speed,
        "prediction_confidence": args.conf,
    }
    (output / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    predictions_dir = output / "predictions"
    predictions_dir.mkdir()
    results = model.predict(
        source=str(test_images),
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        conf=args.conf,
        stream=True,
        verbose=False,
    )
    count = 0
    for result in results:
        result.save(filename=str(predictions_dir / f"{Path(result.path).name}.png"))
        count += 1

    print(f"Evaluation plots and metrics: {output}")
    print(f"Saved {count} test images: {predictions_dir}")


if __name__ == "__main__":
    main()
