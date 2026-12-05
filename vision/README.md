# Computer vision

## Quick start

Use Python with PyTorch and Ultralytics installed. Choose the PyTorch build for your machine. Video export with audio uses FFmpeg where available.

Run from the repository root:

```bash
python vision/track_video.py /path/to/video.mp4 \
  --weights vision/runs/yolo26n_hku_1_v5_finetune/weights/best.pt \
  --device cpu --no-play
```

## Training and evaluation

- [v5 checkpoint](runs/yolo26n_hku_1_v5_finetune/weights/best.pt) for video inference and [v3 checkpoint](runs/yolo26n_hku_1_v3_finetune-3/weights/best.pt) for initializing v5 training.
- [v5 dataset configuration](HKU_1.v5i.yolo26/data.yaml) includes its Roboflow source and license. Place the downloaded train, valid and test folders next to that YAML. Earlier dataset configurations are also included for reference.
- [Historical test reports](evaluations/) include per-class metrics and summaries for the named earlier runs. [Training curves as CSV](runs/) are grouped by run.

```bash
python vision/train_yolo26n.py --help
python vision/evaluate_yolo26n.py \
  --weights vision/runs/yolo26n_hku_1_v5_finetune/weights/best.pt
```
