# RoadVision

YOLO26 project for road-object detection and video tracking. The team won the national HKU competition.

- `MODEL_TRAINING/` contains training, evaluation and video tracking scripts. Dataset YAML files record the class lists and, where available, dataset provenance. Download the appropriate dataset and place its images and labels next to its YAML file.
- `demo.py` previews YOLO26 Nano detections from a USB webcam on Raspberry Pi.
- `yolotracker.py` and `gimbal_calibration.py` contain the HKU workshop pan/tilt demo. They use the servo SDK and the workshop helmet checkpoint separately from the road-object model.

Training and evaluation scripts may require locally downloaded checkpoints. See `--help` on each script for options.
