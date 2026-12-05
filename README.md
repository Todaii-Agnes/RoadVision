# RoadVision

YOLO26 project for road-object detection and video tracking. The team won the national HKU competition.

- `MODEL_TRAINING/` contains training, evaluation and video tracking scripts. Dataset YAML files record the class lists and, where available, dataset provenance. Download the appropriate dataset and place its images and labels next to its YAML file.
- `demo.py` previews YOLO26 Nano detections from a USB webcam on Raspberry Pi.
- `yolotracker.py` and `gimbal_calibration.py` contain the HKU workshop pan/tilt demo. They use the servo SDK and the workshop helmet checkpoint separately from the road-object model.

Training and evaluation scripts may require locally downloaded checkpoints. See `--help` on each script for options.

## Models and example detections

- [YOLO26n v5 fine-tuned checkpoint](MODEL_TRAINING/runs/yolo26n_hku_1_v5_finetune/weights/best.pt)
- [YOLO26n v3 checkpoint used to initialize v5 training](MODEL_TRAINING/runs/yolo26n_hku_1_v3_finetune-3/weights/best.pt)
- [Test-set metrics by class and summary](MODEL_TRAINING/evaluations/)
- [Detection example 1](MODEL_TRAINING/slide_detection_03.png), [example 2](MODEL_TRAINING/slide_detection_04.png), [example 3](MODEL_TRAINING/slide_detection_05.png), [example 4](MODEL_TRAINING/slide_detection_06.png)
