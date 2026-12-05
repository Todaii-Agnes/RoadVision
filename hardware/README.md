# Raspberry Pi and gimbal

- [demo.py](demo.py) runs a USB webcam preview with YOLO26n on CPU.
- [gimbal_calibration.py](gimbal_calibration.py) and [yolotracker.py](yolotracker.py) are for the HKU pan/tilt setup. That tracker expects the servo SDK and a separate helmet checkpoint named `best.pt`.

On the Pi desktop, activate your Python environment with OpenCV and Ultralytics, then run `python hardware/demo.py` from the repository root. For a USB camera with a different device path, pass `--camera /dev/videoN`.

The optional [launcher](run-yolo.sh) expects its demo virtual environment in `hardware/.venv`. Its workshop and calibration modes use the prepared `~/gimbal` installation on the Pi.
