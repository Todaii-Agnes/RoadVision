"""Track road objects, export the annotated video with audio, and open playback."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from train_yolo26n import TRAINING_DIR


def latest(paths):
    return max(paths, key=lambda path: path.stat().st_mtime_ns, default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="Defaults to the newest MP4 in MODEL_TRAINING")
    parser.add_argument("--weights", type=Path, help="Defaults to the newest best.pt under runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--seconds", type=float, help="Process only the first N seconds")
    parser.add_argument("--no-play", action="store_true", help="Export without opening a video player")
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be a positive finite number")

    video = args.video or latest(TRAINING_DIR.glob("*.mp4"))
    weights = args.weights or latest((TRAINING_DIR / "runs").glob("*/weights/best.pt"))
    if video is None or not video.is_file():
        parser.error("No input video found. Pass its path as the first argument.")
    if weights is None or not weights.is_file():
        parser.error("No best.pt found. Pass the checkpoint path with --weights.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg is required to preserve audio. Install it with sudo apt install ffmpeg.")

    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.files import increment_path

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    print(f"Video: {video.name} | Weights: {weights} | Device: {device}", flush=True)

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
        capture.release()
        parser.error(f"Cannot read video frames or timing: {video}")
    frame_limit = math.ceil(args.seconds * fps) if args.seconds is not None else math.inf

    output = increment_path(TRAINING_DIR / "video_reviews" / video.stem, mkdir=True)
    rendered = output / "tracked.mp4"
    detections = Counter()
    confidence_totals = Counter()
    track_ids = defaultdict(set)
    inference_ms = 0.0
    frame_number = 0

    with TemporaryDirectory(dir=output) as temp_dir:
        silent_video = Path(temp_dir) / "annotated.mp4"
        writer = cv2.VideoWriter(str(silent_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        try:
            if not writer.isOpened():
                raise RuntimeError("Cannot open the annotated video writer")
            started = perf_counter()
            with (output / "detections.csv").open("w", encoding="utf-8", newline="") as csv_file:
                log = csv.writer(csv_file)
                log.writerow(["frame", "time_s", "class", "track_id", "confidence", "x1", "y1", "x2", "y2"])
                while frame_number < frame_limit:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    result = model.track(
                        frame, persist=True, tracker="bytetrack.yaml", device=device,
                        imgsz=args.imgsz, conf=args.conf, verbose=False,
                    )[0]
                    inference_ms += result.speed.get("inference") or 0.0
                    boxes = result.boxes.cpu()
                    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
                    for cls, score, track_id, box in zip(
                        boxes.cls.tolist(), boxes.conf.tolist(), ids, boxes.xyxy.tolist()
                    ):
                        name = result.names[int(cls)]
                        detections[name] += 1
                        confidence_totals[name] += score
                        if track_id is not None:
                            track_id = int(track_id)
                            track_ids[name].add(track_id)
                        log.writerow([frame_number, round(frame_number / fps, 3), name, track_id,
                                      round(score, 4), *(round(value, 1) for value in box)])
                    writer.write(result.plot())
                    frame_number += 1
                    if frame_number % 300 == 0:
                        print(f"Processed {frame_number} frames", flush=True)
            elapsed = perf_counter() - started
        finally:
            writer.release()
            capture.release()

        if frame_number == 0:
            raise RuntimeError("No video frames were processed")
        duration = frame_number / fps
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", str(silent_video), "-i", str(video),
             "-map", "0:v:0", "-map", "1:a:0?", "-t", str(duration),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(rendered)],
            check=True,
        )

    summary = {
        "video": str(video.resolve()),
        "checkpoint": str(weights.resolve()),
        "device": device,
        "imgsz": args.imgsz,
        "confidence_threshold": args.conf,
        "frames": frame_number,
        "source_fps": fps,
        "video_seconds": round(duration, 3),
        "processing_fps_before_audio_mux": round(frame_number / elapsed, 2),
        "mean_inference_ms_per_frame": round(inference_ms / frame_number, 2),
        "classes": {
            name: {
                "detections": count,
                "unique_track_ids": len(track_ids[name]),
                "mean_confidence": round(confidence_totals[name] / count, 4),
            }
            for name, count in detections.most_common()
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Video: {rendered}\nStatistics: {output / 'summary.json'}", flush=True)
    if not args.no_play:
        player = shutil.which("ffplay")
        if player:
            subprocess.run([player, "-autoexit", "-loglevel", "error", str(rendered)], check=False)
        else:
            print("Open tracked.mp4 in your video player with sound. Install ffplay for automatic playback.")


if __name__ == "__main__":
    main()
