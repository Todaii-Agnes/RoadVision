"""Play YOLO tracking with source audio while inference runs."""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlparse

from track_video import TRAINING_DIR, latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="Local video path or direct HTTP(S) video URL")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds of source video")
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive and finite")

    default_video = latest(TRAINING_DIR.glob("*.mp4")) if args.source is None else None
    source = args.source or (str(default_video) if default_video else "")
    if urlparse(source).scheme not in {"http", "https"}:
        local_video = Path(source).expanduser()
        if not local_video.is_file():
            parser.error("Provide a local video path or a direct HTTP(S) video URL")
        source = str(local_video.resolve())
    weights = args.weights or latest((TRAINING_DIR / "runs").glob("*/weights/best.pt"))
    if weights is None or not weights.is_file():
        parser.error("No best.pt found. Specify a checkpoint with --weights.")
    ffmpeg = shutil.which("ffmpeg")
    ffplay = shutil.which("ffplay")
    if not ffmpeg or not ffplay:
        parser.error("Install ffmpeg and ffplay with sudo apt install ffmpeg")

    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import ROOT, YAML

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Source: {source}\nCheckpoint: {weights}\nDevice: {device}", flush=True)
    model = YOLO(str(weights))
    tracker_config = TemporaryDirectory(prefix="hku-bytetrack-")
    capture = cv2.VideoCapture(source)
    try:
        tracker = "bytetrack.yaml"
        if args.conf < 0.25:
            settings = YAML.load(ROOT / "cfg" / "trackers" / tracker)
            settings["track_high_thresh"] = args.conf
            settings["new_track_thresh"] = args.conf
            settings["track_low_thresh"] = min(settings["track_low_thresh"], args.conf)
            tracker = str(Path(tracker_config.name) / tracker)
            YAML.save(tracker, settings)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            parser.error("Unable to read video or determine its frame rate")
        ok, frame = capture.read()
        if not ok:
            parser.error("Unable to read the first frame")
        # H.264 with yuv420p requires even frame dimensions.
        height, width = (size - size % 2 for size in frame.shape[:2])
        mux = [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-nostdin",
            "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-i", source,
            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
            "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
            "-g", str(max(1, round(fps))), "-threads", "2",
            "-c:a", "aac", "-af", "apad", "-shortest", "-max_interleave_delta", "100000",
            "-flush_packets", "1", "-f", "mpegts", "pipe:1",
        ]
        play = [
            ffplay, "-hide_banner", "-loglevel", "warning", "-autoexit",
            "-window_title", "YOLO26n live tracking", "-sync", "video",
            "-framedrop", "-f", "mpegts", "-probesize", "2000000",
            "-analyzeduration", "1500000", "-i", "pipe:0",
        ]
        frame_limit = math.ceil(args.seconds * fps) if args.seconds is not None else math.inf
        processed = 0
        started = perf_counter()
        with subprocess.Popen(mux, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as encoder:
            with subprocess.Popen(play, stdin=encoder.stdout) as player:
                encoder.stdout.close()
                try:
                    while ok and processed < frame_limit and player.poll() is None:
                        result = model.track(
                            frame, persist=True, tracker=tracker, device=device,
                            imgsz=args.imgsz, conf=args.conf, verbose=False,
                        )[0]
                        annotated = result.plot()
                        encoder.stdin.write(annotated[:height, :width].tobytes())
                        processed += 1
                        if processed % max(1, round(fps * 5)) == 0:
                            rate = processed / (perf_counter() - started)
                            print(f"Source {processed / fps:.1f}s | processing {rate:.1f} FPS", flush=True)
                        if processed < frame_limit:
                            ok, frame = capture.read()
                except BrokenPipeError:
                    if player.poll() is None and encoder.poll() not in (None, 0):
                        raise
                except KeyboardInterrupt:
                    player.terminate()
                finally:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
                player_code = player.wait()
                encoder_code = encoder.wait()
                if player_code > 0 or (encoder_code != 0 and processed == 0):
                    raise RuntimeError("Live video playback failed. See FFmpeg messages above.")
        print(f"Processed {processed} frames", flush=True)
    finally:
        capture.release()
        tracker_config.cleanup()


if __name__ == "__main__":
    main()
