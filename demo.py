import argparse
from pathlib import Path
from time import perf_counter


def find_camera():
    usb_cameras = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*")):
        if (node / "index").read_text().strip() != "0":
            continue
        if not any((parent / "idVendor").is_file()
                   for parent in node.resolve().parents):
            continue
        device = Path("/dev") / node.name
        if device.is_char_device():
            usb_cameras.append((str(device), (node / "name").read_text().strip()))

    workshop = [device for device, name in usb_cameras if "Wed Camera" in name]
    candidates = workshop or [device for device, _ in usb_cameras]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise SystemExit(f"Nhiều webcam: {', '.join(candidates)}. Chọn bằng --camera.")
    raise SystemExit("Chưa tìm thấy webcam USB. Cắm camera rồi chạy lại.")


def main():
    parser = argparse.ArgumentParser(description="YOLO preview trên Raspberry Pi")
    parser.add_argument("--camera", help="Cổng V4L2. Mặc định tự dò webcam USB.")
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--helmet", action="store_true", help="Hiển thị head/helmet.")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--camera-fps", type=int, default=20)
    args = parser.parse_args()
    if args.helmet and not Path(args.weights).is_file():
        parser.error("--helmet cần --weights trỏ tới checkpoint head/helmet trên Pi")

    import cv2
    from ultralytics import YOLO

    device = args.camera or find_camera()
    print(f"Camera: {device} | Weights: {args.weights}", flush=True)
    model = YOLO(args.weights, task="detect")
    names = {index: name.strip().lower() for index, name in model.names.items()}
    helmet_ids = [index for index, name in names.items() if name in {"head", "helmet"}]
    if args.helmet and {names[index] for index in helmet_ids} != {"head", "helmet"}:
        parser.error("Checkpoint phải có đủ hai lớp head và helmet")

    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    window = "HKU YOLO Preview"
    opened_window = False
    try:
        if not camera.isOpened():
            raise SystemExit(f"Không mở được {device}. Kiểm tra ffplay hoặc tracker BTC.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, args.camera_fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        opened_window = True
        cv2.resizeWindow(window, 800, 600)
        fps = 0.0

        while True:
            started = perf_counter()
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Mất hình webcam. Cắm lại rồi chạy lại lệnh.")
            result = model.predict(
                frame, device="cpu", imgsz=args.imgsz, conf=args.conf,
                classes=helmet_ids if args.helmet else None, verbose=False,
            )[0]
            if args.helmet:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    helmet = names[int(box.cls.item())] == "helmet"
                    color = (0, 210, 0) if helmet else (0, 220, 255)
                    label = "HELMET DETECTED" if helmet else "NO HELMET"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            else:
                frame = result.plot()

            instantaneous = 1.0 / (perf_counter() - started)
            fps = 0.9 * fps + 0.1 * instantaneous if fps else instantaneous
            cv2.putText(frame, f"Detection: {fps:.1f} FPS", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        if opened_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
