"""Se detectan pistolas en webcam, archivo de video o cámara IP."""
import argparse
import time

import cv2
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", default="0", help="camera index, video path or stream URL")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    alert = False
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        start = time.perf_counter()
        result = model.predict(frame, conf=args.conf, iou=0.45, verbose=False)[0]
        fps = 1.0 / max(time.perf_counter() - start, 1e-6)

        # Se avisa solo cuando cambia el estado, no en cada fotograma
        detected = len(result.boxes) > 0
        if detected != alert:
            print("[ALERT] Weapon detected" if detected else "[OK] Clear")
            alert = detected

        if not args.no_window:
            view = result.plot()
            cv2.putText(view, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Weapon detection", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
