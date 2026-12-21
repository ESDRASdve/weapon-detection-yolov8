"""Se entrena YOLOv8n y se evalúa con imágenes de prueba no vistas."""
import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, name="pistols_yolo")
    best = YOLO(model.trainer.best)
    metrics = best.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device)
    print(f"Weights: {model.trainer.best}")
    print(f"Test mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
