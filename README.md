# Real-time weapon detection with YOLOv8

Detects pistols on a webcam, a video file or an IP camera stream, and prints an alert when one appears.
Built with Python, Ultralytics YOLOv8 and OpenCV.

## Usage

```bash
pip install -r requirements.txt

# 1. Split the dataset (70/15/15) with no shared images
python split_dataset.py path/to/export --output dataset

# 2. Train and evaluate on the test split
python train.py --device 0

# 3. Detect in real time
python detect.py --weights path/to/best.pt --source 0
```

Press `q` to close the window.

## Dataset

[Pistols](https://universe.roboflow.com/joseph-nelson/pistols), 2,971 images with one class, released by the
University of Granada and rehosted on Roboflow (public domain). It is not included in this repository.

## Results

First version: YOLOv8n, 50 epochs, 416 px. It reached mAP50 0.96 and mAP50-95 0.80, but **training and validation
used the same images**, so those numbers do not measure performance on new images.

`split_dataset.py` and `train.py` fix this by evaluating on a separate test split. Results are pending a new training run.

## Limitations

- Trained only on pistols; other weapons are not covered.
- Similar objects can cause false alarms. A person must confirm every alert.
- This is a learning project, not a certified security system.

## Author

Esdras Cruz Cruzado, [LinkedIn](https://www.linkedin.com/in/esdras-cruz-ia)
