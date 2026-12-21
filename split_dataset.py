"""Se divide un dataset YOLO en train/val/test sin repetir imágenes."""
import argparse
import random
import shutil
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def split(source: Path, output: Path, val: float, test: float, seed: int) -> dict:
    images = sorted(p for p in (source / "images").iterdir() if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise SystemExit(f"No images found in {source / 'images'}")
    if output.exists():
        raise SystemExit(f"{output} already exists; delete it or choose another folder")
    random.Random(seed).shuffle(images)
    n_val, n_test = int(len(images) * val), int(len(images) * test)
    parts = {
        "val": images[:n_val],
        "test": images[n_val:n_val + n_test],
        "train": images[n_val + n_test:],
    }
    for name, files in parts.items():
        for kind in ("images", "labels"):
            (output / name / kind).mkdir(parents=True)
        for image in files:
            shutil.copy2(image, output / name / "images")
            label = source / "labels" / f"{image.stem}.txt"
            if label.exists():
                shutil.copy2(label, output / name / "labels")
    (output / "data.yaml").write_text(
        f"path: {output.resolve().as_posix()}\n"
        "train: train/images\nval: val/images\ntest: test/images\n"
        "nc: 1\nnames: ['pistol']\n",
        encoding="utf-8",
    )
    return {name: len(files) for name, files in parts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder with images/ and labels/")
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(split(args.source, args.output, args.val, args.test, args.seed))
