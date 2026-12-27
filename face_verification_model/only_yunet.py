
"""Crop the faces from a random sample of a group's frames, for labeling.

Run:  python face_verification_model/only_yunet.py meovv
"""
import random
import sys
from pathlib import Path

import cv2 as cv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "pipeline"))   # so we can import your utils
from utils.face_from_photo import face_pad, load_models

NUM_FRAMES = 150


def main(group):
    # same folder names as group_paths in verification/label_crops.py
    folder = "crops" if group == "hearts2hearts" else f"crops_{group}"
    out_dir = PROJECT_ROOT / "verification" / folder
    if any(out_dir.glob("*.png")):    # a second sample would mix with the first
        sys.exit(f"{out_dir} already has crops")

    det, _ = load_models()

    frames = sorted((PROJECT_ROOT / "photos").glob(f"*_{group}/*.jpg"))
    if not frames:
        sys.exit(f"No frames in photos/ for {group}")
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42)    # same sample every run
    sample = random.sample(frames, min(NUM_FRAMES, len(frames)))

    saved = 0
    for path in sample:
        img = cv.imread(str(path))
        if img is None:
            continue
        height, width = img.shape[:2]
        det.setInputSize((width, height))    # must match each image's size
        _, faces = det.detect(img)

        for i, face in enumerate(faces if faces is not None else []):
            x, y, w, h = face[:4].astype(int)
            if w < 60 or h < 60:
                continue
            crop = face_pad(img, (x, y, w, h))
            cv.imwrite(str(out_dir / f"{path.stem}_{i}.png"), crop)
            saved += 1

    print(f"{saved} crops from {len(sample)} frames")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python face_verification_model/only_yunet.py <group>")
    main(sys.argv[1])