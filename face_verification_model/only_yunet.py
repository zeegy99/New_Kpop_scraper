
import random
import sys
from pathlib import Path

import cv2 as cv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "pipeline"))   # so we can import your utils
from utils.face_from_photo import face_pad, load_models

OUT_DIR = PROJECT_ROOT / "verification" / "crops"
NUM_FRAMES = 150


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    det, _ = load_models()

    frames = sorted((PROJECT_ROOT / "photos").glob("*/*.jpg"))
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
            cv.imwrite(str(OUT_DIR / f"{path.stem}_{i}.png"), crop)
            saved += 1

    print(f"{saved} crops from {len(sample)} frames")


if __name__ == "__main__":
    main()