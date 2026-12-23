"""Detect faces in images using OpenCV's YuNet DNN detector (cv2.FaceDetectorYN).

Run directly:  python pipeline/utils/face_from_photo.py
From code:     from pipeline.utils.face_from_photo import create_detector, detect_faces
"""
import urllib.request
from pathlib import Path

import cv2

MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2026may.onnx"
FACES_DIR = PROJECT_ROOT / "face_detection"


def ensure_model(model_path=MODEL_PATH):
    """Download the YuNet ONNX model on first use."""
    model_path = Path(model_path)
    if not model_path.is_file():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading YuNet model to {model_path} ...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def create_detector(score_threshold=0.7, model_path=MODEL_PATH):
    return cv2.FaceDetectorYN.create(
        str(ensure_model(model_path)), "", (320, 320),
        score_threshold=score_threshold, nms_threshold=0.3,
    )


def detect_faces(bgr_image, detector=None):
    """Return a list of dicts: {"box": (x, y, w, h), "score": float, "landmarks": [(x, y) * 5]}."""
    if detector is None:
        detector = create_detector()
    h, w = bgr_image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr_image)
    results = []
    if faces is None:
        return results
    for f in faces:
        x, y, bw, bh = (int(v) for v in f[:4])
        # clamp to image bounds
        x, y = max(x, 0), max(y, 0)
        bw, bh = min(bw, w - x), min(bh, h - y)
        landmarks = [(int(f[4 + 2 * i]), int(f[5 + 2 * i])) for i in range(5)]
        results.append({"box": (x, y, bw, bh), "score": float(f[14]), "landmarks": landmarks})
    return results


def crop_faces(bgr_image, faces, padding=0.2, size=256):
    """Return a size x size square crop centred on each face.

    The square's side is the face box's longer edge plus `padding` on each side,
    so the whole face fits without stretching. Areas outside the image are filled black.
    """
    h, w = bgr_image.shape[:2]
    crops = []
    for face in faces:
        x, y, bw, bh = face["box"]
        cx, cy = x + bw / 2, y + bh / 2
        side = int(round(max(bw, bh) * (1 + 2 * padding)))
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = x0 + side, y0 + side

        crop = bgr_image[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
        # pad with black where the square runs off the image edge
        crop = cv2.copyMakeBorder(
            crop, max(-y0, 0), max(y1 - h, 0), max(-x0, 0), max(x1 - w, 0),
            cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )
        interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        crops.append(cv2.resize(crop, (size, size), interpolation=interp))
    return crops


def draw_faces(bgr_image, faces):
    out = bgr_image.copy()
    for face in faces:
        x, y, bw, bh = face["box"]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(out, f"{face['score']:.2f}", (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for pt in face["landmarks"]:
            cv2.circle(out, pt, 2, (0, 0, 255), -1)
    return out


def best_face_crop(bgr_image, detector=None, padding=0.2, size=256):
    """Return a size x size crop of the largest face in the image, or None if no face."""
    faces = detect_faces(bgr_image, detector)
    if not faces:
        return None
    largest = max(faces, key=lambda f: f["box"][2] * f["box"][3])
    return crop_faces(bgr_image, [largest], padding, size)[0]


def process_image(image_path, out_dir, detector, padding=0.2, size=256):
    """Save the best face crop to out_dir/<name>_face.png and return it (None if no face)."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not read {image_path}")
        return None
    crop = best_face_crop(img, detector, padding, size)
    if crop is None:
        print(f"{image_path.name}: no face found")
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{image_path.stem}_face.png"), crop)
    print(f"{image_path.name}: saved face crop")
    return crop


def save_all_faces(image_path, out_dir, detector, padding=0.2, size=256, min_face=60):
    """Save every face in the image as out_dir/<name>_<i>_face.png. Returns the saved paths.

    Faces narrower or shorter than min_face pixels are skipped as too blurry to be useful.
    """
    image_path, out_dir = Path(image_path), Path(out_dir)
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not read {image_path}")
        return []

    faces = [f for f in detect_faces(img, detector) if min(f["box"][2:]) >= min_face]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, crop in enumerate(crop_faces(img, faces, padding, size)):
        path = out_dir / f"{image_path.stem}_{i}_face.png"
        if not cv2.imwrite(str(path), crop):
            raise OSError(f"Could not write {path}")
        saved.append(path)
    print(f"{image_path.name}: saved {len(saved)} face(s)")
    return saved


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def process_folder(folder, out_dir, detector=None, padding=0.2, size=256):
    """Run process_image on every image in `folder`. Returns {filename: crop or None}."""
    if detector is None:
        detector = create_detector()
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return {p.name: process_image(p, out_dir, detector, padding, size) for p in paths}


# Example usage: detect faces in the sample image
if __name__ == "__main__":
    detector = create_detector()
    process_image("sample/stella_0.png", "face_detection", detector)
