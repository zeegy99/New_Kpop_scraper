from pathlib import Path

import cv2 as cv

from utils.create_directories import create_in_reference_sorted
from utils.face_from_photo import embed, face_pad, load_models

GROUP = "meovv"
MIN_FACE = 112    # SFace works on 112x112 faces, so skip smaller ones

if __name__ == "__main__":
    create_in_reference_sorted(GROUP)
    out = Path("reference_candidates") / GROUP
    out.mkdir(parents=True, exist_ok=True)
    det, _ = load_models()

    for path in Path("kpop_wiki_photos").iterdir():
        img = cv.imread(str(path))
        if img is None:
            print("couldn't read", path.name)
            continue

        # find every face in the group photo
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None:
            continue

        for i, face in enumerate(faces):
            box = face[:4].astype(int)
            if min(box[2], box[3]) < MIN_FACE:
                continue
            crop = face_pad(img, box, pad=0.4)
            # make sure the pipeline can find the face again in the crop
            if embed(crop) is None:
                continue
            cv.imwrite(str(out / f"{path.stem}_{i}.png"), crop)