"""Label the 50 best face crops by member, saving to a labels csv for that group.

Run:  python verification/label_crops.py meovv
Make the crops first with:  python face_verification_model/only_yunet.py meovv
Number keys pick a member, u undoes the last label and goes back to it, q quits.
Crops that already have a label are skipped, so you can quit and carry on later.
"""
import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "pipeline"))
from utils.face_from_photo import load_models
from utils.remove_blur import MAX_ANGLE, face_angle, sharpness

NUM_BEST = 50
FANCAMS_PATH = HERE.parent / "kpop_info" / "kpop_fancam.json"

UNDO = ord("u")
QUIT = ord("q")

FONT = cv.FONT_HERSHEY_SIMPLEX
COLOR = (0, 255, 0)  # BGR green
FONT_SCALE = 0.7
THICKNESS = 2


def group_paths(group):
    """The group's crops folder and labels file."""
    if group == "hearts2hearts":  # labeled before there were other groups
        return HERE / "crops", HERE / "labels.csv"
    return HERE / f"crops_{group}", HERE / f"labels_{group}.csv"


def crop_scores(img):
    """(face confidence, sharpness, sharpness without grain), or None if there's no front-facing face."""
    det, _ = load_models()
    height, width = img.shape[:2]
    det.setInputSize((width, height))
    _, faces = det.detect(img)
    if faces is None:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    if face_angle(face) > MAX_ANGLE:
        return None
    # video grain counts as sharp, so also measure a smoothed copy
    smooth = cv.GaussianBlur(cv.resize(img, (224, 224), interpolation=cv.INTER_AREA), (0, 0), 2)
    return face[14], sharpness(img), sharpness(smooth)


def best_crops(crops_dir):
    """The best crops in the folder, best first."""
    crops, scores = [], []
    for crop in sorted(crops_dir.glob("*.png")):
        score = crop_scores(cv.imread(str(crop)))
        if score is not None:
            crops.append(crop)
            scores.append(score)
    if not crops:
        return []
    # the scores have different scales, so add up each crop's place in the three rankings
    places = np.argsort(np.argsort(scores, axis=0), axis=0).sum(axis=1)
    return [crops[i] for i in np.argsort(-places, kind="stable")[:NUM_BEST]]


def group_keys(group):
    """Number keys for the group's members, in alphabetical order. 0 is unknown."""
    # kpop_groups.json can be missing members, so use the names in kpop_fancam.json
    with open(FANCAMS_PATH, encoding="utf-8") as file:
        names = json.load(file)
    members = sorted(name.removesuffix(f"_{group}") for name in names if name.endswith(f"_{group}"))
    if not members:
        sys.exit(f"No members found for {group}")
    if len(members) > 9:
        sys.exit(f"{group} has {len(members)} members, but there are only 9 number keys")
    keys = {ord(str(i)): member for i, member in enumerate(members, start=1)}
    keys[ord("0")] = "unknown"
    return keys


def add_legend(img, keys):
    # add 170 px of black on the left, and below if the crop is shorter than the legend
    extra = max(0, 15 + len(keys) * 30 - img.shape[0])
    img = cv.copyMakeBorder(img, 0, extra, 170, 0, cv.BORDER_CONSTANT, value=(0, 0, 0))
    for i, (key, name) in enumerate(keys.items()):
        cv.putText(img, f"{chr(key)}: {name}", (10, 30 + i * 30), FONT, FONT_SCALE, COLOR, THICKNESS)
    return img


def done_screen():
    img = np.zeros((120, 480, 3), dtype=np.uint8)
    cv.putText(img, "All crops labeled", (10, 45), FONT, FONT_SCALE, COLOR, THICKNESS)
    cv.putText(img, "u: undo last, q: quit", (10, 85), FONT, FONT_SCALE, COLOR, THICKNESS)
    return img


def read_rows(labels_path):
    """All rows of the labels csv, header first."""
    if not labels_path.exists():
        return [["crop", "human_label"]]
    with open(labels_path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file)) or [["crop", "human_label"]]


def write_rows(labels_path, rows):
    with open(labels_path, mode="w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)


def wait_for_key(allowed):
    while True:
        key = cv.waitKey(0)
        if key in allowed:
            return key


def main(group):
    crops_dir, labels_path = group_paths(group)
    print(crops_dir, labels_path)
    keys = group_keys(group)
    crops = best_crops(crops_dir)
    if not crops:
        sys.exit(f"No crops in {crops_dir}. Run: python face_verification_model/only_yunet.py {group}")
    names = [crop.name for crop in crops]
    rows = read_rows(labels_path)
    labeled = {row[0] for row in rows[1:]}

    cv.namedWindow("face", cv.WINDOW_NORMAL)
    idx = 0
    while True:
        # move forward to the next crop without a label
        while idx < len(crops) and names[idx] in labeled:
            idx += 1

        if idx < len(crops):
            print(f"{idx + 1}/{len(crops)} {names[idx]}")
            cv.imshow("face", add_legend(cv.imread(str(crops[idx])), keys))
            key = wait_for_key({*keys, UNDO, QUIT})
        else:
            print("All crops labeled")
            cv.imshow("face", done_screen())
            key = wait_for_key({UNDO, QUIT})

        if key == QUIT:
            break

        if key == UNDO:
            if len(rows) == 1:  # only the header is left
                print("Nothing to undo")
                continue
            if rows[-1][0] not in names:  # labeled before, but not one of the best
                print("Nothing to undo")
                continue
            name, label = rows.pop()[:2]
            labeled.discard(name)
            write_rows(labels_path, rows)
            print(f"Undid {name} ({label})")
            idx = names.index(name)  # go back to that crop
            continue

        rows.append([names[idx], keys[key]])
        labeled.add(names[idx])
        write_rows(labels_path, rows)

    cv.destroyAllWindows()


if __name__ == "__main__":
    print("THIS SHOULD FUCKING PRINT")
    if len(sys.argv) != 2:
        sys.exit("Usage: python verification/label_crops.py <group>")
    main(sys.argv[1])
    print("WHAT")
