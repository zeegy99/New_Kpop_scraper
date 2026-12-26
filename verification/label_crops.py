"""Label each face crop by member, saving to verification/labels.csv.

Run:  python verification/label_crops.py
Number keys pick a member, u undoes the last label and goes back to it, q quits.
Crops that already have a label are skipped, so you can quit and carry on later.
"""
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
CROPS_DIR = HERE / "crops"
LABELS_PATH = HERE / "labels.csv"

KEYS = {
    ord("1"): "a-na",
    ord("2"): "carmen",
    ord("3"): "ian",
    ord("4"): "jiwoo",
    ord("5"): "juun",
    ord("6"): "stella",
    ord("7"): "ye-on",
    ord("8"): "yuha",
    ord("0"): "unknown",
}
UNDO = ord("u")
QUIT = ord("q")

FONT = cv.FONT_HERSHEY_SIMPLEX
COLOR = (0, 255, 0)  # BGR green
FONT_SCALE = 0.7
THICKNESS = 2


def add_legend(img):
    # add 170 px of black on the left
    img = cv.copyMakeBorder(img, 0, 0, 170, 0, cv.BORDER_CONSTANT, value=(0, 0, 0))
    for i, (key, name) in enumerate(KEYS.items()):
        cv.putText(img, f"{chr(key)}: {name}", (10, 30 + i * 30), FONT, FONT_SCALE, COLOR, THICKNESS)
    return img


def done_screen():
    img = np.zeros((120, 480, 3), dtype=np.uint8)
    cv.putText(img, "All crops labeled", (10, 45), FONT, FONT_SCALE, COLOR, THICKNESS)
    cv.putText(img, "u: undo last, q: quit", (10, 85), FONT, FONT_SCALE, COLOR, THICKNESS)
    return img


def read_rows():
    """All rows of labels.csv, header first."""
    if not LABELS_PATH.exists():
        return [["crop", "human_label"]]
    with open(LABELS_PATH, newline="", encoding="utf-8") as file:
        return list(csv.reader(file)) or [["crop", "human_label"]]


def write_rows(rows):
    with open(LABELS_PATH, mode="w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)


def wait_for_key(allowed):
    while True:
        key = cv.waitKey(0)
        if key in allowed:
            return key


def main():
    crops = sorted(CROPS_DIR.glob("*.png"))
    names = [crop.name for crop in crops]
    rows = read_rows()
    labeled = {row[0] for row in rows[1:]}

    cv.namedWindow("face", cv.WINDOW_NORMAL)
    idx = 0
    while True:
        # move forward to the next crop without a label
        while idx < len(crops) and names[idx] in labeled:
            idx += 1

        if idx < len(crops):
            print(f"{idx + 1}/{len(crops)} {names[idx]}")
            cv.imshow("face", add_legend(cv.imread(str(crops[idx]))))
            key = wait_for_key({*KEYS, UNDO, QUIT})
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
            name, label = rows.pop()[:2]
            labeled.discard(name)
            write_rows(rows)
            print(f"Undid {name} ({label})")
            idx = names.index(name)  # go back to that crop
            continue

        rows.append([names[idx], KEYS[key]])
        labeled.add(names[idx])
        write_rows(rows)

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
