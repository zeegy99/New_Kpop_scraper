import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv

PROJECT_ROOT = Path(__file__).resolve().parents[1]    # learning/ -> project root
sys.path.insert(0, str(PROJECT_ROOT / "pipeline"))
from utils.face_from_photo import load_models

CROPS = PROJECT_ROOT / "verification" / "crops"
REJECTED = PROJECT_ROOT / "verification" / "rejected"
QUALITY_CSV = PROJECT_ROOT / "verification" / "quality.csv"

MIN_SHARPNESS = 25
MAX_ANGLE = 0.35
MIN_CONFIDENCE = 0.88
REASONS = ["no_face", "blurry", "profile", "low_confidence"]

det, _ = load_models()

def get_face(img):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None:
        return None
    return max(faces, key=lambda f: f[2] * f[3])    # biggest face in the crop


def sharpness(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = gray[h//4:3*h//4, w//4:3*w//4]
    gray = cv.resize(gray, (112, 112), interpolation=cv.INTER_AREA)
    return cv.Laplacian(gray, cv.CV_64F).var()

def nose_eye(img):
    face = get_face(img)
    if face is not None:
        eye1 = face[4:6]
        eye2 = face[6:8]
        nose = face[8:10]

        nose_x = nose[0]
        confidence = face[-1]
        eye_center_x = (eye1[0] + eye2[0]) / 2
        L2_eye_distance = ((eye2[1] - eye1[1]) ** 2 + (eye2[0] - eye1[0]) ** 2) ** .5
        return abs(nose_x - eye_center_x) / max(L2_eye_distance, 1), confidence
    return 0, 0

def quality_check(img):
    '''
    Return (passed, reason, sharp, angled, confidence).
    reason is "ok", or the first check the photo failed.
    '''
    angled, confidence = nose_eye(img)
    sharp = sharpness(img)

    if confidence == 0:              # nose_eye returns 0, 0 when there is no face
        reason = "no_face"
    elif sharp < MIN_SHARPNESS:
        reason = "blurry"
    elif angled > MAX_ANGLE:
        reason = "profile"
    elif confidence < MIN_CONFIDENCE:
        reason = "low_confidence"    # maybe blocked, worth checking by eye
    else:
        reason = "ok"
    return reason == "ok", reason, sharp, angled, confidence


def save_reject(path, reason):
    '''
    Copy a rejected crop into verification/rejected/<reason>/. The original stays in crops/.
    '''
    folder = REJECTED / reason
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, folder / path.name)


def remove_old_copies(path):
    '''
    Remove this crop's copies from an earlier run, in case a threshold changed.
    '''
    for reason in REASONS:
        (REJECTED / reason / path.name).unlink(missing_ok=True)


def check_all():
    '''
    Check every crop, copy the rejects, and write all the scores to verification/quality.csv
    '''
    results = []
    for path in sorted(CROPS.glob("*.png")):
        img = cv.imread(str(path))
        if img is None:
            continue
        passed, reason, sharp, angled, confidence = quality_check(img)
        remove_old_copies(path)
        if not passed:
            save_reject(path, reason)
        results.append((path, reason, sharp, angled, confidence))

    with open(QUALITY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["crop", "reason", "sharpness", "angle", "confidence"])
        for path, reason, sharp, angled, confidence in results:
            writer.writerow([path.name, reason, round(sharp, 1), round(float(angled), 3), round(float(confidence), 3)])
    return results


def show_rejects(results):
    '''
    Look through the rejects, grouped by reason. Any key = next, q = quit.
    '''
    rejects = [r for r in results if r[1] != "ok"]
    rejects.sort(key=lambda r: (REASONS.index(r[1]), r[2]))
    for path, reason, sharp, angled, confidence in rejects:
        print(f"{reason:15} sharp {sharp:5.0f}  angle {angled:.2f}  conf {confidence:.2f}  {path.name}")
        img = cv.resize(cv.imread(str(path)), (400, 400))
        cv.putText(img, reason, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv.imshow("reject", img)
        if cv.waitKey(0) == ord("q"):
            break
    cv.destroyAllWindows()


def main():
    results = check_all()
    counts = Counter(reason for _, reason, *_ in results)
    for reason in ["ok"] + REASONS:
        print(f"{reason:15} {counts[reason]}")
    print(f"{'total':15} {len(results)}")
    show_rejects(results)


if __name__ == "__main__":
    main()
#Surprising Finds (bad):
'''
395 ian_hearts2hearts_6_25_1.png
416 stella_hearts2hearts_7_15_0.png
506 ian_hearts2hearts_7_135_0.png
580 ian_hearts2hearts_2_15_1.png

'''

#Surprising Finds (good):
'''
627 ian_hearts2hearts_5_100_0.png
1188 ian_hearts2hearts_0_65_2.png
'''

#Q4:

