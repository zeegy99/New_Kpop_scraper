
import sys
from pathlib import Path
import cv2 as cv
PROJECT_ROOT = Path(__file__).resolve().parents[1]

print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "pipeline"))

from utils.face_from_photo import photo_to_idol_set_threshold


img = cv.imread("frontend/zeg_photo/az_0.jpg")
scale = 640 / img.shape[0]
img = cv.resize(img, None, fx = scale, fy = scale, interpolation=cv.INTER_AREA)
bool, _, member, score = photo_to_idol_set_threshold(img, "meovv", 0)

print(member, score)
