import numpy as np
import cv2 as cv
import os

img = cv.imread('photos/stella_hearts2hearts/stella_hearts2hearts_0_50.jpg')
os.makedirs("face_detection", exist_ok=True)
cv.namedWindow("face", cv.WINDOW_NORMAL)
det = cv.FaceDetectorYN.create("models/face_detection_yunet_2026may.onnx", "", (320, 320), score_threshold=0.8)
rec = cv.FaceRecognizerSF.create("models/face_recognition_sface_2021dec.onnx", "")
def embed(img, face_row):
    aligned = rec.alignCrop(img, face_row)   # 112x112 straightened face
    return rec.feature(aligned).copy()       # shape (1, 128)
def get_face(path):
    img = cv.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None:
        raise ValueError(f"no face found in {path}")
    return img, max(faces, key=lambda f: f[2] * f[3])


img1, face1 = get_face("training_photos/stella/stella_45_2_face.png")
img2, face2 = get_face("training_photos/ian/stella_50_2_face.png")

f1 = embed(img1, face1)
f2 = embed(img2, face2)
score = rec.match(f1, f2, cv.FaceRecognizerSF_FR_COSINE)
print(score)

#Threshold at .36 seems very fucking good, Stella and stella are .65