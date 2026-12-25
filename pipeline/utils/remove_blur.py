import cv2 as cv
import numpy as np

MIN_SHARPNESS = 25
MAX_ANGLE = 0.35


def sharpness(img):
    '''
    Edge strength in the middle of the crop. Blurry faces score low.
    '''
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = gray[h//4:3*h//4, w//4:3*w//4]
    gray = cv.resize(gray, (112, 112), interpolation=cv.INTER_AREA)
    return cv.Laplacian(gray, cv.CV_64F).var()


def face_angle(face):
    '''
    How far the nose is from the middle of the eyes. Near 0 = frontal, 1 = full profile.
    '''
    eye1, eye2, nose = face[4:6], face[6:8], face[8:10]
    eye_distance = max(np.linalg.norm(eye2 - eye1), 1)
    return abs(nose[0] - (eye1[0] + eye2[0]) / 2) / eye_distance


def check_photo_quality(crop, face):
    '''
    Return (passed, reason). face is the YuNet row from the full frame.
    '''
    if sharpness(crop) < MIN_SHARPNESS:
        return False, "blurry"
    if face_angle(face) > MAX_ANGLE:
        return False, "profile"
    return True, "ok"
