import numpy as np
import cv2 as cv
import os
import json
from glob import glob
from functools import lru_cache
from pathlib import Path

from utils.remove_blur import check_photo_quality

PROJECT_ROOT = Path(__file__).resolve().parents[2]    # utils/ -> pipeline/ -> project root


def face_pad(img, boxes, pad=0.2):
    row, col = img.shape[:2]
    x, y, w, h = boxes
    total_x = x + w
    total_y = y + h
    padding_x = int(pad * w)
    padding_y = int(pad * h)

    new_x_l = max(0, x - padding_x)
    new_x_r = min(col, total_x + padding_x)

    new_y_top = max(0, y - padding_y)
    new_y_bottom = min(row, total_y + padding_y)
    # cv.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 10)
    # expanded_crop = cv.rectangle(img, (new_x_l, new_y_top), (new_x_r, new_y_bottom), (0, 255, 0), 10)
    return img[new_y_top:new_y_bottom, new_x_l:new_x_r]

def get_members(group_name) -> list:
    '''
    Return the group's member names from kpop_groups.json
    '''
    with open(PROJECT_ROOT / "kpop_info" / "kpop_groups.json", "r", encoding="utf-8") as f:
        return json.load(f)[group_name]
@lru_cache(maxsize=None)    # only runs once, then reuses the loaded models
def load_models():
    det = cv.FaceDetectorYN.create(str(PROJECT_ROOT / "models" / "face_detection_yunet_2026may.onnx"), "", (320, 320), score_threshold=0.8)
    rec = cv.FaceRecognizerSF.create(str(PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"), "")
    return det, rec
def embed(photo):
    '''
    Turn the biggest face in the photo into 128 numbers. None if there is no face.
    '''
    if photo is None:
        return None
    det, rec = load_models()
    h, w = photo.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(photo)
    if faces is None:
        return None
    biggest = max(faces, key=lambda f: f[2] * f[3])
    return rec.feature(rec.alignCrop(photo, biggest)).copy()
@lru_cache(maxsize=None)    # only runs once per member
def get_references(member):
    '''
    Embeddings of the member's reference photos
    '''
    embeddings = [embed(cv.imread(p)) for p in glob(f"{PROJECT_ROOT}/reference_photos/*/{member}/*.*")]
    return [e for e in embeddings if e is not None]
def compare_similarity(member, img, threshold = 0.363) -> float:
    '''
    Average similarity between the face in img and the member's reference photos.
    Returns 0.0 (counts as False) if it's below 0.363, i.e. not the same person.
    '''
    references = get_references(member)
    if not references:
        return 0.0
    face = img
    if face is None:
        return 0.0

    _, rec = load_models()
    score = sum(rec.match(face, r, cv.FaceRecognizerSF_FR_COSINE) for r in references) / len(references)
    return score if score >= threshold else 0.0
def next_face_path(group_name, member):
    folder = f"{PROJECT_ROOT}/sorted_by_algorithm/{group_name}/{member}"
    os.makedirs(folder, exist_ok=True)
    idx = 0
    while os.path.exists(f"{folder}/{member}_{idx}_face.png"):
        idx += 1
    return f"{folder}/{member}_{idx}_face.png"

def photo_to_idol(img, group_name):
    
    h, w = img.shape[:2]
    det, rec = load_models()
    det.setInputSize((w, h))
    output = img.copy()
    _, faces = det.detect(output)

    saved = False
    if faces is not None:
        for i, face in enumerate(faces):
            x, y, w, h = face[:4].astype(int)
            if w < 60 or h < 60:                        
                continue
            crop = face_pad(img, (x, y, w, h))
            passed, _ = check_photo_quality(crop, face)
            if not passed:
                continue
            # reuse the face found in the full frame, detecting again on the crop loses some good faces
            face_embedding = rec.feature(rec.alignCrop(img, face)).copy()
            members = get_members(group_name)
            best_member, best_score = None, 0.0
            for member in members:
                score = compare_similarity(member, face_embedding)
                if score > best_score:
                    best_member, best_score = member, score
            if best_member is not None:
                cv.imwrite(next_face_path(group_name, best_member), crop)
                saved = True
    if saved:
        return True, "success"
    return False, "no similarity"


def photo_to_idol_set_threshold(img, group_name, threshold):
    
    h, w = img.shape[:2]
    det, rec = load_models()
    det.setInputSize((w, h))
    output = img.copy()
    _, faces = det.detect(output)

    saved = False
    if faces is not None:
        for i, face in enumerate(faces):
            x, y, w, h = face[:4].astype(int)
            if w < 60 or h < 60:                        
                continue
            crop = face_pad(img, (x, y, w, h))
            passed, _ = check_photo_quality(crop, face)
            if not passed:
                continue
            # reuse the face found in the full frame, detecting again on the crop loses some good faces
            face_embedding = rec.feature(rec.alignCrop(img, face)).copy()
            members = get_members(group_name)
            best_member, best_score = None, 0.0
            for member in members:
                score = compare_similarity(member, face_embedding, threshold)
                if score >= best_score:
                    best_member, best_score = member, score
            if best_member is not None:
                # cv.imwrite(next_face_path(group_name, best_member), crop)
                saved = True
    if saved:
        return True, "success", best_member, best_score
    return False, "no similarity", "piss", "piss"

