import numpy as np
import cv2 as cv
import os

img = cv.imread('photos/stella_hearts2hearts/stella_hearts2hearts_0_50.jpg')
os.makedirs("face_detection", exist_ok=True)
cv.namedWindow("face", cv.WINDOW_NORMAL)

h, w = img.shape[:2]

det = cv.FaceDetectorYN.create("models/face_detection_yunet_2026may.onnx", "", (w, h), score_threshold=0.8)
# _, faces = det.detect(img)
# print(faces.shape)

# print(faces)

#Rows = number of faces detected
#Per Row, [x, y, w, h]
#[x, y pairs as landmarks]
#idx 14 is confidence score

def face_crop(img, boxes, pad=0.2):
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

def yunet():
    for img_idx in range(35, 65, 5):
        img = cv.imread(f'photos/stella_hearts2hearts/stella_hearts2hearts_0_{img_idx}.jpg')
        output = img.copy()
        _, faces = det.detect(output)

        if faces is not None:
            for i, face in enumerate(faces):
                x, y, w, h = face[:4].astype(int)
                if w < 60 or h < 60:                          # width or height under 60
                    continue
                crop = face_crop(img, (x, y, w, h))
                cv.imwrite(f"face_detection/stella_{img_idx}_{i}_face.png", crop)
            
                # photo = face_crop(output, face[:4].astype(int) )
                '''
                for idx in range(5):
                    x = 4 + idx * 2
                    y = 4 + idx * 2 + 1
                    print(x, y)
                    print(face[x])
                    cv.circle(photo, center=(int(face[x]), int(face[y])), radius=10, color=(0, 255, 0), thickness=3)
            cv.imshow("face", photo)
            cv.waitKey(0)
     '''
yunet()
#I odn' know what setInputSize is doing, 
#threshold higher means more accurate less false positives, might miss a face
#lower threshold means everything will be found, many false positives.




#Q15: Done
#Q16


#Recognition vs. Detection 
rec = cv.FaceRecognizerSF.create("models/face_recognition_sface_2021dec.onnx", "")

# def embed(img, face_row):
#     aligned = rec.alignCrop(img, face_row)   # 112x112 straightened face
#     return rec.feature(aligned).copy()       # shape (1, 128)
# score = rec.match(f1, f2, cv.FaceRecognizerSF_FR_COSINE)