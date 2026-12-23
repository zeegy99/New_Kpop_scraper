import numpy as np
import cv2 as cv 

img = cv.imread('photos/stella_hearts2hearts/stella_hearts2hearts_0_50.jpg')

cv.namedWindow("new_img", cv.WINDOW_NORMAL)
cv.namedWindow("original img", cv.WINDOW_NORMAL)
cv.namedWindow("face", cv.WINDOW_NORMAL)
cv.namedWindow("piss", cv.WINDOW_NORMAL)

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# x, y, w, h = cv.selectROI("piss", gray)   # drag a box, press Enter
# print(x, y, w, h)   # write these down so you don't have to pick again
# face = gray[y:y+h, x:x+w]
# cv.imshow("face", face)
# cv.waitKey(0)

#25-40% is the eyes
#40-55% is the cheeks


#1800, 424, 354, 97

#1572 191 716 599

#1572 to 2288 col
#191 to 790 row

cropped_face = gray[191:790,1572:2288]

print(cropped_face.shape)
rows = (cropped_face.shape[0])
cols = (cropped_face.shape[1])

# print(rows, cols)
def haar(image, first_crop: np.array, second_crop: np.array):
    haar_eyes = image[int(first_crop[0]*rows):int(first_crop[1]*rows),:]
    haar_cheeks = image[int(second_crop[0] * rows):int(second_crop[1]*rows), :]

    
    eyes_sum   = int(haar_eyes.sum())
    cheeks_sum = int(haar_cheeks.sum())
    feature = cheeks_sum - eyes_sum
    return (eyes_sum, cheeks_sum, feature)



'''
cv.imshow("face", haar_eyes)
cv.imshow("piss", haar_cheeks)
cv.imshow("new_img", cropped_face)
cv.waitKey(0)
cv.destroyAllWindows()
'''

#Integral Image, to calculate a box it is only 4 lookups, which is constant time
print(img.shape)

def manual_integral_image(img): #Requires a gray image to be passed in, could
    #write something to check but is okay.
    rows, cols = img.shape[:2]
    gray = img
    integral_image = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if r > 0 and c > 0:
                integral_image[r][c] = gray[r][c].astype(int) + integral_image[r-1][c].astype(int) + integral_image[r][c-1].astype(int) - integral_image[r-1][c-1].astype(int)

            elif r > 0 and c == 0:
                integral_image[r][c] = gray[r][c].astype(int) + integral_image[r-1][c]

            elif c > 0 and r == 0:
                integral_image[r][c] = gray[r][c].astype(int) + integral_image[r][c-1].astype(int)

            else:
                integral_image[r][c] = gray[r][c].astype(int)
    return integral_image

# t = np.arange(6).reshape(2, 3)
# print(np.array(manual_integral_image(t)))

#Q9: This is so that on a larger image you aren't doing
#M*N operations and instead O(1) operations

#Q10
def counting(slider = 24, img_dimension = [28, 32], stride = 4):
    rows, cols = img_dimension
    if rows >= slider and cols >= slider:
        return ((rows - slider) // stride + 1) * ((cols - slider) // stride + 1) 

# print(counting())

# new_img = img.copy()
# total = 0
# print(rows, cols)
# while cols > 24 and rows > 24:
#     # print(f"This is rows: {rows}, This is cols: {cols}")
#     total += counting(slider = 24, img_dimension=[rows, cols])
#     new_img = cv.resize(new_img, None, fx = 0.8, fy = 0.8)
#     rows, cols = new_img.shape[:2]

#     # print("new img shape", new_img.shape)

# print(total)

#Q11

def haarcascades(gray_image):
    path = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv.CascadeClassifier(path)
    assert not face_cascade.empty()
    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return faces


#scaleFactor changes how quickly we make the pyramid:
#has to be > 1, but 1.5 means divde by 1.5 (33% lost) causes no face detected
#1.3 is 23%, detects 3 faces (overshot by 1)
#1.1 gives 2 faces that are correct
#1.03 gives 5 faces, 2 correct, one is part of a face (intersecting with a correct one)
#and another is just a shirt, another is part of the youtube video

#minNeighbors requires how many overlap before confirming a match, a larger amount might let some
#smaller faces or weirdly angled faces pass, you will be more accurate but also miss more.
#With minNeighbors at 1, we had 8 'hits'
#At 10, it finds the 2 correct faces,
#At 30 it detects only 1 face, kewl beans

#minSize defines maximum possible object size that detector will recognize
#changing it from (40, 40) to (10, 10) didn't matter huh
def draw_rectangles(faces, image):
    rect = image
    for detection in faces:
        x, y, w, h = detection 
        rect = cv.rectangle(rect, (x, y), (x+w, y+h), (0, 255, 0), 10)
    return rect
def show_image(images):
    for image in images:
        cv.imshow("face", image)
        cv.waitKey(0)
    cv.waitKey(0)
    cv.destroyAllWindows()


def q11(end_range):
    images = []
    for num in range(5, end_range, 5):
        img = cv.imread(f'photos/stella_hearts2hearts/stella_hearts2hearts_0_{num}.jpg')
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        faces = haarcascades(gray)
        rect = draw_rectangles(faces, gray)
        images.append(rect)

    show_image(images)
# q11(100)

#Q11a: It seems to struggle on (20? idk wasn't counting too closely)
#where some idols are have a side photo,
#struggles when faces are hidden (I can see the hair and know someone is behind but model can't)
#side profile again
#frontal clear shot but maybe lighting, shot 40, very bright light behind her
#not sure why 45 isn't detecting, maybe the hand on her forehead casting a shadow?
#55 doesn't detect different person b/c hand somewhat blocking
#hand over forehead causes no detection 
#Q11experiments:
'''
Scale Factor: As the scale factor goes higher (1.3), it is quicker because
there are less pyramids to go through, at the cost of accuracy.

At a small scaleFactor, it should be more accurate but longer. 

minNeighbors: at 10 there are almost no false positives, at 1 there are lots
'''

#Q11a: 
#Q11b: faces is a nparray, len is the number of
#faces detected, and each idx is [x, y, w, h] 
#which contains the face. 


#Q12:

def nms(boxes, confidence_threshold, IOU_threshold = 0.3):
    #boxes: [x1, y1, dx, dy, class, confidence]
    sorted_boxes = sorted(boxes, key=lambda x: x[-1])
    sorted_boxes = sorted_boxes[::-1]
    non_dropped_boxes = []
    for box in sorted_boxes:
        if box[-1] >= confidence_threshold:
            non_dropped_boxes.append(box)
    dropped_idx = set()
    for idx, box in enumerate(non_dropped_boxes):
        if idx in dropped_idx:
            continue
        for j in range(idx+1, len(non_dropped_boxes)):
            iou_value = IOU(box, non_dropped_boxes[j])
            if iou_value >= IOU_threshold:
                dropped_idx.add(j)

    final = []
    for idx in range(len(non_dropped_boxes)):
        if idx not in dropped_idx:
            final.append(non_dropped_boxes[idx])

    return final
def IOU(boxA, boxB):
    
    #returns intersection over union of two boxes
    boxA_x = [boxA[0], boxA[0] + boxA[2]]
    boxA_y = [boxA[1], boxA[1] + boxA[3]]

    boxB_x = [boxB[0], boxB[0] + boxB[2]]
    boxB_y = [boxB[1], boxB[1] + boxB[3]]
    
    x_intersection_start = max(boxA_x[0], boxB_x[0])
    x_intersection_end = min(boxA_x[1], boxB_x[1])

    y_intersection_start = max(boxA_y[0], boxB_y[0])
    y_intersection_end = min(boxA_y[1], boxB_y[1])

    intersect = max(0, (x_intersection_end - x_intersection_start)) * max(0, (y_intersection_end - y_intersection_start))

    area_A = (boxA_x[1] - boxA_x[0]) * (boxA_y[1] - boxA_y[0])
    area_B = (boxB_x[1] - boxB_x[0]) * (boxB_y[1] - boxB_y[0])

    denom = area_A + area_B - intersect
    num = intersect
    return num / denom

    

# boxes = [[100, 100, 50, 50, 0, 0.90],
#          [105, 102, 50, 50, 0, 0.80],   # duplicate of the first
#          [300, 100, 50, 50, 0, 0.85],
#          [302, 105, 50, 50, 0, 0.95]]   # duplicate of the third

# just_xywh = [b[:4] for b in boxes]
# just_scores = [b[-1] for b in boxes]

# keep = cv.dnn.NMSBoxes(just_xywh, just_scores, 0.5, 0.3)
# print("opencv:", [boxes[i] for i in keep])
# print("mine:  ", nms(boxes, 0.5, 0.3))


#Q13

#A CNN detector doesn't have pre-trained Haar features that are detected
#So it can create new features to learn from features that are not hard-encoded

#Q14