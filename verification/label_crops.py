import csv
from pathlib import Path
import cv2 as cv

cv.namedWindow("face", cv.WINDOW_NORMAL)
dir = Path(__file__).resolve().parents[0]/'crops'
cv.namedWindow("face", cv.WINDOW_NORMAL)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

idx = 0
font = cv.FONT_HERSHEY_SIMPLEX   # Font style

color = (0, 255, 0)               # BGR color (Green)


font_scale = 0.7
thickness = 2

def add_legend(img):
    # add 170 px of black on the left
    img = cv.copyMakeBorder(img, 0, 0, 170, 0, cv.BORDER_CONSTANT, value=(0, 0, 0))
    for i, (key, name) in enumerate(KEYS.items()):
        cv.putText(img, f"{chr(key)}: {name}", (10, 30 + i * 30), font, font_scale, color, thickness)
    return img

text = "1: A-na, 2: Carmen, 3: Ian, 4: Jiwoo, 5: Juun, 6: Stella, 7: Ye-on, 8: Yuha"

def write_to_csv(crop, label):
    fieldnames = ["crop", "human_label"]
    with open(PROJECT_ROOT/"verification"/"labels.csv", mode='a', newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames)

        writer.writerow({"crop": crop, "human_label": label})

    return 

for file in dir.iterdir():
    print(file)
    img = cv.imread(file)

    cv.imshow("face", add_legend(img))
    key = cv.waitKey(0)

    while key not in KEYS and key != ord("q"):
        key = cv.waitKey(0)      # wrong key, wait for another

    if key == ord("q"):
        break

    write_to_csv(file.name, KEYS[key])
    # print(file.name, KEYS[key])
    
  
cv.destroyAllWindows()
    

# cv.imshow("face", img)
# print(HERE)
'''

fieldnames = ['crop', 'human_label']
with open("verification/verification/labels.csv", mode="a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    
    writer.writerows([img_name, human_input])
    '''