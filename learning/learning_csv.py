import csv
from pathlib import Path
import cv2 as cv 

PROJECT_ROOT = Path(__file__).resolve().parents[1]    # learning/ -> project root
QUALITY_CSV = PROJECT_ROOT / "verification" / "quality.csv"
PRACTICE_CSV = PROJECT_ROOT / "learning" / "practice.csv"

cv.namedWindow("face", cv.WINDOW_NORMAL)
#Q1:

def open_without_csv():
    with open(QUALITY_CSV, mode='r', newline='', encoding="utf-8") as file:
        for _ in range(3):
            print("?", file.readline())

        for _ in range(3):
            print(repr(file.readline()))
    # print(type(file))

#CSV is just text,
#repr prints out the hidden chars
#with open automatically closes the csv file for you after.

#Q2
import csv
def open_with_csv():
    ok_count = 0
    with open(QUALITY_CSV, mode='r', newline="", encoding="utf-8") as file:
        # print(csv.DictReader(file))
        for row in csv.DictReader(file):
            if row['reason'] == 'ok':
                ok_count += 1

            if ok_count % 100 == 0:
                print(row)

        for row2 in csv.DictReader(file):
            print(row2)

    return ok_count
            

#Q2a: 297 rows b/c the first row has the header information
#Q2b: csv.DictReader keeps track like a bookmark 

#Q3

def q3():
    highest_sharp = 0
    crop_name = ''
    with open(QUALITY_CSV, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row['reason'] == 'ok':
                # print("is ok")
                if float(row['sharpness']) > highest_sharp:
                    # print("higher sharp")
                    highest_sharp = float(row['sharpness'])
                    crop_name = row['crop']
    # print("crop name", crop_name, "highest_sharp", highest_sharp)
    return (crop_name, highest_sharp)

# crop_name, highest_sharp = q3()
# location = PROJECT_ROOT / "verification"/ "crops" / crop_name
# print(location)
# img = cv.imread(location)

#Q4
def q4():
    FIELDS = ["crop", "label"]

    with open(PRACTICE_CSV, "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([{"crop": "a.png", "label": "ian"}, 
                         {"crop": "b.png", "label": "ian"},
                         {"crop": "d.png", "label": "ian"}
                         ])

    return 1
#Q4a: Newline='' makes it so that each newline is only one row, without it it adds an extra space
#Q4b: If you mislabel it it has dict contains field not in fieldnames, but it adds everything else before the error to the csv

#Q5
def misc():
    with open(PRACTICE_CSV, mode='w', newline='', encoding="utf-8") as file:
        pass
def save_label(crop, label):
    FIELDS = ["crop", "label"]
    with open(PRACTICE_CSV, encoding="utf-8", mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        for idx in range(3):
            writer.writerow({"crop": crop, "label": label + str(idx)})




# cv.imshow("face", img)
# cv.waitKey(0)
# cv.destroyAllWindows()