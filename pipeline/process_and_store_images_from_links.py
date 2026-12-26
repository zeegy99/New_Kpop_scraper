import json

import cv2 as cv

from utils.photos_from_video import PHOTOS_DIR, PROJECT_ROOT, capture_youtube_frames
from utils.face_from_photo import photo_to_idol

KPOP_INFO = PROJECT_ROOT / "kpop_info"

with open(KPOP_INFO / "kpop_groups.json", 'r', encoding="utf-8") as f:
    data = json.load(f)
with open(KPOP_INFO / "kpop_fancam.json", 'r', encoding="utf-8") as f:
    box = json.load(f)

def run_main():
    for group in data['kpop_groups']:
        for idol in data[group]:
            abbreviation = f"{idol}_{group}"
            print(abbreviation)

            fancam_links = box[abbreviation]
            for idx, link in enumerate(fancam_links):
                print(f"This is the link: {link}")

                try:
                # every 5 seconds, saved as photos/<idol>_<group>/<idol>_<group>_<idx>_<time>.jpg
                    frames = capture_youtube_frames(
                        link,
                        range(5, 200, 5),
                        name=f"{abbreviation}_{idx}",
                        output_dir=PHOTOS_DIR / abbreviation,
                    )
                    # recognized faces go to sorted_by_algorithm/<group>/<member>_<idx>_face.png
                    for frame in frames:
                        
                        print(frame.name, photo_to_idol(cv.imread(str(frame)), group))
                except Exception as e:
                    print(f"SKIPPED {link}: {e}")
            break
        break

def run_group(group_name):
    if not data[group_name]:
        return "Error"
    group = group_name
    for idol in data[group_name]:
        abbreviation = f"{idol}_{group}"
        print(abbreviation)

        fancam_links = box[abbreviation]
        for idx, link in enumerate(fancam_links):
            print(f"This is the link: {link}")

            try:
            # every 5 seconds, saved as photos/<idol>_<group>/<idol>_<group>_<idx>_<time>.jpg
                frames = capture_youtube_frames(
                    link,
                    range(5, 200, 5),
                    name=f"{abbreviation}_{idx}",
                    output_dir=PHOTOS_DIR / abbreviation,
                )
                # recognized faces go to sorted_by_algorithm/<group>/<member>_<idx>_face.png
                for frame in frames:
                    
                    print(frame.name, photo_to_idol(cv.imread(str(frame)), group))
            except Exception as e:
                print(f"SKIPPED {link}: {e}")
      
if __name__ == "__main__":
    run_group("meovv")