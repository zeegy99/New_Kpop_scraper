import json

from utils.photos_from_video import PHOTOS_DIR, PROJECT_ROOT, capture_youtube_frames
from utils.face_from_photo import FACES_DIR, create_detector, save_all_faces

KPOP_INFO = PROJECT_ROOT / "kpop_info"

with open(KPOP_INFO / "kpop_groups.json", 'r', encoding="utf-8") as f:
    data = json.load(f)
with open(KPOP_INFO / "kpop_fancam.json", 'r', encoding="utf-8") as f:
    box = json.load(f)

detector = create_detector()  # load the model once and reuse it for every frame

for group in data['kpop_groups']:
    for idol in data[group]:
        abbreviation = f"{idol}_{group}"
        print(abbreviation)

        fancam_links = box[abbreviation]
        for idx, link in enumerate(fancam_links):
            print(f"This is the link: {link}")
            # every 5 seconds, saved as photos/<idol>_<group>/<idol>_<group>_<idx>_<time>.jpg
            frames = capture_youtube_frames(
                link,
                range(5, 200, 5),
                name=f"{abbreviation}_{idx}",
                output_dir=PHOTOS_DIR / abbreviation,
            )
            # every face goes to face_detection/<idol>_<group>/<frame name>_<i>_face.png
            for frame in frames:
                save_all_faces(frame, FACES_DIR / abbreviation, detector)
            
        break
    break
