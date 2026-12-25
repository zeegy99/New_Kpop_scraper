# K-pop face scraper

Scrapes fancam videos, finds the faces, and sorts them into a folder per member.

## Pipeline
1. **Scrape links:** `pipeline/scraping_youtube_fancam_links.py`
2. **Get photos from the links:** `capture_youtube_frames` in `pipeline/utils/photos_from_video.py`
3. **Find faces and filter out bad ones:** YuNet, then `check_photo_quality` in `pipeline/utils/remove_blur.py`
4. **Match with SFace and save** to `sorted_by_algorithm/<group>/<member>/`

Run steps 2-4 with `pipeline/process_and_store_images_from_links.py`. Steps 3 and 4 happen per face inside `photo_to_idol` (`pipeline/utils/face_from_photo.py`).

## Todo
- [x] Add the quality filter to the pipeline (tested on 150 frames)
- [ ] **Label the 297 test crops** in `verification/crops/` by member, plus `unknown`. Planned script: `verification/label_crops.py`, saving to `verification/labels.csv`
- [ ] **Measure SFace as it is now**, with one reference per member: precision and recall for each member
- [ ] **Add 3-5 references per member** with a picker script
- [ ] **Measure again** on the same test crops. Compare average and best reference score, and tune the 0.363 cutoff
- [ ] **Run the full pipeline** with the best settings. Remove the two `break`s in `run_main()` first, or it stops after the first idol
- [ ] **Avoid duplicate events**, so the same performance from different channels isn't scraped twice

## Things to know
- Crop filenames are not labels. `ian_hearts2hearts_0_10_2.png` came from an Ian fancam, but the face may be another member.
- Keep references and test crops from different videos. Frames from one performance look almost identical and would inflate the score.
- A person approves every new reference photo. Never add SFace's own picks automatically.
- Don't reject faces for low YuNet confidence. About 7 of the 18 flagged that way were good, clear faces.
- Reuse the face row detected in the full frame. Detecting again on the crop loses some good faces.
- `next_face_path` always picks a new number, so rerunning adds to the existing photos. Rename the old output folder first.
- `sorted_by_algorithm/hearts2hearts_unfiltered_quality/` holds the results from before the quality filter, kept for comparison.
