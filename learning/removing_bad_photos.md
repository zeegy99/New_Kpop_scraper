# Removing bad photos (blur, side profiles, blocked faces)

Work through these in `pipeline/utils/remove_blur.py`.
Each step has a **task**, **questions** to answer in comments, and a **done when**.
Try it yourself first and only read the hints at the bottom if you get stuck.

Order: blur first, then side profiles, then blocked faces (the hardest).

- Practice on the crops in `verification/crops/`.
- Run scripts from the project root so `models/...` paths resolve.
- **Never delete anything.** Only print scores or copy files.

The numbers below come from a random sample of 200 images in `sorted_by_algorithm/`.
They are starting points, not final answers.

---

## Part 1: Blur

### Step 1: Score sharpness
Laplacian is a filter like the Sobel one in Step 7 of the face detection guide.
It responds to edges, and blurry photos have weak edges.

```python
def sharpness(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = cv.resize(gray, (112, 112), interpolation=cv.INTER_AREA)
    return cv.Laplacian(gray, cv.CV_64F).var()
```

**Task:** print the score for 10 crops, then open them.

**Questions:**
- Q1a: Why use the *variance* of the edges, not the mean?
- Q1b: Remove the resize. Why do big and small faces stop being comparable?

**Done when:** blurry crops mostly score lower than sharp ones.

### Step 2: Pick a threshold by looking
**Task:** score every crop, sort by score, and view about 25 spread from lowest to highest.

| Score (whole crop) | What the sample looked like |
|---|---|
| under ~200 | mostly visibly blurry |
| 200-300 | mixed |
| 432 | the median |

Start at **200**.

**Question:** Q2: What do you lose if you set it to 400?

**Done when:** you can point to crops just above and just below your cutoff and defend the choice.

### Step 3: Ignore the background
One soft-looking face scored 4654, the highest in the sample, because the LED mesh behind it is full of edges.

**Task:** score only the middle of the crop, *before* resizing:

```python
h, w = gray.shape
gray = gray[h//4:3*h//4, w//4:3*w//4]
```

Then redo Step 2. The table above is for whole crops, so your threshold will change.

**Question:** Q3: Why crop before resizing instead of after?

**Done when:** soft faces on a busy background no longer score at the top.

---

## Part 2: Pose and blocked faces

These need the YuNet row for the face, not just the image:

| Index | Meaning |
|---|---|
| `face[0:4]` | box: x, y, w, h |
| `face[4:6]`, `face[6:8]` | the two eyes |
| `face[8:10]` | nose tip |
| `face[10:12]`, `face[12:14]` | mouth corners |
| `face[14]` | confidence |

### Step 4: Catch side profiles
On a frontal face the nose sits midway between the eyes. As the head turns, it shifts to one side.

**Task:** compute `abs(nose_x - eye_center_x) / eye_distance`.

| Value | Looks like |
|---|---|
| near 0 | frontal |
| 0.38 | clearly turned |
| 1.01 | full profile |

Start at **0.35**.

**Questions:**
- Q4a: Why divide by the eye distance?
- Q4b: Do you want to remove profiles, or are they useful variety?

**Done when:** sorting by this value goes from frontal to profile.

### Step 5: Blocked faces
YuNet's confidence only partly helps:

| Confidence | Example |
|---|---|
| 0.80 | logo over the face |
| 0.87-0.89 | two faces overlapping |
| 0.93 | something across the eye (**missed**) |

**Task:** flag anything under **0.88** for manual review. Don't reject it automatically, because some good faces score that low too.

**Question:** Q5: Why can a detector be confident about a face that is partly covered?

**Done when:** you've looked through the flagged crops and know roughly how many are really blocked.

---

## Part 3: Put it together

### Step 6: Combine the checks
```python
def check_quality(img, face):
    # return (True, "ok") or (False, "blurry" / "profile" / "low confidence")
```

**Task:** copy rejects into `verification/rejected/<reason>/` and look through them for good photos.

**Question:** Q6: Why return the reason and not just `False`?

**Done when:** you've checked each reject folder and few good faces are in there.

### Step 7: Add it to the pipeline
**Task:** call it in `photo_to_idol` (`pipeline/utils/face_from_photo.py`), after the 60px check and before `embed(crop)`, so bad faces are never embedded.

Measure your baseline accuracy **without** the filter first, then with it.

**Question:** Q7: The filter may raise precision but lower recall. Why?

**Done when:** you have before and after numbers on the same labeled test set.

---

## Gotchas
- Sharpness scores only compare if every image gets the same crop and resize.
- Changing the crop or resize means picking a new threshold.
- Landmarks are in the coordinates of the image you ran `det.detect` on. If you detected on the full frame, don't use them on the crop.
- Call `det.setInputSize((w, h))` before each detect. It takes width first.
- `faces` is `None`, not an empty list, when nothing is found.

## Hints
- **Q1a:** Edges are positive on one side and negative on the other, so the mean cancels out to about 0.
- **Q1b:** The same edge is spread over more pixels in a big image, so it changes more slowly and looks softer to a 3x3 filter.
- **Q2:** The sample's median was 432, so you'd throw away almost half the photos, many of them fine.
- **Q3:** Both orders cover the same part of the face and both give a consistent size, so either works. Cropping first shrinks the face less (to 112x112 instead of 56x56), and shrinking hides blur, so mild blur is easier to detect.
- **Q4a:** So the value doesn't depend on how large the face is in the photo.
- **Q5:** It was trained to find faces, including partly covered ones. Confidence means "this is a face", not "this face is fully visible".
- **Q6:** You can see which rule rejects the most, and tune that one.
- **Q7:** Bad photos are easier to mismatch, so removing them cuts wrong picks. But some would have matched correctly, and those now count as missed.
