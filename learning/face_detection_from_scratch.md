# Face detection from scratch (OpenCV)

Work through these in `pipeline/utils/learning_face_photo.py` (or one file per step).
Each step has a **task**, **questions** to answer in comments (like your Q1–Q3), and a **done when**.
Try it yourself first and only read the hints if you get stuck.

Run scripts from the project root so `photos/...` paths resolve.

---

## Part 1: Images are just arrays

### Step 1: Load and inspect ✅
`cv.imread`, then print `img.shape`, `img.dtype`, `img.min()`, `img.max()`.

> **Fix your note:** `img.shape` is **(height, width, channels)**, i.e. (rows, cols, channels), not width × height.
> And the channels are **B, G, R** in that order, not RGB. Check it: open a 1920×1080 frame and look at the shape.

### Step 2: Handle a failed load ✅
`imread` doesn't raise on a bad path. It returns `None`.
**Task:** add `if img is None: raise FileNotFoundError(...)`.

### Step 3: BGR vs RGB ← you are here
You did `temp = img[:, :, ::-1]` and showed it with `cv.imshow`.

**Questions:**
- Q3a: Why do the colors in the `imshow` window look wrong (blue skin, orange sky)?
- Q3b: `imshow` assumes the array is BGR. So when *is* RGB order needed? (Hint: matplotlib, PIL, and most deep learning models.)
- Q3c: `img[:, :, ::-1]` vs `cv.cvtColor(img, cv.COLOR_BGR2RGB)`: check `np.array_equal` on the two. Then check `.flags['C_CONTIGUOUS']` on each. Why can that difference matter?

**Task:** show the image correctly with `matplotlib.pyplot.imshow` (`pip install matplotlib`). Show it once with BGR and once with RGB, side by side using `plt.subplot`.

**Done when:** you can explain why the same array looks right in one viewer and wrong in another.

### Step 4: Pixels, slicing and drawing
- Read one pixel: `img[100, 200]`. Is that (x=100, y=200) or (row=100, col=200)?
- Crop the top-left quarter with slicing (no OpenCV function).
- Turn a 50×50 square pure red by assigning to a slice. Careful, it's BGR.
- Now use `cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)` and `cv.putText`.

**Questions:**
- Q4a: NumPy indexing is `[y, x]` but `cv.rectangle` takes `(x, y)`. Write down that rule somewhere. It's the #1 source of bugs in this area.
- Q4b: Does cropping with a slice copy the data? Modify the crop and see if the original changes. When do you need `.copy()`?

---

## Part 2: The building blocks detectors use

### Step 5: Grayscale
Classic detectors work on a single channel.
- `gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)`, then print its shape.
- **Implement it yourself:** `Y = 0.299 R + 0.587 G + 0.114 B`. Use float math, then convert back to `uint8`.
- Compare with OpenCV's result: `np.abs(mine.astype(int) - gray.astype(int)).max()`.

**Questions:**
- Q5a: Why is green weighted the most?
- Q5b: What goes wrong if you do the math in `uint8` without converting to float first? (Try `np.uint8(200) + np.uint8(100)`.)

### Step 6: Resizing and image pyramids
Faces show up at many sizes. Detectors handle that by scanning the image at several scales.
- `cv.resize(img, None, fx=0.5, fy=0.5)` vs `cv.resize(img, (w, h))`. Note the size is `(width, height)` here.
- Build a pyramid: keep shrinking by 1.25× until the image is smaller than 24×24, and print each size.

**Question:** Q6: If a detector only recognizes faces that are exactly 24×24, how does a pyramid let it find a 300×300 face?

### Step 7: Convolution (filters by hand)
- Write a 3×3 box blur yourself with two nested loops over a grayscale image. It will be slow, and that's fine.
- Compare with `cv.blur(gray, (3, 3))` and `cv.filter2D`.
- Apply the Sobel kernel `[[-1,0,1],[-2,0,2],[-1,0,1]]` with `filter2D` and look at the result. What does it highlight?

**Question:** Q7: Faces have strong patterns of light/dark regions (eyes darker than cheeks, the bridge of the nose lighter than the eyes). How could a filter detect "dark band above a light band"?

---

## Part 3: How the classic Viola–Jones (Haar cascade) detector works

This is what `cv.CascadeClassifier` does. You'll build the pieces, then use OpenCV's trained version.

### Step 8: Haar features
A Haar feature = (sum of pixels in the white rectangle) − (sum in the black rectangle).
- On a grayscale face crop, compute the "eyes vs cheeks" feature: sum of a horizontal strip over the eyes minus the strip right below it.
- Do the same on a crop of background. Compare the numbers.

### Step 9: Integral image (why Haar is fast)
- Compute it yourself: `ii = gray.astype(np.int64).cumsum(0).cumsum(1)`
- Write `rect_sum(ii, x, y, w, h)` that returns the sum of any rectangle using **only 4 lookups**. Watch the edges, then compare with OpenCV's `cv.integral`, which pads a row and column of zeros.
- Verify it against `gray[y:y+h, x:x+w].sum()`.

**Question:** Q9: Why does it matter that a rectangle sum costs 4 lookups no matter how big the rectangle is?

### Step 10: Sliding window and why a "cascade" is needed
- Slide a 24×24 window with stride 4 over every level of your pyramid. Count the windows.
- Viola–Jones checks ~6000 features per window. Multiply. That's too slow.
- Read about the **cascade**: cheap early stages reject most windows (e.g. "is there any eye-band contrast at all?"), and only survivors get checked further.

**Question:** Q10: In a fancam frame, what fraction of windows do you guess contain a face? Why does that make a cascade so effective?

### Step 11: Use OpenCV's trained Haar cascade
```python
path = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv.CascadeClassifier(path)
assert not face_cascade.empty()
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
```
- Draw every box. Run it on 10+ frames from `photos/`.
- Experiment by changing one parameter at a time and recording what happens:
  - `scaleFactor` 1.05 vs 1.3: how do speed and the number of misses change? (Connect it to Step 6.)
  - `minNeighbors` 1 vs 10: what happens to false positives?
  - `minSize`

**Questions:**
- Q11a: Find frames where it fails: a side profile, a tilted head, a hand over the face, stage lighting. Why does Haar struggle there?
- Q11b: What does `faces` contain? What format is each row in?

### Step 12: Non-maximum suppression (NMS)
Detectors often fire several overlapping boxes on one face.
- Write `iou(boxA, boxB)` (intersection over union) yourself.
- Write `nms(boxes, scores, iou_threshold=0.3)`: sort by score, keep the best box, drop any box overlapping it above the threshold, and repeat.
- Compare with `cv.dnn.NMSBoxes`.

(`minNeighbors` in Step 11 is a crude version of the same idea.)

---

## Part 4: Modern detection (neural nets)

### Step 13: Read the idea before the code
Skim how a CNN detector differs from Haar: it *learns* its filters, like your Sobel kernel in Step 7, instead of using hand-designed rectangles. It also predicts boxes plus **5 landmarks** (eyes, nose, mouth corners) in one pass.

### Step 14: YuNet with `cv.FaceDetectorYN`
- Download `face_detection_yunet_2023mar.onnx` from the `opencv/opencv_zoo` repo on GitHub (`models/face_detection_yunet/`). Put it in a `models/` folder and add that folder to `.gitignore`.
```python
det = cv.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (w, h), score_threshold=0.8)
det.setInputSize((w, h))          # must match the image you pass in
_, faces = det.detect(img)        # BGR is fine here, no conversion needed
```
- Each row: `x, y, w, h, 5 landmark (x, y) pairs, score`. Draw the boxes **and** the landmark dots.
- Run it on the same frames where Haar failed in Step 11. Make a small table: frame | Haar found? | YuNet found?

**Questions:**
- Q14a: What happens if you forget `setInputSize` when frame sizes change?
- Q14b: What does `score_threshold` trade off?

---

## Part 5: Tie it back into the scraper

### Step 15: Crop and save faces
Write `crop_faces(img, boxes, pad=0.2)`:
- Expand each box by 20% on every side (more context helps recognition later).
- **Clamp** to the image bounds. What happens with a negative slice index if you don't? Try it.
- Save the crops to `face_detection/<name>_<i>_face.png`.
- Skip faces smaller than ~60px. They're too blurry to be useful.

### Step 16 (stretch): Is this *her* face? (recognition, not detection)
Detection finds *a* face. Recognition tells *whose* face it is.
- Download `face_recognition_sface_2021dec.onnx` from opencv_zoo.
- `cv.FaceRecognizerSF.create(...)`, then `alignCrop(img, face_row)`, then `feature(...)`, then `match(f1, f2, cv.FaceRecognizerSF_FR_COSINE)`.
- Make a reference embedding from 3–5 clean photos of Stella, then filter fancam crops by similarity.

**Question:** Q16: Why does `alignCrop` use the landmarks from Step 14, and what would go wrong recognizing a tilted face without alignment?

---

## Cheat sheet of gotchas
| Gotcha | Rule |
|---|---|
| Channel order | OpenCV = BGR, almost everything else = RGB |
| Shape | `(h, w, c)` |
| Indexing | `img[y, x]` but OpenCV functions take `(x, y)` points and `(w, h)` sizes |
| Failed load | `imread` returns `None` and doesn't raise |
| dtype | `uint8` wraps around on overflow, so do math in float |
| Slices | are views, so `.copy()` before modifying if you need the original |
| `imshow` | does nothing visible without `cv.waitKey` |
