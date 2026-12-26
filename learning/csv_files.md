# Reading and writing CSV files

Work through these in a new file, `learning/csv_practice.py`.
Each step has a **task**, **questions** to answer in comments, and a **done when**.
Try it yourself first and only read the hints at the bottom if you get stuck.

By the end you'll have every CSV piece that `verification/label_crops.py` needs.

- Steps 1-3 read `verification/quality.csv`. **Only ever open it with `"r"`.**
- Steps 4-7 write to `learning/practice.csv`, a throwaway file you can delete at any time.

Start your file with this, so the paths work from any folder:

```python
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]    # learning/ -> project root
QUALITY_CSV = PROJECT_ROOT / "verification" / "quality.csv"
PRACTICE_CSV = PROJECT_ROOT / "learning" / "practice.csv"
```

---

## Part 1: Reading

### Step 1: A CSV is just text
**Task:** open `quality.csv` without the `csv` module and print the first 3 lines:

```python
with open(QUALITY_CSV, "r", newline="", encoding="utf-8") as f:
    for _ in range(3):
        print(repr(f.readline()))
```

**Questions:**
- Q1a: What does `repr` show at the end of each line that a normal `print` hides?
- Q1b: What does `with` do for you when the block ends?

**Done when:** you can point to the header, the commas and the line endings.

### Step 2: Read rows as dictionaries
`csv.DictReader` uses the header as the keys, so you write `row["reason"]` instead of `row[1]`.

```python
with open(QUALITY_CSV, "r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        print(row)
        break
```

**Task:** remove the `break` and count how many rows have the reason `ok`.

**Questions:**
- Q2a: The file has 298 lines. Why do you only get 297 rows?
- Q2b: Loop over the same reader a second time. Why do you get nothing?

**Done when:** you get 206 `ok` rows out of 297.

### Step 3: Everything is a string
**Task:** print `type(row["sharpness"])`. Then find the `ok` crop with the highest sharpness.

**Question:** Q3: What is `"100.0" > "25.0"`? Why would that break your answer?

**Done when:** you get the right crop, and you can say where you converted the value.

---

## Part 2: Writing

### Step 4: Write a file
`csv.DictWriter` is the reverse: you give it dictionaries. It needs the column names first.

```python
FIELDS = ["crop", "label"]

with open(PRACTICE_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerow({"crop": "a.png", "label": "ian"})
```

`writerow` takes one dictionary. `writerows` takes a list of them.

**Task:** write 3 rows with `writerow`, then do it again with one `writerows` call.

**Questions:**
- Q4a: Remove `newline=""`, run it, and open the file. What changed?
- Q4b: Misspell a key, like `"lable"`. What happens?

**Done when:** the file has 1 header and 3 rows, with no blank lines between them.

### Step 5: `"w"` erases, `"a"` adds

| Mode | File exists | File missing |
|---|---|---|
| `"r"` | reads it | error |
| `"w"` | **erases it**, then writes | creates it |
| `"a"` | adds to the end | creates it |

**Task:** open `practice.csv` with `"w"` and put only `pass` inside the `with`. Look at the file.
Then write a function `save_label(crop, label)` that adds one row with `"a"`, and call it 3 times.

**Questions:**
- Q5a: When does `"w"` erase the file: when you open it, or when you write the first row?
- Q5b: Your script opens `labels.csv` with `"w"` and crashes on the next line. What's left of your labels?

**Done when:** running the script twice gives you 6 rows, not 3.

### Step 6: Write the header only once
If `save_label` always writes the header, it repeats in the middle of your data. If it never does, `DictReader` uses your first label as the column names.

**Task:** make `save_label` write the header only when the file is new.

**Question:** Q6: Why must you check whether the file exists *before* opening it with `"a"`?

**Done when:** you delete `practice.csv`, run the script twice, and find exactly 1 header.

---

## Part 3: Put it together

### Step 7: Stop and resume
**Task:** write `load_done()`, which returns a `set` of the crop names already in `practice.csv`. It should return an empty set if there is no file yet.

Then test it with no images involved:

```python
for crop in ["a.png", "b.png", "c.png", "d.png"]:
    # skip it if it's already done
    # label = input(f"{crop}: "), and stop the loop if it's "q"
    # save it
```

**Questions:**
- Q7a: Why save after every label, not once at the end?
- Q7b: Why a set and not a list?

**Done when:** you label 2, quit with `q`, run it again, and it starts at `c.png`.

### Step 8: Use it for real
**Task:** move `save_label` and `load_done` into `verification/label_crops.py`. Point them at `verification/labels.csv`, loop over the real crops, and swap `input()` for `cv.imshow` and `cv.waitKey`.

**Done when:** you label 3 real crops, quit, and it resumes at the fourth.

---

## Gotchas
- Pass `newline=""` every time you open a CSV, for reading and writing.
- A path like `"verification/labels.csv"` starts from the folder you run in, not the folder the script is in. Build it from `__file__`.
- Excel can lock a CSV it has open. If you get `PermissionError`, close Excel.
- Don't split lines yourself with `line.split(",")`. It breaks when a value contains a comma, and the `csv` module handles that.

## Hints
- **Q1a:** The line ending, `\r\n` or `\n`.
- **Q1b:** It closes the file, even if your code crashed. Closing also makes sure everything is really written to disk.
- **Q2a:** `DictReader` uses the first line as the keys, so it isn't a row.
- **Q2b:** The reader moves through the file once and is now at the end. Save the rows with `rows = list(reader)` if you need them again.
- **Q3:** `False`. Strings compare one character at a time, and `"1"` comes before `"2"`. Use `float(row["sharpness"])`.
- **Q4a:** On Windows you get a blank line after each row. `csv` writes `\r\n`, then Windows turns the `\n` into another `\r\n`.
- **Q4b:** `ValueError`, because the key isn't in `fieldnames`. A *missing* key gives no error, just an empty cell.
- **Q5a:** When you open it.
- **Q5b:** Nothing. The file was already erased before the crash.
- **Step 6:** `is_new = not PRACTICE_CSV.exists()`
- **Q6:** Opening with `"a"` creates the file, so after that it always exists.
- **Step 7:** `{row["crop"] for row in reader}` builds the set.
- **Q7a:** A crash or a quit loses at most one label.
- **Q7b:** Checking `in` is fast however big a set gets, while a list is searched item by item. With 297 crops you won't notice, but it's a good habit.
