# Text and labels

All examples use `import image_studio as ims`.
See [what a function accepts](install.md#models-and-inputs). Back to the [README](../README.md).

## Read text

`ims.read_text(image, min_score=0.5, script="default", columns=False, quality="light") -> Text(boxes, texts, scores)`
Finds the lines of text and reads each one. `texts` holds one string per line, in reading order: top to bottom, left to
right. `boxes` is (n, 4, 2): the four corners of each line, clockwise from the top left, so slanted lines fit.
`scores` (0 to 1) say how sure it is of each line; lines below `min_score` are left out.

```python
found = ims.read_text("receipt.jpg")
print("\n".join(found.texts))             # one string per line of text
for corners, text in zip(found.boxes, found.texts):
    print(corners[0], text)                # top-left corner (x, y) and the line

hindi = ims.read_text("notice.jpg", script="devanagari")
article = ims.read_text("newspaper.jpg", columns=True)
careful = ims.read_text("screenshot.png", quality="heavy")
```

- `script="default"` reads Chinese, Japanese, and languages written in Latin or Greek letters. `script="devanagari"`
  reads Hindi, Marathi, Nepali and Sanskrit, and English words among them. Other Indian scripts are not covered.
- `quality="heavy"` uses PP-OCRv6 medium instead of small to find and read the lines. It is slower, and the first use
  downloads 139 MB. On 60 made-up screenshots, half of them with text over photos, wrong letters over photos fell from
  11.5% to 6.8%. E-mail addresses and phone numbers over photos that it did not read well enough to hide fell from 31 to
  17 of 187, so some still stay. On plain backgrounds there was no real difference (1 and 0 wrong letters of 7,195). The
  median time a page rose from 0.61 to 1.62 s on 20 screenshots, and from 0.61 to 2.55 s on the 60 above. It was not
  tried on receipts or street photos, and does not work with `script="devanagari"`.
- The accuracy figures below are for "light". Printed text works best. On 100 receipts (CORD) 84% of the words it
  returned were right and it found 83% of the words. On 500 street photos (ICDAR 2015) those were 49% and 61%.
- On printed Indian documents ([Sarvam Indic OCR Bench](https://huggingface.co/datasets/sarvamai/indic-ocr-bench), 51
  text blocks each) the share of wrong letters was 18% for Hindi, 11% Marathi, 9% Nepali and 18% Sanskrit. Old scans
  and tables account for much of it. English blocks read with the default script: 0.3%. The default script gets
  83% of Hindi letters wrong.
- On a laptop CPU: about 0.3 s for a 1280x720 photo, 8 s and 2.3 GB for a 12 MP phone photo. Photos are shrunk to at
  most 4000 pixels. When the text is large, shrink the photo yourself: at about 1900 pixels it takes under 1 s.
- Time and peak memory of the whole process, one call in a new process on a laptop CPU, model loading included: a
  1000x330 picture with almost no text took 1.7 s and 0.3 GB with "light", 2.7 s and 0.5 GB with "heavy". A made-up 12
  MP picture with 30 lines of text took 7.9 s and 1.8 GB with "light", 22 s and 3.6 GB with "heavy".
- See-through pictures are read on white, or on black when what is visible in them is mostly light. So white writing
  on a see-through picture is read too (40 of 40 made-up lines). With both white and black writing in one picture, one
  of them is lost.
- Text turned upside down is not read. Tables and page layout are not handled: you get lines, not cells.
- `columns=True` reads columns of running text one after the other, between headings that go across them. On 30 made-up
  pages with two or three columns, 96% of the lines were followed by the right next line, against 21% without it. Leave
  it off for tables: some look like columns and would be read downwards.

## Label images for training

`ims.annotate(folder, classes=None, quality="light", min_score=0.3) -> {name: Detections}`
Runs `detect` on every image in the folder and its subfolders. Names are paths within the folder, with "/". Files it
cannot open, such as HEIC, are skipped and logged.

```python
labels = ims.annotate("photos", classes=["person", "dog"])
```

`ims.to_review(labels, sure=0.5) -> list[str]`
The images to check first: those with a box that scores below `sure`, or with nothing found.

```python
for name in ims.to_review(labels):
    ims.draw(f"photos/{name}", labels[name]).show()
```

`ims.draw(image, detections, trails=None)`
Returns the image with boxes, labels, scores and ids (if any) drawn on it. Outlines (`masks`, from `segment`) are
tinted half transparent under the boxes. A label has the same colour in every image. It sits above its box, or
elsewhere along the box if it would cover another label there. Tracked objects keep it above the box, because it would
jump from frame to frame otherwise. `trails` takes what
[`paths`](video.md#read-video-track-count) returns and shows the way each object came.

`ims.check_labels(labels, folder) -> {name: [problem, ...]}`
Lists the images whose labels need a look, such as after correcting them or reading a dataset from elsewhere. An image
is "missing" or "unreadable: ...". A box, counted from 0, is "outside the picture" (by more than 1 pixel), "empty or
tiny" (a side under 2 pixels) or "same object as box ..." (the same class, overlapping by more than 0.8). Images
without boxes are fine, and images in the folder that are not in `labels` are not looked at.

```python
for name, problems in ims.check_labels(ims.read_coco("review/corrected.json"), "photos").items():
    print(name, problems)
```

It cannot tell whether a box is on the right object or has the right class. A real small object under 2 pixels, or two
objects of one class that nearly cover each other, are listed too.

`ims.compare(labels, truth, overlap=0.5) -> {label: Score(right, wrong, missed)}`
Counts how many boxes are right for each class, given the correct labels of the same images. A box is right if it
overlaps a true box of its class by at least `overlap` (shared area divided by the area both cover together). A second
box on the same object is wrong. Only the images in `truth` count, and names must be the same in both.

Use it to choose `min_score`. Detect once with a low limit, then leave out the weaker boxes:

```python
truth = ims.read_coco("review/corrected.json")
labels = ims.annotate("photos", min_score=0.1)
for limit in (0.3, 0.5, 0.7):
    kept = {}
    for name, found in labels.items():
        count = (found.scores >= limit).sum()      # the best come first
        kept[name] = ims.Detections(found.boxes[:count], found.scores[:count], found.labels[:count])
    print(limit, ims.compare(kept, truth))         # 0.3 {"dog": Score(right=41, wrong=12, missed=6)}
```

The result is only as good as the truth: an object nobody labelled makes a right box count as wrong. So does a crowd in
a COCO file, because `read_coco` leaves those boxes out. Classes must have the same names in both.

`ims.split(labels, folder, shares=(0.8, 0.1, 0.1), seed=0) -> {"train", "val", "test"}`
Divides the labels at random, the same way every time. Copies of an image, even resized, recompressed, mirrored or
turned, stay together. Cropped copies, and different frames of one video, do not. With fewer than about 10 images,
"val" or "test" can stay empty.

Each part also gets about its share of the boxes of each class. The rarest classes are placed first. A class that only a
few images have cannot come out exactly: with shares of 0.8, 0.1 and 0.1, a class in one or two images is only in
"train". The split depends on the labels, so finish correcting them first. Until 2026-12 classes were not balanced, so
the same seed now gives another split of labelled images.

```python
parts = ims.split(labels, "photos", shares=(0.8, 0.1, 0.1))
```

`ims.write_coco(parts, folder, out)`
Writes `out/<part>.json` for each part, in COCO format, with scores kept. Pass `{"all": labels}` for a single file to
correct in CVAT or Label Studio. It stops with `FileExistsError` if a file exists, so corrected labels are never lost.

```python
ims.write_coco({"all": labels}, "photos", "review")        # review/all.json
ims.write_coco(parts, "photos", "dataset-coco")            # train.json, val.json, test.json
```

Outlines (`masks`) are written in "segmentation" as uncompressed run-length data, which keeps every pixel and hole, and
"area" is then the area of the outline. pycocotools, RF-DETR, FiftyOne and Datumaro read this. The Ultralytics converter
keeps only the outer edge of each outline, its reader for training straight from COCO files (`GroundingDataset`) ignores
them, and Label Studio cannot import such a file at all.

**To correct labels in CVAT or Label Studio, write them without outlines** (set `masks` to None). Label Studio fails on
them, and CVAT is likely to save corrected outlines as crowds (`iscrowd`), which `read_coco` leaves out.
CVAT reads the file as it is. Label Studio first needs it turned into tasks with `label-studio-converter import coco`,
and the photo folder added as local storage.

`ims.read_coco(path, masks=False) -> {name: Detections}`
Reads the boxes of a COCO file. Score is 1 where the file has none. Boxes around a whole crowd (`iscrowd`) are left out.

```python
labels = ims.read_coco("review/corrected.json")
```

`masks=True` also reads the outlines. It is off by default because every mask is as large as its photo: 100 photos of 12
megapixels with 20 objects each need about 24 GB. It reads polygons and run-length data, plain or compressed. An image
gets `masks` only if all its objects have an outline; if not, and for an image without objects, `masks` is None.
Several polygons of one object are joined as parts of it, not cut out as holes. A damaged outline raises `ValueError`.

A polygon becomes the pixels whose centre is inside it, so masks differ a little from those of pycocotools at the edge.
On 470 polygon objects from 70 COCO val2017 photos, 99.7% of the 294 objects over 1,000 pixels came within 2% of the
file's "area", and the median difference was 0.9% for the smaller ones.

`ims.write_yolo(parts, folder, out)`
Writes a YOLO dataset to `out`: `data.yaml`, `images/<part>` and `labels/<part>`. `out` must be new or empty.

```python
ims.write_yolo(parts, "photos", "dataset")
```

`ims.read_yolo(folder, classes=None) -> {name: Detections}`
Reads a YOLO dataset. Names are paths within the folder, such as "images/train/1.jpg". `classes` lists the names in the
order of their numbers, and is needed only without a data.yaml. Outlines become boxes. An image without a label file
counts as an image without objects.

```python
labels = ims.read_yolo("dataset")
```

Labels are a plain dictionary, so boxes from anywhere fit in: `{"1.jpg": ims.detect_faces("photos/1.jpg")}`.

**The labels are a first draft. Let a person correct them before you train.** On 150 COCO photos, `annotate` found 70%
of the labelled objects, and 65% of its boxes were right. `to_review` flagged 104 of the 150 photos, and the other 46
still held 9 wrong boxes and 11 missed objects. Classes are numbered in alphabetical order, the same in all parts, so a
new class can change the numbers. The files without outlines were checked with the official COCO tools and with
Datumaro, not in CVAT, Label Studio or a training run. What reads outlines is known from the source code of those tools,
not from running them.
