# Image Studio

Image tools as plain Python functions, with a light and a heavy option for each model.

## Install

Needs Python 3.11 or newer. From a clone of this repository:

```
pip install ".[cpu]"
```

`pip install .` is enough if you only need the edit and quality functions.

There is also a `gpu` extra for NVIDIA cards, which has not been tested yet. Install one of the two, never both.

## Inputs

Every function takes a path, encoded bytes, a PIL image, or a uint8 RGB numpy array. OpenCV arrays are BGR, so flip them
first: `array[..., ::-1]`. Functions that return an image return a PIL image.

## Remove a background

```python
import image_studio as ims

ims.remove_background("photo.jpg").save("cutout.png")
ims.remove_background("photo.jpg", background="white").save("on-white.jpg")
ims.remove_background("photo.jpg", quality="heavy").save("cutout.png")
```

| quality | Model | Download | Time per image | Peak memory |
|---|---|---|---|---|
| `light` (default) | ISNet | 179 MB | about 1 s | about 1 GB |
| `heavy` | BiRefNet lite | 224 MB | 6 to 39 s | about 6.6 GB |

Measured on one laptop CPU with 24 threads, on four photos. `heavy` gives cleaner edges, but needs that much memory free.

Models download on first use to `~/.cache/image-studio`, are checked against a fixed SHA-256, and work offline after
that. An interrupted download continues on the next call.

## Find and hide objects

```python
found = ims.detect("street.jpg")                       # the 80 COCO classes: person, car, dog, laptop...
for label, score, box in zip(found.labels, found.scores, found.boxes):
    print(label, score, box)                           # box is left, top, right, bottom in pixels

people = ims.detect("street.jpg", classes="person", quality="heavy", min_score=0.4)
faces = ims.detect_faces("street.jpg")                 # where faces are, never whose they are
ims.save(ims.blur("street.jpg", faces.boxes), "safe.jpg")     # also style="pixelate" or "solid"
```

| Function | Model | Download | Time per image | Peak memory |
|---|---|---|---|---|
| `detect`, `light` (default) | RF-DETR Nano | 108 MB | about 0.1 s | about 250 MB |
| `detect`, `heavy` | RF-DETR Large | 122 MB | about 0.4 s | about 450 MB |
| `detect_faces` | YuNet | 0.2 MB | about 0.1 s | about 250 MB |

Measured on the same laptop CPU and photos.

Accuracy on 150 labelled COCO validation photos, at the default `min_score`:

| | Boxes that are right | Labelled objects found | AP 50:95 |
|---|---|---|---|
| `detect`, `light` | 87% | 53% | 53.2 |
| `detect`, `heavy` | 89% | 62% | 62.7 |

What is missed is mostly small or hidden: lower `min_score` to find more, with more mistakes. `detect_faces` found 38 of
the 42 clear faces whose eyes were at least 8 pixels apart, and 54 of all 66.

- Boxes fit the upright image, as `ims.load` returns it. Browsers show photos the same way.
- `blur` keeps at most 8 x 8 average colours per box, and the result carries no metadata, so no hidden thumbnail of the
  original is left. "solid" hides the most.
- **No detector finds everything.** Before you publish photos where privacy matters, let a person check them.
- An object outside the 80 classes can get the nearest name: a white tiger is reported as a zebra.
- Number plates are not covered yet.

## Read a video

```python
for seconds, image in ims.read_video("street.mp4"):    # one frame at a time, so long videos need no more memory
    ...                                                # fps=10 takes at most ten frames per second
```

Needs `pip install ".[cpu,video]"`. Sideways phone videos come out upright, damaged parts are skipped with a warning, and only
local files are opened. A 1080p frame takes 10 to 30 ms.

## Track objects in a video

```python
times, found = [], []
for seconds, image in ims.read_video("street.mp4"):
    times.append(seconds)
    found.append(ims.detect(image, "person", min_score=0.1))
tracks = list(ims.track(found))                        # the same objects, now with ids: tracks[0].ids
```

`track` works with the boxes of any detector. Detect with a low `min_score`: weak boxes help to follow somebody who is
half hidden, but never start a new object.

Measured on the seven labelled street videos of [MOT17](https://motchallenge.net/data/MOT17/), with two sets of boxes
that come with it. IDF1 says how well people keep their own id, 100 is perfect:

| Boxes | Plain overlap matching | `track` | Best possible with these boxes |
|---|---|---|---|
| SDP | 51.9 | 62.7 | 80.8 |
| FRCNN | 49.6 | 54.9 | 69.5 |

Tracking adds about 1 ms per frame. Detection takes most of the time.

- **The number of ids is not the number of people.** Somebody who is hidden for long comes back with a new id, and in a
  crowd an id can jump to the person in front. Objects are matched by position only, not by what they look like.
- Use every frame if you can. With every third frame, IDF1 dropped by about 2.5 points.

## Count crossings and time in a zone

```python
entered, exited = ims.count_crossings(tracks, (0, 400), (1280, 400))      # line from left to right: down is entering
zone = [(100, 200), (500, 200), (500, 600), (100, 600)]                   # any polygon, in pixels
ims.in_zone(tracks, zone)                              # the ids inside, for each frame
ims.time_in_zone(tracks, zone, times)                  # {1: 4.2, 3: 0.8}: seconds for each id
frame_numbers, points = ims.paths(tracks)[1]           # where object 1 was, and when
```

`tracks` and `times` are the lists from the section above.

- An object is where it touches the ground: the bottom centre of its box. It crosses a line when it is clearly past it, by
  a tenth of its height, so somebody who stands on the line is not counted again and again.
- On the crowded MOT17 videos, the hand-made labels give 148 crossings with this rule, and `track` gave 118 (SDP boxes) or
  98 (FRCNN). Counting every change of side gives 196 on the labels, but 331 with `track` and SDP. Place the line where
  people are not hidden and walk well past it.

## Measure speed and area

A picture has no scale. Mark four or more points on flat ground whose real positions you know, such as the corners of a
crosswalk or of a sheet of paper, and give both:

```python
marks = [(420, 710), (980, 705), (760, 430), (560, 432)]                  # pixels, around what you want to measure
ground = ims.calibrate(marks, [(0, 0), (7, 0), (7, 20), (0, 20)])         # the same points in metres, in the same order

speeds = ims.speed(tracks, ground, times, size=image.size)                # `tracks` and `times` as above
frame_numbers, kmh, error = speeds[1]                                     # object 1: a speed for each sighting

ims.area([(500, 600), (700, 600), (690, 520), (520, 520)], ground)        # square metres of a polygon on the ground
ims.area(mask, ground)                                                    # or of a mask; without `ground`: pixels
```

`speed` needs a **camera that stands still**. It gives nan where it cannot know: seen too briefly, or cut off by the edge
of the picture. `error` says how badly the positions fit a steady movement. Use it to drop bad values, not as a promise:
on real video the true speed was often outside of it.

Checked against [KITTI](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), which has the real position of every
car. Our own detector and tracker, 13 passing vehicles in one street, most at about 40 km/h, while in plain view:

| Distance | Marks placed exactly | Marks 2 pixels off |
|---|---|---|
| up to 20 m | 1.3 km/h, 1 in 10 worse than 2.5 | 2.0 km/h, 1 in 10 worse than 4.8 |
| 20 to 40 m | 1.8 km/h, 1 in 10 worse than 9.2 | 4.7 km/h, 1 in 10 worse than 12 |
| over 40 m | not reliable | not reliable |

- The median speed was within 3 km/h for 11 of the 12 vehicles that came within 40 m. The other was hidden again and again, and came out as 76 instead of
  12 km/h, with a very large `error`. **These are estimates, not evidence against a driver.**
- On a second, sloping road, speeds came out up to 9 km/h too low. The ground must be flat.
- At motorway speeds (88 to 167 km/h) the typical error was 1% with exact marks and 3% with four marks 2 pixels off. This
  used the real, measured paths of 96 vehicles from
  [Automatum](https://huggingface.co/datasets/AutomatumData/automatum-data-full-highway), but a simulated camera and
  boxes that shake like those of our detector. The detector itself was not tested at such speeds.
- **Give more than four marks if you can.** In the same test, ten marks 2 pixels off gave 2% instead of 3%.
- A length that is measured 5% wrong makes speeds 5% wrong and areas 5% wrong, or 10% if both sides are.
- On a photo of a chessboard, areas inside the marks were right within about 1%, or 2% with marks 2 pixels off. Outside of
  the marks they were 7% to 10% wrong, because lenses bend straight lines.

## Label images for training

```python
labels = ims.annotate("photos", classes=["person", "dog"])       # {"sub/1.jpg": Detections}, for a whole folder
for name in ims.to_review(labels):                                # those with a doubtful box, or with nothing found
    ims.draw(f"photos/{name}", labels[name]).show()               # boxes, names and scores on the image

ims.write_coco({"all": labels}, "photos", "review")               # review/all.json: correct it in CVAT or Label Studio
labels = ims.read_coco("review/corrected.json")

parts = ims.split(labels, "photos", shares=(0.8, 0.1, 0.1))       # {"train": ..., "val": ..., "test": ...}
ims.write_yolo(parts, "photos", "dataset")                        # a new folder: data.yaml, images and labels
ims.write_coco(parts, "photos", "dataset-coco")                   # or train.json, val.json and test.json
labels = ims.read_yolo("dataset")                                 # {"images/train/sub/1.jpg": Detections}
```

Labels are a plain dictionary, so boxes from anywhere fit in: `{"1.jpg": ims.detect_faces("photos/1.jpg")}`.

**These labels are a first draft. Let a person correct them before you train.** On the 150 COCO photos, `annotate` found 70% of
the labelled objects, and 65% of its boxes were right: 85% of those that score 0.5 or more, 37% of those below. `to_review`
picked 104 photos. Of the 46 others, 9 still had a wrong box and 11 missed an object, so look through those too.

- `annotate` takes as long as `detect` on each image. Files it cannot open, such as HEIC, are skipped and logged.
- `split` keeps copies of an image together, even resized or recompressed, but not cropped or mirrored ones, or
  different frames of one video. It does not balance the classes. With fewer than about 10 images "val" or "test" can stay
  empty, and Ultralytics needs images in "train" and "val".
- Classes get their numbers in alphabetical order, the same in all parts. A new class can change the numbers.
- Nothing is overwritten: `write_yolo` needs a new or empty folder, and `write_coco` stops if a file exists.
- `read_yolo` turns outlines into boxes, and takes `classes=[...]` if there is no data.yaml. `read_coco` leaves out boxes
  around whole crowds.
- The files were checked with the official COCO tools and with Datumaro, which CVAT is built on, not in CVAT, Label Studio
  or a training run.

## Moderate sexual content

```python
result = ims.moderate("upload.jpg")        # Moderation(level="neutral", low=0.01, medium=0.01, high=0.0)
if result.medium > 0.5:                    # the chance that the image is medium or above
    ...                                    # hold it for a person to check
```

`level` is "neutral", "low", "medium" or "high". `low`, `medium` and `high` are the chance that the image is at that level
or above it, so you can set your own limit.

| Function | Model | Download | Time per image | Peak memory |
|---|---|---|---|---|
| `moderate` | Freepik NSFW detector | 173 MB | about 0.6 s | about 600 MB |

Safe images that were wrongly rated above neutral, in our own test:

| Images | Flagged |
|---|---|
| Ordinary photos (154, mostly COCO) | 1 |
| AI-generated images | 0 of 60 |
| Tricky ones: nude art, sport, swimming, massage, breastfeeding | 7 of 33 |

- **Nude art and breastfeeding are flagged**, even as "high": Michelangelo's David, for example. So are sumo and massage.
  Let a person decide before you remove something or block someone.
- **We did not test on explicit images.** How much it catches rests on
  [Freepik's own test](https://huggingface.co/Freepik/nsfw_image_detector#model-performance-comparison): 97% to 99.5% per
  level, measured on the original model. We use a 16-bit ONNX copy of it.
- Only sexual content is rated. Violence, gore and hate symbols are not covered.

## Edit and save

```python
ims.save("photo.png", "photo.webp", quality=80)           # convert, and strip GPS, camera details and comments
data = ims.encode("photo.jpg", "avif")                    # the same, as bytes
ims.adjust("photo.jpg", brightness=1.1, saturation=0.8)   # also contrast and sharpness; 1 means unchanged
ims.watermark("photo.jpg", text="© Me", position="bottom-right", opacity=0.5, size=0.3)
ims.watermark("photo.jpg", logo="logo.png")

photo = ims.load("photo.jpg")                             # an upright PIL image: resize, crop, rotate as usual
photo.resize((800, 600)); photo.crop((0, 0, 400, 400)); photo.rotate(90, expand=True)
```

- Only `save` and `encode` promise a file without metadata. `load(...).save(...)` is plain Pillow and can keep some.
- Colours are converted to sRGB, 16-bit images become 8-bit, and only the first frame of an animation is used.
- JPEG has no transparency, so transparent images get a white background.
- The built-in watermark font covers Latin letters only. Pass `font="file.ttf"` for other scripts.

## Check quality

```python
ims.sharpness("photo.jpg")                 # higher is sharper
ims.exposure("photo.jpg")                  # Exposure(brightness=0.48, dark=0.0, bright=0.01)
ims.find_duplicates(["a.jpg", "b.jpg"])    # [[0, 1]]: positions of images that look the same
```

- There is no universal "blurry" number. Four test photos scored 161 to 9208, and 27 to 160 after a slight blur.
  Pick a limit from your own photos.
- Duplicates are found after resizing, recompression and small colour changes, not after mirroring, rotating or cropping.

## Model licences

The code is Apache 2.0. ISNet is released under Apache 2.0 and BiRefNet under MIT. Both were trained on data that
includes sets licensed for non-commercial use only (DIS5K). BiRefNet's author
[considers commercial use of the weights allowed](https://github.com/ZhengPeng7/BiRefNet#commercial-use-of-the-released-weights),
and says that is not legal advice. Check this for your own case before selling a product built on either model.

RF-DETR Nano and Large are Apache 2.0, and YuNet is MIT. Freepik's NSFW detector is MIT; the file used is the
[ONNX copy by doppeltilde](https://huggingface.co/doppeltilde/nsfw_image_detector-ONNX).

The `video` extra installs PyAV. Its code is BSD, but its ready-made packages contain FFmpeg (LGPL) with x264 and x265,
which are GPL or paid ([details](https://github.com/PyAV-Org/PyAV/issues/2270)). Using them on your own server is not
distribution. If you ship a product with PyAV inside, follow the GPL for those parts, buy licences, or build PyAV without
them. This is not legal advice.

## Develop

```
pip install -e ".[cpu,dev]"
pytest
```

The tests need no network and no model files.
