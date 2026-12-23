# Image Studio

Image tools as plain Python functions: edit, quality checks, background removal, detection, tracking, speed and area, and label files.

## Install

Needs Python 3.11 or newer. From a clone of this repository:

```
pip install ".[cpu]"
```

`pip install .` is enough for the edit and quality functions. Extras:

- `cpu`: onnxruntime, for everything that uses a model.
- `gpu`: onnxruntime-gpu with CUDA and cuDNN, for NVIDIA cards. Install `cpu` or `gpu`, never both.
- `video`: PyAV, for `read_video`.

### NVIDIA GPU

```
pip uninstall -y onnxruntime
pip install ".[gpu]"
```

- Needs an NVIDIA driver for CUDA 13 (version 580 or newer; `nvidia-smi` shows it). CUDA and cuDNN come with the
  package as pip wheels, so nothing else has to be installed.
- The first line removes the CPU runtime if it is there: the two overwrite each other's files and the GPU then
  silently goes unused.
- Models then run on the GPU on their own. When a card is found but cannot be used, the first model call logs a warning
  that says why and how to fix it.
- All models share one GPU memory pool, kept until the program ends.
- On an RTX 5050 laptop card (8 GB, Windows 11) results matched the CPU's (pixels within 5 grey levels, the same boxes,
  labels and text) and repeat calls were faster: classify 30 to 40 times, moderate, erase, upscale and read_text 8 to 15
  times, remove_background (light) and detect (heavy) 3 to 4 times. detect_faces and same_person are tiny and gain little.
- Heavy background removal fills an 8 GB card: 2.3 s a photo, and up to 8 s once other models are loaded too (CPU:
  6 s). Its `half=True` option takes 0.34 s with the same masks; see below.

Models download on first use to `~/.cache/image-studio`, are checked against a fixed SHA-256, and work offline after that.

Every function takes a path, encoded bytes, a PIL image, or a uint8 RGB numpy array. OpenCV arrays are BGR: flip them
first with `array[..., ::-1]`. Functions that return an image return a PIL image. All examples use
`import image_studio as ims`.

## Load, edit and save

`ims.load(image)`
Returns an upright PIL image (EXIF rotation applied). Use Pillow's own methods for resize, crop and rotate.

```python
photo = ims.load("photo.jpg")
photo = photo.resize((800, 600)).rotate(90, expand=True)
```

`ims.save(image, path, quality=85)`
Writes the image in the format of the file extension. GPS, camera details and comments are removed. Colours are converted
to sRGB. Transparent images get a white background when the format is JPEG.

```python
ims.save("photo.png", "photo.webp", quality=80)
```

`ims.encode(image, format, quality=85) -> bytes`
The same as `save`, but returns the bytes. `format` is "jpeg", "png", "webp", "avif" and so on.

```python
data = ims.encode("photo.jpg", "avif")
```

`ims.adjust(image, brightness=1, contrast=1, saturation=1, sharpness=1)`
1 keeps a property as it is, 0 removes it, 2 doubles it.

```python
ims.adjust("photo.jpg", brightness=1.1, saturation=0.8).save("out.jpg")
```

`ims.watermark(image, text=None, logo=None, position="bottom-right", opacity=0.5, size=0.3, font=None)`
Puts text or a logo on the image. Give exactly one of `text` and `logo`. `position` is "top-left", "top-right", "center",
"bottom-left" or "bottom-right". `size` is the largest share of the width and height the mark may take. The built-in font
has Latin letters only: pass a .ttf file as `font` for other scripts.

```python
ims.watermark("photo.jpg", text="(c) Me", opacity=0.5).save("marked.jpg")
ims.watermark("photo.jpg", logo="logo.png", position="top-left", size=0.2).save("marked.jpg")
```

Only `save` and `encode` promise a file without metadata. `load(...).save(...)` is plain Pillow and can keep some.
16-bit images become 8-bit, and only the first frame of an animation is used.

## Remove a background

`ims.remove_background(image, background=None, quality="light", device="auto", half=False)`
Cuts out the subject. Returns RGBA, or RGB on top of `background` (a colour name or tuple) when you give one. `quality`
is "light" (ISNet, 179 MB) or "heavy" (BiRefNet lite, 224 MB). Heavy has cleaner edges, is slower, and needs about 6 GB of
free memory.

```python
ims.remove_background("photo.jpg").save("cutout.png")
ims.remove_background("photo.jpg", background="white", quality="heavy").save("on-white.jpg")
ims.remove_background("photo.jpg", quality="heavy", half=True)  # on a GPU: same cutout, much faster
```

- `device`: "auto" uses the GPU when it can, "cpu" never does. Use "cpu" to keep the GPU free for other work.
- `half=True` (heavy only) uses a 16-bit copy of the same model (115 MB). On an 8 GB RTX 5050 laptop card it took 0.34 s
  a photo instead of 2.3 s and used 1.7 GB less GPU memory. On 44 photos its masks matched the full model's (median
  overlap 99.94%, worst 99.24%). On the CPU it is no faster (6.5 s), so it only helps on a GPU.

## Erase objects

`ims.erase(image, mask, quality="light") -> Image`
Removes what `mask` covers and fills the gap from its surroundings. `mask` is an image of the same size; every pixel
that is not black is removed. The mask is widened by 4 pixels, because masks hug the object and its edge would show.
Each separate area is filled in its own crop, and pixels outside the mask do not change. `quality` is "light" (MI-GAN,
28 MB) or "heavy" (LaMa, 208 MB). Heavy leaves fewer marks. On a laptop CPU, removing a person from a 1920x1080 photo
takes about 0.6 s light and 2.3 s heavy.

```python
from PIL import Image, ImageDraw

photo = ims.load("street.jpg")
mask = Image.new("L", photo.size)
for box in ims.detect(photo, "person").boxes:
    ImageDraw.Draw(mask).rectangle(box.tolist(), fill=255)
ims.erase(photo, mask, quality="heavy").save("empty-street.jpg")
```

- Small and medium holes on backgrounds such as walls, sky, grass and roads fill well. A large hole across an object,
  such as half a car, comes back blurred: neither model can invent the missing half.
- Shadows and reflections are not part of a detected box; add them to the mask to remove them too.

## Upscale

`ims.upscale(image, scale=2) -> Image`
Makes an image 2 or 4 times larger with RealPLKSR (30 MB per scale), which draws fine detail where resizing would blur.
Large images are done in overlapping tiles that are blended, so no seams show.

```python
ims.upscale("small.jpg", scale=4).save("large.png")
```

- On crops of real photos shrunk to half size, x2 came back closer to the original than bicubic resizing (32.9 against
  31.1 dB PSNR). At x4 it is much sharper than bicubic, but invents texture: leaves and grass in a small, compressed
  photo can look painted.
- It is slow on a CPU: the image is processed in pieces of 512x512 pixels at x2 (about 10 s each on a laptop CPU) or
  256x256 at x4 (about 2 s each). A 640x480 photo takes about 20 s at x2 and 13 s at x4. The result is held in memory
  as 32-bit numbers, so x4 of a 12-megapixel photo needs about 3 GB.

## Make ads

`ims.make_ad(product, background="white", logo=None, text=None, sizes=ims.ads.SIZES, font=None, shadow=True) -> dict`
Lays out the real product, a logo and a text in each ad size, and returns `{name: RGB image}`. Nothing is redrawn: a
product photo without transparency is cut out with `remove_background`, a transparent one is used as it is. The default
sizes are square 1080x1080, portrait 1080x1350, story 1080x1920 and landscape 1200x628; pass your own as
`{"name": (width, height)}`.

```python
ads = ims.make_ad("bottle.jpg", "beach.jpg", logo="logo.png", text="SUMMER SALE\n50% OFF")
for name, ad in ads.items():
    ims.save(ad, f"ad-{name}.jpg")
```

- `background` is a colour ("white", "#1e3c78", (30, 60, 120)) or an image. An image is cropped to each size where it
  keeps the most of what `detect` and `detect_faces` find, or around its centre when they find nothing. On 150 COCO
  photos this kept the largest object whole in 73% of square crops (centre crop: 51%) and 52% of story crops (25%).
  Cropping towards edges and texture, as some tools do, did worse than the centre.
- The logo goes top left, the product in the middle with a soft shadow (`shadow=False` leaves it out). Each line of
  text is 8% of the height, or less when it is wide. Everything stays 5% of the shorter side away from the edges.
- On ads wider than 3:2, such as a 970x250 billboard or a 728x90 banner, the product takes the left 45% when that
  shows it larger, and the logo and text share the column beside it at up to the full height. A wide product such as
  a car on a 1200x628 ad stays stacked, because side by side would shrink it. Sizes down to 50 pixels work (320x50);
  text smaller than 10 pixels a line is refused.
- 9:16 sizes keep the logo, product and text out of the top 14%, the bottom 35% and 6% at each side, where Instagram
  and Facebook draw their buttons (Meta's Ads Guide for Stories and Reels).
- The text goes as low and as centred as it stays readable, in black or white, never over the product or the logo. It
  is readable when, behind each letter, under 10% of the pixels have less than 3:1 contrast with it. On 152 photos that
  rule never let through text that OCR could not read back. The usual rule, the contrast with the average colour, let
  through 3% unreadable. Where no place passes, the text gets a half-dark box behind it (at least 4:1 contrast).
- The logo gets a plate (light behind a dark logo, dark behind a light one) where, behind any letter-sized part of
  it, 10% of its pixels are close in colour to the background. On 150 photos that caught 23 of 28 logos OCR could not
  read, and left 82% of logos without a plate. Colour, not brightness, decides this: red and blue logos stayed readable
  where a brightness rule would have put a plate behind 85% of them.
- The built-in font covers Latin letters only: pass a .ttf file as `font` for other scripts. Hindi, Arabic and other
  scripts whose letters join need Pillow's text shaping (raqm). Where Pillow cannot load it, `make_ad` and `watermark`
  refuse such text instead of drawing the letters in the wrong order. On Windows, raqm needs `fribidi-0.dll`.

## Check quality

`ims.sharpness(image) -> float`
Higher is sharper. There is no universal limit: compare photos of the same kind, and pick a limit from your own. A plain
wall scores low even in perfect focus. Measured at 1024 pixels on the long side at most.

```python
ims.sharpness("photo.jpg")                 # 487.4
```

`ims.exposure(image) -> Exposure(brightness, dark, bright)`
All three are from 0 to 1: the average brightness, the share of nearly black pixels, and the share of nearly white
pixels. These are numbers, not a verdict: a night scene is dark on purpose.

```python
ims.exposure("photo.jpg")                  # Exposure(brightness=0.44, dark=0.0, bright=0.04)
```

`ims.find_duplicates(images, max_distance=6) -> list[list[int]]`
Groups the positions of images that look the same, also after resizing, recompression and small colour changes. Mirrored,
rotated and cropped copies are not matched. `max_distance` is how many of 64 fingerprint bits may differ.

```python
ims.find_duplicates(["a.jpg", "b.jpg", "c.jpg"])    # [[0, 1]]
```

## Detect objects and faces

`ims.detect(image, classes=None, quality="light", min_score=0.5) -> Detections`
Finds the 80 COCO classes, such as person, car, dog or laptop. `classes` is a name or a list of names to keep. `quality`
is "light" (RF-DETR Nano) or "heavy" (RF-DETR Large). Lower `min_score` finds more objects and more mistakes.

`Detections` has `boxes` (n x 4 array: left, top, right, bottom in pixels of the upright image), `scores`, `labels`, and
`ids` (None unless the frames went through `track`). Item i of each field describes object i, best score first.

```python
found = ims.detect("street.jpg", classes="person", min_score=0.4)
for label, score, box in zip(found.labels, found.scores, found.boxes):
    print(label, score, box)
```

`ims.detect_faces(image, min_score=0.6) -> Detections`
Finds faces from about 10 pixels wide with YuNet. It says where a face is, never whose it is. Labels are all "face".

```python
faces = ims.detect_faces("street.jpg")
```

`ims.detect_plates(image, min_score=0.3) -> Detections`
Finds the number plates of vehicles with a small D-FINE model (18 MB). It says where a plate is and does not read it.
Labels are all "number plate".

```python
ims.blur("street.jpg", ims.detect_plates("street.jpg").boxes).save("safe.jpg")
```

**It misses plates, so check every photo before you publish it.** Plates hidden by the line above, meaning that at least
90% of the plate lies under the blur:

| Photos | Plates hidden |
|---|---|
| Parking cameras, mostly Vietnamese (294 photos) | 94% |
| Open Images (300 photos with plates) | 86%; under 32 pixels wide: 49% |
| Indian vehicles (47 photos) | 81% |
| Nepali vehicles (131 photos) | 34%; on motorbikes: 10% |

The model was trained on other Open Images photos, so that row flatters it. In 300 photos without plates it marked 97
things, mostly headlights, displays and signs. A `min_score` of 0.2 hides 1 to 6 points more plates, and marks almost
twice as many wrong things.

Long curved plates on the front of motorbikes are missed most. Hiding all writing on motorbikes as well took 66 Nepali
photos from 35% to 67%. It also hides brand names and stickers, and adds about 1.5 boxes per photo:

```python
import numpy as np

photo = ims.load("street.jpg")
boxes = [ims.detect_plates(photo).boxes]
for left, top, right, bottom in ims.detect(photo, classes="motorcycle", min_score=0.3).boxes.round():
    lines = ims.read_text(photo.crop((left, top, right, bottom)), min_score=0).boxes
    boxes.append(np.hstack([lines.min(axis=1), lines.max(axis=1)]) + [left, top, left, top])
ims.blur(photo, np.concatenate(boxes)).save("safe.jpg")
```

`ims.blur(image, boxes, style="blur", margin=0.1)`
Hides the boxes. `style` is "blur", "pixelate" or "solid" (black). `margin` grows each box by that share of its size on
every side. Only a few average colours of each box are kept and the result has no metadata, so the original cannot be
sharpened back. "solid" hides the most.

```python
ims.blur("street.jpg", faces.boxes, style="pixelate").save("safe.jpg")
```

- No detector finds everything. If privacy matters, let a person check the result before you publish.
- Small or hidden objects are missed most often.
- An object outside the 80 classes can get the nearest name.

## Match faces and people

`ims.match_face(image, gallery, min_score=0.6) -> Detections`
Finds the faces in `image` and names the ones that match a person in `gallery`, a dict of name to one or more photos of
that person. Each face gets the best match's name, "unknown" when nobody in the gallery matches, or "unsure" when the
face is too small (under 15 pixels between the eyes) or too unclear to judge. `scores` are the similarities to the best
match, from -1 to 1; 0.30 and above counts as a match. Nothing is stored: the gallery is read on every call.

```python
gallery = {"Asha": ["asha-1.jpg", "asha-2.jpg"], "Ravi": "ravi.jpg"}
found = ims.match_face("team-photo.jpg", gallery)
for box, name, score in zip(found.boxes, found.labels, found.scores):
    print(name, round(float(score), 2))
```

- Gallery photos must show a clear face; one that is too small or unclear is refused with an error, since it would
  give wrong matches later. Several photos per person, from different days, make matches more reliable.
- On 2,400 hard pairs (turned heads and age gaps, from CPLFW and CALFW), it was right for 95%. At the 0.30 cut, 0.5%
  of pairs of strangers matched and 89% of real pairs did. Front-facing photos do better. OpenCV's SFace scored 90% on
  the same pairs.
- Face recognition is biometric data, which laws such as the GDPR restrict. Collect gallery photos only with consent.
- About 0.25 s per photo on a laptop CPU, after a first call that loads the model.

`ims.same_person(a, b) -> float`
How alike two pictures of whole people are, from -1 to 1, by build and clothes, without using the face. Give it crops
of one person each, such as boxes from `detect`, taken in different frames or by different cameras.

```python
people = ims.detect(frame, "person")
a, b = (frame.crop(tuple(box)) for box in people.boxes[:2])
print(ims.same_person(a, b))
```

- 0.44 and above counts as the same person. On VIPeR (632 people, each seen by two cameras, not used in training), 1%
  of pairs of strangers reached 0.44 and 70% of real pairs did. Picking the closest of all 632 found the right person
  first for 47%, and among the top five for 67%.
- Clothes count for a lot: the same person in a different coat scores low, and two people in similar clothes can score
  high. Use it to link sightings within a day, not to recognise someone.

## Moderate sexual content

`ims.moderate(image) -> Moderation(level, low, medium, high)`
`level` is "neutral", "low", "medium" or "high". `low`, `medium` and `high` are the chance, 0 to 1, that the image is at
that level or above, so you can set your own limit.

```python
result = ims.moderate("upload.jpg")        # Moderation(level='neutral', low=0.01, medium=0.01, high=0.01)
if result.medium > 0.5:
    print("hold for a person to check")
```

- Only sexual content is rated. Violence, gore and hate symbols are not covered.
- Nude art and breastfeeding are flagged, also as "high". So are some sport and massage photos. Let a person decide before
  you remove something or block someone.
- It was not tested on explicit images. How much it catches rests on
  [Freepik's own test](https://huggingface.co/Freepik/nsfw_image_detector#model-performance-comparison), measured on the
  original model. This library uses a 16-bit ONNX copy.

## Classify images

`ims.classify(image, labels, quality="light") -> dict[str, float]`
Scores each label you write against the image and returns them best first. The scores add up to 1, so the labels compete:
include every answer you would accept, and a catch-all such as "something else" if the image may fit none.

```python
scores = ims.classify("tiger.jpg", ["beach", "office", "kitchen", "forest"])
best = next(iter(scores))                 # "forest"
print(scores)                             # {'forest': 0.89, 'office': 0.11, 'beach': 0.0, 'kitchen': 0.0}
```

- Light uses CLIP ViT-B/32 (downloads 300 MB), heavy SigLIP 2 base (785 MB). On 900 scene photos from SUN397 (397 kinds
  of place) the right label came first for 65% with light and 74% with heavy. On a laptop CPU an image takes about
  0.06 s light and 0.3 s heavy, and each new label 3 ms light and 28 ms heavy.
- Each label is sent as "a photo of the beach.". A label that starts with "a", "an" or "the" keeps its own article.
- Labels are cached, so calling it again with the same labels only looks at the new image.
- English labels work best.

`ims.scenes(frames, labels, quality="light", every=1.0) -> list[Scene(start, end, scores)]`
Splits a video into scenes at hard cuts and classifies each scene. `frames` are (seconds, image) pairs: pass every frame,
as `read_video` gives them without `fps`, because cuts are found between neighbouring frames. One frame per `every`
seconds of each scene is classified, and the scores are averaged. `start` and `end` are the times of its first and last
frame.

```python
for scene in ims.scenes(ims.read_video("holiday.mp4"), ["beach", "city street", "restaurant", "hotel room"]):
    print(f"{scene.start:6.1f} to {scene.end:6.1f} s", next(iter(scene.scores)))
```

- Only hard cuts are found. Fades and dissolves are usually not split, and a scene shorter than 0.5 s joins the next.
- A change of frame size counts as a cut, so joined clips of different sizes are split where they meet.

## Read text

`ims.read_text(image, min_score=0.5, script="default") -> Text(boxes, texts, scores)`
Finds the lines of text and reads each one. `texts` holds one string per line, in reading order: top to bottom, left to
right. `boxes` is (n, 4, 2): the four corners of each line, clockwise from the top left, so slanted lines fit.
`scores` (0 to 1) say how sure it is of each line; lines below `min_score` are left out.

```python
found = ims.read_text("receipt.jpg")
print("\n".join(found.texts))             # one string per line of text
for corners, text in zip(found.boxes, found.texts):
    print(corners[0], text)                # top-left corner (x, y) and the line

hindi = ims.read_text("notice.jpg", script="devanagari")
```

- `script="default"` reads Chinese, Japanese, and languages written in Latin or Greek letters. `script="devanagari"`
  reads Hindi, Marathi, Nepali and Sanskrit, and English words among them. Other Indian scripts are not covered.
- Printed text works best. On 100 receipts (CORD) 84% of the words it returned were right and it found 83% of the
  words. On 500 street photos (ICDAR 2015) those were 49% and 61%.
- On printed Indian documents ([Sarvam Indic OCR Bench](https://huggingface.co/datasets/sarvamai/indic-ocr-bench), 51
  text blocks each) the share of wrong letters was 18% for Hindi, 11% Marathi, 9% Nepali and 18% Sanskrit. Old scans
  and tables account for much of it. English blocks read with the default script: 0.3%. The default script gets 83% of Hindi letters wrong.
- On a laptop CPU: about 0.3 s for a 1280x720 photo, 8 s and 2.3 GB for a 12 MP phone photo. Photos are shrunk to at
  most 4000 pixels. When the text is large, shrink the photo yourself: at about 1900 pixels it takes under 1 s.
- Text turned upside down is not read. Tables and page layout are not handled: you get lines, not cells or columns.

## Read video, track, count

`ims.read_video(path, fps=None)`
Yields `(seconds, image)` one frame at a time, so a long video needs no more memory than a short one. Seconds start at 0
for the first frame. `fps` keeps at most that many frames per second. Needs `pip install ".[video]"`. Sideways phone
videos come out upright, damaged parts are skipped with a warning, and only local files are opened.

```python
for seconds, image in ims.read_video("street.mp4", fps=10):
    print(seconds, image.size)
```

`ims.track(frames, min_score=0.5, max_gap=30)`
Takes one `Detections` per frame, in order, and yields the same detections with `ids` set: the same object keeps the same
id. An object needs `min_score` once to get an id. Weaker boxes only continue an object that is already followed, so
detect with a low `min_score` such as 0.1. An object hidden for more than `max_gap` frames gets a new id. Matching uses
position only, not looks.

```python
times, found = [], []
for seconds, image in ims.read_video("street.mp4", fps=10):
    times.append(seconds)
    found.append(ims.detect(image, "person", min_score=0.1))
tracks = list(ims.track(found))
print(tracks[0].ids)
```

The next functions use `tracks` and `times` from this example. The number of ids is not the number of people: someone
hidden for long comes back with a new id, and in a crowd an id can jump to the person in front. Use every frame if you can.

`ims.paths(tracks) -> {id: (frames, points)}`
Where each object was: frame numbers from 0, and its (x, y) in each. An object is where it touches the ground, the bottom
centre of its box.

```python
frames, points = ims.paths(tracks)[1]
```

`ims.count_crossings(tracks, start, end) -> Crossings(entered, exited)`
Counts crossings of the line from `start` to `end`, both (x, y) in pixels. Looking from `start` to `end`, going from left
to right is entering. For a line drawn from left to right that means downwards. Swap the points to swap the directions.
An object counts once it was clearly on both sides, by a tenth of its height, so one that stands on the line is not
counted again and again. Walking around the end of the line does not count.

```python
entered, exited = ims.count_crossings(tracks, (0, 400), (1280, 400))
```

Place the line where people are not hidden. On crowded videos, counts from `track` came out lower than counts from
hand-made labels.

`ims.in_zone(tracks, zone) -> list[ndarray]`
For each frame, the ids inside the polygon `zone`, a list of (x, y) corners.

```python
zone = [(100, 200), (500, 200), (500, 600), (100, 600)]
ims.in_zone(tracks, zone)
```

`ims.time_in_zone(tracks, zone, times) -> {id: seconds}`
Seconds each object spent in the zone, all visits added up. The time between two sightings counts when the object was
inside at both.

```python
ims.time_in_zone(tracks, zone, times)      # {1: 4.2, 3: 0.8}
```

## Measure speed and area

A picture has no scale. Mark four or more points on flat ground whose real positions you know, such as the corners of a
crosswalk or a sheet of paper, and give both lists in the same order.

`ims.calibrate(points, metres) -> ndarray`
Returns the 3x3 matrix that turns pixels into metres on the ground. `points` are pixels, `metres` the real (x, y)
positions from any corner. No three points on one line. Put the marks around what you measure: outside them, small
mistakes grow fast. More than four marks is better.

```python
marks = [(420, 710), (980, 705), (760, 430), (560, 432)]
ground = ims.calibrate(marks, [(0, 0), (7, 0), (7, 20), (0, 20)])    # 7 m x 20 m
```

`ims.speed(tracks, calibration, times, size, window=1.5) -> {id: Speed}`
Speed in km/h of each tracked object on the calibrated ground. `size` is the (width, height) of the frames. `Speed` has
`frames`, `kmh` and `error` (plus or minus km/h, large means do not trust it), one item per sighting. The value is nan
where it cannot be known: seen too briefly, or cut off by the edge of the picture. `window` is the seconds around each
sighting used for the fit: longer shakes less, but reacts later.

```python
speeds = ims.speed(tracks, ground, times, size=image.size)
frames, kmh, error = speeds[1]
```

`ims.area(shape, calibration=None) -> float`
Area of a flat shape. `shape` is a polygon (list of (x, y) corners) or a mask as large as the picture (bool, or uint8
where 128 and above is inside). Square metres with `calibration`, pixels without.

```python
ims.area([(500, 600), (700, 600), (690, 520), (520, 520)], ground)    # about 17 square metres
ims.area(mask, ground)
```

- The camera must stand still and the ground must be flat. On a sloping road, speeds came out up to 9 km/h too low.
- These are estimates, not evidence against a driver. In tests on KITTI, the median error was 1.3 km/h within 20 m and
  1.8 km/h at 20 to 40 m. Beyond 40 m speeds were not reliable. One car that was hidden again and again came out at 76
  instead of 12 km/h, with a very large `error`: use `error` to drop bad values.
- A length measured 5% wrong makes speeds 5% wrong and areas 5% to 10% wrong.
- Lenses bend straight lines, so areas outside the marks can be 7% to 10% wrong.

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

`ims.draw(image, detections)`
Returns the image with boxes, labels, scores and ids (if any) drawn on it. A label has the same colour in every image.

`ims.split(labels, folder, shares=(0.8, 0.1, 0.1), seed=0) -> {"train", "val", "test"}`
Divides the labels at random, the same way every time. Copies of an image, even resized or recompressed, stay together.
Cropped or mirrored copies, and different frames of one video, do not. Classes are not balanced. With fewer than about 10
images, "val" or "test" can stay empty.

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

`ims.read_coco(path) -> {name: Detections}`
Reads the boxes of a COCO file. Score is 1 where the file has none. Boxes around a whole crowd (`iscrowd`) are left out.

```python
labels = ims.read_coco("review/corrected.json")
```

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

**The labels are a first draft. Let a person correct them before you train.** On 150 COCO photos, `annotate` found 70% of the
labelled objects, and 65% of its boxes were right. `to_review` flagged 104 of the 150 photos, and the other 46 still held
9 wrong boxes and 11 missed objects. Classes are numbered in alphabetical order, the same in all parts, so a new class can
change the numbers. The files were checked with the official COCO tools and with Datumaro, not in CVAT, Label Studio or a
training run.

## Model licences

The code is Apache 2.0. The models keep their own licences.

| Model | Used by | Licence |
|---|---|---|
| ISNet | `remove_background` (light) | Apache 2.0 |
| BiRefNet lite | `remove_background` (heavy) | MIT |
| BiRefNet lite 16-bit ([ONNX copy by onnx-community](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX)) | `remove_background(half=True)` | MIT |
| RF-DETR Nano, Large | `detect` | Apache 2.0 |
| YuNet | `detect_faces` | MIT |
| D-FINE nano for number plates ([by tinylens](https://huggingface.co/tinylens/license-plate-detector-small)) | `detect_plates` | Apache 2.0 |
| Freepik NSFW detector ([ONNX copy by doppeltilde](https://huggingface.co/doppeltilde/nsfw_image_detector-ONNX)) | `moderate` | MIT |
| CLIP ViT-B/32 ([ONNX copy by Xenova](https://huggingface.co/Xenova/clip-vit-base-patch32)) | `classify` (light) | MIT |
| SigLIP 2 base ([ONNX copy by onnx-community](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX)) | `classify` (heavy) | Apache 2.0 |
| PP-OCRv6 small detection and recognition, and its character list | `read_text` | Apache 2.0 |
| PP-OCRv5 Devanagari recognition, and its character list | `read_text(script="devanagari")` | Apache 2.0 |
| AdaFace IR50 WebFace4M ([ONNX conversion](https://huggingface.co/roshanmlds/adaface-ir50-webface4m-onnx)) | `match_face` | none given; follow WebFace4M's terms (research only) |
| Youtu ReID baseline (OpenCV Zoo) | `same_person` | Apache 2.0 |
| MI-GAN 512 Places2 pipeline | `erase` (light) | MIT |
| RealPLKSR x2, x4 ([ONNX copy by darktable](https://huggingface.co/darktable-org/upscale-realplksr-onnx)) | `upscale` | MIT |
| Big LaMa ([ONNX copy by Carve](https://huggingface.co/Carve/LaMa-ONNX)) | `erase` (heavy) | Apache 2.0 |

ISNet and BiRefNet were trained on data that includes sets licensed for non-commercial use only (DIS5K). BiRefNet's author
[considers commercial use of the weights allowed](https://github.com/ZhengPeng7/BiRefNet#commercial-use-of-the-released-weights),
and says that is not legal advice. Check this for your own case before selling a product built on either model.

AdaFace's authors give no licence for its weights and ask users to follow the licence of the training data,
WebFace4M, which allows non-commercial research only. Youtu ReID is labelled Apache 2.0 but was trained on Market-1501,
DukeMTMC, CUHK03 and MSMT17, which are research sets; Duke withdrew DukeMTMC in 2019 over the consent of the people
filmed. Check both before using these functions in a product.

LaMa's code is Apache 2.0. Whether that also covers its weights, which were trained on Places2 (a dataset for research
and education), [has been asked but not answered](https://github.com/advimman/lama/issues/376). MI-GAN's authors
[confirmed that MIT covers their weights](https://github.com/Picsart-AI-Research/MI-GAN/issues/25).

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
