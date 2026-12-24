# Detection and people

All examples use `import image_studio as ims`.
See [what a function accepts](install.md#models-and-inputs). Back to the [README](../README.md).

## Detect objects and faces

`ims.detect(image, classes=None, quality="light", min_score=0.5, sliced=False) -> Detections`
Finds the 80 COCO classes, such as person, car, dog or laptop. `classes` is a name or a list of names to keep. `quality`
is "light" (RF-DETR Nano) or "heavy" (RF-DETR Large). Lower `min_score` finds more objects and more mistakes.

`Detections` has `boxes` (n x 4 array: left, top, right, bottom in pixels of the upright image), `scores`, `labels`,
`ids` (None unless the frames went through `track`) and `masks` (None unless made by `segment`). Item i of each field
describes object i, best score first.

```python
found = ims.detect("street.jpg", classes="person", min_score=0.4)
for label, score, box in zip(found.labels, found.scores, found.boxes):
    print(label, score, box)
```

`sliced=True` finds small objects in large photos. The model shrinks every photo to 384 pixels (heavy: 704), so small
things vanish. Sliced, it also looks at overlapping pieces of 640 x 640 pixels and joins the results.

```python
found = ims.detect("crowd.jpg", classes=["person", "car"], quality="heavy", sliced=True)
```

Tested on 4 images of 2560 x 2560 pixels, each joined from 16 COCO photos. Small is under 32 x 32 pixels, large over
96 x 96:

| Detector | Small found | Medium found | Large found | Boxes right | Laptop CPU |
|---|---|---|---|---|---|
| Light | 0% | 1% | 28% | 92% | 0.5 s |
| Heavy | 0% | 8% | 46% | 88% | 0.9 s |
| Light, sliced | 16% | 57% | 82% | 85% | 4 s |
| Heavy, sliced | 34% | 71% | 86% | 85% | 11 s |

- **Name the classes you want.** On 12 phone photos of vehicles, light sliced added 11 boxes. The 4 right ones were
  people and vehicles; the other 7 were things like leaves taken for bananas.
- Pieces overlap by 128 pixels. A larger object can be cut by every piece, and is then found only if the look at the
  whole photo finds it.
- Photos up to 640 pixels are not sliced. For photos not much larger, `quality="heavy"` is as good and faster.
- The time grows with the photo: 12 megapixels take about 8 s with light.

`ims.segment(image, classes=None, min_score=0.5) -> Detections`
Finds the same 80 classes with RF-DETR-Seg Nano (123 MB) and also gives the outline of each object. `masks` is an array
of True and False, n x height x width, in pixels of the upright image. `write_coco` saves them
([Labels](text-and-labels.md#label-images-for-training)).

```python
photo = ims.load("street.jpg")
people = ims.segment(photo, "person")
ims.blur(photo, people.boxes, masks=people.masks).save("hidden.jpg")       # hides the people, not what is around them
grow = max(4, max(photo.size) // 150)                                      # rough outlines need a wider margin
ims.erase(photo, people.masks.any(axis=0), grow=grow).save("empty.jpg")
```

On 70 COCO photos with 470 objects it found as many as `detect` (56% each) and 90% of its boxes were right (`detect`
light: 86%). For the objects it found, the outlines overlap the true ones by 81% on average, and by 66% for objects
smaller than 32 x 32 pixels.

- **The outlines are rough:** the model draws them on 78 x 78 cells, so one cell is about 50 pixels wide on a 4000 pixel
  photo. On average 12% of a found object lies outside its outline. Growing it by half a cell, as above, leaves out 3%,
  but also takes in background worth 45% of the object.
- If privacy matters, hide the boxes and not the masks.
- Things carried or worn, such as ski poles or bags, are often not part of the outline of the person.
- Every mask is as large as the photo: 20 objects on a 12-megapixel photo take about 240 MB.

`ims.find(image, names, min_score=0.5) -> Detections`
Finds anything you can name in English, also outside the 80 classes, with Grounding DINO tiny (204 MB). `names` is a
name or a list of names, and the labels are the names you gave.

```python
found = ims.find("street.jpg", ["helmet", "number plate"])
ims.blur("street.jpg", found.boxes).save("safe.jpg")
```

| Test at `min_score` 0.5 | Boxes right | Found |
|---|---|---|
| 20 COCO photos, objects over 32 x 32 pixels | 95% | 58% |
| 32 photos with number plates, asked for "number plate" | 91% | 75% |

- **It goes by the main word.** "Blue car" marked a black scooter, "green jacket" a red one, and "car logo" the whole
  car. A name that is not in the photo can mark something else. Check the results.
- Each name takes its own run: about 2.5 s on a laptop CPU, up to 7 s when it is busy. It always runs on the CPU.
- For the 80 classes `detect` is much faster, and `quality="heavy"` finds more.
- Lower `min_score` finds more and is wrong more often: at 0.3, 60% of the boxes were right.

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
| Parking cameras, mostly Vietnamese (294 photos) | 90% |
| Open Images (300 photos with plates) | 83%; under 32 pixels wide: 46% |
| Indian vehicles (47 photos) | 77% |
| Nepali vehicles (131 photos) | 29%; on motorbikes: 10% |

The model was trained on other Open Images photos, so that row flatters it. In 300 photos without plates it marked 97
things, mostly headlights, displays and signs. A `min_score` of 0.2 hides 1 to 6 points more plates, and marks almost
twice as many wrong things.

Long curved plates on the front of motorbikes are missed most. If you know that the photos show vehicles, ask `find` as
well. That took 118 Nepali photos from 28% to 60% hidden, and 41 Indian ones from 78% to 93%:

```python
import numpy as np

photo = ims.load("street.jpg")
boxes = [ims.detect_plates(photo).boxes, ims.find(photo, "number plate").boxes]
ims.blur(photo, np.concatenate(boxes)).save("safe.jpg")
```

It takes a few seconds per photo. `detect_plates` does not do this by itself, because in photos without plates `find`
marked about one more thing in every 2 to 3 photos, such as signs, displays and whole cars. On Open Images and parking
cameras it hid only 1 to 2 points more.

Hiding all writing on motorbikes instead does as much for the Nepali photos (59%), and both together reach 72%. It also
hides brand names and stickers, and adds about 1.5 boxes per photo:

```python
import numpy as np

photo = ims.load("street.jpg")
boxes = [ims.detect_plates(photo).boxes]
for left, top, right, bottom in ims.detect(photo, classes="motorcycle", min_score=0.3).boxes.round():
    lines = ims.read_text(photo.crop((left, top, right, bottom)), min_score=0).boxes
    boxes.append(np.hstack([lines.min(axis=1), lines.max(axis=1)]) + [left, top, left, top])
ims.blur(photo, np.concatenate(boxes)).save("safe.jpg")
```

`ims.blur(image, boxes, style="blur", margin=0.1, masks=None)`
Hides the boxes. `style` is "blur", "pixelate" or "solid" (black). `margin` grows each box by that share of its size on
every side. Only a few average colours of each box are kept and the result has no metadata, so the original cannot be
sharpened back. "solid" hides the most. With `masks`, one per box as `segment` gives them, only the object is hidden,
grown by `margin` of the shorter side of its box.

```python
ims.blur("street.jpg", faces.boxes, style="pixelate").save("safe.jpg")
```

**To hide people also from behind, hide the whole person.** `detect_faces` finds faces, not heads:

```python
photo = ims.load("street.jpg")
people = ims.detect(photo, "person", quality="heavy", min_score=0.4)
ims.blur(photo, people.boxes, style="solid").save("safe.jpg")
```

On 60 photos with 193 heads this hid 98% of the heads (at least 90% of each head), and 53 of the 55 seen from behind.
Blurring the boxes of `detect_faces` hid 6%, as they cover the face and not the whole head. With `quality="light"` and
`min_score=0.3` it was 95%, in about a quarter of the time. It hides much more of the picture: 15% of a typical photo,
against under 1%. Very small people are still missed, so look at every photo before you publish it. Most of these photos
were chosen because `detect` found people in them, so expect less on others.

**To hide text, such as a card number, use "solid" and spare room around it.** A blur keeps average colours: in our test
they named a hidden digit every time when the font and place were known. JPEG also spreads a mark over its block of 8x8
pixels (16x16 for colour), past a tight box, and saving does not remove that. So add 8 pixels on every side of black
text and 16 of coloured text: `ims.blur(photo, boxes + (-16, -16, 16, 16), style="solid")`. With less, the pixels
outside the box still told digits apart.

- No detector finds everything. If privacy matters, let a person check the result before you publish.
- Small or hidden objects are missed most often.
- An object outside the 80 classes can get the nearest name.

## Match faces and people

`ims.match_face(image, gallery, min_score=0.6) -> Detections`
The first use needs a [Hugging Face login](install.md#models-that-need-a-hugging-face-login).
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
- Nude art and breastfeeding are flagged, also as "high". So are some sport and massage photos. Let a person decide
  before you remove something or block someone.
- It was not tested on explicit images. How much it catches rests on
  [Freepik's own test](https://huggingface.co/Freepik/nsfw_image_detector#model-performance-comparison), measured on the
  original model. This library uses a 16-bit ONNX copy.

## Classify images

`ims.classify(image, labels, quality="light") -> dict[str, float]`
Scores each label you write against the image and returns them best first. The scores add up to 1, so the labels
compete: include every answer you would accept, and a catch-all such as "something else" if the image may fit none.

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

To search a folder by a description, score it against "something else" on every photo:

```python
from pathlib import Path

text = "a dog on a beach"
scores = {path: ims.classify(path, [text, "something else"])[text] for path in Path("photos").rglob("*.jpg")}
for path in sorted(scores, key=scores.get, reverse=True)[:5]:
    print(f"{scores[path]:.2f}", path)
```

- Among 864 photos, the one described came first for 14 of 15 descriptions with light and for all 15 with heavy.
- The best photos are listed even if none fits: "a giraffe" scored 0.88 where no giraffe was found.
- Every search looks at all the photos again: about 0.1 s each with light, 0.2 s for 12 megapixels.
- A damaged photo stops it; `ims.check_folder` finds those first.

`ims.scenes(frames, labels, quality="light", every=1.0) -> list[Scene(start, end, scores)]`
Splits a video into scenes at hard cuts and classifies each scene. `frames` are (seconds, image) pairs: pass every
frame, as `read_video` gives them without `fps`, because cuts are found between neighbouring frames. One frame per
`every` seconds of each scene is classified, and the scores are averaged. `start` and `end` are the times of its first
and last frame.

```python
for scene in ims.scenes(ims.read_video("holiday.mp4"), ["beach", "city street", "restaurant", "hotel room"]):
    print(f"{scene.start:6.1f} to {scene.end:6.1f} s", next(iter(scene.scores)))
```

- Only hard cuts are found. Fades and dissolves are usually not split, and a scene shorter than 0.5 s joins the next.
- A change of frame size counts as a cut, so joined clips of different sizes are split where they meet.
