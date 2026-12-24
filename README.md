# Image Studio

A Python library for everyday work on photos and videos: remove backgrounds, find and blur faces, read text, count
objects and make training labels. Each job is one function, and the models run on your own computer.

[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

![A drawn bottle on a table, the same bottle with the background removed, and two ads made from it: a square one and a
tall story with the words FRESH LIME](docs/pictures/product.jpg)

The code is Apache 2.0. **The models keep their own licences, and not all are free for commercial use**:
read [Licences](#licences) before you build a product.

## Install

Needs Python 3.11 or newer and [git](https://git-scm.com/downloads). The package is not on PyPI, so install it from
GitHub:

```
pip install "image-studio[cpu] @ git+https://github.com/roshancharlie/Image-Studio"
```

The part in square brackets picks the extras:

- `cpu`: onnxruntime, for everything that uses a model.
- `gpu`: onnxruntime-gpu with CUDA and cuDNN, for NVIDIA cards. Install `cpu` or `gpu`, never both.
- `video`: PyAV, for reading and writing video, as in `[cpu,video]`.

The edit and quality functions need no extra. On an NVIDIA card (driver 580 or newer):

```
pip uninstall -y onnxruntime
pip install "image-studio[gpu] @ git+https://github.com/roshancharlie/Image-Studio"
```

Details and measured speed-ups are in [Install and GPU](docs/install.md#nvidia-gpu).

## First run

This draws its own picture, so you need no file. The first run downloads the text models (32 MB).

```python
import image_studio as ims
from PIL import Image, ImageDraw, ImageFont

page = Image.new("RGB", (600, 160), "white")
ImageDraw.Draw(page).text((40, 50), "Hello from Image Studio", "black", ImageFont.load_default(40))
print(ims.read_text(page).texts)  # ['Hello from Image Studio']
```

The same function on a drawn receipt:

![A drawn shop receipt with a box around each line of text, next to the list of lines that read_text returned: the
shop name, date, four items with prices, the total and Thank you](docs/pictures/text.jpg)

Then try your own photos:

```python
import image_studio as ims

ims.remove_background("photo.jpg", background="white").save("on-white.jpg")
found = ims.detect("street.jpg", classes="person")
for label, score, box in zip(found.labels, found.scores, found.boxes):
    print(label, score, box)
```

Functions that take an image accept a path, encoded bytes, a PIL image or a uint8 RGB numpy array. OpenCV
arrays are BGR: flip them first with `array[..., ::-1]`. Models download on first use, are checked against a fixed
SHA-256, and work offline after that. Only `match_face` needs a free
[Hugging Face login](docs/install.md#models-that-need-a-hugging-face-login).

## Command line

The most used functions also work on one photo, a folder or a video without Python:

```
image-studio blur photos safe --faces --plates
image-studio remove-background photos cutouts
image-studio convert iphone-exports jpegs --to jpg --max-bytes 500000
image-studio check photos
```

Check blurred results before you publish them: faces and plates get missed. All commands and options are in
[Command line](docs/command-line.md).

## Features

| Task | Functions | Docs |
|---|---|---|
| Load and save | `load`, `save`, `encode` | [Load, edit and save](docs/images.md#load-edit-and-save) |
| Edit | `adjust`, `trim`, `watermark` | [Load, edit and save](docs/images.md#load-edit-and-save) |
| Remove a background | `remove_background` | [Remove a background](docs/images.md#remove-a-background) |
| Erase objects | `erase` | [Erase objects](docs/images.md#erase-objects) |
| Upscale 2x or 4x | `upscale` | [Upscale](docs/images.md#upscale) |
| Lay out ads | `make_ad` | [Make ads](docs/images.md#make-ads) |
| Check quality, find copies | `check_folder`, `sharpness`, `exposure`, `find_duplicates` | [Check quality](docs/images.md#check-quality) |
| Detect objects, faces, plates | `detect`, `detect_faces`, `detect_plates` | [Detect](docs/detection.md#detect-objects-and-faces) |
| Find anything by name | `find` | [Detect](docs/detection.md#detect-objects-and-faces) |
| Outline objects | `segment` | [Detect](docs/detection.md#detect-objects-and-faces) |
| Hide faces, plates or objects | `blur` | [Detect](docs/detection.md#detect-objects-and-faces) |
| Match faces (research only) | `match_face` | [Match faces and people](docs/detection.md#match-faces-and-people) |
| Match whole people | `same_person` | [Match faces and people](docs/detection.md#match-faces-and-people) |
| Moderate sexual content | `moderate` | [Moderate](docs/detection.md#moderate-sexual-content) |
| Classify images and scenes | `classify`, `scenes` | [Classify images](docs/detection.md#classify-images) |
| Read text | `read_text` | [Read text](docs/text-and-labels.md#read-text) |
| Hide faces in a video | `blur_video`, `image-studio blur` | [Video](docs/video.md#hide-faces-in-a-video) |
| Make a wide video vertical | `reframe`, `write_video` | [Reframe](docs/video.md#make-a-wide-video-vertical) |
| Read and track video | `read_video`, `track` | [Video](docs/video.md#read-video-track-count) |
| Count and time objects | `paths`, `crossings`, `count_crossings`, `in_zone`, `time_in_zone`, `heatmap` | [Video](docs/video.md#read-video-track-count) |
| Measure speed and area | `calibrate`, `speed`, `area`, `camera_shift` | [Speed and area](docs/video.md#measure-speed-and-area) |
| Label images | `annotate`, `to_review`, `check_labels`, `draw`, `compare`, `split` | [Labels](docs/text-and-labels.md#label-images-for-training) |
| Edit photos or a video without Python | `image-studio` command | [Command line](docs/command-line.md) |
| COCO and YOLO files | `write_coco`, `read_coco`, `write_yolo`, `read_yolo` | [Labels](docs/text-and-labels.md#label-images-for-training) |

## Examples

Blur faces:

```python
faces = ims.detect_faces("street.jpg")
ims.blur("street.jpg", faces.boxes, style="pixelate").save("safe.jpg")
```

Read text:

```python
found = ims.read_text("receipt.jpg")
print("\n".join(found.texts))
```

Count people crossing a line in a video (needs the `cpu` and `video` extras):

```python
frames = ims.read_video("street.mp4", fps=10)
found = (ims.detect(image, "person", min_score=0.1) for _, image in frames)
entered, exited = ims.count_crossings(ims.track(found), (0, 400), (1280, 400))
```

Turn a wide video into a vertical one that follows the people in it, with its sound:

```python
ims.write_video("tall.mp4", ims.reframe("wide.mp4", size=(1080, 1920)), sound="wide.mp4")
```

Make a YOLO dataset from a folder of photos. Correct the labels before you train:

```python
labels = ims.annotate("photos", classes=["person", "dog"])
print(ims.to_review(labels))                                   # the images to check first
ims.write_coco({"all": labels}, "photos", "review")            # correct review/all.json in CVAT or Label Studio
labels = ims.read_coco("review/corrected.json")                # the file you saved after correcting
ims.write_yolo(ims.split(labels, "photos"), "photos", "dataset")
```

## Known limits

- **Number plates get missed**, so check every photo before you publish it. On Nepali motorbikes only 10% of plates
  were hidden ([measured rates](docs/detection.md#detect-objects-and-faces)).
- **`read_text` can mix up the order on a tilted page**, such as giving a price before its item. Check rows you pair up.
- No detector finds everything. Small or hidden objects are missed most often.
- **Labels are a first draft.** On 150 COCO photos, `annotate` found 70% of the labelled objects, and 65% of its boxes
  were right.
- **Speeds are estimates**, not evidence against a driver. The camera must stand still and the ground must be flat.
- `moderate` rates sexual content only, not violence, gore or hate symbols.
- **`reframe` picks people, not the story.** In wide shots of many small people a plain centre crop can be better.
- Face recognition is biometric data, which laws such as the GDPR restrict. Collect gallery photos only with consent.

## Documentation

- [Install and GPU](docs/install.md)
- [Images](docs/images.md): edit, backgrounds, erase, upscale, ads, quality
- [Detection and people](docs/detection.md): detect, blur, match, moderate, classify
- [Video, tracking and measurement](docs/video.md)
- [Text and labels](docs/text-and-labels.md)
- [Model licences](docs/licences.md)
- [Examples](examples/README.md): scripts to run and change

## Tests and problems

```
git clone https://github.com/roshancharlie/Image-Studio
cd Image-Studio
pip install -e ".[cpu,dev]"
pytest
```

The tests need no network and no model files.

Found a bug or a wrong result? [Open an issue](https://github.com/roshancharlie/Image-Studio/issues) with your system,
Python version, the call you made and the full error. Do not attach private photos: issues are public.

## Licences

The code is [Apache 2.0](LICENSE). Each model keeps its own licence; the full table is in
[Model licences](docs/licences.md). **Check these before you use them in a product:**

- **`match_face` is for non-commercial research only.** It uses [AdaFace](https://github.com/mk-minchul/AdaFace) by
  Minchul Kim, Anil K. Jain and Xiaoming Liu, converted to ONNX by us. Commercial use needs a
  [licence from Michigan State University](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE).
- `remove_background`, and `make_ad` when it cuts out a product: ISNet and BiRefNet were trained on data that includes
  sets licensed for non-commercial use only (DIS5K).
- `same_person`: Youtu ReID is labelled Apache 2.0 but was trained on research sets, one of them withdrawn.
- `erase(quality="heavy")`: whether LaMa's Apache 2.0 licence covers its weights has been asked but not answered.
- The `video` extra: PyAV's ready-made packages contain FFmpeg (LGPL) with x264 and x265, which are GPL or paid.

This is not legal advice.
