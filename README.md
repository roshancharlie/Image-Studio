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

## Develop

```
pip install -e ".[cpu,dev]"
pytest
```

The tests need no network and no model files.
