# Image Studio

Image tools as plain Python functions, with a light and a heavy option for each model.

## Install

Needs Python 3.11 or newer. From a clone of this repository:

```
pip install ".[cpu]"
```

There is also a `gpu` extra for NVIDIA cards, which has not been tested yet. Install one of the two, never both.

## Remove a background

```python
import image_studio as ims

ims.remove_background("photo.jpg").save("cutout.png")
ims.remove_background("photo.jpg", background="white").save("on-white.jpg")
ims.remove_background("photo.jpg", quality="heavy").save("cutout.png")
```

The image can be a path, encoded bytes, a PIL image, or a uint8 RGB numpy array. OpenCV arrays are BGR, so flip them
first: `array[..., ::-1]`.

| quality | Model | Download | Time per image | Peak memory |
|---|---|---|---|---|
| `light` (default) | ISNet | 179 MB | about 1 s | about 1 GB |
| `heavy` | BiRefNet lite | 224 MB | 6 to 39 s | about 6.6 GB |

Measured on one laptop CPU with 24 threads, on four photos. `heavy` gives cleaner edges, but needs that much memory free.

Models download on first use to `~/.cache/image-studio`, are checked against a fixed SHA-256, and work offline after
that. An interrupted download continues on the next call.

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
