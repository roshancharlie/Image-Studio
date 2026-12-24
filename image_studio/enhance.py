"""Make an image larger with a model that draws fine detail instead of blur."""

import numpy as np
from PIL import Image

from .image import ImageInput, load_rgb
from .models import session

_MODELS = {2: ("plksr-x2", 512), 4: ("plksr-x4", 256)}  # scale: the model and the one tile size it accepts
_OVERLAP, _DROP = 32, 8  # input pixels neighbouring tiles share, and how many at each shared edge are ignored


def upscale(image: ImageInput, scale: int = 2) -> Image.Image:
    """Make the image 2 or 4 times larger with RealPLKSR. Large images go in overlapping tiles blended without seams."""
    if scale not in _MODELS:
        raise ValueError(f"scale must be 2 or 4, not {scale!r}")
    name, side = _MODELS[scale]
    photo = np.asarray(load_rgb(image), np.float32) / 255
    height, width = photo.shape[:2]
    padded = np.pad(photo, ((0, max(side - height, 0)), (0, max(side - width, 0)), (0, 0)), mode="reflect")
    rows, columns = padded.shape[:2]
    total = np.zeros((rows * scale, columns * scale, 3), np.float32)
    weights = np.zeros((rows * scale, columns * scale, 1), np.float32)
    net = session(name)
    for top in _starts(rows, side):
        for left in _starts(columns, side):
            tile = padded[top : top + side, left : left + side].transpose(2, 0, 1)[None]
            out = net.run(None, {"input": np.ascontiguousarray(tile)})[0][0].transpose(1, 2, 0)
            weight = np.outer(
                _fade(side * scale, top > 0, top + side < rows, scale),
                _fade(side * scale, left > 0, left + side < columns, scale),
            )[..., None]
            area = np.s_[top * scale : (top + side) * scale, left * scale : (left + side) * scale]
            total[area] += out * weight
            weights[area] += weight
    result = (total / weights)[: height * scale, : width * scale]
    for channel in range(3):  # the model shifts colours a little: take off what it changed in each input pixel
        colours = result[..., channel]
        shrunk = colours.reshape(height, scale, width, scale).mean((1, 3))
        change = Image.fromarray(shrunk - photo[..., channel])
        colours -= np.asarray(change.resize((width * scale, height * scale), Image.Resampling.BICUBIC))
    return Image.fromarray((np.clip(result, 0, 1) * 255).round().astype(np.uint8))


def _starts(length: int, side: int, overlap: int = _OVERLAP) -> list[int]:
    """Where tiles begin along one side, so that neighbours share at least `overlap` pixels and the last one ends at
    the edge."""
    if length <= side:
        return [0]
    return list(range(0, length - side, side - overlap)) + [length - side]


def _fade(size: int, before: bool, after: bool, scale: int) -> np.ndarray:
    """A tile's weight along one side: 1, but at an edge shared with a neighbour 0 for the outer _DROP pixels, which
    see the least around them, then a smooth rise over the next half overlap (as chaiNNer blends tiles)."""
    weight = np.ones(size, np.float32)
    drop, rise = _DROP * scale, _OVERLAP // 2 * scale
    curve = np.sin(np.linspace(0, np.pi / 2, rise + 2)[1:-1]).astype(np.float32) ** 2
    if before:
        weight[:drop], weight[drop : drop + rise] = 0, curve
    if after:
        weight[size - drop :], weight[size - drop - rise : size - drop] = 0, curve[::-1]
    return weight
