"""Hide parts of an image or a video."""

from collections.abc import Callable, Iterator
from os import PathLike

import numpy as np
from PIL import Image

from .image import ImageInput, load, to_rgb
from .inpaint import _grow
from .video import read_video

_AROUND = 5  # frames before and after whose boxes a frame also hides: a detector misses faces in some frames
_STYLES = {"blur": Image.Resampling.BICUBIC, "pixelate": Image.Resampling.NEAREST, "solid": None}


def blur(
    image: ImageInput, boxes: np.ndarray, style: str = "blur", margin: float = 0.1, masks: np.ndarray | None = None
) -> Image.Image:
    """Hide the boxes (left, top, right, bottom), such as `detect_faces(image).boxes`.

    `style` is "blur", "pixelate" or "solid" (black). `margin` grows each box by that share of its size per side.
    With `masks`, one per box as `segment` gives them, only the object is hidden, grown by `margin` of its shorter side.
    """
    if style not in _STYLES:
        raise ValueError(f"style must be one of {list(_STYLES)}, not {style!r}")
    result = to_rgb(load(image))
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    grow = np.tile((boxes[:, 2:] - boxes[:, :2]) * margin, 2) * (-1, -1, 1, 1)
    if masks is not None and np.shape(masks) != (len(boxes), result.height, result.width):
        raise ValueError(f"masks must be {(len(boxes), result.height, result.width)}, not {np.shape(masks)}")
    limits = np.tile(result.size, 2)
    edges = np.hstack([np.floor((boxes + grow)[:, :2]), np.ceil((boxes + grow)[:, 2:])]).clip(0, limits).astype(int)
    for number, (left, top, right, bottom) in enumerate(edges.tolist()):
        if right <= left or bottom <= top:
            continue
        size = (right - left, bottom - top)
        only = None
        if masks is not None:
            shape = np.asarray(masks[number], bool)[top:bottom, left:right]
            only = Image.fromarray(_grow(shape, round(grow[number, 2:].min())))
        if style == "solid":
            result.paste("black", (left, top, right, bottom), only)
            continue
        # Keep only a few average colours, so the original cannot be sharpened back.
        cell = max(1, max(size) / 8)
        few = result.crop((left, top, right, bottom)).resize(
            (max(1, round(size[0] / cell)), max(1, round(size[1] / cell))), Image.Resampling.BOX
        )
        result.paste(few.resize(size, _STYLES[style]), (left, top), only)
    return result


def blur_video(
    path: str | PathLike, find: Callable[[Image.Image], np.ndarray], style: str = "blur"
) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds, image) of the video with hidden what `find(image)` gives boxes for, for `write_video`.

    Each frame also hides what was found in the 5 frames before and after it. What is never found stays visible, so
    watch the result. Reads the file twice and keeps only the boxes in between.
    """
    found = [find(image) for _, image in read_video(path)]
    for number, (seconds, image) in enumerate(read_video(path)):
        yield seconds, blur(image, np.concatenate(found[max(number - _AROUND, 0) : number + _AROUND + 1]), style)
