"""Hide parts of an image."""
import numpy as np
from PIL import Image

from .image import ImageInput, load, to_rgb

_STYLES = {"blur": Image.Resampling.BICUBIC, "pixelate": Image.Resampling.NEAREST, "solid": None}


def blur(image: ImageInput, boxes: np.ndarray, style: str = "blur", margin: float = 0.1) -> Image.Image:
    """Hide the boxes (left, top, right, bottom), such as `detect_faces(image).boxes`.

    `style` is "blur", "pixelate" or "solid" (black). `margin` grows each box by that share of its size per side.
    """
    if style not in _STYLES:
        raise ValueError(f"style must be one of {list(_STYLES)}, not {style!r}")
    result = to_rgb(load(image))
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    grow = np.tile((boxes[:, 2:] - boxes[:, :2]) * margin, 2) * (-1, -1, 1, 1)
    limits = np.tile(result.size, 2)
    edges = np.hstack([np.floor((boxes + grow)[:, :2]), np.ceil((boxes + grow)[:, 2:])]).clip(0, limits).astype(int)
    for left, top, right, bottom in edges.tolist():
        if right <= left or bottom <= top:
            continue
        size = (right - left, bottom - top)
        if style == "solid":
            result.paste("black", (left, top, right, bottom))
            continue
        # Keep only a few average colours, so the original cannot be sharpened back.
        cell = max(1, max(size) / 8)
        few = result.crop((left, top, right, bottom)).resize(
            (max(1, round(size[0] / cell)), max(1, round(size[1] / cell))), Image.Resampling.BOX
        )
        result.paste(few.resize(size, _STYLES[style]), (left, top))
    return result
