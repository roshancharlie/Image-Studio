"""Open any supported input as an upright PIL image."""
import io
from os import PathLike

import numpy as np
from PIL import Image, ImageOps

ImageInput = str | PathLike | bytes | Image.Image | np.ndarray


def load(image: ImageInput) -> Image.Image:
    """Accepts a path, encoded bytes, a PIL image, or a uint8 RGB array (OpenCV arrays are BGR: flip them first)."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image)
    with Image.open(io.BytesIO(image) if isinstance(image, bytes) else image) as opened:
        return ImageOps.exif_transpose(opened)
