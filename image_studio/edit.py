"""Save, colour and watermark images. Resize, crop and rotate are Pillow's own methods on `load(image)`."""

import io
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from .image import ImageInput, flatten, load, text_image, to_rgb

_POSITIONS = {
    "top-left": (0, 0),
    "top-right": (1, 0),
    "center": (0.5, 0.5),
    "bottom-left": (0, 1),
    "bottom-right": (1, 1),
}
_MIN_QUALITY = 10  # max_bytes goes no lower: the picture is visibly damaged by then


def encode(image: ImageInput, format: str, quality: int = 85, max_bytes: int | None = None) -> bytes:
    """Encode as "jpeg", "png", "webp", "avif"..., without GPS, camera details, comments or any other metadata.

    Colours are converted to sRGB. JPEG has no transparency, so transparent images get a white background.
    With `max_bytes`, JPEG, WebP and AVIF get about the highest quality up to `quality` that fits, or a ValueError. The
    picture is never resized.
    """
    format = "JPEG" if format.upper() == "JPG" else format.upper()
    pixels = to_rgb(load(image))
    if format == "JPEG":
        pixels = flatten(pixels)

    def at(quality: int, **options: bool) -> bytes:
        buffer = io.BytesIO()
        pixels.save(buffer, format, quality=quality, **options)
        return buffer.getvalue()

    smaller = {"progressive": True} if format == "JPEG" else {}  # the same pixels in about 6% fewer bytes
    if max_bytes is None:
        return at(quality, **smaller)
    data = at(quality)
    fits = len(data) <= max_bytes
    if not fits and format not in ("JPEG", "WEBP", "AVIF"):  # Pillow silently ignores `quality` for most other formats
        raise ValueError(
            f"{format} takes {len(data)} bytes, over max_bytes={max_bytes}, and has no quality to lower: "
            "use JPEG, WebP or AVIF, or a smaller picture"
        )
    # Binary search. Size can dip a little as quality rises, so keep the bytes that fit instead of encoding again.
    lowest = min(_MIN_QUALITY, quality)
    best, low, high = (data, quality + 1, quality) if fits else (None, lowest, quality - 1)
    while low <= high:
        middle = (low + high) // 2
        data = at(middle)
        if len(data) <= max_bytes:
            best, low = data, middle + 1
        else:
            high = middle - 1
    if smaller:  # only now, because it takes 5 times as long
        data = at(max(lowest, low - 1), **smaller)
        if len(data) <= max_bytes:
            return data
    if best is None:  # every try was too large, so the last one was at the lowest quality
        raise ValueError(
            f"{format} still takes {len(data)} bytes at quality {lowest}, over max_bytes={max_bytes}: "
            "use a smaller picture"
        )
    return best


def save(image: ImageInput, path: str | PathLike, quality: int = 85, max_bytes: int | None = None) -> None:
    """Write the image in the format its file extension names. See `encode`."""
    extension = Path(path).suffix.lower()
    formats = Image.registered_extensions()
    if extension not in formats:
        raise ValueError(f"unknown image extension {extension!r} in {str(path)!r}")
    # Encode first: a failure must not leave a half-written file over the original.
    Path(path).write_bytes(encode(image, formats[extension], quality, max_bytes))


def adjust(
    image: ImageInput, brightness: float = 1, contrast: float = 1, saturation: float = 1, sharpness: float = 1
) -> Image.Image:
    """Change the look. 1 keeps a property as it is, 0 removes it, 2 doubles it."""
    result = to_rgb(load(image))
    result = ImageEnhance.Brightness(result).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)
    result = ImageEnhance.Color(result).enhance(saturation)
    return ImageEnhance.Sharpness(result).enhance(sharpness)


def trim(image: ImageInput, tolerance: int = 20) -> Image.Image:
    """Cut off a border of one colour, or a transparent one.

    `tolerance` is how far, of 255, the border may differ from its colour. Without a transparent corner, the picture
    comes back whole if its corners differ by more than that. So does one that is all one colour.
    """
    photo = to_rgb(load(image))
    right, bottom = photo.width - 1, photo.height - 1
    corners = np.array([photo.getpixel(corner) for corner in ((0, 0), (right, 0), (0, bottom), (right, bottom))])
    if photo.mode == "RGBA" and corners[:, 3].min() <= tolerance:  # transparent pixels can have any colour
        difference = photo.getchannel("A")
    elif np.ptp(corners, axis=0).max() > tolerance:
        return photo
    else:
        colour = tuple(np.median(corners, axis=0).round().astype(int).tolist())
        bands = ImageChops.difference(photo, Image.new(photo.mode, photo.size, colour)).split()
        difference = bands[0]
        for band in bands[1:]:
            difference = ImageChops.lighter(difference, band)
    difference = difference.filter(ImageFilter.MedianFilter(3))  # single specks are not content
    return photo.crop(difference.point(lambda value: 255 * (value > tolerance)).getbbox())  # None: the whole picture


def watermark(
    image: ImageInput,
    text: str | None = None,
    logo: ImageInput | None = None,
    position: str = "bottom-right",
    opacity: float = 0.5,
    size: float = 0.3,
    font: str | PathLike | None = None,
) -> Image.Image:
    """Put a text or a logo on the image. `size` is the largest share of the width and height it may take.

    The built-in font covers Latin letters only: pass a .ttf file as `font` for other scripts.
    """
    if (text is None) == (logo is None):
        raise ValueError("give either text or logo")
    if position not in _POSITIONS:
        raise ValueError(f"position must be one of {list(_POSITIONS)}, not {position!r}")
    photo = to_rgb(load(image))
    box = (max(1, round(photo.width * size)), max(1, round(photo.height * size)))
    if logo is None:
        mark = text_image(text, box, font)
    else:
        mark = ImageOps.contain(to_rgb(load(logo)).convert("RGBA"), box)
    mark.putalpha(mark.getchannel("A").point(lambda alpha: round(alpha * opacity)))

    margin = min(photo.size) // 50
    x, y = (
        margin + round((outer - inner - 2 * margin) * share)
        for outer, inner, share in zip(photo.size, mark.size, _POSITIONS[position])
    )
    result = photo.convert("RGBA")
    result.alpha_composite(mark, (max(0, x), max(0, y)))
    return result.convert(photo.mode)
