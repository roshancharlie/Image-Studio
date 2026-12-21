"""Open any supported input, and bring it to plain sRGB."""
import io
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps

ImageInput = str | PathLike | bytes | Image.Image | np.ndarray

# HEIC cannot be opened, but is listed so that such photos are reported and not silently missed.
_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def load(image: ImageInput) -> Image.Image:
    """Accepts a path, encoded bytes, a PIL image, or a uint8 RGB array (OpenCV arrays are BGR: flip them first)."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image)
    with Image.open(io.BytesIO(image) if isinstance(image, bytes) else image) as opened:
        return ImageOps.exif_transpose(opened)


def image_names(folder: str | PathLike) -> list[str]:
    """The images in a folder and its subfolders, as paths within it, with "/" on every system."""
    names = sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.suffix.lower() in _EXTENSIONS)
    if not names:
        raise ValueError(f"no images in {str(folder)!r}")
    return names


def upright_size(path: str | PathLike) -> tuple[int, int]:
    """The same as `load(path).size`, without decoding the pixels."""
    with Image.open(path) as image:
        turned = image.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
        return image.size[::-1] if turned else image.size


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert to 8-bit sRGB (RGBA when it has transparency) and drop all metadata."""
    if image.mode.startswith("I;16"):  # Pillow would clip these to white instead of scaling
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    mode = "RGBA" if image.has_transparency_data else "RGB"
    profile = image.info.get("icc_profile")
    if mode == "RGBA" or image.mode not in ("L", "CMYK"):  # those two need their own colour profile first
        image = image.convert(mode)
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            image = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"), outputMode=mode)
        except (ImageCms.PyCMSError, OSError):
            pass  # a broken profile: use the pixels as they are
    image = image.convert(mode)
    image.info = {}
    return image


def flatten(image: Image.Image, background: str | tuple = "white") -> Image.Image:
    """Put a transparent image on a plain colour."""
    result = Image.new("RGB", image.size, background)
    result.paste(image, mask=image.getchannel("A") if image.mode == "RGBA" else None)
    return result
