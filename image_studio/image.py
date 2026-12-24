"""Open any supported input, and bring it to plain sRGB."""
import io
import re
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError, features

ImageInput = str | PathLike | bytes | Image.Image | np.ndarray

# Scripts whose letters change shape or order when joined (Hebrew, Arabic, Indic, Tibetan, Myanmar, Khmer).
_SHAPED = re.compile("[\u0590-\u0dff\u0f00-\u109f\u1780-\u17ff\ufb1d-\ufdff\ufe70-\ufeff]")
# HEIC cannot be opened, but is listed so that such photos are reported and not silently missed.
_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
# Header names for HEVC pictures. "mif1" alone says nothing: AVIF files use it too.
_HEIC = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"}


def load(image: ImageInput) -> Image.Image:
    """Accepts a path, encoded bytes, a PIL image, or a uint8 RGB array (OpenCV arrays are BGR: flip them first)."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image)
    with _open(image) as opened:
        return ImageOps.exif_transpose(opened)


def _open(source: str | PathLike | bytes) -> Image.Image:
    """`Image.open`, but saying what a HEIC photo is."""
    try:
        return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    except UnidentifiedImageError as error:
        if isinstance(source, bytes):
            name, header = "", source[:256]
        else:
            with open(source, "rb") as file:
                name, header = f"{str(source)!r}: ", file.read(256)
        brands = header[8:min(int.from_bytes(header[:4]), len(header))]
        is_heic = header[4:8] == b"ftyp" and any(brands[i:i + 4] in _HEIC for i in range(0, len(brands), 4))
        if not is_heic or "HEIF" in Image.OPEN:  # with a HEIF opener registered, the file is damaged
            raise
        raise UnidentifiedImageError(
            f"{name}this is a HEIC/HEIF photo, which Pillow cannot open. Save it as JPEG on your phone or computer, "
            "or in Python: pip install pillow-heif, then pillow_heif.register_heif_opener()"
        ) from error


def image_names(folder: str | PathLike) -> list[str]:
    """The images in a folder and its subfolders, as paths within it, with "/" on every system."""
    names = sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.suffix.lower() in _EXTENSIONS)
    if not names:
        raise ValueError(f"no images in {str(folder)!r}")
    return names


def upright_size(path: str | PathLike) -> tuple[int, int]:
    """The same as `load(path).size`, without decoding the pixels."""
    with _open(path) as image:
        turned = image.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8)
        # Pillow gives the size of a TIFF turned already.
        return image.size[::-1] if turned and image.format != "TIFF" else image.size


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


def load_rgb(image: ImageInput) -> Image.Image:
    """`load`, as plain RGB for a model: see-through parts become white."""
    return flatten(to_rgb(load(image)))


def regions(mask: np.ndarray) -> list[np.ndarray]:
    """The pixels of each group of touching True pixels (diagonals count), as the two ends of each row of it."""
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]  # one past the last pixel of each row piece
    first = np.searchsorted(rows, np.arange(mask.shape[0] + 1))

    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for row in range(1, mask.shape[0]):
        above, here = slice(first[row - 1], first[row]), slice(first[row], first[row + 1])
        if above.start == above.stop or here.start == here.stop:
            continue
        # Pieces above that touch [start, end) of a piece here: they end at or after start and begin at or before end.
        low = above.start + np.searchsorted(ends[above], starts[here])
        high = above.start + np.searchsorted(starts[above], ends[here], side="right")
        for piece, (a, b) in enumerate(zip(low, high), here.start):
            for other in range(a, b):
                parent[root(other)] = root(piece)

    labels = np.array([root(i) for i in range(len(rows))])
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1) if len(order) else []
    return [np.concatenate([np.stack([starts[g], rows[g]], 1), np.stack([ends[g] - 1, rows[g]], 1)]) for g in groups]


def text_image(
    text: str, box: tuple[int, int], font: str | PathLike | None, fill="white", outline: str | tuple | None = "black"
) -> Image.Image:
    """The text on a transparent image as large as fits in `box`, with an outline unless `outline` is None."""
    def measure(size):
        face = ImageFont.truetype(font, size) if font else ImageFont.load_default(size)
        stroke = max(1, round(size / 25)) if outline else 0
        return face, stroke, ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, face, stroke_width=stroke)

    if _SHAPED.search(text) and not features.check("raqm"):
        raise ValueError(
            "this script needs text shaping, and Pillow cannot load raqm here: letters would be drawn in the wrong "
            "order. See raqm in Pillow's installation notes (on Windows it needs fribidi-0.dll)."
        )
    left, top, right, bottom = measure(100)[2]
    if right <= left or bottom <= top or not text.strip():
        raise ValueError("text is empty")
    size = 100 * min(box[0] / (right - left), box[1] / (bottom - top))
    while True:  # text does not grow exactly with the font size (line gaps, hinting): shrink until it fits
        face, stroke, bounds = measure(max(1, size))
        left, top, right, bottom = (round(edge) for edge in bounds)
        if size <= 1 or (right - left <= box[0] and bottom - top <= box[1]):
            break
        size = min(size - 1, size * min(box[0] / (right - left), box[1] / (bottom - top)))
    mark = Image.new("RGBA", (right - left, bottom - top))
    ImageDraw.Draw(mark).text((-left, -top), text, fill, face, stroke_width=stroke, stroke_fill=outline)
    return mark
