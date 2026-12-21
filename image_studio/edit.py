"""Save, colour and watermark images. Resize, crop and rotate are Pillow's own methods on `load(image)`."""
import io
from os import PathLike
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

from .image import ImageInput, flatten, load, to_rgb

_POSITIONS = {
    "top-left": (0, 0), "top-right": (1, 0), "center": (0.5, 0.5), "bottom-left": (0, 1), "bottom-right": (1, 1),
}


def encode(image: ImageInput, format: str, quality: int = 85) -> bytes:
    """Encode as "jpeg", "png", "webp", "avif"..., without GPS, camera details, comments or any other metadata.

    Colours are converted to sRGB. JPEG has no transparency, so transparent images get a white background.
    """
    format = "JPEG" if format.upper() == "JPG" else format.upper()
    pixels = to_rgb(load(image))
    buffer = io.BytesIO()
    (flatten(pixels) if format == "JPEG" else pixels).save(buffer, format, quality=quality)
    return buffer.getvalue()


def save(image: ImageInput, path: str | PathLike, quality: int = 85) -> None:
    """Write the image in the format its file extension names. See `encode`."""
    extension = Path(path).suffix.lower()
    formats = Image.registered_extensions()
    if extension not in formats:
        raise ValueError(f"unknown image extension {extension!r} in {str(path)!r}")
    # Encode first: a failure must not leave a half-written file over the original.
    Path(path).write_bytes(encode(image, formats[extension], quality))


def adjust(
    image: ImageInput, brightness: float = 1, contrast: float = 1, saturation: float = 1, sharpness: float = 1
) -> Image.Image:
    """Change the look. 1 keeps a property as it is, 0 removes it, 2 doubles it."""
    result = to_rgb(load(image))
    result = ImageEnhance.Brightness(result).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)
    result = ImageEnhance.Color(result).enhance(saturation)
    return ImageEnhance.Sharpness(result).enhance(sharpness)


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
        mark = _draw_text(text, box, font)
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


def _draw_text(text: str, box: tuple[int, int], font: str | PathLike | None) -> Image.Image:
    """White text with a dark outline, readable on any photo, as large as fits in `box`."""
    def measure(size):
        face = ImageFont.truetype(font, size) if font else ImageFont.load_default(size)
        stroke = max(1, round(size / 25))
        return face, stroke, ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, face, stroke_width=stroke)

    left, top, right, bottom = measure(100)[2]
    if right <= left or bottom <= top or not text.strip():
        raise ValueError("text is empty")
    face, stroke, bounds = measure(max(1, 100 * min(box[0] / (right - left), box[1] / (bottom - top))))
    left, top, right, bottom = (round(edge) for edge in bounds)
    mark = Image.new("RGBA", (right - left, bottom - top))
    ImageDraw.Draw(mark).text((-left, -top), text, "white", face, stroke_width=stroke, stroke_fill="black")
    return mark
