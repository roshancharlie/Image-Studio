"""Ads: the real product cut out and laid out with a logo and text, in the common ad sizes. Nothing is redrawn."""
from os import PathLike

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps

from .background import remove_background
from .image import ImageInput, load, text_image, to_rgb

SIZES = {"square": (1080, 1080), "portrait": (1080, 1350), "story": (1080, 1920), "landscape": (1200, 628)}
# Text was read back every time when under 10% of the pixels behind it were below 3:1 contrast (152 photos, 3 runs).
# Applied to each letter-sized cell, so that the dark or light pixels cannot all sit behind one letter.
_MAX_LOW = 0.10
_SRGB = np.arange(256) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4).astype(np.float32)  # WCAG


def make_ad(
    product: ImageInput,
    background: str | tuple | ImageInput = "white",
    logo: ImageInput | None = None,
    text: str | None = None,
    sizes: dict[str, tuple[int, int]] = SIZES,
    font: str | PathLike | None = None,
) -> dict[str, Image.Image]:
    """One RGB image per entry of `sizes`. A product without transparency is cut out first with `remove_background`.

    `background` is a colour or an image (cropped around its centre to each size). The logo goes top left, the
    product in the middle, and the text where it is readable, as low and as centred as possible, never over the
    product or logo. Where no spot is readable, the text gets a half-dark box behind it. Everything stays inside a
    margin of 5% of the shorter side. The built-in font covers Latin letters only: pass a .ttf file for other scripts.
    """
    for name, (width, height) in sizes.items():
        if min(width, height) < 100:
            raise ValueError(f"size {name!r} is smaller than 100 pixels")
    item = to_rgb(load(product))
    if item.mode != "RGBA" or item.getchannel("A").getextrema()[0] == 255:
        item = remove_background(item)
    bounds = item.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("no product found in the image")
    item = item.crop(bounds)
    try:
        scene = ImageColor.getrgb(background) if isinstance(background, str) else background
    except ValueError:  # not a colour name: a path
        scene = background
    if not isinstance(scene, tuple):
        scene = to_rgb(load(scene)).convert("RGB")
    mark = None if logo is None else to_rgb(load(logo)).convert("RGBA")
    return {name: _layout(item, scene, mark, text, size, font) for name, size in sizes.items()}


def _layout(item, scene, mark, text, size, font) -> Image.Image:
    width, height = size
    # shortcut: the background is cropped around its centre; upgrade to a content-aware crop if subjects get cut.
    canvas = Image.new("RGBA", size, scene) if isinstance(scene, tuple) else ImageOps.fit(scene, size).convert("RGBA")
    margin = round(0.05 * min(size))
    line = round(0.08 * (height - 2 * margin))  # height of a line of text, and the most the logo may take
    lines = 1 if text is None else text.count("\n") + 1
    gap = margin // 2
    taken = []  # boxes the text keeps clear of
    if mark is not None:
        logo = ImageOps.contain(mark, ((width - 2 * margin) // 4, line))
        canvas.alpha_composite(logo, (margin, margin))
        taken.append((margin - gap, margin - gap, margin + logo.width + gap, margin + logo.height + gap))
    band = line * lines + gap  # rows kept free above and below the product
    room = height - 2 * margin - 2 * band
    if room < 0.25 * height:
        raise ValueError(f"too many lines of text for a {width}x{height} ad")
    shown = ImageOps.contain(item, (width - 2 * margin, room))
    x, y = (width - shown.width) // 2, (height - shown.height) // 2
    canvas.alpha_composite(shown, (x, y))
    taken.append((x - gap, y - gap, x + shown.width + gap, y + shown.height + gap))
    if text is not None:
        _place_text(canvas, text, font, margin, line * lines, lines, taken)
    return canvas.convert("RGB")


def _place_text(canvas: Image.Image, text, font, margin, tall, lines, taken) -> None:
    width, height = canvas.size
    shape = text_image(text, (width - 2 * margin, tall), font, outline=None)
    if shape.height / lines < 0.03 * height:
        raise ValueError(f"text is too long for a {width}x{height} ad: shorten it or break it into lines")
    w, h = shape.size
    lum = _LINEAR[np.asarray(canvas.convert("RGB"))] @ np.float32([0.2126, 0.7152, 0.0722])
    # WCAG contrast is below 3:1 for white text where luminance is above 0.30, for black text where it is below 0.10.
    counts = {
        colour: np.pad(low.cumsum(0, np.int32).cumsum(1, np.int32), ((1, 0), (1, 0)))
        for colour, low in (("white", lum > 0.3), ("black", lum < 0.1))
    }
    # Cell edges: one row per line of text, columns about half a line wide (a letter).
    rows = np.linspace(0, h, lines + 1).round().astype(int)
    columns = np.linspace(0, w, max(1, round(2 * w * lines / h)) + 1).round().astype(int)
    area = np.outer(np.diff(rows), np.diff(columns))

    def worst(sums, x, y):  # largest share of low-contrast pixels in any cell
        corners = sums[np.ix_(y + rows, x + columns)]
        return (np.diff(np.diff(corners, axis=0), axis=1) / area).max()

    middle = (width - w) // 2
    spots = []
    for y in sorted({*range(height - margin - h, margin, -max(1, h // 4)), margin}, reverse=True):
        for x in sorted({*range(margin, width - margin - w + 1, max(1, w // 8)), middle}):
            if any(x < right and left < x + w and y < bottom and top < y + h for left, top, right, bottom in taken):
                continue
            share, colour = min((worst(sums, x, y), colour) for colour, sums in counts.items())
            spots.append((share, colour, x, y))
    readable = [spot for spot in spots if spot[0] < _MAX_LOW]
    _, colour, x, y = min(readable or spots, key=lambda spot: (-spot[3], abs(spot[2] - middle)))  # lowest, centred
    if not readable:  # white on a box of 50% black has at least 4:1 contrast whatever is behind it
        colour, pad = "white", min(h // 4, margin // 2)
        box = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(box).rectangle((x - pad, y - pad, x + w + pad - 1, y + h + pad - 1), (0, 0, 0, 128))
        canvas.alpha_composite(box)
    painted = Image.new("RGBA", shape.size, colour)
    painted.putalpha(shape.getchannel("A"))
    canvas.alpha_composite(painted, (x, y))
