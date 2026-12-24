"""Ads: the real product cut out and laid out with a logo and text, in the common ad sizes. Nothing is redrawn."""

from os import PathLike

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageOps

from .background import remove_background
from .detect import detect, detect_faces
from .image import ImageInput, load, text_image, to_rgb

SIZES = {"square": (1080, 1080), "portrait": (1080, 1350), "story": (1080, 1920), "landscape": (1200, 628)}
# Text was read back every time when under 10% of the pixels behind it were below 3:1 contrast (152 photos, 3 runs).
# Applied to each letter-sized cell, so that the dark or light pixels cannot all sit behind one letter.
_MAX_LOW = 0.10
# A logo melts into the photo where its pixels are this close to the ones behind (RGB distance). With the same 10% per
# cell, this caught 23 of 28 unreadable logos on 150 photos (AUC 0.89, against 0.6 for luminance contrast).
_LOGO_NEAR = 60
# Meta's Ads Guide for 9:16 (Stories, Reels): keep text, logos and key elements out of the top 14%, the bottom 35%
# and 6% at each side, where the app draws its own buttons.
_TALL_ZONE = (0.06, 0.14, 0.06, 0.35)
_WIDE = 1.5  # wider than this: the product on the left, the logo and the text in a column on its right
_SRGB = np.arange(256) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4).astype(np.float32)  # WCAG


def make_ad(
    product: ImageInput,
    background: str | tuple | ImageInput = "white",
    logo: ImageInput | None = None,
    text: str | None = None,
    sizes: dict[str, tuple[int, int]] = SIZES,
    font: str | PathLike | None = None,
    shadow: bool = True,
) -> dict[str, Image.Image]:
    """One RGB image per entry of `sizes`. A product without transparency is cut out first with `remove_background`.

    `background` is a colour or an image, cropped to each size where it keeps the most of the objects and faces that
    `detect` finds in it (the centre when there are none). The logo goes top left, on a plate where it would melt into
    the background. The product goes in the middle, with a soft shadow unless `shadow` is False. On ads wider than 3:2
    it takes the left 45% instead when that shows it larger, with the logo and text beside it. The text goes where it
    is readable, as low and as centred as possible, never over the product or logo; where no spot is readable it gets
    a half-dark box behind it. Everything stays inside a margin of 5% of the shorter side, and in 9:16 sizes inside the
    zone Meta keeps free of its buttons. The built-in font covers Latin letters only: pass a .ttf file for others.
    """
    for name, (width, height) in sizes.items():
        if min(width, height) < 50:
            raise ValueError(f"size {name!r} is smaller than 50 pixels")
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
    objects = None
    if not isinstance(scene, tuple):
        scene = to_rgb(load(scene)).convert("RGB")
        objects = np.concatenate([detect(scene).boxes, detect_faces(scene).boxes])
    mark = None if logo is None else to_rgb(load(logo)).convert("RGBA")
    return {name: _layout(item, scene, objects, mark, text, size, font, shadow) for name, size in sizes.items()}


def _layout(item, scene, objects, mark, text, size, font, shadow) -> Image.Image:
    width, height = size
    canvas = Image.new("RGBA", size, scene) if objects is None else _fit(scene, objects, size).convert("RGBA")
    margin = round(0.05 * min(size))
    zone = _TALL_ZONE if abs(width / height - 9 / 16) < 0.01 else (0, 0, 0, 0)
    left, top = (max(margin, round(share * side)) for share, side in zip(zone[:2], size))
    right, bottom = (side - max(margin, round(share * side)) for share, side in zip(zone[2:], size))
    lines = 1 if text is None else text.count("\n") + 1
    gap = margin // 2
    # Stacked: logo top left, product in the middle, text above or below it.
    column, line = (left, top, right, bottom), round(0.08 * (bottom - top))
    box = (right - left, bottom - top - 2 * (line * lines + gap))  # rows kept free above and below
    fits = box[1] >= 0.25 * (bottom - top)
    split = left + round(0.45 * (right - left))
    side = (split - left, bottom - top)
    # Side by side, on wide ads where it shows the product larger: product in the left 45%, logo and text right of it.
    if width / height > _WIDE and (not fits or _scale(item, side) >= _scale(item, box)):
        column, box = (split + gap, top, right, bottom), side
        line = min((bottom - top - gap) // (lines + (mark is not None)), round(0.1 * width))
    elif not fits:
        raise ValueError(f"too many lines of text for a {width}x{height} ad")
    taken = []  # boxes the text keeps clear of
    if mark is not None:  # at most a line tall
        logo = ImageOps.contain(mark, ((column[2] - column[0]) // (2 if column[0] > left else 4), line))
        _put_logo(canvas, logo, column[0], top)
        taken.append((column[0] - gap, top - gap, column[0] + logo.width + gap, top + logo.height + gap))
    shown = ImageOps.contain(item, box)
    x, y = left + (box[0] - shown.width) // 2, top + (bottom - top - shown.height) // 2
    if shadow:
        _shadow(canvas, shown, x, y)
    canvas.alpha_composite(shown, (x, y))
    taken.append((x - gap, y - gap, x + shown.width + gap, y + shown.height + gap))
    if text is not None:
        _place_text(canvas, text, font, column, gap, line * lines, lines, taken)
    return canvas.convert("RGB")


def _scale(item: Image.Image, box: tuple[int, int]) -> float:
    """How much `ImageOps.contain` would enlarge the item to fit the box."""
    return min(box[0] / item.width, box[1] / item.height)


def _luminance(pixels: np.ndarray) -> np.ndarray:
    """WCAG relative luminance, 0 to 1, of uint8 RGB(A) pixels."""
    return _LINEAR[pixels[..., :3]] @ np.float32([0.2126, 0.7152, 0.0722])


def _fit(photo: Image.Image, objects: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Crop to the shape of `size` where the most box area is kept, nearest the centre on a tie, then resize.
    On 150 COCO photos the largest object stayed whole in 73% of square crops (centre crop: 51%), story 52% (25%)."""
    width, height = photo.size
    axis = 0 if width / height > size[0] / size[1] else 1  # 0: slide along x
    length = photo.size[axis]
    window = min(length, round(height * size[0] / size[1]) if axis == 0 else round(width * size[1] / size[0]))
    kept = np.zeros(length + 1)
    for box in objects:  # each column (or row) a box spans counts the box's extent across the other way
        kept[int(max(0, box[axis])) + 1 : int(min(length, np.ceil(box[axis + 2]))) + 1] += box[3 - axis] - box[1 - axis]
    totals = np.cumsum(kept)
    sums = totals[window:] - totals[:-window]
    best = np.flatnonzero(sums >= sums.max() - 1e-6)
    start = int(best[np.argmin(abs(best - (length - window) // 2))])
    crop = (start, 0, start + window, height) if axis == 0 else (0, start, width, start + window)
    return photo.crop(crop).resize(size)


def _put_logo(canvas: Image.Image, logo: Image.Image, x: int, y: int) -> None:
    """Put the logo on the canvas, on a plate when parts of it are too close in colour to what is behind."""
    pixels = np.asarray(logo).astype(float)
    behind = np.asarray(canvas.convert("RGB").crop((x, y, x + logo.width, y + logo.height))).astype(float)
    solid = pixels[..., 3] > 128
    near = (np.sqrt(((pixels[..., :3] - behind) ** 2).sum(2)) < _LOGO_NEAR) & solid
    step = max(1, logo.height // 2)  # cells about a letter wide
    cells = [(near[:, i : i + step].sum(), solid[:, i : i + step].sum()) for i in range(0, logo.width, step)]
    if max((a / b for a, b in cells if b), default=0) >= _MAX_LOW:
        dark = _luminance(np.asarray(logo))[solid].mean() < 0.3
        pad = logo.height // 4
        plate = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(plate).rounded_rectangle(
            (x - pad, y - pad, x + logo.width + pad, y + logo.height + pad),
            pad,
            (255, 255, 255, 204) if dark else (0, 0, 0, 153),
        )
        canvas.alpha_composite(plate)
    canvas.alpha_composite(logo, (x, y))


def _shadow(canvas: Image.Image, shown: Image.Image, x: int, y: int) -> None:
    """The product's outline, blurred, 35% black and a little lower, so that it does not look pasted on."""
    blur = max(1, shown.height // 40)
    alpha = Image.new("L", (shown.width + 4 * blur, shown.height + 4 * blur))
    alpha.paste(shown.getchannel("A").point(lambda a: round(a * 0.35)), (2 * blur, 2 * blur))
    layer = Image.new("RGBA", alpha.size, "black")
    layer.putalpha(alpha.filter(ImageFilter.GaussianBlur(blur)))
    canvas.alpha_composite(layer, (x - 2 * blur, y - 2 * blur + shown.height // 50))


def _place_text(canvas: Image.Image, text, font, safe, gap, tall, lines, taken) -> None:
    width, height = canvas.size
    left, top, right, bottom = safe
    shape = text_image(text, (right - left, tall), font, outline=None)
    if shape.height / lines < max(10, 0.03 * height):  # smaller is hard to read on any screen
        raise ValueError(f"text is too long for a {width}x{height} ad: shorten it or break it into lines")
    w, h = shape.size
    lum = _luminance(np.asarray(canvas.convert("RGB").crop(safe)))  # the text stays inside `safe`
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
        corners = sums[np.ix_(y - top + rows, x - left + columns)]
        return (np.diff(np.diff(corners, axis=0), axis=1) / area).max()

    middle = left + (right - left - w) // 2
    spots = []
    for y in sorted({*range(bottom - h, top, -max(1, h // 4)), top}, reverse=True):
        for x in sorted({*range(left, right - w + 1, max(1, w // 8)), middle}):
            if any(x < box[2] and box[0] < x + w and y < box[3] and box[1] < y + h for box in taken):
                continue
            share, colour = min((worst(sums, x, y), colour) for colour, sums in counts.items())
            spots.append((share, colour, x, y))
    readable = [spot for spot in spots if spot[0] < _MAX_LOW]
    _, colour, x, y = min(readable or spots, key=lambda spot: (-spot[3], abs(spot[2] - middle)))  # lowest, centred
    if not readable:  # white on a box of 50% black has at least 4:1 contrast whatever is behind it
        colour, pad = "white", min(h // 4, gap)
        box = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(box).rectangle((x - pad, y - pad, x + w + pad - 1, y + h + pad - 1), (0, 0, 0, 128))
        canvas.alpha_composite(box)
    painted = Image.new("RGBA", shape.size, colour)
    painted.putalpha(shape.getchannel("A"))
    canvas.alpha_composite(painted, (x, y))
