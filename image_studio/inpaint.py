"""Remove something from a photo and fill the gap from what surrounds it."""
import numpy as np
from PIL import Image

from .image import ImageInput, flatten, load, regions, to_rgb
from .models import session

_SIDE = 512  # LaMa's input size, and the smallest crop, so that small holes are filled at full resolution


def erase(image: ImageInput, mask: ImageInput, quality: str = "light", grow: int = 4) -> Image.Image:
    """Remove what `mask` covers (its non-zero pixels) and fill it in from the surroundings.

    Light uses MI-GAN, heavy LaMa, which is slower and fills large holes better. Each separate area is filled in its
    own crop and only the masked pixels change. `grow` widens the mask by that many pixels: whatever is left of an
    object bleeds into the fill. Rough masks of large photos need more, see `segment` in the docs.
    """
    if quality not in ("light", "heavy"):
        raise ValueError(f"quality must be 'light' or 'heavy', not {quality!r}")
    if grow < 0:
        raise ValueError(f"grow must be 0 or more, not {grow}")
    photo = flatten(to_rgb(load(image)))
    hole = load(mask).convert("L")
    if hole.size != photo.size:
        raise ValueError(f"the mask is {hole.size[0]}x{hole.size[1]}, the image {photo.size[0]}x{photo.size[1]}")
    holes = _grow(np.asarray(hole) > 0, grow)
    hole = Image.fromarray(holes.astype(np.uint8) * 255)
    filled = np.zeros_like(holes)
    fill = _migan if quality == "light" else _lama
    for points in regions(holes):
        if filled[points[:, 1], points[:, 0]].all():
            continue  # already inside an earlier crop
        box = _around(*points.min(0), *(points.max(0) + 1), photo.size)
        crop, cut = photo.crop(box), hole.crop(box)
        photo.paste(fill(crop, cut), box[:2], cut)
        filled[box[1]:box[3], box[0]:box[2]] |= holes[box[1]:box[3], box[0]:box[2]]
    return photo


def _grow(holes: np.ndarray, by: int) -> np.ndarray:
    """Widen the True areas by `by` pixels in each direction, as a square; 70 times faster than Pillow's MaxFilter."""
    rows = holes.copy()
    for step in range(1, by + 1):
        rows[:, step:] |= holes[:, :-step]
        rows[:, :-step] |= holes[:, step:]
    grown = rows.copy()
    for step in range(1, by + 1):
        grown[step:] |= rows[:-step]
        grown[:-step] |= rows[step:]
    return grown


def _around(left: int, top: int, right: int, bottom: int, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """A square twice the hole's size, at least 512, centred on it and moved inside the image, cut to the image."""
    side = max(2 * max(right - left, bottom - top), _SIDE)
    width, height = min(side, size[0]), min(side, size[1])
    x = min(max((left + right - width) // 2, 0), size[0] - width)
    y = min(max((top + bottom - height) // 2, 0), size[1] - height)
    return x, y, x + width, y + height


def _migan(crop: Image.Image, hole: Image.Image) -> Image.Image:
    """MI-GAN's file crops, resizes and blends by itself; it wants 255 where the photo is kept."""
    keep = 255 - np.asarray(hole)
    out = session("migan").run(None, {"image": np.asarray(crop).transpose(2, 0, 1)[None], "mask": keep[None, None]})
    return Image.fromarray(out[0][0].transpose(1, 2, 0))


def _lama(crop: Image.Image, hole: Image.Image) -> Image.Image:
    """LaMa takes exactly 512x512, colours from 0 to 1 and 1 where to fill; it answers in 0 to 255."""
    x = (np.asarray(crop.resize((_SIDE, _SIDE), Image.BICUBIC), np.float32) / 255).transpose(2, 0, 1)[None]
    m = (np.asarray(hole.resize((_SIDE, _SIDE), Image.NEAREST)) > 0).astype(np.float32)[None, None]
    out = session("lama").run(None, {"image": x, "mask": m})[0][0].transpose(1, 2, 0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize(crop.size, Image.BICUBIC)
