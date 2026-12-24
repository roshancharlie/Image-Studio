"""Tell whether one photo is a part of another, for `find_duplicates(..., cropped=True)`."""

import numpy as np
from PIL import Image

_STORED = 512  # longest side of the gray copy kept of each photo
_COARSE, _FINE, _BLOCK = 64, 256, 16
# Limits chosen on 175 photos and their crops. A part must be found roughly (_ROUGH), then fit closely (_ALIKE), with no
# block that differs by more than _WORST gray levels on average (a moved car, other words on a page). Fine detail must
# agree too (_DETAIL), or any smooth sky would fit inside any other.
_ROUGH, _ALIKE, _WORST, _DETAIL = 0.85, 0.95, 20, 0.35
_EDGE_CHANGES = (
    (1, 0, 1, 0),
    (0, 1, 0, 1),
    (-1, -1, 1, 1),  # move sideways, move down, grow
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
)  # left, top, right and bottom alone


def stored(gray: Image.Image) -> Image.Image:
    """The copy of a gray photo that `find_part` compares."""
    return _shrink(gray, _STORED) if max(gray.size) > _STORED else gray


def find_part(a: Image.Image, b: Image.Image) -> tuple[bool, float] | None:
    """Whether `b` is a part of `a` or `a` of `b`, from their `stored` copies.

    Returns whether `a` is the larger picture and the share of its area that the other one covers, or None when neither
    is a part of the other. Mirrored and turned parts are not found.
    """
    if min(*a.size, *b.size) < 2 * _BLOCK:
        return None
    (rough, box), a_holds = max((_search(a, b), True), (_search(b, a), False), key=lambda found: found[0][0])
    if rough < _ROUGH or not _fits(*((a, b) if a_holds else (b, a)), box):
        return None
    return a_holds, box[2] * box[3]


def _shrink(image: Image.Image, side: int) -> Image.Image:
    scale = side / max(image.size)
    return image.resize((max(8, round(image.width * scale)), max(8, round(image.height * scale))), Image.Resampling.BOX)


def _search(whole: Image.Image, part: Image.Image) -> tuple[float, tuple[float, float, float, float]]:
    """The best place of `part` in small copies: its correlation and (left, top, width, height) as shares of `whole`."""
    pixels = np.asarray(_shrink(whole, _COARSE), np.float32)
    height, width = pixels.shape
    spectrum = np.fft.rfft2(pixels, (_COARSE, _COARSE))
    sums = np.zeros((2, height + 1, width + 1))  # running totals, to get the spread of every window at once
    sums[0, 1:, 1:] = pixels.cumsum(0, dtype=np.float64).cumsum(1)
    sums[1, 1:, 1:] = (pixels.astype(np.float64) ** 2).cumsum(0).cumsum(1)
    widest = min(width, height * part.width / part.height)
    best = (-1.0, (0.0, 0.0, 1.0, 1.0))
    for scale in 1.02 ** -np.arange(36):  # from the whole width down to half of it
        across = round(widest * scale)
        down = min(height, max(1, round(widest * scale * part.height / part.width)))
        small = np.asarray(part.resize((across, down), Image.Resampling.BOX), np.float64)
        small = small - small.mean()
        norm = np.sqrt((small * small).sum())
        if norm < 1e-6:  # one flat colour
            continue
        product = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(small, (_COARSE, _COARSE))), (_COARSE, _COARSE))
        product = product[: height - down + 1, : width - across + 1]
        total, squares = (
            s[down:, across:] - s[:-down, across:] - s[down:, :-across] + s[:-down, :-across] for s in sums
        )
        spread = squares - total**2 / (down * across)
        match = np.where(spread > down * across, product / (norm * np.sqrt(np.maximum(spread, 1))), 0)
        y, x = np.unravel_index(match.argmax(), match.shape)
        if match[y, x] > best[0]:
            best = (float(match[y, x]), (x / width, y / height, across / width, down / height))
    return best


def _fits(whole: Image.Image, part: Image.Image, box: tuple[float, float, float, float]) -> bool:
    """Move the edges of `box` until it matches `part` best, then judge how close that match is."""
    left, top, across, down = box
    edges = np.array([left, top, left + across, top + down]) * (whole.size * 2)
    widest = min(_FINE, part.width, round(edges[2] - edges[0]))
    step = max(whole.size) / _COARSE
    # A small copy first: its match changes smoothly, so a rough start is not caught by detail that looks alike.
    for width, smallest_step in ((min(96, widest), 1.0), (widest, 0.2)):
        size = (width, max(_BLOCK, round(width * part.height / part.width)))
        small = np.asarray(part.resize(size, Image.Resampling.BILINEAR), np.float32)
        score = _correlation(_region(whole, edges, size), small)
        while step >= smallest_step:
            moved = False
            for change in _EDGE_CHANGES:
                for amount in (step, -step):
                    tried = edges + amount * np.array(change)
                    new = _correlation(_region(whole, tried, size), small)
                    if new > score + 1e-5:
                        score, edges, moved = new, tried, True
                        break
            if not moved:
                step /= 2
        step = max(step * 4, 1.0)
    region = _region(whole, edges, size)
    if score < _ALIKE or _correlation(_detail(small), _detail(region)) < _DETAIL:
        return False
    # what is left after matching brightness and contrast, in blocks that overlap by half and reach every edge
    flat, seen = small - small.mean(), region - region.mean()
    rest = np.abs(seen - (flat * seen).sum() / max((flat * flat).sum(), 1e-6) * flat)
    rows, columns = ([*range(0, side - _BLOCK, _BLOCK // 2), side - _BLOCK] for side in rest.shape)
    return max(rest[y : y + _BLOCK, x : x + _BLOCK].mean() for y in rows for x in columns) <= _WORST


def _region(whole: Image.Image, edges: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The pixels between `edges` (left, top, right, bottom, not only whole numbers), resized to `size`."""
    box = np.clip(edges, 0, whole.size * 2)
    if min(box[2] - box[0], box[3] - box[1]) < 8:
        return np.zeros(size[::-1], np.float32)
    return np.asarray(whole.resize(size, Image.Resampling.BILINEAR, box=tuple(box)), np.float32)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-6))


def _detail(a: np.ndarray) -> np.ndarray:
    return a[1:-1, 1:-1] - (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4
