"""Read text with PP-OCRv6: find the lines, straighten each one, then read it."""

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
from PIL import Image, ImageDraw, ImageStat

from .image import ImageInput, flatten, load, regions, to_rgb
from .models import IMAGENET, session

# Settings of PaddleOCR's own pipeline.
_THRESHOLD = 0.3  # a pixel belongs to text above this
_BOX_SCORE = 0.6  # a line is kept when the average inside its box is above this
_GROW = 1.5  # the model marks the middle of a line; this widens the box back to the letters
_LONGEST = 4000  # larger photos are shrunk to this before looking for lines
_SHORTEST = 736  # smaller images are enlarged towards this, at most twice, so that small letters are found
_HEIGHT = 48  # the recognizer reads lines of this height
_BATCH = 6  # lines read at once
# Recognizer and its character list (from PaddleOCR, Apache 2.0) for each script.
_SCRIPTS = {
    "default": ("ppocr-rec", "ocr_characters.txt"),
    "devanagari": ("ppocr-rec-devanagari", "ocr_characters_devanagari.txt"),
}
# quality="heavy": PP-OCRv6 medium instead of small, finder and recognizer. Same settings and default characters.
_HEAVY = ("ppocr-det-medium", "ppocr-rec-medium")


@dataclass
class Text:
    """Item i of each field describes line i, in reading order: top to bottom, left to right, or by column."""

    boxes: np.ndarray  # (n, 4, 2): corners (x, y) clockwise from the top left, in pixels of the upright image
    texts: list[str]
    scores: np.ndarray  # (n,): 0 to 1, how sure the recognizer is of the line


def read_text(
    image: ImageInput, min_score: float = 0.5, script: str = "default", columns: bool = False, quality: str = "light"
) -> Text:
    """Read printed text. "default" reads Chinese, Japanese, and languages in Latin or Greek letters.
    "devanagari" reads Hindi, Marathi, Nepali and Sanskrit, and English words among them.

    `columns=True` reads columns of running text one after the other. Not for tables: some look the same.
    `quality="heavy"` uses larger models that make fewer errors and take longer, for `script="default"` only."""
    if script not in _SCRIPTS:
        raise ValueError(f"script must be one of {list(_SCRIPTS)}, not {script!r}")
    if quality not in ("light", "heavy"):
        raise ValueError(f"quality must be 'light' or 'heavy', not {quality!r}")
    if quality == "heavy" and script != "default":
        raise ValueError('quality="heavy" needs script="default"')
    recognizer, characters = _SCRIPTS[script]
    detector = "ppocr-det"
    if quality == "heavy":
        detector, recognizer = _HEAVY
    photo = to_rgb(load(image))
    # Light writing on a see-through picture would vanish on white.
    light = photo.mode == "RGBA" and ImageStat.Stat(photo.convert("L"), photo.getchannel("A")).mean[0] > 128
    photo = flatten(photo, "black" if light else "white")
    boxes = _find_lines(photo, detector)
    if columns and len(boxes):
        boxes = boxes[_column_order(boxes)]
    texts, scores = _recognize([_crop(photo, box) for box in boxes], recognizer, characters)
    keep = [i for i in range(len(boxes)) if scores[i] >= min_score and texts[i].strip()]
    return Text(boxes[keep].reshape(-1, 4, 2), [texts[i] for i in keep], scores[keep])


def _find_lines(photo: Image.Image, detector: str = "ppocr-det") -> np.ndarray:
    width, height = photo.size
    # More than double makes a single big line too blurry to find: on English blocks 0.3% wrong letters instead of 1.3%.
    scale = min(max(1, min(2, _SHORTEST / min(width, height))), _LONGEST / max(width, height))
    # The model halves the image five times, so both sides must be multiples of 32.
    size = [max(32, round(side * scale / 32) * 32) for side in (width, height)]
    pixels = np.asarray(photo.resize(size, Image.Resampling.BILINEAR), np.float32) / 255
    mean, spread = np.array(IMAGENET, np.float32)
    pixels = (pixels[..., ::-1] - mean) / spread  # trained on BGR, with ImageNet's values in RGB order
    net = session(detector)
    chance = net.run(None, {net.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None].copy()})[0][0, 0]

    boxes = []
    for points in regions(chance > _THRESHOLD):
        box = _smallest_rectangle(points)
        sides = np.linalg.norm(box - np.roll(box, -1, axis=0), axis=1)
        if min(sides) < 3 or _mean_inside(chance, box) < _BOX_SCORE:
            continue
        # Grow every side by the same distance, as Paddle does with its polygon offset.
        grow = sides[0] * sides[1] * _GROW / (2 * (sides[0] + sides[1]))
        center = box.mean(axis=0)
        across = (box[0] + box[1]) / 2 - center, (box[1] + box[2]) / 2 - center
        box = box + sum(np.sign(np.dot(box - center, d))[:, None] * d / np.linalg.norm(d) * grow for d in across)
        if min(sides) + 2 * grow < 5:
            continue
        boxes.append(box * (width / size[0], height / size[1]))
    if not boxes:
        return np.zeros((0, 4, 2))
    boxes = np.clip(np.array(boxes), 0, (width, height))
    return boxes[_reading_order(boxes)]


def _smallest_rectangle(points: np.ndarray) -> np.ndarray:
    """The rotated rectangle of least area around the points: one of its sides lies on a side of their hull."""
    hull = _hull(points.astype(np.float64))
    if len(hull) < 3:
        hull = np.vstack([hull, hull + 1e-3])
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    best = None
    for angle in angles:
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        turned = hull @ turn.T
        low, high = turned.min(axis=0), turned.max(axis=0)
        area = np.prod(high - low)
        if best is None or area < best[0]:
            corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]])
            best = area, corners @ turn
    return _order_corners(best[1])


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull by the monotone chain method."""
    points = np.unique(points, axis=0)
    if len(points) < 3:
        return points

    def half(sequence):
        chain = []
        for x, y in sequence:
            while (
                len(chain) >= 2
                and (
                    (chain[-1][0] - chain[-2][0]) * (y - chain[-2][1])
                    - (chain[-1][1] - chain[-2][1]) * (x - chain[-2][0])
                )
                <= 0
            ):
                chain.pop()
            chain.append((x, y))
        return chain[:-1]

    listed = points.tolist()
    return np.array(half(listed) + half(listed[::-1]))


def _order_corners(box: np.ndarray) -> np.ndarray:
    """Top left, top right, bottom right, bottom left: the two leftmost points are the left side."""
    left, right = box[np.argsort(box[:, 0], kind="stable")].reshape(2, 2, 2)
    left, right = left[np.argsort(left[:, 1])], right[np.argsort(right[:, 1])]
    return np.array([left[0], right[0], right[1], left[1]])


def _mean_inside(chance: np.ndarray, box: np.ndarray) -> float:
    low = np.floor(box.min(axis=0)).astype(int).clip(0)
    high = np.ceil(box.max(axis=0)).astype(int).clip(None, np.array(chance.shape[::-1]) - 1)
    mask = Image.new("1", tuple(high - low + 1))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in box - low], fill=1)
    return float(chance[low[1] : high[1] + 1, low[0] : high[0] + 1][np.asarray(mask)].mean())


def _reading_order(boxes: np.ndarray) -> list[int]:
    """Sort by top, then put boxes whose tops differ by less than half a line in left-to-right order."""
    tops, lefts = boxes[:, 0, 1], boxes[:, 0, 0]
    heights = np.linalg.norm(boxes[:, 3] - boxes[:, 0], axis=1)
    order = sorted(range(len(boxes)), key=lambda i: (tops[i], lefts[i]))
    for i in range(1, len(order)):
        j = i
        while (
            j
            and abs(tops[order[j]] - tops[order[j - 1]]) < min(heights[order[j]], heights[order[j - 1]]) / 2
            and lefts[order[j]] < lefts[order[j - 1]]
        ):
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    return order


def _column_order(boxes: np.ndarray) -> list[int]:
    """The order of lines that `_reading_order` has sorted, on a page with columns."""
    across = boxes[:, 1] - boxes[:, 0]
    tilt = np.median(np.arctan2(across[:, 1], across[:, 0]))
    level = boxes @ np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    return _by_column(list(range(len(boxes))), np.hstack([level.min(axis=1), level.max(axis=1)]))


def _by_column(order: list[int], boxes: np.ndarray) -> list[int]:
    """Put columns of running text one after the other, between the lines that go across them."""
    left, top, right, bottom = boxes[order].T
    slack = np.median(bottom - top) / 2  # boxes are a little larger than their text
    best, sides = 0, ()
    for x in np.unique(left):
        before, after = right <= x + slack, left >= x - slack
        count = before.sum() + after.sum()
        if count > best and _running_text(boxes[order][before]) and _running_text(boxes[order][after]):
            best, sides = count, (before, after)
    if not sides:
        return order
    middle, order = (top + bottom) / 2, np.array(order)
    result, start = [], -np.inf
    for end in [*np.unique(middle[~(sides[0] | sides[1])]), np.inf]:
        for side in sides:
            part = order[side & (middle > start) & (middle < end)].tolist()
            result += _by_column(part, boxes) if part else []
        result += order[middle == end].tolist()
        start = end
    return result


def _running_text(boxes: np.ndarray) -> bool:
    """Whether most lines are long and about equally long. Those of most tables, forms and receipts are not."""
    if len(boxes) < 4:
        return False
    widths, heights = (boxes[:, 2:] - boxes[:, :2]).T
    usual = np.median(widths)
    return usual > 8 * np.median(heights) and np.mean(abs(widths / usual - 1) < 0.2) > 0.6


def _crop(photo: Image.Image, box: np.ndarray) -> Image.Image:
    """Cut out a line and straighten it. Lines much taller than wide are turned to lie flat."""
    width = round(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[3] - box[2])))
    height = round(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    corners = box[[0, 3, 2, 1]].ravel().tolist()  # Pillow wants top left, bottom left, bottom right, top right
    line = photo.transform((max(width, 1), max(height, 1)), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC)
    return line.transpose(Image.Transpose.ROTATE_90) if height >= 1.5 * width else line


@lru_cache(maxsize=None)
def _characters(name: str) -> list[str]:
    """The recognizer's outputs: number 0 means "no letter here", the last one is a space."""
    return ["", *files(__package__).joinpath("assets", name).read_text("utf-8").split("\n")[:-1], " "]


def _recognize(lines: list[Image.Image], model: str, characters: str) -> tuple[list[str], np.ndarray]:
    texts, scores = [""] * len(lines), np.zeros(len(lines))
    net = session(model)
    characters = _characters(characters)
    # Lines of similar length go together, so that little of each batch is padding.
    order = sorted(range(len(lines)), key=lambda i: lines[i].width / lines[i].height)
    for start in range(0, len(order), _BATCH):
        group = order[start : start + _BATCH]
        width = min(3200, int(_HEIGHT * max(320 / _HEIGHT, *(lines[i].width / lines[i].height for i in group))))
        pixels = np.zeros((len(group), 3, _HEIGHT, width), np.float32)  # padding is grey after normalizing
        for row, i in enumerate(group):
            fitted = min(width, math.ceil(_HEIGHT * lines[i].width / lines[i].height))
            line = np.asarray(lines[i].resize((fitted, _HEIGHT), Image.Resampling.BILINEAR), np.float32)
            pixels[row, :, :, :fitted] = (line[..., ::-1] / 255 - 0.5).transpose(2, 0, 1) / 0.5
        chances = net.run(None, {net.get_inputs()[0].name: pixels})[0]
        for row, i in enumerate(group):
            texts[i], scores[i] = _decode(chances[row], characters)
    return texts, scores


def _decode(chances: np.ndarray, characters: list[str]) -> tuple[str, float]:
    """Best character per step; repeats merge unless "no letter" lies between them."""
    best = chances.argmax(axis=1)
    keep = (best != 0) & np.diff(best, prepend=-1).astype(bool)
    if not keep.any():
        return "", 0.0
    return "".join(characters[c] for c in best[keep]), float(chances.max(axis=1)[keep].mean())
