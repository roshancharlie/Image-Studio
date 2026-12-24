"""Label a folder of images automatically, pick what a person should check, and split it for training."""
import colorsys
import logging
import random
import zlib
from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .count import _checked
from .detect import Detections, detect
from .image import ImageInput, image_names, load, to_rgb
from .quality import fingerprint

log = logging.getLogger(__name__)

# Up to this many of 64 fingerprint bits may differ between copies of an image, as in `find_duplicates`.
_COPY = 6


def annotate(
    folder: str | PathLike, classes: str | Sequence[str] | None = None, quality: str = "light", min_score: float = 0.3
) -> dict[str, Detections]:
    """Run `detect` on every image in the folder and its subfolders. Returns {path within the folder: Detections}.

    Files that cannot be read are skipped with a warning. The labels are a first draft: see `to_review`.
    """
    # shortcut: nothing is kept when it is interrupted, yield image by image if folders take hours
    labels = {}
    for name in image_names(folder):
        try:
            image = load(Path(folder, name))
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            log.warning("Skipped %s: %s", name, error)
            continue
        labels[name] = detect(image, classes, quality, min_score)
    return labels


def to_review(labels: dict[str, Detections], sure: float = 0.5) -> list[str]:
    """The images a person should check first: with a box that scores below `sure`, or with nothing found."""
    return [name for name, found in labels.items() if min(found.scores, default=0) < sure]


def split(
    labels: dict[str, Detections], folder: str | PathLike, shares: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 0
) -> dict[str, dict[str, Detections]]:
    """Divide the labels at random into {"train": ..., "val": ..., "test": ...}, the same way every time.

    Copies of an image, even resized or recompressed, stay together, so that a model is not tested on what it has seen.
    """
    if len(shares) != 3 or min(shares) < 0 or abs(sum(shares) - 1) > 1e-6:
        raise ValueError(f"shares must be three numbers that add up to 1, not {shares!r}")
    names = sorted(labels)
    prints = np.array([fingerprint(Path(folder, name)) for name in names])
    group = np.arange(len(names))
    # shortcut: compares every pair, add an index above about 50,000 images
    for i in range(len(names)):  # if b is a copy of a, and c of b, all three belong together
        near = group[(prints != prints[i]).sum(axis=1) <= _COPY]
        if near.min() != near.max():
            group[np.isin(group, near)] = near.min()

    groups = [np.flatnonzero(group == number) for number in np.unique(group)]
    random.Random(seed).shuffle(groups)
    parts = {"train": [], "val": [], "test": []}
    missing = dict(zip(parts, np.multiply(shares, len(names))))
    for members in sorted(groups, key=len, reverse=True):  # large groups first, while there is room for them
        part = max(missing, key=missing.get)
        parts[part] += [names[i] for i in members]
        missing[part] -= len(members)
    return {part: {name: labels[name] for name in sorted(chosen)} for part, chosen in parts.items()}


def draw(
    image: ImageInput, detections: Detections, trails: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
) -> Image.Image:
    """Draw the boxes with their label, score and id, and tint the outlines if there are `masks`.

    A label has the same colour in every image.

    `trails`, as `paths` returns them, adds the way each object in `detections` came, broken where it was not seen. All
    of it is drawn, so for a video pass the paths of the frames up to this one only.
    """
    result = to_rgb(load(image))
    pen = ImageDraw.Draw(result)
    line = max(1, round(max(result.size) / 400))
    font = ImageFont.load_default(max(10, line * 7))
    ids = [None] * len(detections.labels) if detections.ids is None else detections.ids
    masks = [None] * len(detections.labels) if detections.masks is None else detections.masks
    if trails is not None:
        numbers, _ = _checked(detections)
        for number, label in zip(numbers.tolist(), detections.labels):  # first, so that no box or label is covered
            frames, points = trails.get(number, (np.empty(0), np.empty((0, 2))))
            for part in np.split(points, np.flatnonzero(np.diff(frames) > 1) + 1):
                if len(part) > 1:
                    pen.line(part.ravel().tolist(), fill=_colour(label), width=line, joint="curve")
    found = list(zip(detections.boxes, detections.scores, detections.labels, ids, masks))
    for box, score, label, number, mask in reversed(found):  # the best is drawn last, on top
        colour = _colour(label)
        text = f"{label} {score:.2f}" if number is None else f"{label} #{number} {score:.2f}"
        left, top, right, bottom = box.tolist()
        if mask is not None:  # half transparent, in place so that `pen` keeps drawing on the same image
            result.paste(colour, mask=Image.fromarray(np.where(mask, 128, 0).astype(np.uint8)))
        pen.rectangle((left, top, right, bottom), outline=colour, width=line)
        _, _, width, height = pen.textbbox((0, 0), text, font)
        x = max(0, min(left, result.width - width - 2 * line))
        y = top - height - line if top >= height + line else top  # inside the box when there is no room above
        pen.rectangle((x, y, x + width + 2 * line, y + height + line), fill=colour)
        pen.text((x + line, y), text, "black", font)
    return result


def _colour(label: str) -> tuple[int, ...]:
    hue = zlib.crc32(label.encode()) % 360 / 360
    return tuple(round(255 * part) for part in colorsys.hls_to_rgb(hue, 0.65, 1))  # light enough for black text
