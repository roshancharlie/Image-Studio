"""Label a folder of images automatically, check and measure the labels, and split them for training."""

import colorsys
import logging
import random
import zlib
from collections import Counter
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .count import _checked
from .detect import Detections, detect, shared_area
from .image import ImageInput, image_names, load, to_rgb
from .quality import alike, fingerprints

log = logging.getLogger(__name__)


class Score(NamedTuple):
    right: int
    wrong: int
    missed: int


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


def check_labels(labels: dict[str, Detections], folder: str | PathLike) -> dict[str, list[str]]:
    """List the images in `folder` whose labels need a look, each with its problems. Run it before training.

    The problems are "missing", "unreadable: ..." and, for a box, "outside the picture", "empty or tiny" (a side under
    2 pixels) or "same object as box ..." (the same class, overlapping by more than 0.8). Boxes count from 0.
    """
    problems = {}
    for name, found in labels.items():
        try:
            width, height = load(Path(folder, name)).size  # all of it, as a cut-off file has a readable start
        except FileNotFoundError:
            problems[name] = ["missing"]
            continue
        except Exception as error:  # noqa: BLE001 - a damaged photo can raise almost anything
            problems[name] = [f"unreadable: {error}"]
            continue
        boxes, bad = found.boxes, []
        sides = boxes[:, 2:] - boxes[:, :2]
        areas = sides.prod(axis=1)
        sized = (sides >= 2).all(axis=1)  # False for NaN too
        # One pixel of slack, because label files round their numbers.
        outside = (boxes < -1).any(axis=1) | (boxes[:, 2:] > (width + 1, height + 1)).any(axis=1)
        for i, label in enumerate(found.labels):
            box = f"box {i} ({label})"
            if outside[i]:
                bad.append(f"{box}: outside the picture")
            if not sized[i]:
                bad.append(f"{box}: empty or tiny")
                continue
            shared = shared_area(boxes[i], boxes[:i])
            overlap = shared / (areas[i] + areas[:i] - shared)
            twins = [j for j in np.flatnonzero((overlap > 0.8) & sized[:i]) if found.labels[j] == label]
            if twins:
                bad.append(f"{box}: same object as box {twins[0]}")
        if bad:
            problems[name] = bad
    return problems


def compare(labels: dict[str, Detections], truth: dict[str, Detections], overlap: float = 0.5) -> dict[str, Score]:
    """Count for each class how many boxes in `labels` are right or wrong, and how many in `truth` were missed.

    A box is right if it overlaps a true box of its class by at least `overlap`: the area they share, divided by the
    area they cover together. Each true box counts once, for the best score first, so a second box on it is wrong.
    Images that are only in `labels` are left out. One that is only in `truth` has all its boxes missed.
    """
    if not 0 < overlap <= 1:
        raise ValueError(f"overlap must be above 0 and at most 1, not {overlap!r}")
    if truth and not labels.keys() & truth.keys():
        raise ValueError(f"labels and truth have no image name in common, such as {next(iter(truth))!r}")
    counts = {}
    for name, real in truth.items():
        for label in real.labels:
            counts.setdefault(label, [0, 0, 0])[2] += 1  # missed, until a box claims it
        if name not in labels:
            continue
        found, free = labels[name], np.ones(len(real.labels), bool)
        found_areas, real_areas = ((boxes[:, 2:] - boxes[:, :2]).prod(axis=1) for boxes in (found.boxes, real.boxes))
        for i in np.argsort(-found.scores, kind="stable"):
            count = counts.setdefault(found.labels[i], [0, 0, 0])
            shared = shared_area(found.boxes[i], real.boxes)
            same = np.array([label == found.labels[i] for label in real.labels], bool)
            share = np.where(free & same, shared / (found_areas[i] + real_areas - shared).clip(1e-9), 0)
            if share.max(initial=0) >= overlap:
                free[share.argmax()] = False
                count[0] += 1
                count[2] -= 1
            else:
                count[1] += 1
    return {label: Score(*counts[label]) for label in sorted(counts)}


def split(
    labels: dict[str, Detections], folder: str | PathLike, shares: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 0
) -> dict[str, dict[str, Detections]]:
    """Divide the labels into {"train": ..., "val": ..., "test": ...}, at random but the same way every time.

    Each part gets about its share of the images, and of the boxes of each class, the rarest classes first.
    Not every class can come out exactly, such as one that only a few images have.

    Copies of an image, even resized, recompressed, mirrored or turned, stay together, so that a model is not tested on
    what it has seen.
    """
    if len(shares) != 3 or min(shares) < 0 or abs(sum(shares) - 1) > 1e-6:
        raise ValueError(f"shares must be three numbers that add up to 1, not {shares!r}")
    names = sorted(labels)
    groups = _copies_together([Path(folder, name) for name in names])
    random.Random(seed).shuffle(groups)

    boxes = _boxes_of_each_class([[labels[names[i]] for i in members] for members in groups])
    total = boxes.sum(axis=0)
    rarest = [min(np.flatnonzero(row), key=total.__getitem__, default=None) for row in boxes]
    # The rarest class first, as it can come out even in the fewest ways; then large groups, while there is room.
    order = sorted(
        range(len(groups)),
        key=lambda g: ((np.inf, 0) if rarest[g] is None else (total[rarest[g]], rarest[g]), -len(groups[g])),
    )

    parts = [], [], []
    images, wanted = np.multiply(shares, len(names)), np.outer(shares, total)  # what each part still misses
    for g in order:
        members, rare = groups[g], rarest[g]
        room = [p for p in range(3) if images[p] >= len(members) - 0.5] or [int(images.argmax())]
        part = max(room, key=lambda p: (0 if rare is None else wanted[p, rare], images[p]))
        parts[part].extend(names[i] for i in members)
        images[part] -= len(members)
        wanted[part] -= boxes[g]
    named = zip(("train", "val", "test"), parts)
    return {part: {name: labels[name] for name in sorted(chosen)} for part, chosen in named}


def _boxes_of_each_class(groups: list[list[Detections]]) -> np.ndarray:
    """How many boxes each group has of each class: a row for each group, a column for each class."""
    counts = [Counter(label for found in group for label in found.labels) for group in groups]
    classes = sorted(set().union(*counts))
    return np.array([[count[label] for label in classes] for count in counts], float).reshape(len(groups), len(classes))


def _copies_together(paths: list[Path]) -> list[np.ndarray]:
    """The positions of the images, in groups that hold an image and all its copies."""
    prints = np.array([fingerprints(path) for path in paths])
    group = np.arange(len(paths))
    # shortcut: compares every pair, add an index above about 50,000 images
    for i in range(len(paths)):  # if b is a copy of a, and c of b, all three belong together
        near = group[alike(prints, i)]
        if near.min() != near.max():
            group[np.isin(group, near)] = near.min()
    return [np.flatnonzero(group == number) for number in np.unique(group)]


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
    texts, places = [], []
    for box, score, label, number in zip(detections.boxes, detections.scores, detections.labels, ids):
        texts.append(f"{label} {score:.2f}" if number is None else f"{label} #{number} {score:.2f}")
        _, _, width, height = pen.textbbox((0, 0), texts[-1], font)
        taken = places if detections.ids is None else []  # in a video, labels that make room jump from frame to frame
        places.append(_label_place(box.tolist(), width + 2 * line, height + line, result.size, taken))
    found = list(zip(detections.boxes, detections.labels, masks, texts, places))
    for box, label, mask, text, place in reversed(found):  # the best is drawn last, on top
        colour = _colour(label)
        if mask is not None:  # half transparent, in place so that `pen` keeps drawing on the same image
            result.paste(colour, mask=Image.fromarray(np.where(mask, 128, 0).astype(np.uint8)))
        pen.rectangle(box.tolist(), outline=colour, width=line)
        pen.rectangle(place, fill=colour)
        pen.text((place[0] + line, place[1]), text, "black", font)
    return result


def _label_place(
    box: list[float], width: float, height: float, size: tuple[int, int], taken: list[tuple[float, ...]]
) -> tuple[float, ...]:
    """Where a label covers the least of those in `taken`, always touching its box. Above its left corner if free."""
    left, top, right, bottom = box
    places = [(left, top - height if top >= height else top)]  # inside the box when there is no room above
    places += [
        (x, y)
        for y in (top - height, top, bottom - height, bottom)
        for x in (left, right - width, right, left - width)
        if 0 <= y <= size[1] - height
    ]
    corners = [(max(0, min(x, size[0] - width)), y) for x, y in places]
    places = [(x, y, x + width, y + height) for x, y in corners]
    others = np.array(taken).reshape(-1, 4)
    return min(places, key=lambda place: shared_area(np.array(place), others).sum())  # the first one in a tie


def _colour(label: str) -> tuple[int, ...]:
    hue = zlib.crc32(label.encode()) % 360 / 360
    return tuple(round(255 * part) for part in colorsys.hls_to_rgb(hue, 0.65, 1))  # light enough for black text
