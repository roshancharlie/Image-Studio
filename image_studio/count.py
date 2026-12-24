"""Count tracked objects: their paths, line crossings, the time they spend in a zone, and a map of where they were.

An object is where it touches the ground: the bottom centre of its box. `tracks` is what `track` yields, one
`Detections` per frame. Put it in a list first if you want to call more than one function on it.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
from PIL import Image

from .detect import Detections
from .image import ImageInput, load, to_rgb

# How far past the line an object must be, as a share of its height. Boxes shake by a few percent of their size.
_MARGIN = 0.1


class Crossings(NamedTuple):
    entered: int
    exited: int


class Crossing(NamedTuple):
    id: int
    frame: int
    entered: bool


def paths(tracks: Iterable[Detections]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {id: (frames, points)}: the frame numbers, from 0, where the object was seen, and its (x, y) in each."""
    return {number: (frames, ground_points(boxes)) for number, (frames, boxes) in boxes_by_id(tracks).items()}


def crossings(tracks: Iterable[Detections], start: Sequence[float], end: Sequence[float]) -> list[Crossing]:
    """List each time an object crossed the line from `start` to `end`, both (x, y) in pixels, in order of time.

    Looking from `start` to `end`, going from left to right is entering: downwards, for a line drawn from left to right.
    Swap the points to swap the directions. An object counts once it was clearly on both sides (a tenth of its height),
    so one that stands on the line is not counted again and again. Walking around the end of the line does not count.

    `frame` is the first frame, from 0, where the object was clearly past the line.
    """
    start, end = _points([start, end], "The line")
    along = end - start
    length = np.hypot(*along)
    if not length:
        raise ValueError("The line needs two different points")

    found = []
    for number, (frames, boxes) in boxes_by_id(tracks).items():
        offset = ground_points(boxes) - start
        side = (along[0] * offset[:, 1] - along[1] * offset[:, 0]) / length  # pixels to the right of the line
        position = offset @ along / length**2  # 0 at the start of the line, 1 at its end
        margin = _MARGIN * (boxes[:, 3] - boxes[:, 1])
        settled = None  # the side it was last clearly on: True is right
        on_line = False  # whether its last change of side was between the two ends
        for i in range(len(side)):
            if i and (side[i] > 0) != (side[i - 1] > 0):
                part = side[i - 1] / (side[i - 1] - side[i])
                on_line = 0 <= position[i - 1] + part * (position[i] - position[i - 1]) <= 1
            if abs(side[i]) <= margin[i]:
                continue
            right = bool(side[i] > 0)
            if settled is not None and right != settled and on_line:
                found.append(Crossing(number, int(frames[i]), right))
            settled = right
    return sorted(found, key=lambda crossing: crossing.frame)


def count_crossings(
    tracks: Iterable[Detections], start: Sequence[float], end: Sequence[float], by_class: bool = False
) -> Crossings | dict[str, Crossings]:
    """Count how often objects cross the line from `start` to `end`, by the rules of `crossings`.

    `by_class=True` returns {label: Crossings} instead, without the classes that never crossed. An object's class is the
    label its id had in most frames.
    """
    if by_class:
        tracks = list(tracks)  # read twice below, and it may be a generator
    found = crossings(tracks, start, end)  # first, so that missing ids are explained
    labels = _main_labels(tracks) if by_class else {}

    counts = {}  # {label: [entered, exited]}, all under None without by_class
    for number, _, entered in found:
        counts.setdefault(labels.get(number), [0, 0])[0 if entered else 1] += 1
    if by_class:
        return {label: Crossings(*both) for label, both in counts.items()}
    return Crossings(*counts.get(None, (0, 0)))


def in_zone(tracks: Iterable[Detections], zone: Sequence[Sequence[float]], wait: int = 1) -> list[np.ndarray]:
    """Return the ids inside the polygon `zone`, a list of (x, y) corners, for each frame.

    Boxes shake, so an object at the edge seems to go in and out. With `wait`, going in or out counts only if it lasts
    that many sightings in a row, and then from the first of them.
    """
    tracks = list(tracks)
    sides = {number: iter(inside) for number, (_, inside) in _sides(tracks, zone, wait).items()}
    ids = [np.asarray(found.ids) for found in tracks]
    return [seen[np.array([next(sides[number]) for number in seen.tolist()], bool)] for seen in ids]


def time_in_zone(
    tracks: Iterable[Detections], zone: Sequence[Sequence[float]], times: Sequence[float], wait: int = 1
) -> dict[int, float]:
    """Return {id: seconds} for every object that was inside the polygon `zone`, all its visits added up.

    `times` is the moment of each frame in seconds, as `read_video` gives it. The time between two sightings counts when
    the object was inside at both, so one that was inside in a single frame gets 0. `wait` is explained in `in_zone`.
    """
    tracks = list(tracks)
    sides = _sides(tracks, zone, wait)
    times = frame_times(times, len(tracks))
    seconds = {}
    for number, (frames, inside) in sides.items():
        if inside.any():
            seconds[number] = float(np.diff(times[frames])[inside[:-1] & inside[1:]].sum())
    return seconds


def heatmap(image: ImageInput, tracks: Iterable[Detections]) -> Image.Image:
    """Tint `image`, one of the frames, where objects were: from blue for a short time to red for the longest.

    Every frame an object is seen in counts the same, so one that stands still adds up. Ids are not needed.
    """
    result = to_rgb(load(image))
    width, height = result.size
    points = np.concatenate([np.empty((0, 2)), *(ground_points(found.boxes) for found in tracks)])
    if not len(points):
        return result
    spread = max(width, height) / 50  # pixels, about the shaking of a box
    shape = [max(1, round(4 * side / spread)) for side in (height, width)]  # a coarse grid, 4 cells for each spread
    x, y = points.T
    heat, *edges = np.histogram2d(y.clip(0, height), x.clip(0, width), shape, [(0, height), (0, width)])
    down, across = (np.exp(-(((side[:-1, None] - side[:-1]) / spread) ** 2) / 2) for side in edges)
    heat = down @ heat @ across  # a Gaussian blur, first down and then across
    heat = np.asarray(Image.fromarray((heat / heat.max()).astype(np.float32)).resize(result.size, Image.BILINEAR))
    ramp = (0, 0, 255, 255), (0, 255, 255, 0), (255, 255, 0, 0)  # red, green and blue of: blue, cyan, yellow, red
    colour = np.stack([np.interp(heat, (0, 1 / 3, 2 / 3, 1), stops) for stops in ramp], axis=2)
    strength = 0.7 * np.sqrt(heat)[..., None]  # the root keeps short visits visible
    return Image.fromarray((np.asarray(result) * (1 - strength) + colour * strength).round().astype(np.uint8))


def _sides(
    tracks: list[Detections], zone: Sequence[Sequence[float]], wait: int
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {id: (frames, whether it was inside in each)}, without changes of side shorter than `wait` sightings."""
    zone = polygon(zone)
    if wait < 1:
        raise ValueError(f"wait must be at least 1, not {wait!r}")
    sides = {}
    for number, (frames, points) in paths(tracks).items():
        inside = _inside(points, zone)
        changes = np.flatnonzero(inside[1:] != inside[:-1]) + 1
        for start, end in zip(changes, [*changes[1:], len(inside)]):
            if end - start < wait:
                inside[start:end] = inside[start - 1]
        sides[number] = frames, inside
    return sides


def _checked(found: Detections) -> tuple[np.ndarray, np.ndarray]:
    if found.ids is None:
        raise ValueError("These detections have no ids. Pass them through `track` first.")
    return np.asarray(found.ids), found.boxes


def boxes_by_id(tracks: Iterable[Detections]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {id: (frames, boxes)}."""
    seen = {}
    for frame, (ids, boxes) in enumerate(map(_checked, tracks)):
        for number, box in zip(ids.tolist(), boxes):
            seen.setdefault(number, ([], []))[0].append(frame)
            seen[number][1].append(box)
    return {number: (np.array(frames), np.array(boxes)) for number, (frames, boxes) in seen.items()}


def _main_labels(tracks: list[Detections]) -> dict[int, str]:
    """Return {id: the label it had in most frames}. In a tie, the one seen first."""
    votes = {}
    for found in tracks:
        for number, label in zip(np.asarray(found.ids).tolist(), found.labels):
            votes.setdefault(number, Counter())[label] += 1
    return {number: count.most_common(1)[0][0] for number, count in votes.items()}  # ties keep the order of adding


def ground_points(boxes: np.ndarray) -> np.ndarray:
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)


def _points(points: Sequence[Sequence[float]], name: str) -> np.ndarray:
    try:
        array = np.array(points, float)
    except (TypeError, ValueError):
        array = np.empty(0)
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be made of (x, y) points, not {points!r}")
    return array


def polygon(corners: Sequence[Sequence[float]], name: str = "The zone") -> np.ndarray:
    """Check the corners of a polygon and return them as an array."""
    array = _points(corners, name)
    if len(array) < 3 or not signed_area(array - array[0]):
        raise ValueError(f"{name} needs at least three corners that are not on one line")
    return array


def signed_area(corners: np.ndarray) -> float:
    """The area of a polygon, below 0 when its corners run the other way round."""
    x, y = corners.T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def frame_times(times: Sequence[float], count: int) -> np.ndarray:
    """Check that there is a time for each of `count` frames."""
    array = np.asarray(times, float)
    if array.shape != (count,) or not (np.diff(array) >= 0).all():
        raise ValueError(f"times needs one rising number of seconds for each of the {count} frames")
    return array


def _inside(points: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """A point is inside when a ray from it to the right meets an odd number of edges."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    for (x1, y1), (x2, y2) in zip(zone, np.roll(zone, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) / (y2 - y1) * (x2 - x1))
    return inside
