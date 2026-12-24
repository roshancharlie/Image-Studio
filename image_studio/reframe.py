"""Turn a wide video into a tall or square one with a crop that follows the people in it."""

from bisect import bisect
from collections.abc import Iterator
from os import PathLike

import numpy as np
from PIL import Image

from .detect import detect, detect_faces
from .video import read_video, shots

_EVERY = 0.5  # seconds between looks for people; four a second was hardly better, one a second worse
_PLACES = 61  # places the crop can take, from one end of the frame to the other
_MOVE = 1.0  # moving by one crop width must pay for itself: it costs as much as losing everyone in one look
_OFF_CENTRE = 0.1  # small, so that people are centred but never cut off for it
_SOFTEN = 0.4  # seconds; turns the steps of the path into smooth camera moves


def reframe(path: str | PathLike, size: tuple[int, int] = (1080, 1920)) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds, image) of the video cropped to the shape of `size`, for `write_video`.

    The crop follows faces, then people without a visible face, then other objects, and is centred when nothing is
    found. It is planned a whole shot ahead, so it keeps still when it can and jumps only at cuts. Reads the file twice.
    """
    if min(size) < 1:
        raise ValueError(f"size must be above 0, not {size}")
    starts, plans = _plan(path, size)
    for seconds, image in read_video(path):
        times, places = plans[bisect(starts, seconds) - 1]
        axis, window = _window(image.size, size)
        start = float(np.interp(seconds, times, places)) * (image.size[axis] - window)
        box = (start, 0, start + window, image.height) if axis == 0 else (0, start, image.width, start + window)
        yield seconds, image.resize(size, Image.Resampling.BICUBIC, box=box)  # parts of a pixel keep moves smooth


def _window(frame: tuple[int, int], size: tuple[int, int]) -> tuple[int, float]:
    """The side the crop slides along (0: x, 1: y) and the crop's length on it, in pixels."""
    axis = 0 if frame[0] * size[1] > frame[1] * size[0] else 1
    return axis, frame[1 - axis] * size[axis] / size[1 - axis]


def _plan(path, size) -> tuple[list[float], list[tuple[np.ndarray, np.ndarray]]]:
    """When each shot starts, and its (seconds, places): 0 is the left or top end of the frame, 1 the other end."""
    starts, looks, last = [], [], None

    def look(seconds, frame):
        axis, window = _window(frame.size, size)
        times, scores, _ = looks[-1]
        if not times or seconds > times[-1]:
            # The last look can come right after another, and then counts for less.
            counts = min(1, (seconds - times[-1]) / _EVERY) if times else 1
            times.append(seconds)
            scores.append(counts * _score(*_people(frame), axis, window, frame.size[axis]))

    for seconds, frame, first in shots(read_video(path)):
        if first:
            if last is not None:
                look(*last)  # the end of a shot, so that the crop is right until the cut
            starts.append(seconds)
            axis, window = _window(frame.size, size)
            looks.append(([], [], _MOVE * (frame.size[axis] - window) / window))
        if first or seconds >= looks[-1][0][-1] + _EVERY:
            look(seconds, frame)
        last = seconds, frame
    if last is not None:
        look(*last)
    return starts, [_soften(np.array(times), _path(np.array(scores), cost)) for times, scores, cost in looks]


def _people(frame: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Boxes to keep in view and how much each counts: people by their size, shown by their face when it is seen."""
    found, faces = detect(frame, min_score=0.3), detect_faces(frame).boxes
    area = (found.boxes[:, 2:] - found.boxes[:, :2]).prod(axis=1)
    middle = (faces[:, :2] + faces[:, 2:]) / 2
    boxes, weights, free = [], [], np.ones(len(faces), bool)
    for body, weight in ((found.boxes[i], area[i]) for i, label in enumerate(found.labels) if label == "person"):
        head = np.array([*body[:3], body[1] + 0.6 * (body[3] - body[1])])
        own = np.flatnonzero(((middle >= head[:2]) & (middle <= head[2:])).all(axis=1))
        if len(own):
            widest = own[np.argmax(faces[own, 2] - faces[own, 0])]
            free[widest] = False
            boxes.append(faces[widest])
        else:
            boxes.append(body)
        weights.append(weight)
    for face in faces[free]:  # a close-up can show a face without the person being found; a body is about 6 faces large
        boxes.append(face)
        weights.append(6 * (face[2:] - face[:2]).prod())
    return (np.array(boxes), np.array(weights)) if boxes else (found.boxes, area)


def _score(boxes: np.ndarray, weights: np.ndarray, axis: int, window: float, length: int) -> np.ndarray:
    """How good each place is for the crop: the share of the boxes it keeps, and slightly less when off their middle."""
    if not len(boxes) or not weights.sum():
        return np.zeros(_PLACES)
    start = np.linspace(0, length - window, _PLACES)
    low, high, weights = boxes[:, axis], boxes[:, axis + 2], weights / weights.sum()
    kept = np.minimum(high, start[:, None] + window) - np.maximum(low, start[:, None])
    off = abs(start + window / 2 - weights @ (low + high) / 2) / window
    return kept.clip(0) / (high - low).clip(1e-6) @ weights - _OFF_CENTRE * off


def _path(scores: np.ndarray, cost: float) -> np.ndarray:
    """The place for each look, 0 to 1, with the best total score after paying `cost` for a move across the frame."""
    if not scores.any():
        return np.full(len(scores), 0.5)
    places = np.linspace(0, 1, _PLACES)
    moves = cost * abs(places[:, None] - places)
    best, came_from = scores[0], []
    for score in scores[1:]:
        totals = best[:, None] - moves
        came_from.append(totals.argmax(axis=0))
        best = totals.max(axis=0) + score
    path = [int(best.argmax())]
    for before in reversed(came_from):
        path.append(int(before[path[-1]]))
    return places[path[::-1]]


def _soften(times: np.ndarray, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The path in steps of 1/20 second, blurred over time so that the camera starts and stops gently."""
    reach = 3 * _SOFTEN
    fine = np.arange(times[0] - reach, times[-1] + 2 * reach, 0.05)
    side = np.arange(-reach, reach + 0.01, 0.05)
    blur = np.exp(-((side / _SOFTEN) ** 2) / 2)
    padded = np.pad(np.interp(fine, times, places), len(side) // 2, mode="edge")
    return fine, np.convolve(padded, blur / blur.sum(), mode="valid")
