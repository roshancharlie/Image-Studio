"""Real speed and size from a picture, for flat ground seen by a camera that does not move."""
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
from PIL import Image

from .count import boxes_by_id, frame_times, ground_points, polygon, signed_area
from .detect import Detections

# A box this close to the edge of the picture, as a share of its width, is taken as cut off.
_EDGE = 0.0025


class Speed(NamedTuple):
    """Item i of each field describes sighting i of the object. nan: not known there."""
    frames: np.ndarray  # frame numbers, from 0
    kmh: np.ndarray
    error: np.ndarray  # plus or minus, in km/h: how badly the positions fit a line. Large means do not trust it.


def calibrate(points: Sequence[Sequence[float]], metres: Sequence[Sequence[float]]) -> np.ndarray:
    """Return the 3x3 matrix that turns pixels into metres on the ground, for `speed` and `area`.

    `points` are four or more (x, y) pixels of marks on the ground, no three on one line, and `metres` their real (x, y)
    positions, from any corner: (0, 0), (3.5, 0), (3.5, 10), (0, 10) for 10 m of a lane 3.5 m wide. Put the marks
    around what you measure: outside of them, small mistakes grow fast.
    """
    pixels, ground = (np.array(p, float) for p in (points, metres))
    if pixels.ndim != 2 or pixels.shape != ground.shape or pixels.shape[1] != 2 or len(pixels) < 4:
        raise ValueError("Calibration needs at least four (x, y) points, and a position in metres for each")
    (pixels, before), (ground, after) = _centred(pixels), _centred(ground)
    x, y, one, zero = *pixels.T, np.ones(len(pixels)), np.zeros(len(pixels))
    rows = [
        np.stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u] if first else
                 [zero, zero, zero, x, y, one, -u * x, -u * y, -u], axis=1)
        for first, u in ((True, ground[:, 0]), (False, ground[:, 1]))
    ]
    _, strength, solutions = np.linalg.svd(np.concatenate(rows))
    fitted = solutions[-1].reshape(3, 3)
    matrix = np.linalg.inv(after) @ fitted @ before
    depth = _depth(np.array(points, float), matrix)
    # Several answers fit, or none that is flat, or the horizon would run between the marks.
    unclear = strength[7] < 1e-6 * strength[0] or abs(np.linalg.det(fitted)) < 1e-6
    if unclear or depth.min() * depth.max() <= 0:
        raise ValueError(
            "These points do not fit flat ground. Give both lists in the same order, with no three points on one line"
        )
    return matrix / depth.mean()  # depth is now above 0 for all ground on this side of the horizon


def speed(
    tracks: Iterable[Detections], calibration: np.ndarray, times: Sequence[float], size: tuple[int, int],
    window: float = 1.5,
) -> dict[int, Speed]:
    """Return {id: Speed} for objects that move on the calibrated ground. The camera must stand still.

    `times` is the moment of each frame in seconds, as `read_video` gives it, and `size` the (width, height) of the
    frames: an object cut off by their edge has no known place on the ground, so its speed is nan there. Each speed is
    that of a straight line through the positions within `window` seconds around the sighting: a longer window shakes
    less, but reacts later.
    """
    tracks = list(tracks)
    times = frame_times(times, len(tracks))
    if not window > 0:
        raise ValueError(f"window must be above 0 seconds, not {window!r}")
    speeds = {}
    width, height = size
    edge = _EDGE * width
    for number, (frames, boxes) in boxes_by_id(tracks).items():
        ground = _to_ground(ground_points(boxes), calibration)
        whole = (boxes[:, 0] > edge) & (boxes[:, 2] < width - edge) & (boxes[:, 3] < height - edge)
        known = whole & np.isfinite(ground).all(axis=1)
        kmh, error = np.full((2, len(frames)), np.nan)
        if known.any():
            kmh[known], error[known] = _fit(times[frames[known]], ground[known], window)
        speeds[number] = Speed(frames, kmh, error)
    return speeds


def area(shape: Sequence[Sequence[float]] | np.ndarray | Image.Image, calibration: np.ndarray | None = None) -> float:
    """Return the size of a flat shape on the calibrated ground in square metres, or in pixels without `calibration`.

    `shape` is a polygon, a list of (x, y) corners, or a mask as large as the picture: True or 128 to 255 is inside.
    """
    flat = np.asarray(shape)
    if flat.ndim == 2 and flat.shape[1] != 2:
        if flat.dtype not in (bool, np.uint8):
            raise ValueError(f"A mask must be bool or uint8, not {flat.dtype}")
        rows, columns = np.nonzero(flat if flat.dtype == bool else flat >= 128)
        if calibration is None:
            return float(len(rows))
        depth = _depth(np.stack([columns, rows], axis=1) + 0.5, calibration)
        # How much ground one pixel covers grows with its distance.
        size = abs(np.linalg.det(calibration)) * (1 / depth ** 3).sum()
    else:
        corners = polygon(shape, "The shape")
        if calibration is None:
            return abs(signed_area(corners))
        depth, size = _depth(corners, calibration), abs(signed_area(_to_ground(corners, calibration)))
    if (depth <= 0).any():
        raise ValueError("The shape reaches the horizon, so it is not all on the ground")
    return float(size)


def _fit(times: np.ndarray, ground: np.ndarray, window: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit a line through the positions around each moment. Returns its speed and twice its standard error, in km/h."""
    times, ground = times - times.mean(), ground - ground.mean(axis=0)
    first = np.searchsorted(times, times - window / 2 - 1e-6)
    last = np.searchsorted(times, times + window / 2 + 1e-6)
    count = last - first

    def total(values: np.ndarray) -> np.ndarray:  # over each window
        sums = np.concatenate([np.zeros((1, *values.shape[1:])), values.cumsum(axis=0)])
        return sums[last] - sums[first]

    with np.errstate(divide="ignore", invalid="ignore"):  # too few sightings give nan
        time, place = total(times) / count, total(ground) / count[:, None]
        spread = total(times ** 2) - count * time ** 2
        velocity = (total(times[:, None] * ground) - (count * time)[:, None] * place) / spread[:, None]
        pace = np.hypot(*velocity.T)
        heading = velocity / pace[:, None]
        scatter = total(ground[:, :, None] * ground[:, None])
        scatter -= count[:, None, None] * place[:, :, None] * place[:, None]
        rest = np.einsum("ni,nij,nj->n", heading, scatter, heading) - pace ** 2 * spread  # not explained by the line
        error = 2 * np.sqrt(rest.clip(0) / (count - 2) / spread)
    enough = (count >= 4) & (spread > 1e-9)
    return np.where(enough, pace, np.nan) * 3.6, np.where(enough, error, np.nan) * 3.6


def _to_ground(points: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    """Turn pixels into metres. Points at or above the horizon become nan."""
    depth = _depth(points, calibration)
    depth = np.where(depth > 0, depth, np.nan)
    return (points @ calibration[:2, :2].T + calibration[:2, 2]) / depth[:, None]


def _depth(points: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    return points @ calibration[2, :2] + calibration[2, 2]


def _centred(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move and scale points to about 1 around 0, which keeps the fit exact. Returns them and the matrix for it."""
    middle, scale = points.mean(axis=0), 1 / max(points.std(), 1e-9)
    x, y = -middle * scale
    return (points - middle) * scale, np.array([[scale, 0, x], [0, scale, y], [0, 0, 1]])
