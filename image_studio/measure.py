"""Real speed and size from a picture, for flat ground seen by a camera that does not move."""

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
from PIL import Image

from .count import boxes_by_id, frame_times, ground_points, polygon, signed_area
from .detect import Detections
from .image import ImageInput, load

# A box this close to the edge of the picture, as a share of its width, is taken as cut off.
_EDGE = 0.0025
# camera_shift works on a gray copy about _WIDE pixels on its long side, cut into square tiles of _TILE pixels. A tile
# counts with a contrast of _CONTRAST gray levels and a match (correlation) of _SAME. It needs _USABLE of all tiles to
# count, and _AGREE of those to move alike, within _NEAR pixels of the small copy.
_WIDE, _TILE, _CONTRAST, _SAME, _USABLE, _AGREE, _NEAR = 480, 32, 3.0, 0.7, 0.1, 0.65, 0.5
_BOTH = 0.003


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
        np.stack(
            [x, y, one, zero, zero, zero, -u * x, -u * y, -u]
            if first
            else [zero, zero, zero, x, y, one, -u * x, -u * y, -u],
            axis=1,
        )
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
    tracks: Iterable[Detections],
    calibration: np.ndarray,
    times: Sequence[float],
    size: tuple[int, int],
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
        size = abs(np.linalg.det(calibration)) * (1 / depth**3).sum()
    else:
        corners = polygon(shape, "The shape")
        if calibration is None:
            return abs(signed_area(corners))
        depth, size = _depth(corners, calibration), abs(signed_area(_to_ground(corners, calibration)))
    if (depth <= 0).any():
        raise ValueError("The shape reaches the horizon, so it is not all on the ground")
    return float(size)


def camera_shift(reference: ImageInput, frame: ImageInput) -> tuple[float, float] | None:
    """Return how far the picture moved from `reference` to `frame`, as (x, y) pixels, or None if it cannot tell.

    A point at p in `reference` is now at p + (x, y). `speed` and `crossings` need a camera that stands still: compare
    with the frame the marks were placed on, not the one before, or a slow drift stays unseen. Most parts of the
    picture decide, so moving people and cars do not. None also means the camera may have turned or zoomed.
    """
    reference, frame = load(reference), load(frame)
    if reference.size != frame.size:
        raise ValueError(f"the two pictures must have the same size: got {reference.size} and {frame.size}")
    scale = max(1, round(max(reference.size) / _WIDE))
    a, b = (_smooth_gray(image, scale) for image in (reference, frame))
    height, width = a.shape
    if min(height, width) < 2 * _TILE:
        return None

    # Moving objects can make the highest peak, so keep the shift that explains the most tiles.
    def matching(shift: tuple[int, int]) -> int:
        x, y, tiles, contrast = _tiles(a, *shift)
        match = (tiles * _normal(_cut(b, x + shift[0], y + shift[1]))[0]).mean(axis=(1, 2))
        return int(((match >= 0.8) & (contrast >= _CONTRAST)).sum())

    dx, dy = max(dict.fromkeys(_likely_shifts(a, b)), key=matching)
    x, y, tiles, contrast = _tiles(a, dx, dy)
    # Then move each tile by less than a pixel until it fits (Lucas and Kanade, 1981).
    scaled = np.maximum(contrast, 1e-6)[:, None, None]
    across = (_cut(a, x + 1, y) - _cut(a, x - 1, y)) / 2 / scaled
    down = (_cut(a, x, y + 1) - _cut(a, x, y - 1)) / 2 / scaled
    across, down = (slope - slope.mean(axis=(1, 2), keepdims=True) for slope in (across, down))
    xx, xy, yy = ((p * q).mean(axis=(1, 2)) for p, q in ((across, across), (across, down), (down, down)))
    fine = np.zeros((len(x), 2))
    for _ in range(2):
        rest = _normal(_between(b, x + dx + fine[:, 0], y + dy + fine[:, 1]))[0] - tiles
        ex, ey = (across * rest).mean(axis=(1, 2)), (down * rest).mean(axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):  # a tile with lines one way only has no answer
            step = np.stack([yy * ex - xy * ey, xx * ey - xy * ex], axis=1) / (xx * yy - xy**2)[:, None]
        fine = np.clip(fine - np.clip(np.nan_to_num(step), -1, 1), -2, 2)
    match = (tiles * _normal(_between(b, x + dx + fine[:, 0], y + dy + fine[:, 1]))[0]).mean(axis=(1, 2))
    # A tile with edges one way only, such as a rail, cannot say how far it moved along them.
    both = (xx + yy) / 2 - np.hypot((xx - yy) / 2, xy) >= _BOTH
    good = both & (contrast >= _CONTRAST) & (match >= _SAME) & (np.abs(fine) < 2).all(axis=1)
    shifts = fine[good] + (dx, dy)
    if len(shifts) < max(4, _USABLE * (width // _TILE) * (height // _TILE)):
        return None
    near = np.hypot(*(shifts - np.median(shifts, axis=0)).T) <= _NEAR
    if near.mean() < _AGREE:
        return None
    across, down = np.median(shifts[near], axis=0) * scale
    return float(across), float(down)


def _smooth_gray(image: Image.Image, scale: int) -> np.ndarray:
    gray = np.asarray(image.convert("L").reduce(scale), np.float32)
    gray = (gray[:-2] + 2 * gray[1:-1] + gray[2:]) / 4
    return (gray[:, :-2] + 2 * gray[:, 1:-1] + gray[:, 2:]) / 4


def _likely_shifts(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    """The highest peaks of the correlation of the whole pictures, and no shift."""
    a, b = (image[: a.shape[0] // _TILE * _TILE, : a.shape[1] // _TILE * _TILE] for image in (a, b))  # sizes FFT likes
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    first, second = (np.fft.rfft2((image - image.mean()) * window) for image in (a, b))
    cross = second * first.conj()
    peaks = np.fft.irfft2(cross / (np.abs(cross) + 1e-6), a.shape)
    height, width = a.shape
    found = [(0, 0)]
    for _ in range(4):
        y, x = np.unravel_index(peaks.argmax(), a.shape)
        found.append((int((x + width // 2) % width - width // 2), int((y + height // 2) % height - height // 2)))
        peaks[np.ix_((y + np.arange(-2, 3)) % height, (x + np.arange(-2, 3)) % width)] = -np.inf
    return found


def _tiles(a: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut `a` into the tiles that stay inside the picture after the shift. Returns their x, y, pixels, contrast."""
    height, width = a.shape
    xs = np.arange(max(1, 1 - dx), min(width - _TILE, width - _TILE - dx + 1), _TILE)
    ys = np.arange(max(1, 1 - dy), min(height - _TILE, height - _TILE - dy + 1), _TILE)
    x, y = (grid.ravel() for grid in np.meshgrid(xs, ys))
    return (x, y, *_normal(_cut(a, x, y)))


def _cut(a: np.ndarray, x: np.ndarray, y: np.ndarray, side: int = _TILE) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(a, (side, side))[y, x]


def _between(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Like `_cut`, at positions between pixels, up to 2 pixels outside the picture."""
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (part.astype(np.float32)[:, None, None] for part in (x - left, y - top))
    tiles = _cut(np.pad(a, 3, "edge"), left + 3, top + 3, _TILE + 1)
    rows = tiles[:, :-1] * (1 - fy) + tiles[:, 1:] * fy
    return rows[:, :, :-1] * (1 - fx) + rows[:, :, 1:] * fx


def _normal(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take the light out of each tile: mean 0, spread 1. Returns the tiles and their spread before.

    An even slope of brightness goes too: on a clear sky it looks the same wherever the camera points.
    """
    flat = tiles.reshape(-1, _TILE * _TILE)
    down, across = np.indices((_TILE, _TILE), np.float32).reshape(2, -1) - (_TILE - 1) / 2
    light = np.stack([np.ones_like(down) / _TILE, *(slope / np.linalg.norm(slope) for slope in (down, across))])
    flat = flat - flat @ light.T @ light
    spread = np.sqrt((flat**2).mean(axis=1))
    return (flat / np.maximum(spread, 1e-6)[:, None]).reshape(tiles.shape), spread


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
        spread = total(times**2) - count * time**2
        velocity = (total(times[:, None] * ground) - (count * time)[:, None] * place) / spread[:, None]
        pace = np.hypot(*velocity.T)
        heading = velocity / pace[:, None]
        scatter = total(ground[:, :, None] * ground[:, None])
        scatter -= count[:, None, None] * place[:, :, None] * place[:, None]
        rest = np.einsum("ni,nij,nj->n", heading, scatter, heading) - pace**2 * spread  # not explained by the line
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
