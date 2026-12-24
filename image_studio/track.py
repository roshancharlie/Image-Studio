"""Follow objects through a video: the same object keeps the same id.

Our own matching, after the main idea of ByteTrack: a weak box may continue an object, but never start one. Optimal
instead of best-first pairing, and OC-SORT's speed correction after a gap, did not help on MOT17 and were left out.
"""

from collections.abc import Iterable, Iterator

import numpy as np

from .detect import Detections

# Noise of the motion filter per frame, as a share of the object's height: position 1/20, speed 1/80.
_POSITION, _SPEED = (1 / 20) ** 2, (1 / 80) ** 2


class _Track:
    """One object, with a Kalman filter for constant speed. `position` is center x, center y, width, height."""

    def __init__(self, number: int, label: str, seen: np.ndarray):
        self.number, self.label = number, label
        self.position, self.speed = seen, np.zeros(4)
        # Uncertainty of position, of both together, and of speed. In heights, so one set serves all four numbers.
        self.pp, self.pv, self.vv = 4 * _POSITION, 0.0, 100 * _SPEED
        self.missed = 0  # frames since it was last seen

    def predict(self) -> None:
        if self.missed:
            self.speed[2:] = 0  # a hidden object keeps its size
        self.position = self.position + self.speed
        self.pp += 2 * self.pv + self.vv + _POSITION
        self.pv += self.vv
        self.vv += _SPEED
        self.missed += 1

    def update(self, seen: np.ndarray) -> None:
        total = self.pp + _POSITION
        error = seen - self.position
        self.position = self.position + self.pp / total * error
        self.speed = self.speed + self.pv / total * error
        self.vv -= self.pv**2 / total
        self.pp, self.pv = self.pp * _POSITION / total, self.pv * _POSITION / total
        self.missed = 0


def track(frames: Iterable[Detections], min_score: float = 0.5, max_gap: int = 30) -> Iterator[Detections]:
    """Yield the objects of each frame with their `ids`. `frames` are the detections of a video, in order.

    An object needs `min_score` once to get an id; weaker boxes only continue an object that is already followed, and
    are dropped otherwise. So detect with a low limit, such as 0.1. An object hidden for more than `max_gap` frames gets
    a new id.
    """
    tracks: list[_Track] = []
    count = 0
    for found in frames:
        corners = np.asarray(found.boxes, float).reshape(-1, 4)
        seen = np.hstack([(corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]])
        strong = found.scores >= min_score
        for item in tracks:
            item.predict()

        ids = np.zeros(len(seen), int)  # 0: no object yet
        for group, limit, longest in ((strong, 0.2, max_gap), (~strong, 0.5, 0)):  # a weak box cannot end a gap
            free = [item for item in tracks if 0 < item.missed <= longest + 1]
            for item, box in _match(free, seen, found.labels, np.flatnonzero(group), limit):
                item.update(seen[box])
                ids[box] = item.number
        for box in np.flatnonzero(strong & (ids == 0)):
            count += 1
            ids[box] = count
            tracks.append(_Track(count, found.labels[box], seen[box]))
        tracks = [item for item in tracks if item.missed <= max_gap]

        keep = np.flatnonzero(ids)
        yield Detections(
            corners[keep],
            found.scores[keep],
            [found.labels[i] for i in keep],
            ids[keep],
            None if found.masks is None else found.masks[keep],
        )


def _match(
    tracks: list[_Track], seen: np.ndarray, labels: list[str], group: np.ndarray, limit: float
) -> list[tuple[_Track, int]]:
    """Pair tracks with the boxes in `group` that they overlap by at least `limit`, best overlap first."""
    if not tracks or not len(group):
        return []
    guess, box = np.array([item.position for item in tracks])[:, None], seen[group][None]
    low = np.maximum(guess[..., :2] - guess[..., 2:] / 2, box[..., :2] - box[..., 2:] / 2)
    high = np.minimum(guess[..., :2] + guess[..., 2:] / 2, box[..., :2] + box[..., 2:] / 2)
    shared = (high - low).clip(0).prod(axis=2)
    overlap = shared / (guess[..., 2:].prod(axis=2) + box[..., 2:].prod(axis=2) - shared).clip(1e-9)
    overlap[np.array([item.label for item in tracks])[:, None] != np.array(labels)[group][None]] = 0

    pairs, used_tracks, used_boxes = [], set(), set()
    for row, column in zip(*np.unravel_index(np.argsort(-overlap, axis=None), overlap.shape)):
        if overlap[row, column] < limit:
            break
        if row not in used_tracks and column not in used_boxes:
            used_tracks.add(row)
            used_boxes.add(column)
            pairs.append((tracks[row], int(group[column])))
    return pairs
