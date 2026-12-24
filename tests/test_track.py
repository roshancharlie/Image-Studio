import numpy as np

from image_studio.detect import Detections
from image_studio.track import track


def frame(*objects):
    """Each object is (left, score) or (left, score, label), in a box of 40 x 100."""
    boxes = [(item[0], 0, item[0] + 40, 100) for item in objects]
    labels = [item[2] if len(item) > 2 else "person" for item in objects]
    return Detections(np.array(boxes, float).reshape(-1, 4), np.array([item[1] for item in objects], float), labels)


def ids(frames, **options):
    return [found.ids.tolist() for found in track(frames, **options)]


def test_two_people_who_cross_keep_their_ids():
    def at(t):
        first, second = (6 * t, 0.9), (600 - 6 * t, 0.9)
        return frame(first) if 46 <= t <= 54 else frame(first, second)  # the second is hidden while they pass

    tracks = list(track(map(at, range(100))))

    assert tracks[0].ids.tolist() == tracks[99].ids.tolist() == [1, 2]
    assert tracks[50].ids.tolist() == [1]
    assert tracks[99].boxes[:, 0].tolist() == [594, 6]  # the boxes stay those of the detector


def test_a_weak_box_continues_an_object_but_never_starts_one():
    assert ids([frame((0, 0.9)), frame((0, 0.2), (300, 0.2)), frame((0, 0.9))]) == [[1], [1], [1]]


def test_a_weak_box_does_not_end_a_gap():
    assert ids([frame((0, 0.9)), frame(), frame((0, 0.2)), frame((0, 0.9))]) == [[1], [], [], [1]]


def test_an_object_hidden_too_long_gets_a_new_id():
    def after(gap):
        return ids([frame((0, 0.9)), *[frame()] * gap, frame((0, 0.9))], max_gap=5)[-1]

    assert after(5) == [1]
    assert after(6) == [2]


def test_another_class_in_the_same_place_is_another_object():
    assert ids([frame((0, 0.9, "person")), frame((0, 0.9, "dog")), frame((0, 0.9, "person"))]) == [[1], [2], [1]]


def test_the_best_overlap_wins():
    assert ids([frame((0, 0.9), (30, 0.9)), frame((28, 0.9), (2, 0.9))]) == [[1, 2], [2, 1]]


def test_frames_are_read_one_at_a_time_and_nothing_found_is_fine():
    def endless():
        while True:
            yield frame()

    found = next(track(endless()))

    assert found.ids.tolist() == [] and found.boxes.shape == (0, 4)


def test_masks_stay_with_their_objects():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    masks = np.zeros((2, 80, 80), bool)
    masks[1] = True
    found = Detections(boxes, np.array([0.2, 0.9]), ["dog", "dog"], masks=masks)  # the first is too weak to follow
    (tracked,) = track([found])
    assert tracked.masks.shape == (1, 80, 80) and tracked.masks.all()
