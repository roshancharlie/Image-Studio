import numpy as np
import pytest
from PIL import Image

from image_studio.count import count_crossings, crossings, heatmap, in_zone, paths, time_in_zone
from image_studio.detect import Detections

LINE = (0, 100), (200, 100)  # drawn from left to right, so down is entering
SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def frame(*objects, labels=None):
    """Each object is (id, x, y), standing at x, y in a box of 20 x 50."""
    boxes = [(x - 10, y - 50, x + 10, y) for _, x, y in objects]
    ids = np.array([number for number, _, _ in objects], int)
    return Detections(np.array(boxes, float).reshape(-1, 4), np.ones(len(ids)), labels or ["person"] * len(ids), ids)


def walk(*points):
    """One object, seen at each point in turn. None is a frame where it was missed."""
    return [frame() if point is None else frame((7, *point)) for point in points]


def test_paths_give_the_frames_and_ground_points():
    found = paths([frame((1, 50, 60)), frame(), frame((2, 5, 90), (1, 54, 66))])

    assert list(found) == [1, 2]
    assert found[1][0].tolist() == [0, 2] and found[1][1].tolist() == [[50, 60], [54, 66]]
    assert found[2][0].tolist() == [2] and found[2][1].tolist() == [[5, 90]]


@pytest.mark.parametrize(
    "points, expected",
    [
        ([(50, 80), (50, 120)], (1, 0)),
        ([(50, 120), (50, 80)], (0, 1)),
        ([(50, 80), (50, 120), (50, 80)], (1, 1)),
        ([(50, 80), (50, 100), (50, 120)], (1, 0)),  # exactly on the line in between
        ([(50, 80), (50, 100), (50, 80)], (0, 0)),  # touches it and goes back
        ([(50, 80), None, None, (50, 120)], (1, 0)),  # missed while it crossed
        ([(50, 80)], (0, 0)),  # seen once
        ([(50, 80)] + [(50, 98), (50, 102)] * 9, (0, 0)),  # stands on the line and shakes
        ([(50, 80)] + [(50, 98), (50, 102)] * 9 + [(50, 120)], (1, 0)),  # and then goes on
        ([(250, 80), (250, 120)], (0, 0)),  # past the end of the line
        ([(250, 80), (250, 120), (50, 120), (50, 80)], (0, 1)),  # around the end, then back across
        ([(150, 80), (150, 98), (250, 98), (250, 120)], (0, 0)),  # follows the line and passes its end
    ],
)
def test_crossings(points, expected):
    assert count_crossings(walk(*points), *LINE) == expected


def test_crossings_of_several_objects_and_a_swapped_line():
    tracks = [frame((1, 50, 80), (2, 90, 130)), frame((2, 90, 70), (1, 50, 125)), frame((3, 20, 20))]

    assert count_crossings(tracks, *LINE) == (1, 1)
    assert count_crossings(tracks[:1] + [frame((1, 50, 125))], *reversed(LINE)) == (0, 1)


def test_crossings_list_the_id_frame_and_direction():
    tracks = [
        frame((1, 50, 80), (2, 90, 130)),
        frame((1, 50, 102)),
        frame(),  # 1 is on the line, then missed
        frame((2, 90, 70)),
        frame((1, 50, 120)),
        frame((1, 50, 80)),
    ]

    assert crossings(iter(tracks), *LINE) == [(2, 3, False), (1, 4, True), (1, 5, False)]


def test_crossings_by_class():
    tracks = [
        frame((1, 50, 80), (2, 90, 130), (3, 20, 20), labels=["car", "bus", "dog"]),
        frame((1, 50, 120), (2, 90, 70), (3, 20, 20), labels=["car", "bus", "dog"]),
    ]

    found = count_crossings(iter(tracks), *LINE, by_class=True)

    assert found == {"car": (1, 0), "bus": (0, 1)}  # the dog never crossed
    assert tuple(map(sum, zip(*found.values()))) == count_crossings(tracks, *LINE)


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["car", "truck", "car"], "car"),  # not the label it had while crossing
        (["truck", "car"], "truck"),  # a tie: the one seen first
    ],
)
def test_a_changing_label_is_one_object(labels, expected):
    tracks = [frame((7, 50, y), labels=[label]) for y, label in zip((80, 120, 130), labels)]

    assert count_crossings(tracks, *LINE, by_class=True) == {expected: (1, 0)}


def test_zone_lists_the_ids_inside_for_each_frame():
    tracks = [frame((1, 50, 50), (2, 150, 50)), frame(), frame((2, 99, 50), (1, 50, 101))]
    notched = [(0, 0), (100, 0), (100, 100), (50, 20), (0, 100)]  # the middle is cut out from below

    assert [ids.tolist() for ids in in_zone(tracks, SQUARE)] == [[1], [], [2]]
    assert [ids.tolist() for ids in in_zone([frame((1, 50, 50), (2, 5, 50))], notched)] == [[2]]


@pytest.mark.parametrize(
    "points, seconds",
    [
        ([(50, 50)] * 4, {7: 2.5}),  # the times are uneven, as phones film
        ([(50, 50), None, None, (50, 50)], {7: 2.5}),  # missed, but inside before and after
        ([(50, 50), None, None, (150, 50)], {7: 0}),  # left at an unknown moment
        ([(50, 50), (50, 50), (150, 50), (50, 50)], {7: 0.1}),  # came back, but was only seen once
        ([(150, 50)] * 4, {}),
    ],
)
def test_time_in_zone(points, seconds):
    assert time_in_zone(walk(*points), SQUARE, [0, 0.1, 2, 2.5]) == pytest.approx(seconds)


def test_heatmap_is_hottest_where_an_object_stood():
    grey = Image.new("RGB", (400, 200), (128, 128, 128))
    tracks = [frame((1, 300, 120), (2, 5 * i, 60)) for i in range(40)]  # 1 stands still, 2 walks past

    heat = np.asarray(heatmap(grey, iter(tracks))).astype(int)

    y, x = np.unravel_index((heat[..., 0] - heat[..., 1]).argmax(), (200, 400))
    assert abs(x - 300) <= 4 and abs(y - 120) <= 4
    assert heat[60, 100, 2] > 128 + 10  # the walk shows, in blue
    assert (heat[190, 20] == 128).all()  # nobody was here
    assert heatmap(grey, [frame((1, 450, 200))]).size == grey.size  # partly outside the picture
    assert (np.asarray(heatmap(grey, [frame()])) == 128).all()


@pytest.mark.parametrize(
    "wait, frames, seconds",
    [
        (1, [1, 2, 4, 5, 9], 2),
        (2, [1, 2, 3, 4, 5], 4),  # out at 3 and in at 9 did not last
        (3, [], None),  # it was never inside three times in a row
    ],
)
def test_zone_waits_until_a_change_lasts(wait, frames, seconds):
    out, inside = (50, 105), (50, 95)
    tracks = walk(out, inside, inside, out, inside, inside, None, out, out, inside)  # missed at 6

    assert [i for i, ids in enumerate(in_zone(iter(tracks), SQUARE, wait)) if 7 in ids] == frames
    assert time_in_zone(iter(tracks), SQUARE, range(10), wait).get(7) == seconds


def test_nothing_found():
    for tracks in ([], [frame(), frame()]):
        assert paths(tracks) == {} == time_in_zone(tracks, SQUARE, range(len(tracks)))
        assert crossings(tracks, *LINE) == []
        assert count_crossings(tracks, *LINE) == (0, 0)
        assert count_crossings(tracks, *LINE, by_class=True) == {}


def test_mistakes_are_explained():
    untracked = [Detections(np.empty((0, 4)), np.empty(0), [])]
    for call in (
        paths,
        lambda t: crossings(t, *LINE),
        lambda t: count_crossings(t, *LINE),
        lambda t: count_crossings(t, *LINE, by_class=True),
        lambda t: in_zone(t, SQUARE),
    ):
        with pytest.raises(ValueError, match="track"):
            call(untracked)
    for line in (((5, 5), (5, 5)), ((0, 0), (1, float("nan"))), (1, 2), ((0, 0), (1, 2, 3))):
        with pytest.raises(ValueError, match="line"):
            count_crossings([], *line)
    for zone in ([], [(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], "abc"):
        with pytest.raises(ValueError, match="zone"):
            in_zone([], zone)
    for call in (lambda: in_zone([], SQUARE, 0), lambda: time_in_zone([], SQUARE, [], 0)):
        with pytest.raises(ValueError, match="wait"):
            call()
    for times in ([], [0], [1, 0], 30):
        with pytest.raises(ValueError, match="times"):
            time_in_zone(walk((1, 1), (2, 2)), SQUARE, times)
