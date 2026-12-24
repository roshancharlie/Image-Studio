from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio.detect import Detections
from image_studio.measure import area, calibrate, speed

# A road seen from above and behind: 3.5 x 30 m, narrower where it is far away.
MARKS = [(200, 700), (800, 700), (560, 300), (440, 300)]
METRES = [(0, 0), (3.5, 0), (3.5, 30), (0, 30)]
SIZE = (1000, 800)


def to_pixels(points):
    """The camera itself, from metres to pixels."""
    x, y, depth = np.linalg.inv(calibrate(MARKS, METRES)) @ np.c_[points, np.ones(len(points))].T
    return np.stack([x / depth, y / depth], axis=1)


def drive(positions, shake=0.0, seed=0):
    """One object, a frame per position in metres."""
    points = to_pixels(positions) + np.random.default_rng(seed).normal(0, shake, (len(positions), 2))
    return [Detections(np.array([[x - 20, y - 60, x + 20, y]]), np.ones(1), ["car"], np.array([7])) for x, y in points]


def test_calibration_gives_metres_everywhere_on_the_ground():
    calibration = calibrate(MARKS, METRES)
    x, y, depth = calibration @ np.c_[MARKS, np.ones(4)].T

    assert np.stack([x / depth, y / depth], axis=1) == pytest.approx(np.array(METRES), abs=1e-6)
    more = [(1, 5), (3, 12), (0.5, 20), (2, 29), (3.4, 2)]  # more than four marks work too
    assert area(MARKS, calibrate(to_pixels(more), more)) == pytest.approx(3.5 * 30)


@pytest.mark.parametrize(
    "points, metres",
    [
        (MARKS[:3], METRES[:3]),
        (MARKS, METRES[:3]),
        (MARKS, [(0, 0), (1, 0), (2, 0), (3, 5)]),  # three on one line
        (MARKS, [(0, 0), (1, 1), (2, 2), (3, 3)]),
        ([MARKS[i] for i in (0, 2, 1, 3)], METRES),  # not in the same order
    ],
)
def test_marks_that_cannot_work_are_refused(points, metres):
    with pytest.raises(ValueError):
        calibrate(points, metres)


def test_speed_is_the_same_near_and_far_and_with_uneven_times():
    times = np.cumsum([0, 0.03, 0.04, 0.1, 0.03, 0.07] * 10)
    along = [(1.75, 10 * t) for t in times]  # 10 m/s

    found = speed(drive(along), calibrate(MARKS, METRES), times, SIZE)[7]

    assert found.frames.tolist() == list(range(60))
    assert found.kmh == pytest.approx(36, abs=0.01) and found.error == pytest.approx(0, abs=0.01)


def test_speed_follows_a_change():
    times = np.arange(0, 4, 0.04)
    braking = [(1.75, 10 * min(t, 2)) for t in times]  # 10 m/s, and standing still after 2 seconds

    kmh = speed(drive(braking), calibrate(MARKS, METRES), times, SIZE)[7].kmh

    assert kmh[25] == pytest.approx(36, abs=0.01) and kmh[75] == pytest.approx(0, abs=0.01)


def test_error_is_twice_the_real_spread_of_the_speeds():
    times = np.arange(0, 0.41, 0.04)
    along = [(1.75, 5 + 10 * t) for t in times]
    calibration = calibrate(MARKS, METRES)
    runs = [speed(drive(along, shake=2, seed=seed), calibration, times, SIZE)[7] for seed in range(300)]
    middle = len(times) // 2

    spread = np.std([run.kmh[middle] for run in runs])

    assert spread > 0.5
    assert np.mean([run.error[middle] for run in runs]) == pytest.approx(2 * spread, rel=0.15)


def test_unknown_speeds_are_nan():
    calibration = calibrate(MARKS, METRES)
    sky = [Detections(np.array([[90, 0, 110, 50]]), np.ones(1), ["bird"], np.array([1]))]

    assert np.isnan(speed(sky * 9, calibration, range(9), SIZE, window=20)[1].kmh).all()  # above the horizon
    assert np.isnan(speed(drive([(1, 1)] * 3), calibration, [0, 0.1, 0.2], SIZE)[7].kmh).all()  # seen too briefly
    assert speed([], calibration, [], SIZE) == {}


@pytest.mark.parametrize("side", ["left", "right", "bottom"])
def test_a_box_cut_off_by_the_edge_is_left_out(side):
    times = np.arange(0, 2, 0.04)
    tracks = drive([(1.75, 5 + 10 * t) for t in times])
    for found in tracks[:10]:
        left, top, right, bottom = found.boxes[0]
        found.boxes[0] = {
            "left": (0, top, right, bottom),
            "right": (left, top, 1000, bottom),
            "bottom": (left, top, right, 800),
        }[side]

    kmh = speed(tracks, calibrate(MARKS, METRES), times, SIZE)[7].kmh

    assert np.isnan(kmh[:10]).all() and kmh[10:] == pytest.approx(36, abs=0.01)


def test_area_of_a_polygon_and_of_a_mask():
    calibration = calibrate(MARKS, METRES)
    plot = to_pixels([(1, 2), (3, 2), (3, 7), (1, 7)])  # 2 x 5 m
    y, x = np.mgrid[0:800, 0:1000] + 0.5
    ground = np.stack([x, y, np.ones_like(x)], axis=-1) @ calibration.T
    real = ground[..., :2] / ground[..., 2:]
    mask = (ground[..., 2] > 0) & ((real > (1, 2)) & (real < (3, 7))).all(axis=-1)

    assert area(plot, calibration) == area(plot[::-1], calibration) == pytest.approx(10)
    assert area(mask, calibration) == pytest.approx(10, rel=0.01)
    assert area(mask.astype(np.uint8) * 255, calibration) == area(mask, calibration)
    assert area(mask) == mask.sum() and area([(0, 0), (4, 0), (4, 3)]) == 6  # pixels


def test_area_mistakes_are_explained():
    calibration = calibrate(MARKS, METRES)
    with pytest.raises(ValueError, match="horizon"):
        area([(0, 0), (500, 0), (500, 700)], calibration)
    with pytest.raises(ValueError, match="horizon"):
        area(np.ones((800, 1000), bool), calibration)
    with pytest.raises(ValueError, match="corners"):
        area([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="bool or uint8"):
        area(np.ones((5, 5)))


@pytest.fixture
def scene():
    """The demo photo, large enough to move a 960x540 view over it."""
    return ims.load(Path(__file__).with_name("demo.jpg")).convert("RGB").resize((1100, 700), Image.Resampling.BICUBIC)


def view(scene, x, y):
    return scene.crop((x, y, x + 960, y + 540))


def test_camera_shift_finds_how_far_the_picture_moved(scene):
    before = view(scene, 60, 60)
    after = view(scene, 73, 53)
    after.paste((200, 30, 30), (300, 200, 520, 380))  # a passing car, and less light
    assert ims.camera_shift(before, after.point(lambda value: value * 0.8)) == pytest.approx((-13, 7), abs=0.5)
    assert ims.camera_shift(before, before) == pytest.approx((0, 0), abs=0.05)


def test_camera_shift_says_when_it_cannot_tell(scene):
    before = view(scene, 60, 60)
    plain = Image.new("RGB", (960, 540), "gray")
    assert ims.camera_shift(plain, plain) is None
    assert ims.camera_shift(before, before.transpose(Image.Transpose.ROTATE_180)) is None
    assert ims.camera_shift(before.crop((0, 0, 60, 60)), before.crop((0, 0, 60, 60))) is None
    with pytest.raises(ValueError, match="same size"):
        ims.camera_shift(before, scene)


def test_camera_shift_of_a_low_picture_moved_by_half_of_its_height():
    pixels = np.random.default_rng(0).integers(0, 256, (66, 300, 3), np.uint8)
    assert ims.camera_shift(Image.fromarray(pixels), Image.fromarray(np.roll(pixels, -33, axis=0))) is None
