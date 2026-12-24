import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims

reframing = importlib.import_module("image_studio.reframe")  # the package exports a function of the same name


@pytest.fixture
def person(monkeypatch):
    """The stand-in detector sees a person wherever the frame is red."""

    def seen(frame, min_score=None):
        columns = np.flatnonzero(np.asarray(frame)[:, :, 0].max(axis=0) > 200)
        boxes = [[columns[0], 0, columns[-1] + 1, frame.height]] if len(columns) else []
        return ims.Detections(np.array(boxes, float).reshape(-1, 4), np.ones(len(boxes)), ["person"] * len(boxes))

    nobody = ims.Detections(np.zeros((0, 4)), np.zeros(0), [])
    monkeypatch.setattr(reframing, "detect", seen)
    monkeypatch.setattr(reframing, "detect_faces", lambda frame: nobody)


def play(monkeypatch, lefts, back=(0, 0, 90)):
    """Show 10 frames a second of 320 x 160 with a red person 20 wide at each of `lefts` (None: nobody)."""

    def frames(path):
        for number, left in enumerate(lefts):
            frame = Image.new("RGB", (320, 160), back[number] if isinstance(back, list) else back)
            if left is not None:
                frame.paste((255, 0, 0), (left, 0, left + 20, 160))
            yield number / 10, frame

    monkeypatch.setattr(reframing, "read_video", frames)
    out = list(ims.reframe("clip.mp4", (90, 160)))
    middles = []
    for _, image in out:
        columns = np.flatnonzero(np.asarray(image)[:, :, 0].mean(axis=0) > 128)
        middles.append(columns.mean() if len(columns) else None)
    return out, middles


def test_a_person_who_stands_still_is_centred_and_the_camera_rests(person, monkeypatch):
    out, middles = play(monkeypatch, [220] * 30)
    assert [seconds for seconds, _ in out] == [n / 10 for n in range(30)]
    assert {image.size for _, image in out} == {(90, 160)}
    assert np.ptp(middles) == 0 and abs(middles[0] - 44.5) < 4


def test_a_walking_person_stays_in_view(person, monkeypatch):
    _, middles = play(monkeypatch, [10 + 4 * n for n in range(70)])
    assert all(middle is not None and 9 < middle < 80 for middle in middles)


def test_one_wrong_detection_does_not_move_the_camera(person, monkeypatch):
    _, middles = play(monkeypatch, [40] * 20 + [280] + [40] * 20)
    middles.pop(20)
    assert np.ptp(middles) == 0
    _, middles = play(monkeypatch, [40] * 42 + [110])  # the last frame of a shot is looked at too
    assert np.ptp(middles[:-1]) == 0


def test_the_crop_jumps_at_a_cut_and_not_before(person, monkeypatch):
    _, middles = play(monkeypatch, [20] * 20 + [270] * 20, [(0, 0, 90)] * 20 + [(0, 160, 0)] * 20)
    assert np.ptp(middles[:20]) == 0 and np.ptp(middles[20:]) == 0 and None not in middles


def test_without_anyone_the_middle_is_kept(person, monkeypatch):
    ramp = np.tile(np.linspace(0, 190, 320).astype(np.uint8), (160, 1))  # dark on the left, never as bright as a person
    monkeypatch.setattr(reframing, "read_video", lambda path: iter([(0.0, Image.fromarray(ramp).convert("RGB"))]))
    ((_, image),) = ims.reframe("clip.mp4", (90, 160))
    assert abs(np.asarray(image).mean() - 95) < 2


def test_a_tall_video_slides_up_and_down():
    assert reframing._window((90, 160), (160, 90)) == (1, 90 * 90 / 160)
    assert reframing._window((320, 160), (90, 160)) == (0, 90)


def test_a_person_is_shown_by_the_face(monkeypatch):
    body = ims.Detections(np.array([[0, 0, 100, 200], [150, 0, 190, 90]], float), np.ones(2), ["person", "dog"])
    faces = SimpleNamespace(boxes=np.array([[60, 10, 80, 40], [200, 0, 210, 10]], float))
    monkeypatch.setattr(reframing, "detect", lambda frame, min_score: body)
    monkeypatch.setattr(reframing, "detect_faces", lambda frame: faces)
    boxes, weights = reframing._people(None)
    assert boxes.tolist() == faces.boxes.tolist() and weights.tolist() == [20000, 600]


def test_reframe_rejects_an_empty_size():
    with pytest.raises(ValueError):
        next(ims.reframe("clip.mp4", (0, 100)))
