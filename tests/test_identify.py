from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import identify


def test_similarity_finds_a_known_turn_scale_and_shift():
    angle, scale, shift = np.radians(25), 1.7, np.array([12.0, -4.0])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    source = np.random.default_rng(1).uniform(0, 100, (5, 2))
    a, t = identify._similarity(source, source @ (scale * turn).T + shift)
    assert np.allclose(a, scale * turn) and np.allclose(t, shift)


def test_align_leaves_a_face_already_on_the_template_untouched():
    pixels = np.random.default_rng(2).integers(0, 256, (112, 112, 3), np.uint8)
    out = identify._align(Image.fromarray(pixels), identify._TEMPLATE)
    assert np.abs(np.asarray(out, int) - pixels).max() <= 1


@pytest.fixture
def colour_models(monkeypatch):
    """Every photo holds one face; a face's vector is its average colour, its quality the vector's length."""

    def faces(photo, min_score):
        eyes = 40 if photo.width >= 100 else 10
        five = identify._TEMPLATE * eyes / 35.2 + 5
        found = int(min_score <= 0.9)  # the face is found with a score of 0.9
        return np.array([[0, 0, photo.width, photo.height]], float)[:found], np.array([0.9])[:found], five[None][:found]

    def adaface(_, feed):
        assert feed["input"].shape == (2, 3, 112, 112)  # the face and its mirror image
        return [feed["input"].mean(axis=(2, 3)) * 40]

    def reid(_, feed):
        assert feed["input"].shape == (1, 3, 256, 128)
        return [feed["input"].mean(axis=(2, 3))[..., None, None]]

    models = {"adaface": SimpleNamespace(run=adaface), "youtu-reid": SimpleNamespace(run=reid)}
    monkeypatch.setattr(identify, "_faces", faces)
    monkeypatch.setattr(identify, "session", models.get)


def test_faces_are_named_unknown_or_unsure(colour_models):
    gallery = {"ann": Image.new("RGB", (120, 120), "red"), "bob": [Image.new("RGB", (120, 120), "blue")] * 2}
    named = lambda colour, size=120: ims.match_face(Image.new("RGB", (size, size), colour), gallery)
    assert named("red").labels == ["ann"] and named("red").scores[0] == pytest.approx(1)
    assert named("blue").labels == ["bob"]
    assert named("green").labels == ["unknown"]
    assert named("gray").labels == ["unsure"]  # mid grey: a vector near zero, so no quality
    assert named("red", size=60).labels == ["unsure"]  # 10 px between the eyes


def test_the_face_score_limits_the_photo_but_not_the_gallery(colour_models):
    red = Image.new("RGB", (120, 120), "red")
    assert ims.match_face(red, {"ann": red}, min_score=0.9).labels == ["ann"]
    assert ims.match_face(red, {"ann": red}, min_score=0.95).labels == []


def test_a_bad_gallery_is_refused(colour_models, monkeypatch):
    with pytest.raises(ValueError, match="empty"):
        ims.match_face(Image.new("RGB", (120, 120)), {})
    with pytest.raises(ValueError, match="too small or unclear"):
        ims.match_face(Image.new("RGB", (120, 120)), {"ann": Image.new("RGB", (120, 120), "gray")})
    monkeypatch.setattr(identify, "_faces", lambda photo, s: (np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))))
    with pytest.raises(ValueError, match="no face found in a photo of 'ann'"):
        ims.match_face(Image.new("RGB", (120, 120)), {"ann": Image.new("RGB", (120, 120), "red")})


def test_same_person_compares_whole_bodies(colour_models):
    red, blue = Image.new("RGB", (60, 150), "red"), Image.new("RGB", (40, 90), "blue")
    assert ims.same_person(red, red.resize((30, 75))) == pytest.approx(1)
    assert ims.same_person(red, blue) < 0.5
