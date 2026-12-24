import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims

finder = importlib.import_module("image_studio.find")  # the package exports a function of the same name

WORDS = {word: i for i, word in enumerate(["helmet", "number", "plate", "fork", "##lift", "cafe", "-"], start=2000)}


@pytest.fixture
def model(monkeypatch):
    """Finds a helmet at 0.88 twice in nearly the same place, and a plate at 0.73. Records what it was given."""
    asked = []

    def run(outputs, given):
        asked.append(given)
        logits, boxes = np.full((1, 900, 256), -20.0), np.zeros((1, 900, 4))
        boxes[0, :3] = [[0.5, 0.5, 0.2, 0.4], [0.5, 0.5, 0.2, 0.41], [0.1, 0.5, 0.4, 0.2]]
        if WORDS["helmet"] in given["input_ids"]:
            logits[0, :2, 1] = 2, 1.9
        if WORDS["plate"] in given["input_ids"]:
            logits[0, 2, 2] = 1  # the second word
        logits[0, 5, 0] = logits[0, 5, given["input_ids"].shape[1] - 2] = 9  # the start and the ".": not the name
        return [logits, boxes]

    monkeypatch.setattr(finder, "session", lambda name, device: SimpleNamespace(run=run))
    monkeypatch.setattr(finder, "_vocabulary", lambda: WORDS)
    return asked


def test_each_name_is_asked_alone_and_the_best_comes_first(model):
    found = ims.find(Image.new("RGB", (600, 400)), ["number plate", "helmet", "number plate"])
    assert found.labels == ["helmet", "number plate"] and found.scores.round(2).tolist() == [0.88, 0.73]
    assert found.boxes.round().tolist() == [[240, 120, 360, 280], [0, 160, 180, 240]]  # cut at the edge of the photo
    asked = [given["input_ids"][0].tolist() for given in model]
    assert asked == [[101, 2001, 2002, 1012, 102], [101, 2000, 1012, 102]]


def test_the_photo_keeps_its_shape_and_the_rest_is_masked(model):
    ims.find(Image.new("RGB", (600, 300), "white"), "helmet")
    pixels, seen = model[0]["pixel_values"], model[0]["pixel_mask"]
    assert pixels.shape == (1, 3, 800, 800) and seen[0, :400].all() and not seen[0, 400:].any()
    assert (pixels[0, :, :400] > 2).all() and not pixels[0, :, 400:].any()


def test_nothing_found(model):
    found = ims.find(Image.new("RGB", (60, 40)), ["helmet", "fork"], min_score=0.95)
    assert (found.boxes.shape, found.scores.shape, found.labels) == ((0, 4), (0,), [])
    assert ims.find(Image.new("RGB", (60, 40)), []).labels == []


def test_names_are_split_into_known_pieces(monkeypatch):
    monkeypatch.setattr(finder, "_vocabulary", lambda: WORDS)
    assert finder._pieces("Forklift") == [2003, 2004] and finder._pieces("caf\u00e9-plate.") == [2005, 2006, 2002]
    for bad, message in (("", "not a name"), (" . ", "not a name"), ("helmet zzz", "cannot read 'zzz'")):
        with pytest.raises(ValueError, match=message):
            finder._pieces(bad)
