from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageColor

import image_studio as ims
from image_studio import ocr
from image_studio.image import regions


def chances_for(text, sure, characters="ocr_characters.txt"):
    """Recognizer output that spells `text`, with a blank after each letter so that doubled letters survive."""
    characters = ocr._characters(characters)
    steps = []
    for letter in text:
        steps += [characters.index(letter), 0]
    out = np.full((len(steps), len(characters)), (1 - sure) / (len(characters) - 1), np.float32)
    out[np.arange(len(steps)), steps] = sure
    return out


@pytest.fixture
def models(monkeypatch):
    """Three lines on a 640x320 page: two side by side, given right one first, and one below."""
    chance = np.zeros((320, 640), np.float32)
    chance[150:170, 50:250] = 0.9
    chance[52:68, 400:500] = 0.9
    chance[50:70, 100:300] = 0.9
    chance[250:252, 10:12] = 0.9  # a speck, too small to be a line

    def detector(pixels):
        assert pixels.shape == (1, 3, 320, 640)
        return [chance[None, None]]

    monkeypatch.setattr(ocr, "_SHORTEST", 320)  # the page is used at its own size

    sure = {"value": 0.9}

    def recognizer(pixels):
        assert pixels.shape[2] == 48 and pixels.shape[3] >= 320
        return [np.stack([chances_for("Hello", sure["value"])] * len(pixels))]

    def hindi(pixels):
        line = chances_for("नमस्ते", sure["value"], "ocr_characters_devanagari.txt")
        return [np.stack([line] * len(pixels))]

    nets = {"ppocr-det": detector, "ppocr-rec": recognizer, "ppocr-rec-devanagari": hindi}
    nets |= {"ppocr-det-medium": detector, "ppocr-rec-medium": recognizer}
    sure["loaded"] = []

    def session(name):
        sure["loaded"].append(name)
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda names, inputs: nets[name](inputs["x"])
        )

    monkeypatch.setattr(ocr, "session", session)
    return sure


def test_read_text_returns_lines_in_reading_order(models):
    found = ims.read_text(Image.new("RGB", (640, 320), "white"))
    assert found.texts == ["Hello"] * 3
    assert found.scores.round(2).tolist() == [0.9] * 3
    assert found.boxes.shape == (3, 4, 2)
    lefts, tops = found.boxes[:, 0, 0], found.boxes[:, 0, 1]
    assert lefts[0] < lefts[1] and tops[2] > tops[0] + 50  # left line, right line, then the one below
    # The box is grown past the marked middle of the line, as far on every side.
    first = found.boxes[0]
    assert first.min(axis=0).tolist() == pytest.approx([87, 37], abs=1)
    assert first.max(axis=0).tolist() == pytest.approx([312, 82], abs=1)


@pytest.mark.parametrize("tilt", [0, 0.03])
def test_columns_are_read_one_after_the_other(tilt):
    def lines(left, top, *widths):
        return [(left, top + 30 * i, left + width, top + 30 * i + 20) for i, width in enumerate(widths)]

    page = [
        *lines(0, 0, 900),  # a heading across both columns
        *lines(0, 60, 390, 400, 395, 380, 400, 120),
        *lines(450, 70, 400, 380, 400, 390),
        *lines(0, 270, 850),
        *lines(0, 330, 400, 390),
        *lines(450, 330, 380),
    ]
    corners = np.array(page, float)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    corners = corners @ np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
    mixed = ocr._reading_order(corners)
    assert mixed != sorted(mixed)
    assert [mixed[i] for i in ocr._column_order(corners[mixed])] == list(range(len(page)))


def test_receipts_keep_their_rows_with_columns():
    rows = [(x, 30 * i, x + width, 30 * i + 20) for i in range(8) for x, width in ((0, 200 + 25 * i), (500, 60))]
    corners = np.array(rows, float)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    assert ocr._column_order(corners) == list(range(len(rows)))


def test_read_text_with_columns_and_nothing_to_read(monkeypatch):
    monkeypatch.setattr(ocr, "_find_lines", lambda photo, detector: np.zeros((0, 4, 2)))
    monkeypatch.setattr(ocr, "_recognize", lambda lines, *names: ([], np.zeros(0)))
    assert ims.read_text(Image.new("RGB", (64, 64)), columns=True).texts == []


def test_read_text_drops_unsure_lines(models):
    models["value"] = 0.4
    found = ims.read_text(Image.new("RGB", (640, 320)))
    assert found.texts == [] and found.boxes.shape == (0, 4, 2)
    assert len(ims.read_text(Image.new("RGB", (640, 320)), min_score=0.3).texts) == 3


def test_read_text_reads_devanagari_with_its_own_model(models):
    assert ims.read_text(Image.new("RGB", (640, 320)), script="devanagari").texts == ["नमस्ते"] * 3
    with pytest.raises(ValueError, match="script"):
        ims.read_text(Image.new("RGB", (640, 320)), script="hindi")


@pytest.mark.parametrize(
    "arguments, loaded",
    [
        ({}, ["ppocr-det", "ppocr-rec"]),
        ({"quality": "heavy"}, ["ppocr-det-medium", "ppocr-rec-medium"]),
    ],
)
def test_quality_chooses_both_models(models, arguments, loaded):
    assert ims.read_text(Image.new("RGB", (640, 320)), **arguments).texts == ["Hello"] * 3
    assert models["loaded"] == loaded


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"quality": "medium"}, "quality must be"),
        ({"quality": "heavy", "script": "devanagari"}, 'needs script="default"'),
    ],
)
def test_read_text_refuses_a_quality_it_does_not_have(models, arguments, message):
    with pytest.raises(ValueError, match=message):
        ims.read_text(Image.new("RGB", (640, 320)), **arguments)
    assert models["loaded"] == []


@pytest.mark.parametrize("ink, behind", [("white", "black"), ("black", "white")])
def test_writing_on_a_see_through_picture_stays_visible(monkeypatch, ink, behind):
    seen = []
    monkeypatch.setattr(ocr, "_find_lines", lambda photo, detector: seen.append(photo) or np.zeros((0, 4, 2)))
    monkeypatch.setattr(ocr, "_recognize", lambda lines, *names: ([], np.zeros(0)))
    picture = Image.new("RGBA", (60, 40))
    picture.paste(ink, (10, 10, 50, 20))
    ims.read_text(picture)
    assert seen[0].getpixel((0, 0)) == ImageColor.getrgb(behind)
    assert seen[0].getpixel((20, 15)) == ImageColor.getrgb(ink)


def test_small_images_are_enlarged_and_large_ones_shrunk(monkeypatch):
    seen = []

    def detector(pixels):
        seen.append(pixels.shape[2:])
        return [np.zeros((1, 1, *pixels.shape[2:]), np.float32)]

    monkeypatch.setattr(
        ocr,
        "session",
        lambda name: SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda names, inputs: detector(inputs["x"])
        ),
    )
    ocr._find_lines(Image.new("RGB", (300, 100)))
    ocr._find_lines(Image.new("RGB", (8000, 1000)))
    ocr._find_lines(Image.new("RGB", (1000, 500)))
    assert seen == [(192, 608), (512, 4000), (736, 1472)]  # (height, width), multiples of 32; at most twice as large


def test_regions_joins_diagonal_neighbours_only():
    mask = np.zeros((6, 8), bool)
    mask[0, 0:2] = mask[1, 2] = mask[2, 3:5] = True  # a staircase, touching only at corners
    mask[4:6, 6:8] = True
    groups = sorted(regions(mask), key=len)
    assert len(groups) == 2
    assert {tuple(p) for p in groups[0]} == {(6, 4), (7, 4), (6, 5), (7, 5)}
    assert {tuple(p) for p in groups[1]} == {(0, 0), (1, 0), (2, 1), (3, 2), (4, 2)}


def test_smallest_rectangle_follows_a_slanted_line():
    angle = np.radians(20)
    along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    points = np.array([10 + a * along + b * across for a in range(100) for b in range(10)])
    box = ocr._smallest_rectangle(points)
    sides = np.linalg.norm(box - np.roll(box, -1, axis=0), axis=1)
    assert sorted(sides.round(1).tolist()) == [9.0, 9.0, 99.0, 99.0]
    assert box[0][0] < box[1][0] and box[0][1] < box[3][1]  # top left, top right, bottom right, bottom left


def test_decode_merges_repeats_unless_a_blank_separates_them():
    characters = ["", "a", "b", " "]
    steps = [1, 1, 0, 1, 2, 2, 0, 3, 0]
    chances = np.eye(4)[steps] * 0.8
    assert ocr._decode(chances, characters) == ("aab ", pytest.approx(0.8))
    assert ocr._decode(np.eye(4)[[0, 0]], characters) == ("", 0.0)


def test_tall_lines_are_turned_to_lie_flat():
    photo = Image.new("RGB", (100, 200))
    tall = ocr._crop(photo, np.array([[10, 10], [30, 10], [30, 110], [10, 110]], float))
    assert tall.size == (100, 20)


def test_character_lists_match_the_models():
    characters = ocr._characters("ocr_characters.txt")
    assert len(characters) == 18710  # the recognizer's output size: no letter, 18,708 characters, space
    assert characters[0] == "" and characters[-1] == " " and "A" in characters
    devanagari = ocr._characters("ocr_characters_devanagari.txt")
    assert len(devanagari) == 570 and "क" in devanagari and "A" in devanagari
