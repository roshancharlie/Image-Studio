import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import image_studio as ims

NOISE = np.random.default_rng(0).integers(0, 256, (100, 200, 3), np.uint8)
BOX = [50, 20, 90, 60]


@pytest.mark.parametrize("style", ["blur", "pixelate", "solid"])
def test_only_the_box_changes_and_its_detail_is_gone(style):
    result = np.asarray(ims.blur(NOISE, [BOX], style, margin=0)).astype(int)
    outside = np.ones((100, 200), bool)
    outside[20:60, 50:90] = False
    assert (result[outside] == NOISE[outside]).all()
    assert result[20:60, 50:90].std() < NOISE[20:60, 50:90].std() / 3


def test_little_enough_is_kept_that_it_cannot_be_restored():
    hidden = np.asarray(ims.blur(NOISE, [BOX], "pixelate", margin=0))[20:60, 50:90]
    assert len(np.unique(hidden.reshape(-1, 3), axis=0)) <= 64


def test_margin_and_image_edges():
    result = np.asarray(ims.blur(np.full((100, 200, 3), 255, np.uint8), [[-20, 50, 100, 150]], "solid", margin=0.1))
    rows, columns = np.nonzero((result == 0).all(axis=2))
    assert (rows.min(), rows.max(), columns.min(), columns.max()) == (40, 99, 0, 111)


def test_boxes_that_hide_nothing():
    for boxes in ([], np.zeros((0, 4)), [[500, 500, 600, 600]], [[90, 60, 50, 20]]):
        assert (np.asarray(ims.blur(NOISE, boxes)) == NOISE).all()


def test_a_tiny_box_still_changes_and_the_input_does_not():
    image = Image.fromarray(NOISE)
    result = np.asarray(ims.blur(image, [[10, 10, 12, 11]], "solid", margin=0))
    assert (result[10, 10:12] == 0).all() and (np.asarray(image) == NOISE).all()
    ims.blur(image, [[10, 10, 11, 90]])  # one pixel wide


def test_transparency_is_kept():
    clear = Image.new("RGBA", (50, 50), (255, 0, 0, 0))
    assert ims.blur(clear, [[10, 10, 30, 30]]).getchannel("A").getextrema() == (0, 0)


@pytest.mark.parametrize("style", ["blur", "pixelate", "solid"])
def test_a_mask_hides_the_object_and_not_the_rest_of_its_box(style):
    mask = np.zeros((1, 100, 200), bool)
    mask[0, 30:50, 60:80] = True
    result = np.asarray(ims.blur(NOISE, [BOX], style, margin=0, masks=mask))
    assert (result[~mask[0]] == NOISE[~mask[0]]).all() and (result[mask[0]] != NOISE[mask[0]]).any(axis=1).mean() > 0.9
    grown = np.asarray(ims.blur(np.full((100, 200, 3), 255, np.uint8), [BOX], "solid", margin=0.1, masks=mask))
    rows, columns = np.nonzero((grown == 0).all(axis=2))
    assert (rows.min(), rows.max(), columns.min(), columns.max()) == (26, 53, 56, 83)  # 4 pixels on each side


def test_masks_must_fit_the_boxes_and_the_image():
    for shape in ((2, 100, 200), (1, 200, 100), (100, 200)):
        with pytest.raises(ValueError, match="masks"):
            ims.blur(NOISE, [BOX], masks=np.zeros(shape, bool))


def test_unknown_style():
    with pytest.raises(ValueError, match="style"):
        ims.blur(NOISE, [BOX], "gaussian")


def test_a_jpeg_keeps_traces_of_text_just_outside_a_tight_box():
    """Why docs/detection.md says to spare 8 pixels around black text."""

    def hidden(digit, spare):
        photo = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(photo).text((21, 21), digit, 0, ImageFont.load_default(16))
        data = ims.encode(photo, "jpeg", quality=75)
        box = ImageDraw.Draw(photo).textbbox((21, 21), "0", ImageFont.load_default(16))
        return np.asarray(ims.blur(data, [np.add(box, (-spare, -spare, spare, spare))], "solid", margin=0))

    assert (hidden("1", 0) != hidden("8", 0)).any()
    assert (hidden("1", 8) == hidden("8", 8)).all()
