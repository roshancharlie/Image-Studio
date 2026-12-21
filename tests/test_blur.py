import numpy as np
import pytest
from PIL import Image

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


def test_unknown_style():
    with pytest.raises(ValueError, match="style"):
        ims.blur(NOISE, [BOX], "gaussian")
