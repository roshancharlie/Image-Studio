from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import inpaint


@pytest.fixture
def green_models(monkeypatch):
    """Both models paint the whole crop green and record what they were given."""
    calls = []

    def migan(_, feed):
        calls.append(("migan", feed["image"].shape, feed["mask"]))
        out = np.zeros_like(feed["image"])
        out[:, 1] = 255
        return [out]

    def lama(_, feed):
        calls.append(("lama", feed["image"].shape, feed["mask"]))
        out = np.zeros(feed["image"].shape, np.float32)
        out[:, 1] = 255
        return [out]

    models = {"migan": SimpleNamespace(run=migan), "lama": SimpleNamespace(run=lama)}
    monkeypatch.setattr(inpaint, "session", models.get)
    return calls


def test_only_the_grown_hole_changes(green_models):
    photo = Image.new("RGB", (100, 80), "red")
    mask = Image.new("L", (100, 80))
    mask.paste(1, (40, 30, 50, 40))  # any non-zero value counts
    out = np.asarray(ims.erase(photo, mask))
    green = (out == [0, 255, 0]).all(2)
    grow = 4
    assert green[30 - grow : 40 + grow, 40 - grow : 50 + grow].all()
    assert green.sum() == (10 + 2 * grow) ** 2
    assert (out[~green] == [255, 0, 0]).all()
    name, shape, keep = green_models[0]
    assert name == "migan" and shape == (1, 3, 80, 100)  # small image: the crop is all of it
    assert keep.dtype == np.uint8 and set(np.unique(keep)) == {0, 255}


def test_far_apart_holes_get_their_own_crops_and_lama_gets_512(green_models):
    photo = Image.new("RGB", (3000, 1000), "red")
    mask = Image.new("L", photo.size)
    mask.paste(255, (100, 100, 120, 120))
    mask.paste(255, (2800, 800, 2820, 820))
    ims.erase(photo, mask, quality="heavy")
    assert [(name, shape) for name, shape, _ in green_models] == [("lama", (1, 3, 512, 512))] * 2
    assert all(m.dtype == np.float32 and set(np.unique(m)) == {0, 1} for *_, m in green_models)


def test_near_holes_share_one_crop(green_models):
    mask = Image.new("L", (2000, 2000))
    mask.paste(255, (1000, 1000, 1010, 1010))
    mask.paste(255, (1100, 1000, 1110, 1010))
    ims.erase(Image.new("RGB", mask.size), mask)
    assert len(green_models) == 1


def test_crop_is_twice_the_hole_and_stays_inside():
    assert inpaint._around(0, 0, 10, 10, (2000, 1000)) == (0, 0, 512, 512)
    assert inpaint._around(1500, 400, 1900, 700, (2000, 1000)) == (1200, 150, 2000, 950)  # moved left to fit
    assert inpaint._around(10, 10, 20, 20, (300, 200)) == (0, 0, 300, 200)


def test_empty_mask_returns_the_photo_and_bad_input_is_refused(green_models):
    photo = Image.new("RGB", (50, 40), "blue")
    assert ims.erase(photo, Image.new("L", (50, 40))).tobytes() == photo.tobytes()
    assert not green_models
    with pytest.raises(ValueError, match="mask is 40x40"):
        ims.erase(photo, Image.new("L", (40, 40)))
    with pytest.raises(ValueError, match="quality"):
        ims.erase(photo, Image.new("L", (50, 40)), quality="best")


def test_grow_and_the_combined_masks_of_segment(green_models):
    photo, masks = Image.new("RGB", (100, 80), "red"), np.zeros((2, 80, 100), bool)
    masks[0, 30:40, 20:30] = masks[1, 30:40, 60:70] = True
    green = lambda **how: (np.asarray(ims.erase(photo, masks.any(axis=0), **how)) == [0, 255, 0]).all(2).sum()
    assert green(grow=0) == 200 and green(grow=10) == 1800 and green() == green(grow=4) == 648
    assert ims.erase(photo, masks[:0].any(axis=0)).tobytes() == photo.tobytes()  # nothing found, nothing erased
    with pytest.raises(ValueError, match="grow"):
        ims.erase(photo, masks[0], grow=-1)
