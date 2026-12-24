import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import ads


@pytest.fixture(autouse=True)
def no_objects(monkeypatch):
    """Photo backgrounds go through detect; the tests run without models."""
    nothing = ims.Detections(np.zeros((0, 4)), np.zeros(0), [])
    monkeypatch.setattr(ads, "detect", lambda image: nothing)
    monkeypatch.setattr(ads, "detect_faces", lambda image: nothing)


def red_product():
    """A red square in the middle of a transparent image, like a cutout."""
    product = Image.new("RGBA", (200, 200))
    product.paste((255, 0, 0, 255), (50, 50, 150, 150))
    return product


def changed(a, b):
    return (np.asarray(a).astype(int) != np.asarray(b)).any(axis=2)


def test_every_size_is_made_and_text_stays_clear_of_product_and_margin():
    made = ims.make_ad(red_product(), "white", text="SUMMER SALE")
    assert {name: image.size for name, image in made.items()} == ads.SIZES
    for name, image in made.items():
        assert image.mode == "RGB"
        text = changed(image, ims.make_ad(red_product(), "white", sizes={name: image.size})[name])
        rows, columns = np.nonzero(text)
        margin = round(0.05 * min(image.size))
        assert rows.min() >= margin and columns.min() >= margin
        assert rows.max() < image.height - margin and columns.max() < image.width - margin
        red = (np.asarray(image) == (255, 0, 0)).all(axis=2)
        assert red.sum() > 0.1 * red.size and not (text & red).any()
        red_rows, red_columns = np.nonzero(red)  # on a plain colour the text goes below the product or right of it
        assert rows.min() > red_rows.max() or columns.min() > red_columns.max()
        assert np.asarray(image)[text].min() < 30  # black text on white


def test_text_moves_to_the_quiet_part_of_a_busy_photo():
    photo = np.full((1080, 1080, 3), 200, np.uint8)
    photo[540:] = np.indices((540, 1080)).sum(0)[..., None] % 2 * 255  # top grey, bottom a black-white checkerboard
    image = ims.make_ad(red_product(), photo, text="SALE", sizes={"square": (1080, 1080)})["square"]
    plain = ims.make_ad(red_product(), photo, sizes={"square": (1080, 1080)})["square"]
    assert np.nonzero(changed(image, plain))[0].max() < 540


def test_unreadable_everywhere_gets_a_dark_box():
    busy = np.indices((1080, 1080)).sum(0)[..., None].repeat(3, 2) % 2 * 255
    image = ims.make_ad(red_product(), busy.astype(np.uint8), text="SALE", sizes={"square": (1080, 1080)})["square"]
    pixels = np.asarray(image).astype(int)
    assert ((np.abs(pixels - 128) <= 1).all(axis=2)).sum() > 1000  # white squares darkened by half


def test_logo_goes_top_left_and_opaque_products_are_cut_out(monkeypatch):
    calls = []
    monkeypatch.setattr(ads, "remove_background", lambda image: calls.append(image.size) or red_product())
    logo = Image.new("RGB", (100, 50), (0, 0, 255))
    image = ims.make_ad(Image.new("RGB", (200, 200)), "white", logo=logo, sizes={"square": (1080, 1080)})["square"]
    assert calls == [(200, 200)]
    blue = np.nonzero((np.asarray(image) == (0, 0, 255)).all(axis=2))
    assert blue[0].min() == 54 and blue[1].min() == 54


def text_rows_and_columns(background, text):
    size = {"square": (1080, 1080)}
    image = ims.make_ad(red_product(), background, text=text, sizes=size)["square"]
    return np.nonzero(changed(image, ims.make_ad(red_product(), background, sizes=size)["square"]))


def test_text_is_not_split_by_a_thin_dark_stripe():
    photo = np.full((1080, 1080, 3), 255, np.uint8)
    photo[900:, 525:555] = 0  # under 10% of the text's width, but a whole letter
    rows, columns = text_rows_and_columns(photo, "SUMMER SALE")
    assert columns.max() < 525 or columns.min() >= 555 or rows.max() < 900


def test_each_line_gets_its_own_height():
    one = np.ptp(text_rows_and_columns("white", "SALE")[0])
    two = np.ptp(text_rows_and_columns("white", "SALE\nSALE")[0])
    assert two > 1.8 * one


def test_tall_ads_keep_everything_out_of_the_app_buttons():
    logo = Image.new("RGB", (100, 50), (0, 0, 255))
    image = ims.make_ad(red_product(), "white", logo=logo, text="SALE", sizes={"story": (1080, 1920)})["story"]
    rows, columns = np.nonzero((np.asarray(image) != 255).any(axis=2))
    assert rows.min() >= round(0.14 * 1920) and rows.max() < 1920 - round(0.35 * 1920)
    assert columns.min() >= round(0.06 * 1080) and columns.max() < 1080 - round(0.06 * 1080)


@pytest.mark.parametrize("shadow", [True, False])
def test_shadow_is_grey_and_optional(shadow):
    pixels = np.asarray(ims.make_ad(red_product(), "white", sizes={"square": (500, 500)}, shadow=shadow)["square"])
    grey = (pixels[..., 0] == pixels[..., 1]) & (pixels[..., 1] == pixels[..., 2]) & (pixels[..., 0] < 250)
    assert grey.any() == shadow


@pytest.mark.parametrize("boxes, brightness", [([[1500, 200, 1900, 800]], 229), ([], 127)])
def test_crop_keeps_the_objects_else_the_centre(boxes, brightness):
    photo = Image.new("RGB", (2000, 1000))
    photo.paste((255, 255, 255), (1000, 0, 2000, 1000))  # left half black, right half white
    square = ads._fit(photo, np.array(boxes).reshape(-1, 4), (500, 500))
    assert square.size == (500, 500) and abs(np.asarray(square).mean() - brightness) < 3


@pytest.mark.parametrize("colour, plate", [((0, 0, 0), True), ((0, 0, 255), False)])
def test_logo_gets_a_plate_only_where_it_melts_in(colour, plate):
    logo = Image.new("RGB", (100, 50), colour)
    image = ims.make_ad(red_product(), "black", logo=logo, sizes={"square": (1080, 1080)})["square"]
    assert (np.asarray(image)[84, 44] > 150).all() == plate  # just left of the logo


@pytest.mark.parametrize("size", [(970, 250), (728, 90), (320, 50)])
def test_wide_ads_put_logo_and_text_right_of_the_product(size):
    logo = Image.new("RGB", (100, 50), (0, 0, 255))
    image = np.asarray(ims.make_ad(red_product(), "white", logo=logo, text="SALE", sizes={"ad": size})["ad"])
    plain = np.asarray(ims.make_ad(red_product(), "white", logo=logo, sizes={"ad": size})["ad"])
    text_rows, text_columns = np.nonzero(changed(image, plain))
    red_columns = np.nonzero((image == (255, 0, 0)).all(axis=2))[1]
    blue_columns = np.nonzero((image == (0, 0, 255)).all(axis=2))[1]
    assert red_columns.max() < blue_columns.min() and red_columns.max() < text_columns.min()
    assert np.ptp(text_rows) >= 10


def test_wide_ads_stay_stacked_when_that_shows_the_product_larger():
    wide = Image.new("RGBA", (420, 120))  # transparent around it, so it is used as a cutout
    wide.paste((255, 0, 0, 255), (10, 10, 410, 110))
    image = np.asarray(ims.make_ad(wide, "white", text="SALE", sizes={"ad": (1200, 628)})["ad"])
    plain = np.asarray(ims.make_ad(wide, "white", sizes={"ad": (1200, 628)})["ad"])
    red_rows = np.nonzero((image == (255, 0, 0)).all(axis=2))[0]
    assert np.nonzero(changed(image, plain))[0].min() > red_rows.max()  # text below the product


@pytest.mark.parametrize(
    "arguments",
    [
        {"product": Image.new("RGBA", (50, 50))},
        {"text": "a very long line of text " * 20},
        {"text": " "},
        {"text": "a\nb\nc\nd\ne"},
        {"sizes": {"tiny": (40, 40)}},
        {"text": "SALE", "sizes": {"small": (100, 100)}},  # under 10 pixels a line
    ],
)
def test_make_ad_rejects_bad_arguments(arguments):
    with pytest.raises(ValueError):
        ims.make_ad(**{"product": red_product(), **arguments})
