from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

import image_studio as ims

PHOTO = Path(__file__).with_name("demo.jpg")


def test_sharpness_falls_as_blur_grows():
    photo = ims.load(PHOTO)
    scores = [ims.sharpness(photo.filter(ImageFilter.GaussianBlur(radius))) for radius in (0, 1, 2, 4)]
    assert scores == sorted(scores, reverse=True) and scores[0] > 5 * scores[-1]


def test_sharpness_needs_a_few_pixels():
    with pytest.raises(ValueError, match="too small"):
        ims.sharpness(Image.new("RGB", (2, 2)))


def test_exposure():
    half = np.zeros((10, 10, 3), np.uint8)
    half[:5] = 255
    assert ims.exposure(half) == (0.5, 0.5, 0.5)


def test_hidden_pixels_of_a_cutout_do_not_count():
    assert ims.exposure(Image.new("RGBA", (10, 10), (0, 0, 0, 0))) == (1, 0, 1)


def test_find_duplicates():
    photo = ims.load(PHOTO)
    copy = ims.encode(photo.resize((photo.width // 2, photo.height // 2)), "jpeg", quality=20)
    mirrored = photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert ims.find_duplicates([mirrored, photo, Image.new("RGB", (9, 9)), copy, mirrored]) == [[0, 4], [1, 3]]
    assert ims.find_duplicates([]) == []
