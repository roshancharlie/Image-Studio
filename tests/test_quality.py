from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

import image_studio as ims
from image_studio import quality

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
    assert ims.find_duplicates([]) == [] == ims.find_duplicates([], turned=True)


@pytest.mark.parametrize("turn", Image.Transpose)
def test_find_duplicates_that_are_turned(turn):
    photo = ims.load(PHOTO)
    copy = ims.encode(photo.transpose(turn).resize((300, 200)), "jpeg", quality=30)
    images = [photo, Image.new("RGB", (9, 9)), copy]
    assert ims.find_duplicates(images, turned=True) == [[0, 2]]
    assert ims.find_duplicates(images) == []


def test_check_folder(tmp_path):
    photo = ims.load(PHOTO).convert("RGB")
    photo = photo.crop((0, 0, photo.height * 3 // 2, photo.height))
    photo.thumbnail((600, 600))
    small = photo.resize((photo.width // 4, photo.height // 4))
    turned = [photo.rotate(angle, expand=True) for angle in (90, 180, 270)]
    (tmp_path / "more").mkdir()
    for name, image in {
        "good.png": photo,
        "more/good.png": turned[0],
        "small.png": small,
        "blurry.png": turned[1].filter(ImageFilter.GaussianBlur(8)),
        "dark.png": turned[2].point(lambda v: v // 5),
        "bright.png": photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT).point(lambda v: 200 + v // 5),
        "narrow.png": turned[1].crop((0, 0, photo.width, photo.width // 4)),
    }.items():
        image.save(tmp_path / name)
    (tmp_path / "broken.jpg").write_bytes(b"not a photo")
    found = ims.check_folder(tmp_path)
    assert found.pop("broken.jpg")[0].startswith("unreadable: ")
    assert found == {
        "blurry.png": ["blurry"],
        "bright.png": ["bright"],
        "dark.png": ["dark"],
        "narrow.png": ["narrow"],
        "small.png": ["small", "copy of good.png"],
    }


def test_check_folder_with_photos_of_one_size_one_large_or_none_readable(tmp_path):
    for i in range(3):  # noise: sharp, and no copies of each other
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (60, 60, 3), np.uint8)).save(tmp_path / f"{i}.png")
    assert ims.check_folder(tmp_path) == {}
    large = np.random.default_rng(9).integers(0, 256, (200, 200, 3), np.uint8)  # 11 times the pixels of the others
    Image.fromarray(large).save(tmp_path / "large.png")
    assert ims.check_folder(tmp_path) == {"large.png": ["large"]}
    for path in tmp_path.iterdir():
        path.write_bytes(b"")
    assert len(ims.check_folder(tmp_path)) == 4


@pytest.fixture
def same_features(monkeypatch):
    """CLIP finds every photo as near as any other, so the comparison of the pixels decides alone."""
    monkeypatch.setattr(quality, "_image_features", lambda photo, size: np.ones(4, np.float32) / 2)


def test_find_duplicates_that_are_cropped(same_features):
    photo = ims.load(PHOTO)
    width, height = photo.size
    part = photo.crop((width // 5, height // 6, width * 19 // 20, height * 17 // 20))
    smaller = part.crop((0, 0, part.width * 4 // 5, part.height * 4 // 5)).resize((part.width // 2, part.height // 2))
    other = Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 400, 3), np.uint8))
    images = [part, other, photo, smaller]
    assert ims.find_duplicates(images, cropped=True) == [[2, 0, 3]]  # the whole photo first
    assert ims.find_duplicates(images) == []
    assert ims.find_duplicates([], cropped=True) == ims.find_duplicates([photo], cropped=True) == []


def test_a_changed_part_or_a_plain_picture_is_not_a_crop(same_features):
    photo = ims.load(PHOTO)
    width, height = photo.size
    part = photo.crop((width // 5, height // 6, width * 19 // 20, height * 17 // 20))
    side = part.width // 6
    part.paste("white", (part.width // 2, part.height // 2, part.width // 2 + side, part.height // 2 + side))
    noise = np.random.default_rng(0).normal(0, 3, (2, 300, 300))
    skies = [
        Image.fromarray((np.linspace(low, 240, 300)[:, None] + grain).astype(np.uint8))
        for low, grain in zip((90, 140), noise)
    ]
    assert ims.find_duplicates([photo, part], cropped=True) == []
    assert ims.find_duplicates(skies, max_distance=-1, cropped=True) == []
