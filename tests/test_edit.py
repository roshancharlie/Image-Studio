import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

import image_studio as ims
from image_studio.image import to_rgb, upright_size

PHOTO = Path(__file__).with_name("demo.jpg")


def private_jpeg():
    """A photo carrying GPS, a camera name, XMP, a comment and a colour profile."""
    exif = Image.Exif()
    exif[0x010F] = "secret camera"
    exif.get_ifd(0x8825)[1] = "N"
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(
        buffer,
        "JPEG",
        exif=exif,
        comment=b"secret comment",
        xmp=b"<x>secret xmp</x>",
        icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes(),
    )
    return buffer.getvalue()


@pytest.mark.parametrize("extension", ["jpg", "png", "webp", "avif"])
def test_saved_files_carry_no_metadata(tmp_path, extension):
    source = private_jpeg()
    assert b"secret" in source
    path = tmp_path / f"out.{extension}"

    ims.save(source, path)

    assert b"secret" not in path.read_bytes()
    with Image.open(path) as saved:
        assert saved.size == (40, 30)
        assert not saved.getexif()
        assert not {"exif", "xmp", "comment", "icc_profile"} & set(saved.info)


def test_png_text_is_removed():
    source = Image.new("RGB", (4, 4))
    source.info = {"parameters": "secret prompt"}
    assert b"secret" not in ims.encode(source, "png")


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "I;16"])
@pytest.mark.parametrize("format", ["jpg", "png"])
def test_every_mode_can_be_encoded(mode, format):
    source = Image.new(mode, (20, 10))
    assert Image.open(io.BytesIO(ims.encode(source, format))).size == (20, 10)


def test_transparency_becomes_white_in_jpeg_and_stays_in_png():
    clear = Image.new("RGBA", (20, 10), (255, 0, 0, 0))
    assert Image.open(io.BytesIO(ims.encode(clear, "jpeg"))).getpixel((5, 5)) == (255, 255, 255)
    assert Image.open(io.BytesIO(ims.encode(clear, "png"))).getpixel((5, 5))[3] == 0


def test_16_bit_images_are_scaled_not_clipped():
    gray = Image.fromarray(np.full((4, 4), 32768, np.uint16))
    assert to_rgb(gray).getpixel((0, 0)) == (128, 128, 128)


def test_colour_profile_is_applied_before_it_is_dropped():
    image = Image.new("RGB", (4, 4), (200, 100, 50))
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    # A profile whose red and blue primaries are swapped.
    swapped = srgb.replace(b"rXYZ", b"tmp_").replace(b"bXYZ", b"rXYZ").replace(b"tmp_", b"bXYZ")
    image.info["icc_profile"] = swapped
    red, _, blue = to_rgb(image).getpixel((0, 0))
    assert blue > 150 and red < 100

    image.info["icc_profile"] = b"broken"
    assert to_rgb(image).getpixel((0, 0)) == (200, 100, 50)


def test_failed_save_keeps_the_existing_file(tmp_path):
    path = tmp_path / "photo.webp"
    path.write_bytes(b"original")
    with pytest.raises(ValueError):
        ims.save(Image.new("RGB", (20000, 1)), path)  # WebP allows 16383 pixels
    assert path.read_bytes() == b"original"
    with pytest.raises(ValueError, match="extension"):
        ims.save(Image.new("RGB", (4, 4)), tmp_path / "photo.nope")


@pytest.mark.parametrize("format", ["jpeg", "webp", "avif"])
def test_max_bytes_lowers_quality_until_the_file_fits(format):
    photo = ims.load(PHOTO)
    limit = len(ims.encode(photo, format, quality=40))
    data = ims.encode(photo, format, max_bytes=limit)
    lowest = 0.8 if format == "jpeg" else 0.95  # JPEG shrinks after the search; WebP is larger at 39 than at 40
    assert lowest * limit <= len(data) <= limit
    assert Image.open(io.BytesIO(data)).size == photo.size
    assert ims.encode(photo, format, max_bytes=10**8) == ims.encode(photo, format)
    assert ims.encode(photo, format, quality=20, max_bytes=limit) == ims.encode(photo, format, quality=20)


def test_jpeg_is_smaller_with_the_same_pixels():
    photo, plain = ims.load(PHOTO), io.BytesIO()
    photo.save(plain, "JPEG", quality=85)
    data = ims.encode(photo, "jpeg")
    assert len(data) < 0.99 * len(plain.getvalue())
    assert (np.asarray(ims.load(data)) == np.asarray(ims.load(plain.getvalue()))).all()


def test_max_bytes_that_cannot_be_reached_keeps_the_existing_file(tmp_path):
    photo = ims.load(PHOTO)
    for name, message in [("a.jpg", "at quality 10.*smaller picture"), ("a.png", "no quality to lower")]:
        (tmp_path / name).write_bytes(b"original")
        with pytest.raises(ValueError, match=message):
            ims.save(photo, tmp_path / name, max_bytes=100)
        assert (tmp_path / name).read_bytes() == b"original"
    with pytest.raises(ValueError, match="at quality 3"):
        ims.encode(photo, "jpeg", quality=3, max_bytes=0)
    assert ims.encode(photo, "png", max_bytes=10**8) == ims.encode(photo, "png")


def test_adjust():
    image = Image.new("RGB", (8, 8), (100, 50, 50))
    assert ims.adjust(image).getpixel((4, 4)) == (100, 50, 50)
    assert ims.adjust(image, brightness=2).getpixel((4, 4)) == (200, 100, 100)
    r, g, b = ims.adjust(image, saturation=0).getpixel((4, 4))
    assert r == g == b


def test_adjust_contrast_and_sharpness():
    image = Image.new("L", (16, 16), 80)
    image.paste(160, (8, 0, 16, 16))
    step = lambda **change: int(np.ptp(np.asarray(ims.adjust(image, **change), int)[8, 6:10]))
    assert step(contrast=0) == 0 and step(contrast=0.5) < 80 < step(contrast=1.5)
    # The step itself, between the two middle pixels: softer without sharpness, harder with more.
    edge = lambda amount: int(np.diff(np.asarray(ims.adjust(image, sharpness=amount), int)[8, 7:9], axis=0).max())
    assert edge(0) < edge(1) == 80 < edge(2)


@pytest.mark.parametrize(
    "position, corner",
    [
        ("top-left", (0, 0)),
        ("top-right", (1, 0)),
        ("bottom-left", (0, 1)),
        ("bottom-right", (1, 1)),
    ],
)
@pytest.mark.parametrize("mark", [{"text": "Hi"}, {"logo": Image.new("RGB", (50, 50), "white")}])
def test_watermark_only_touches_its_corner(position, corner, mark):
    photo = Image.new("RGB", (400, 200), "blue")
    changed = np.asarray(ims.watermark(photo, position=position, **mark)) != np.asarray(photo)
    rows, columns = np.nonzero(changed.any(axis=2))
    assert len(rows)
    assert (columns.mean() > 200, rows.mean() > 100) == corner
    assert np.ptp(columns) < 400 * 0.33 and np.ptp(rows) < 200 * 0.33


def test_watermark_opacity_and_transparency():
    photo = Image.new("RGBA", (100, 100), (0, 0, 255, 0))
    logo = Image.new("RGB", (10, 10), "white")
    assert ims.watermark(photo, logo=logo, opacity=0).getchannel("A").getextrema() == (0, 0)
    marked = ims.watermark(photo, logo=logo, opacity=1)
    assert (marked.mode, marked.getpixel((0, 0))[3], marked.getchannel("A").getextrema()[1]) == ("RGBA", 0, 255)


@pytest.mark.parametrize("arguments", [{}, {"text": "a", "logo": b""}, {"text": " "}, {"text": "a", "position": "x"}])
def test_watermark_rejects_bad_arguments(arguments):
    with pytest.raises(ValueError):
        ims.watermark(Image.new("RGB", (100, 100)), **arguments)


@pytest.mark.parametrize(
    "mode, border",
    [
        ("RGB", "white"),
        ("RGB", (3, 90, 200)),
        ("RGBA", (255, 0, 0, 0)),
        ("RGBA", (0, 0, 0, 255)),
    ],
)
def test_trim_removes_a_plain_border(mode, border):
    photo = Image.new(mode, (80, 60), border)
    photo.paste((120, 130, 10), (12, 7, 50, 41))
    photo.putpixel((70, 50), (120, 130, 10))  # a speck
    assert ims.trim(photo).size == (38, 34)


def test_trim_cutout_that_touches_a_corner():
    cutout = Image.new("RGBA", (80, 60))
    cutout.paste("red", (0, 0, 30, 20))
    assert ims.trim(cutout).size == (30, 20)


def test_trim_leaves_other_pictures_whole():
    uneven = Image.new("RGB", (80, 60), "white")
    uneven.paste("black", (0, 0, 80, 20))  # the corners differ
    for photo in (uneven, Image.new("RGB", (80, 60), "white"), Image.new("RGBA", (80, 60))):
        assert ims.trim(photo).size == (80, 60)


def test_trim_tolerance():
    pale = Image.new("RGB", (80, 60), "white")
    pale.paste((240, 240, 240), (10, 10, 40, 40))
    assert ims.trim(pale).size == (80, 60)
    assert ims.trim(pale, tolerance=5).size == (30, 30)


def test_huge_pictures_are_refused_from_the_header_and_large_ones_are_not(tmp_path):
    def header_only(width, height):  # a small JPEG that says it is larger
        Image.new("RGB", (16, 16)).save(tmp_path / "a.jpg")
        data = bytearray((tmp_path / "a.jpg").read_bytes())
        start = data.index(b"\xff\xc0") + 5
        data[start : start + 4] = height.to_bytes(2) + width.to_bytes(2)
        (tmp_path / "a.jpg").write_bytes(data)
        return tmp_path / "a.jpg"

    with pytest.raises(Image.DecompressionBombError):
        ims.load(header_only(30_000, 30_000))
    for size in ((15_754, 1382), (12_000, 7000)):  # a wide panorama and an 84-megapixel photo
        assert upright_size(header_only(*size)) == size


@pytest.mark.parametrize("extension", ["jpg", "png", "webp", "tif"])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_upright_size_is_the_size_that_load_gives(tmp_path, extension, orientation):
    path = tmp_path / f"photo.{extension}"
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", (64, 32)).save(path, exif=exif)
    assert upright_size(path) == ims.load(path).size
