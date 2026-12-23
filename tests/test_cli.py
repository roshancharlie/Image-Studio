import io
import sys

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import cli


@pytest.fixture
def photos(tmp_path):
    """in/a.jpg, in/more/b.png and a damaged in/broken.jpg."""
    (tmp_path / "in" / "more").mkdir(parents=True)
    Image.new("RGB", (40, 30), "white").save(tmp_path / "in" / "a.jpg")
    Image.new("RGB", (40, 30), "white").save(tmp_path / "in" / "more" / "b.png")
    (tmp_path / "in" / "broken.jpg").write_bytes(b"not a photo")
    return tmp_path


@pytest.fixture
def one_face(monkeypatch):
    found = ims.Detections(np.array([[10, 10, 20, 20]], float), np.ones(1), ["face"])
    monkeypatch.setattr(cli, "detect_faces", lambda photo: found)


def run(folder, *arguments):
    paths = ("in", "out", "in/a.jpg", "in/new", "x.jpg", "x.png", "x.txt")
    return cli.main([str(folder / a) if a in paths else a for a in arguments])


def test_a_folder_is_done_and_a_damaged_photo_is_reported(photos, one_face, capsys):
    before = {p: p.read_bytes() for p in (photos / "in").rglob("*") if p.is_file()}
    assert run(photos, "blur", "in", "out", "--faces", "--style", "solid") == 1
    shown = capsys.readouterr()
    assert "broken.jpg: FAILED" in shown.err and "2 saved, 0 skipped, 1 failed" in shown.out and "1 hidden" in shown.out
    results = sorted(p.relative_to(photos / "out").as_posix() for p in (photos / "out").rglob("*.*"))
    assert results == ["a.jpg", "more/b.png"]
    assert Image.open(photos / "out" / "more" / "b.png").getpixel((15, 15)) == (0, 0, 0)
    assert {p: p.read_bytes() for p in before} == before  # the originals did not change


def test_a_hindi_file_name_does_not_stop_a_folder_logged_on_windows(photos, one_face, monkeypatch):
    (photos / "in" / "broken.jpg").unlink()
    (photos / "in" / "a.jpg").rename(photos / "in" / "\u092b\u094b\u091f\u094b.jpg")
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    assert run(photos, "blur", "in", "out", "--faces") == 0
    assert run(photos, "blur", "in", "out", "--faces") == 0  # and neither does skipping it
    assert len(list((photos / "out").rglob("*.*"))) == 2


def test_results_are_replaced_only_when_asked(photos, one_face, capsys):
    (photos / "x.png").write_bytes(b"mine")
    assert run(photos, "blur", "in/a.jpg", "x.png", "--faces") == 0
    assert (photos / "x.png").read_bytes() == b"mine" and "1 skipped" in capsys.readouterr().out
    assert run(photos, "blur", "in/a.jpg", "x.png", "--faces", "--overwrite") == 0
    assert Image.open(photos / "x.png").size == (40, 30)


def test_transparent_results_are_saved_as_png(photos, monkeypatch):
    monkeypatch.setattr(cli, "remove_background", lambda photo, background, quality: photo.convert("RGBA"))
    run(photos, "remove-background", "in", "out")
    assert (photos / "out" / "a.png").exists() and not (photos / "out" / "a.jpg").exists()


@pytest.mark.parametrize("arguments, message", [
    (("blur", "in", "out"), "what to hide"),
    (("blur", "in", "in", "--faces"), "outside"),
    (("blur", "in", "in/new", "--faces"), "outside"),
    (("blur", "in/a.jpg", "in/a.jpg", "--faces", "--overwrite"), "would be replaced"),
    (("reframe", "in/a.jpg", "in/a.jpg", "--overwrite"), "would be replaced"),
    (("blur", "in/a.jpg", "x.txt", "--faces"), "extension"),
    (("blur", "in/a.jpg", "out", "--faces"), "file name"),
    (("remove-background", "in/a.jpg", "x.jpg"), "transparency"),
    (("upscale", "x.png", "x.jpg"), "does not exist"),
    (("reframe", "in", "out"), "not a video"),
    (("blur", "in", "out", "--faces", "--sliced"), "needs --objects"),
    (("blur", "in", "out", "--find", "glove", "--sliced"), "needs --objects"),
    (("check", "in/a.jpg"), "not a folder"),
])
def test_mistakes_are_explained_and_change_nothing(photos, one_face, capsys, arguments, message):
    before = sorted(photos.rglob("*"))
    assert run(photos, *arguments) == 1
    assert message in capsys.readouterr().err and sorted(photos.rglob("*")) == before


def test_a_result_never_lands_on_another_original(tmp_path, one_face, capsys):
    (tmp_path / "in" / "in").mkdir(parents=True)
    for name in ("in/a.png", "in/in/a.png"):  # the result of the second belongs where the first one is
        Image.new("RGB", (40, 30), "white").save(tmp_path / name)
    assert cli.main(["blur", str(tmp_path / "in"), str(tmp_path), "--faces", "--overwrite"]) == 1
    assert "original" in capsys.readouterr().err and not (tmp_path / "a.png").exists()


@pytest.mark.parametrize("option", [
    ("erase", "--objects", "persn"), ("erase", "--objects", ","), ("blur", "--find", ","),
    ("remove-background", "--background", "wite"),
    ("reframe", "--size", "big")])
def test_wrong_values_stop_before_the_first_photo(photos, capsys, option):
    with pytest.raises(SystemExit):
        run(photos, option[0], "in", "out", *option[1:])
    assert option[1] in capsys.readouterr().err and not (photos / "out").exists()


def test_two_photos_never_share_a_result(photos, capsys):
    Image.new("RGB", (40, 30)).save(photos / "in" / "a.png")
    assert run(photos, "remove-background", "in", "out") == 1
    assert "would both be saved" in capsys.readouterr().err and not (photos / "out").exists()


def test_check_lists_problems_and_changes_nothing(photos, capsys):
    before = sorted(photos.rglob("*"))
    assert run(photos, "check", "in") == 0
    shown = capsys.readouterr().out
    assert "broken.jpg: unreadable" in shown and "more/b.png: bright, copy of a.jpg" in shown
    assert "3 photos may need a look" in shown and sorted(photos.rglob("*")) == before


def test_sliced_reaches_the_detector(photos, monkeypatch):
    asked = []
    found = ims.Detections(np.zeros((0, 4)), np.zeros(0), [])
    monkeypatch.setattr(cli, "detect", lambda photo, names, sliced: asked.append((names, sliced)) or found)
    for extra in ([], ["--sliced"]):
        assert run(photos, "blur", "in/a.jpg", "x.png", "--objects", "car", "--overwrite", *extra) == 0
    assert asked == [(["car"], False), (["car"], True)]


def test_erase_uses_the_outlines(photos, monkeypatch):
    found = ims.Detections(np.zeros((1, 4)), np.ones(1), ["person"], masks=np.zeros((1, 30, 40), bool))
    monkeypatch.setattr(cli, "segment", lambda photo, names: found)
    asked = []
    monkeypatch.setattr(cli, "erase", lambda photo, mask, *how: asked.append((mask.shape, *how)) or photo)
    assert run(photos, "erase", "in/a.jpg", "x.png", "--objects", "person, car") == 0
    assert asked == [((30, 40), "light", 4)]


def test_find_gets_the_names_and_its_boxes_join_the_others(photos, one_face, monkeypatch, capsys):
    asked = []
    found = ims.Detections(np.array([[0, 0, 5, 5]], float), np.ones(1), ["helmet"])
    monkeypatch.setattr(cli, "_pieces", lambda name: [1])
    monkeypatch.setattr(cli, "find", lambda photo, names: asked.append(names) or found)
    assert run(photos, "blur", "in/a.jpg", "x.png", "--faces", "--find", "helmet, car logo") == 0
    assert asked == [["helmet", "car logo"]] and "2 hidden" in capsys.readouterr().out


def test_an_unreadable_name_stops_before_the_first_photo(photos, monkeypatch, capsys):
    def pieces(name):
        if name != "helmet":
            raise ValueError(f"cannot read {name!r}")

    monkeypatch.setattr(cli, "_pieces", pieces)
    monkeypatch.setattr(cli, "find", lambda photo, names: pytest.fail("a photo was read"))
    assert run(photos, "blur", "in", "out", "--find", "helmet,xyz") == 1
    shown = capsys.readouterr()
    assert shown.err.count("cannot read") == 1 and "FAILED" not in shown.err and not (photos / "out").exists()
