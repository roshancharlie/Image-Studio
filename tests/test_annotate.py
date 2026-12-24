import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import image_studio as ims

PHOTO = Path(__file__).with_name("demo.jpg")
NOTHING = ims.Detections(np.zeros((0, 4)), np.zeros(0), [])


def found(*scores):
    return ims.Detections(np.tile([10.0, 20, 60, 80], (len(scores), 1)), np.array(scores), ["dog"] * len(scores))


def test_annotate_reads_subfolders_and_skips_broken_files(tmp_path, monkeypatch, caplog):
    calls = []
    module = importlib.import_module("image_studio.annotate")  # the package exports a function of the same name
    monkeypatch.setattr(module, "detect", lambda image, *settings: calls.append((image.size, *settings)) or NOTHING)
    (tmp_path / "sub").mkdir()
    Image.new("RGB", (30, 20)).save(tmp_path / "sub" / "B.PNG")
    Image.new("RGB", (40, 20)).save(tmp_path / "a.jpg")
    (tmp_path / "cut.jpg").write_bytes(PHOTO.read_bytes()[:5000])
    (tmp_path / "phone.heic").write_bytes(b"not supported")
    (tmp_path / "notes.txt").write_text("not an image")

    assert list(ims.annotate(tmp_path, "dog", "heavy", 0.2)) == ["a.jpg", "sub/B.PNG"]
    assert calls == [((40, 20), "dog", "heavy", 0.2), ((30, 20), "dog", "heavy", 0.2)]
    assert "cut.jpg" in caplog.text and "phone.heic" in caplog.text and "notes" not in caplog.text


def test_annotate_needs_images(tmp_path):
    for folder in (tmp_path, tmp_path / "missing"):
        with pytest.raises(ValueError, match="no images"):
            ims.annotate(folder)


def test_to_review():
    labels = {"sure": found(0.9, 0.5), "doubtful": found(0.9, 0.49), "empty": NOTHING}
    assert ims.to_review(labels) == ["doubtful", "empty"]
    assert ims.to_review(labels, sure=0.95) == ["sure", "doubtful", "empty"]


def objects(*items):
    """Each item is (label, left, score), a box of 10 x 10 pixels."""
    boxes = [(left, 0, left + 10, 10) for _, left, _ in items]
    return ims.Detections(
        np.array(boxes, float).reshape(-1, 4),
        np.array([score for *_, score in items], float),
        [label for label, *_ in items],
    )


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([("dog", 0, 0.9), ("dog", 50, 0.8)], (2, 0, 0)),
        ([("dog", 5, 0.9)], (0, 1, 2)),  # overlaps by a third
        ([("cat", 0, 0.9)], (0, 0, 2)),  # another class
        ([("dog", 0, 0.9), ("dog", 1, 0.8)], (1, 1, 1)),  # two boxes on one dog
        ([], (0, 0, 2)),
    ],
)
def test_compare(labels, expected):
    scores = ims.compare({"a": objects(*labels)}, {"a": objects(("dog", 0, 1), ("dog", 50, 1))})
    assert scores.pop("dog") == expected
    assert scores == ({"cat": (0, 1, 0)} if labels and labels[0][0] == "cat" else {})


def test_compare_lets_the_best_score_choose_first():
    truth = {"a": objects(("dog", 0, 1), ("dog", 4, 1))}
    # The 0.9 box takes the nearer dog at 0. The other is left with the dog at 4, which it overlaps by a third.
    labels = {"a": objects(("dog", -1, 0.3), ("dog", 1, 0.9))}
    assert ims.compare(labels, truth) == {"dog": (1, 1, 1)}
    assert ims.compare(labels, truth, overlap=0.3) == {"dog": (2, 0, 0)}


def test_compare_images_that_are_not_in_both():
    dog = objects(("dog", 0, 1))
    assert ims.compare({"a": dog, "extra": dog}, {"a": dog, "lost": dog, "empty": NOTHING}) == {"dog": (1, 0, 1)}
    assert ims.compare({"a": dog}, {"a": NOTHING}) == {"dog": (0, 1, 0)}
    assert ims.compare({}, {}) == {}


def test_compare_explains_mistakes():
    with pytest.raises(ValueError, match="images/a.jpg"):
        ims.compare({"a.jpg": NOTHING}, {"images/a.jpg": NOTHING})
    for overlap in (0, 1.1, 50, float("nan")):
        with pytest.raises(ValueError, match="overlap"):
            ims.compare({}, {}, overlap)


def test_check_labels(tmp_path):
    for name in ("good.jpg", "bad.jpg", "empty.jpg"):
        Image.new("RGB", (100, 80)).save(tmp_path / name)
    (tmp_path / "cut.jpg").write_bytes(PHOTO.read_bytes()[:5000])

    def boxes(*items):
        labels, corners = zip(*items)
        return ims.Detections(np.array(corners, float), np.ones(len(items)), list(labels))

    labels = {
        # On the edges, a rounding step past them, small, two classes on one object, overlapping neighbours.
        "good.jpg": boxes(
            ("dog", (-0.5, 0, 100.5, 80)),
            ("dog", (10, 10, 12, 12)),
            ("dog", (20, 20, 60, 60)),
            ("cat", (20, 20, 60, 60)),
            ("dog", (28, 20, 68, 60)),
        ),
        "bad.jpg": boxes(
            ("dog", (-3, 0, 50, 50)),
            ("cat", (10, 10, 11, 50)),
            ("cat", (10, 10, np.nan, 50)),
            ("owl", (20, 20, 60, 60)),
            ("owl", (21, 20, 61, 59)),
            ("fox", (90, 70, 200, 70)),
        ),
        "empty.jpg": NOTHING,
        "cut.jpg": NOTHING,
        "gone.jpg": NOTHING,
    }
    found = ims.check_labels(labels, tmp_path)
    assert found.pop("cut.jpg")[0].startswith("unreadable: ")
    assert found == {
        "bad.jpg": [
            "box 0 (dog): outside the picture",
            "box 1 (cat): empty or tiny",
            "box 2 (cat): empty or tiny",
            "box 4 (owl): same object as box 3",
            "box 5 (fox): outside the picture",
            "box 5 (fox): empty or tiny",
        ],
        "gone.jpg": ["missing"],
    }


def noise(seed):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (8, 8, 3), np.uint8)).resize((64, 64))


def test_split_is_repeatable_complete_and_keeps_copies_together(tmp_path):
    for i in range(20):
        noise(i).save(tmp_path / f"{i}.png")
        if i < 5:
            noise(i).resize((50, 50)).transpose(Image.Transpose(i)).save(tmp_path / f"copy{i}.jpg")
    labels = {path.name: NOTHING for path in tmp_path.iterdir()}
    for seed in range(5):
        parts = ims.split(labels, tmp_path, (0.6, 0.2, 0.2), seed)
        where = {name: part for part, names in parts.items() for name in names}
        assert where.keys() == labels.keys() and sum(map(len, parts.values())) == 25
        assert all(where[f"{i}.png"] == where[f"copy{i}.jpg"] for i in range(5))
        assert [len(names) for names in parts.values()] == [15, 5, 5]
    assert ims.split(dict(reversed(labels.items())), tmp_path, (0.6, 0.2, 0.2), seed) == parts
    assert ims.split(labels, tmp_path, (0.6, 0.2, 0.2), seed=99) != parts


def test_split_balances_classes_from_the_rarest(monkeypatch):
    names = [f"{i:03}" for i in range(100)]
    prints = dict(zip(names, np.random.default_rng(0).choice([-1.0, 1.0], (100, 8, 64))))
    module = importlib.import_module("image_studio.annotate")
    monkeypatch.setattr(module, "fingerprints", lambda path: prints[path.name])
    wanted = {"fox": range(0, 100, 10), "owl": range(5, 100, 5)}  # 10 and 19 images, 9 of them with both
    labels = {
        name: ims.Detections(np.zeros((0, 4)), np.zeros(0), [c for c, have in wanted.items() if i in have])
        for i, name in enumerate(names)
    }
    for seed in range(20):
        parts = ims.split(labels, "", seed=seed)
        assert [len(part) for part in parts.values()] == [80, 10, 10]
        for label, most in (("fox", [8, 1, 1]), ("owl", [15, 2, 2])):
            got = [sum(label in found.labels for found in part.values()) for part in parts.values()]
            assert np.abs(np.subtract(got, most)).max() <= 1, (seed, label, got)


def test_split_follows_chains_of_copies(monkeypatch):
    """b is close to a and to c, but a and c are not close to each other."""
    bits = {"a": 0, "c": 10, "b": 5, "other": 64}
    prints = {name: np.where(np.arange(64) < count, 1, -1) for name, count in bits.items()}
    module = importlib.import_module("image_studio.annotate")
    monkeypatch.setattr(module, "fingerprints", lambda path: prints[path.name][None])
    for seed in range(5):
        parts = ims.split(dict.fromkeys(prints, NOTHING), "", (0.75, 0.25, 0), seed)
        assert [list(names) for names in parts.values()] == [["a", "b", "c"], ["other"], []]


@pytest.mark.parametrize("shares", [(0.8, 0.2), (0.8, 0.1, 0.2), (1.2, -0.1, -0.1)])
def test_split_rejects_wrong_shares(shares):
    with pytest.raises(ValueError, match="shares"):
        ims.split({"a": NOTHING}, "", shares)


def test_split_of_nothing():
    assert ims.split({}, "") == {"train": {}, "val": {}, "test": {}}


def test_draw_marks_the_box_edge_only():
    image = Image.new("RGB", (400, 300), "white")
    result = np.asarray(ims.draw(image, ims.Detections(np.array([[100.0, 100, 300, 200]]), np.array([0.9]), ["dog"])))
    changed = (result != 255).any(axis=2)
    assert changed[100:201, 100].all() and changed[200, 100:301].all() and not changed[105:195, 105:295].any()
    assert image.getextrema() == ((255, 255),) * 3


@pytest.mark.parametrize("ids", [None, np.arange(5)])
def test_draw_labels_make_room_only_without_ids(monkeypatch, ids):
    painted, paint = [], ImageDraw.ImageDraw.rectangle
    monkeypatch.setattr(
        ImageDraw.ImageDraw,
        "rectangle",
        lambda pen, place, fill=None, **rest: (
            painted.append(place) if fill else None,
            paint(pen, place, fill, **rest),
        ),
    )
    boxes = np.array([[100.0, 100, 300, 200]] * 4 + [[360, 0, 399, 20]])

    ims.draw(Image.new("RGB", (400, 300)), ims.Detections(boxes, np.linspace(0.9, 0.5, 5), ["dog"] * 5, ids))

    *others, best = painted  # the best is drawn last
    assert best[0] == 100 and best[3] == 100  # its usual place, on top of the box
    if ids is not None:  # they would jump around in a video
        assert others[1:] == [best] * 3
        return
    for i, (left, top, right, bottom) in enumerate(painted):
        assert 0 <= left and 0 <= top and right <= 400 and bottom <= 300
        for x, y, x_end, y_end in painted[:i]:
            assert right <= x or x_end <= left or bottom <= y or y_end <= top


def test_draw_tints_the_outlines_under_the_boxes():
    boxes = np.array([[100.0, 100, 300, 200], [200.0, 100, 390, 250]])
    masks = np.zeros((2, 300, 400), bool)
    masks[0, 150:180, 100:280] = masks[1, 150:180, 250:350] = True
    masks[0, 160:170, 150:160] = False  # a hole
    masks[0, -1, -1] = True
    found = ims.Detections(boxes, np.array([0.9, 0.8]), ["dog", "cat"], masks=masks)
    white = Image.new("RGB", (400, 300), "white")
    result = np.asarray(ims.draw(white, found), int)
    plain = np.asarray(ims.draw(white, ims.Detections(found.boxes, found.scores, found.labels)), int)
    dog, cat = result[155, 130], result[155, 340]
    assert (dog != 255).any() and (dog != cat).any() and (result[299, 399] == dog).all()
    assert (result[165, 155] == 255).all() and (result[120, 130] == 255).all()
    assert (result[155, 100] == plain[155, 100]).all()  # the box is on top of the tint
    assert (result[~masks.any(axis=0)] == plain[~masks.any(axis=0)]).all()


def test_draw_at_the_corners_with_ids_and_without_boxes():
    corners = np.array([[0, 0, 5, 5], [395, 295, 400, 300], [0, 0, 400, 300]], float)
    tracked = ims.Detections(corners, np.array([0.9, 0.8, 0.7]), ["dog", "a very long name" * 9, "chat"], np.arange(3))
    assert ims.draw(Image.new("RGB", (400, 300)), tracked).size == (400, 300)
    assert ims.draw(Image.new("RGB", (4, 3)), NOTHING).getextrema() == ((0, 0),) * 3


def test_draw_adds_the_trails_of_the_objects_in_the_frame():
    white = Image.new("RGB", (400, 300), "white")
    found = ims.Detections(np.array([[100.0, 100, 300, 200]]), np.array([0.9]), ["dog"], np.array([7]))
    frames = np.array([0, 1, 2, 5, 6, 9])  # not seen in 3, 4, 7 and 8
    points = np.array([[10, 250], [40, 250], [70, 250], [130, 250], [160, 250], [220, 250]], float)
    trails = {7: (frames, points), 8: (np.arange(2), np.array([[0, 280], [399, 280]], float))}  # 8 has left
    result = np.asarray(ims.draw(white, found, trails))
    colour = result[150, 100]  # the box
    assert (result[250, 10:71] == colour).all() and (result[250, 130:161] == colour).all()
    assert (result[250, 75:125] == 255).all() and (result[250, 165:] == 255).all()
    assert (result[280] == 255).all()
    plain = np.asarray(ims.draw(white, found))
    assert (np.asarray(ims.draw(white, found, {7: (frames[:1], points[:1])})) == plain).all()


def test_draw_trails_need_ids():
    found = ims.Detections(np.array([[1.0, 1, 3, 3]]), np.array([0.9]), ["dog"])
    with pytest.raises(ValueError, match="ids"):
        ims.draw(Image.new("RGB", (4, 3)), found, {})
