import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims

detection = importlib.import_module("image_studio.detect")  # the package exports a function of the same name


def fake_model(monkeypatch, run, shape=(1, 3, 100, 100), outputs=()):
    fake = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input", shape=shape)],
        get_outputs=lambda: [SimpleNamespace(name=name) for name in outputs],
        run=lambda names, inputs: run(inputs["input"]),
    )
    monkeypatch.setattr(detection, "session", lambda name: fake)


@pytest.fixture
def objects(monkeypatch):
    """A dog at 0.73, a person at 0.95, a car at 0.27, and a class number COCO never used."""
    logits = np.full((4, 91), -20.0)
    for row, (number, logit) in enumerate([(18, 1), (1, 3), (3, -1), (12, 5)]):
        logits[row, number] = logit
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.5, 0.4, 1], [0.5, 0.5, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]])
    fake_model(monkeypatch, lambda pixels: [boxes[None], logits[None]])


def test_detect_scales_boxes_to_the_image_and_sorts_by_score(objects):
    found = ims.detect(Image.new("RGB", (600, 400)))
    assert found.labels == ["person", "dog"]
    assert found.scores.round(2).tolist() == [0.95, 0.73]
    assert found.boxes.round().tolist() == [[0, 0, 180, 400], [240, 120, 360, 280]]  # the person is cut at the edge


@pytest.fixture
def squares(monkeypatch):
    """A model that finds each bright square in the piece it is given, as a dog (red) or a cat (green)."""
    seen = []

    def run(net, photo):
        seen.append(photo.size)
        pixels, boxes, logits = np.asarray(photo), np.zeros((9, 4)), np.full((9, 91), -20.0)
        for row, (channel, number) in enumerate([(0, 18), (1, 17)]):
            ys, xs = np.nonzero(pixels[..., channel] > 200)
            if len(xs):
                box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / np.tile(photo.size, 2)
                boxes[row] = np.hstack([(box[:2] + box[2:]) / 2, box[2:] - box[:2]])
                logits[row, number] = 3
        return [boxes[None], logits[None]]

    monkeypatch.setattr(detection, "session", lambda name: None)
    monkeypatch.setattr(detection, "run", run)
    return seen


@pytest.mark.parametrize(
    "box", [(10, 10, 40, 40), (500, 300, 660, 420), (1160, 960, 1200, 1000), (100, 100, 1100, 900)]
)
def test_sliced_finds_each_object_once_and_in_place(squares, box):
    photo = Image.new("RGB", (1200, 1000))  # boxes: in a corner, across pieces, at the end, larger than a piece
    photo.paste("red", box)
    found = ims.detect(photo, sliced=True)
    assert found.labels == ["dog"] and np.abs(found.boxes - box).max() < 0.01
    assert squares[0] == (1200, 1000) and set(squares[1:]) == {(640, 640)} and len(squares) == 1 + 3 * 2


def test_sliced_keeps_other_classes_at_the_same_place_and_skips_small_photos(squares):
    photo = Image.new("RGB", (900, 500))
    photo.paste("yellow", (300, 200, 350, 250))  # red and green: both a dog and a cat
    assert sorted(ims.detect(photo, sliced=True).labels) == ["cat", "dog"]
    assert ims.detect(photo, "cat", sliced=True).labels == ["cat"]
    assert ims.detect(Image.new("RGB", (900, 500)), sliced=True).boxes.shape == (0, 4)
    squares.clear()
    ims.detect(photo.resize((640, 480)), sliced=True)
    assert squares == [(640, 480)]


def test_detect_filters(objects):
    image = Image.new("RGB", (60, 40))
    assert ims.detect(image, classes="dog").labels == ["dog"]
    assert ims.detect(image, classes=["dog", "car"], min_score=0.2).labels == ["dog", "car"]
    nothing = ims.detect(image, min_score=0.99)
    assert (nothing.boxes.shape, nothing.scores.shape, nothing.labels) == ((0, 4), (0,), [])


@pytest.fixture
def outlined(monkeypatch):
    """A dog on the right half at 0.73, a person on the left half at 0.95, a cat nobody is sure of."""
    logits, masks = np.full((3, 91), -20.0), np.full((3, 4, 4), -9.0, np.float32)
    logits[0, 18], logits[1, 1], logits[2, 17] = 1, 3, -5
    masks[0, :, 2:] = masks[1, :, :2] = 9
    boxes = np.array([[0.75, 0.5, 0.5, 1], [0.25, 0.5, 0.5, 1], [0.5, 0.5, 1, 1]])
    fake_model(monkeypatch, lambda pixels: [boxes[None], logits[None], masks[None]])


def test_segment_gives_each_object_its_own_outline(outlined):
    found = ims.segment(Image.new("RGB", (60, 40)))
    assert found.labels == ["person", "dog"] and found.masks.shape == (2, 40, 60) and found.masks.dtype == bool
    left = np.zeros((40, 60), bool)
    left[:, :30] = True
    assert (found.masks[0] == left).all() and (found.masks[1] == ~left).all()
    assert (ims.segment(Image.new("RGB", (60, 40)), "dog").masks[0] == ~left).all()


def test_segment_keeps_what_reaches_the_score(outlined):
    image = Image.new("RGB", (60, 40))
    assert ims.segment(image, min_score=0.9).labels == ["person"]
    everything = ims.segment(image, min_score=0.001)
    assert everything.labels == ["person", "dog", "cat"] and len(everything.masks) == 3


def test_segment_without_objects_and_with_a_sideways_photo(outlined):
    assert ims.segment(Image.new("RGB", (60, 40)), "car").masks.shape == (0, 40, 60)
    phone = Image.new("RGB", (60, 40))
    phone.getexif()[274] = 6  # stored sideways, as phones do
    assert ims.segment(phone).masks.shape == (2, 60, 40)


def test_detect_has_no_masks(objects):
    assert ims.detect(Image.new("RGB", (60, 40))).masks is None


@pytest.mark.parametrize("arguments", [{"classes": "dgo"}, {"classes": ["dog", ""]}, {"quality": "huge"}])
def test_detect_rejects_unknown_names(arguments):
    with pytest.raises(ValueError):
        ims.detect(Image.new("RGB", (60, 40)), **arguments)


def test_coco_class_numbers():
    names = dict(enumerate(detection._CLASSES))
    assert len(names) == 91 and sum(map(bool, names.values())) == 80
    assert (names[1], names[13], names[27], names[44], names[67], names[90]) == (
        "person",
        "stop sign",
        "backpack",
        "bottle",
        "dining table",
        "toothbrush",
    )


def test_faces_are_found_once_and_in_the_right_place(monkeypatch):
    """The stand-in model sees a face wherever a cell of its input is pure red."""

    def run(pixels):
        outputs = []
        for stride in (8, 16, 32):
            blue, green, red = pixels[0, :, stride // 2 :: stride, stride // 2 :: stride]
            hit = ((red == 255) & (green == 0) & (blue == 0)).astype(np.float32).reshape(1, -1, 1)
            hit = hit if stride == 32 else hit * 0
            offset = np.zeros((1, hit.size, 4), np.float32) + [0.5, 0.5, 0, 0]  # a box as large as the cell
            points = np.zeros((1, hit.size, 10), np.float32) + [0, 0, 1, 0, 0.5, 0.5, 0, 1, 1, 1]  # corners and centre
            outputs += [hit, hit, offset, points]
        return outputs

    names = [f"{n}_{s}" for s in (8, 16, 32) for n in ("cls", "obj", "bbox", "kps")]
    fake_model(monkeypatch, run, outputs=names)
    image = np.zeros((700, 1280, 3), np.uint8)
    image[128:192, 640:704, 0] = 255

    found = ims.detect_faces(image)

    small = found.boxes[(found.boxes[:, 2] - found.boxes[:, 0]).argmax()]
    assert small.tolist() == [640, 128, 704, 192] and set(found.labels) == {"face"}
    assert ims.detect_faces(np.zeros((50, 40, 3), np.uint8)).boxes.shape == (0, 4)
    boxes, _, points = detection._faces(Image.fromarray(image), 0.6)
    at = (boxes[:, 2] - boxes[:, 0]).argmax()
    assert points[at].tolist() == [[640, 128], [704, 128], [672, 160], [640, 192], [704, 192]]


def test_plates_are_scaled_sorted_and_reported_once(monkeypatch):
    seen = []
    boxes = np.array([[0.5, 0.5, 0.2, 0.1], [0.51, 0.5, 0.2, 0.1], [0, 0.9, 0.2, 0.1], [0.2, 0.2, 0.1, 0.1]])
    scores = np.array([[0.6], [0.5], [0.8], [0.1]])  # a plate, the same plate again, one cut by the edge, a guess
    fake_model(monkeypatch, lambda pixels: seen.append(pixels) or [scores[None], boxes[None]])
    found = ims.detect_plates(Image.new("RGB", (600, 400), "white"))
    assert found.boxes.round().tolist() == [[0, 340, 60, 380], [240, 180, 360, 220]]
    assert found.scores.tolist() == [0.8, 0.6] and found.labels == ["number plate"] * 2
    assert seen[0].min() == seen[0].max() == 1  # this model takes plain 0 to 1, not ImageNet's normalized colours
    assert ims.detect_plates(Image.new("RGB", (60, 40)), min_score=0.9).boxes.shape == (0, 4)


def test_drop_overlaps_keeps_the_best_and_the_separate():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [100, 0, 110, 10], [0, 0, 100, 100]], float)
    assert detection._drop_overlaps(boxes, np.array([0.7, 0.9, 0.5, 0.6])) == [1, 3, 2]
    assert detection._drop_overlaps(np.zeros((0, 4)), np.zeros(0)) == []
