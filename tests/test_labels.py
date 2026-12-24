import json

import numpy as np
import pytest
from PIL import Image

import image_studio as ims


def detections(*items):
    boxes, scores, labels = zip(*items) if items else ((), (), ())
    return ims.Detections(np.array(boxes, float).reshape(-1, 4), np.array(scores, float), list(labels))


@pytest.fixture
def photos(tmp_path):
    """Two photos and their labels. The second was taken sideways: 100 x 200 pixels as stored, 200 x 100 upright."""
    folder = tmp_path / "photos"
    (folder / "sub").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(folder / "a.jpg")
    sideways = Image.new("RGB", (100, 200))
    exif = sideways.getexif()
    exif[0x0112] = 6
    sideways.save(folder / "sub" / "b.jpg", exif=exif)
    dog, cat = ((20, 10, 60, 90), 0.9, "dog"), ((100, 0, 200, 50), 0.4, "traffic light")
    return folder, {"train": {"a.jpg": detections(dog)}, "val": {"sub/b.jpg": detections(dog, cat)}}


def same(labels, expected, scores=True):
    assert labels.keys() == expected.keys()
    for name, found in labels.items():
        assert found.labels == expected[name].labels
        np.testing.assert_allclose(found.boxes, expected[name].boxes, atol=0.01)
        np.testing.assert_allclose(found.scores, expected[name].scores if scores else 1)


def test_coco_there_and_back(photos, tmp_path):
    folder, parts = photos
    ims.write_coco(parts, folder, tmp_path / "out")
    for part, labels in parts.items():
        same(ims.read_coco(tmp_path / "out" / f"{part}.json"), labels)

    train, val = (json.loads((tmp_path / "out" / f"{part}.json").read_text()) for part in parts)
    assert train["categories"] == val["categories"] == [{"id": 1, "name": "dog"}, {"id": 2, "name": "traffic light"}]
    assert val["images"] == [{"id": 1, "file_name": "sub/b.jpg", "width": 200, "height": 100}]
    assert val["annotations"][0] == {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [20, 10, 40, 80],
        "area": 3200,
        "iscrowd": 0,
        "segmentation": [],
        "score": 0.9,
    }


def test_coco_does_not_overwrite_corrected_labels(photos, tmp_path):
    folder, parts = photos
    ims.write_coco({"val": parts["val"]}, folder, tmp_path)
    with pytest.raises(FileExistsError, match="val.json"):
        ims.write_coco(parts, folder, tmp_path)
    assert not (tmp_path / "train.json").exists()


def test_coco_from_other_tools(tmp_path):
    """No scores, a crowd, and an image without objects."""
    data = {
        "images": [{"id": 7, "file_name": "a.jpg"}, {"id": 9, "file_name": "b.jpg"}],
        "categories": [{"id": 18, "name": "dog"}],
        "annotations": [
            {"id": 1, "image_id": 7, "category_id": 18, "bbox": [1, 2, 3, 4], "iscrowd": 1},
            {"id": 2, "image_id": 7, "category_id": 18, "bbox": [10, 20, 30, 40]},
        ],
    }
    (tmp_path / "labels.json").write_text(json.dumps(data))
    expected = {"a.jpg": detections(((10, 20, 40, 60), 1, "dog")), "b.jpg": detections()}
    same(ims.read_coco(tmp_path / "labels.json"), expected)


def test_coco_outlines_there_and_back(photos, tmp_path):
    """The second photo is 200 wide and 100 high. A hole, an empty mask and the last pixel."""
    folder, parts = photos
    found = parts["val"]["sub/b.jpg"]
    found.masks = np.zeros((2, 100, 200), bool)
    found.masks[0, 10:90, 20:60] = True
    found.masks[0, 40:50, 30:40] = False
    found.masks[0, -1, -1] = found.masks[0, 0, 0] = True
    ims.write_coco({"val": parts["val"]}, folder, tmp_path)

    first, second = json.loads((tmp_path / "val.json").read_text())["annotations"]
    assert first["area"] == found.masks[0].sum() and second["area"] == 0
    assert second["segmentation"] == {"size": [100, 200], "counts": [20000]}
    assert first["segmentation"]["counts"][:2] == [0, 1] and first["segmentation"]["counts"][-1] == 1
    back = ims.read_coco(tmp_path / "val.json", masks=True)["sub/b.jpg"]
    assert back.masks.dtype == bool and (back.masks == found.masks).all()
    assert ims.read_coco(tmp_path / "val.json")["sub/b.jpg"].masks is None

    found.masks = found.masks[:, :, :100]
    with pytest.raises(ValueError, match="masks"):
        ims.write_coco({"val": parts["val"]}, folder, tmp_path / "wrong")


def test_coco_outlines_from_other_tools(tmp_path):
    """Masks follow their boxes when sorted by score. Empty or missing outlines give no masks."""

    def item(image, score, segmentation=None):
        extra = {} if segmentation is None else {"segmentation": segmentation}
        return {"image_id": image, "category_id": 1, "bbox": [0, 0, 1, 1], "score": score, **extra}

    top, bottom = {"size": [2, 3], "counts": [0, 1, 5]}, {"size": [2, 3], "counts": [5, 1]}
    others = [[], None]
    annotations = [item(1, 0.2, top), item(1, 0.9, bottom)]
    for image, other in enumerate(others, 2):
        annotations += [item(image, 0.9, top), item(image, 0.5, other)]
    data = {
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in range(1, 5)],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "dog"}],
    }
    (tmp_path / "labels.json").write_text(json.dumps(data))
    labels = ims.read_coco(tmp_path / "labels.json", masks=True)
    assert [np.argwhere(mask).tolist() for mask in labels["1.jpg"].masks] == [[[1, 2]], [[0, 0]]]
    assert [labels[f"{i}.jpg"].masks for i in range(2, 5)] == [None] * 3  # the last has no objects

    data["annotations"] = [item(1, 0.9, {"size": [2, 3], "counts": [1000000000000]})]
    (tmp_path / "labels.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="run-length"):
        ims.read_coco(tmp_path / "labels.json", masks=True)


def outlines(tmp_path, *segmentations, height=8, width=9):
    """A COCO file with one image that has these outlines."""
    data = {
        "images": [{"id": 1, "file_name": "a.jpg", "height": height, "width": width}],
        "categories": [{"id": 1, "name": "dog"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "segmentation": segmentation}
            for segmentation in segmentations
        ],
    }
    (tmp_path / "labels.json").write_text(json.dumps(data))
    return tmp_path / "labels.json"


def test_coco_polygons(tmp_path):
    """Pixels whose centre is inside. Parts that overlap make no hole, and corners outside the image are cut off."""
    parts = [[1, 1, 4, 1, 4, 3, 1, 3], [3, 2, 6, 2, 6, 5, 3, 5]]
    outside = [-5, 6.4, 20, 6.4, 20, 30, -5, 30]
    triangle = [0, 0, 4, 0, 0, 4]
    run = {"size": [8, 9], "counts": [71, 1]}
    path = outlines(tmp_path, parts, [outside], [triangle], run)
    masks = ims.read_coco(path, masks=True)["a.jpg"].masks
    expected = np.zeros((4, 8, 9), bool)
    expected[0, 1:3, 1:4] = expected[0, 2:5, 3:6] = True
    expected[1, 6:] = True
    expected[2, 0, :3] = expected[2, 1, :2] = expected[2, 2, :1] = True
    expected[3, -1, -1] = True
    np.testing.assert_array_equal(masks, expected)


def test_coco_compressed_outlines(tmp_path):
    """Worked out by hand: 40 takes two characters, and the 4th and 6th counts are less than two places before."""
    runs = [{"size": [8, 9], "counts": counts} for counts in ("3X12mNb0M", [3, 40, 2, 5, 20, 2])]
    text, plain = ims.read_coco(outlines(tmp_path, *runs), masks=True)["a.jpg"].masks
    assert plain.sum() == 47
    np.testing.assert_array_equal(text, plain)


@pytest.mark.parametrize(
    "segmentation",
    [
        [[0, 0, 4, 0, 4, 4, 0]],
        [[0, 0, 4, 4]],
        [[0, 0, 4, 0, float("nan"), 4]],
        [[0, 0, 4, 0, 1e300, 4]],
        [0, 0, 4, 0],
        [["0", "0", "4", "0", "4", "4"]],
        {"size": [8, 9], "counts": "3X12mNb0"},
        {"size": [8, 9], "counts": "3X"},
        {"size": [8, 9], "counts": "3 "},
        {"size": [8, 9], "counts": "o" * 100},
        {"size": [8, 9], "counts": [73, -1]},
        {"size": [8, 9], "counts": [72.0]},
        {"size": [8, 9], "counts": [2**63, 2**63, 72]},
        {"size": [9, 8], "counts": [1000000, 72]},
        {"size": [8, 9]},
        {"counts": [72]},
        {"size": [8, 9], "counts": 72},
        {"size": [8, 9], "counts": [[72]]},
        {"size": [8, 9], "counts": [1, [71]]},
        [[[0, 0], [1, 1, 2], [3, 3], 4, 5, 6]],
    ],
)
def test_coco_refuses_damaged_outlines(tmp_path, segmentation):
    path = outlines(tmp_path, segmentation)
    assert ims.read_coco(path)["a.jpg"].masks is None  # boxes alone can still be read
    with pytest.raises(ValueError, match="a.jpg"):
        ims.read_coco(path, masks=True)


@pytest.mark.parametrize("height", [None, 0, -8, 8.5, 10**12])
def test_coco_refuses_an_impossible_image_size(tmp_path, height):
    with pytest.raises(ValueError, match="height and width"):
        ims.read_coco(outlines(tmp_path, [[0, 0, 4, 0, 0, 4]], height=height), masks=True)


def test_yolo_there_and_back(photos, tmp_path):
    folder, parts = photos
    out = tmp_path / "images" / "out"  # a folder called "images" further up must not matter
    parts["val"]["empty.jpg"] = detections()
    Image.new("RGB", (9, 9)).save(folder / "empty.jpg")
    ims.write_yolo({**parts, "test": {}}, folder, out)

    assert (out / "data.yaml").read_text() == (
        'train: images/train\nval: images/val\nnames: ["dog", "traffic light"]\n'
    )
    assert (out / "labels/val/sub/b.txt").read_text().splitlines() == [
        "0 0.200000 0.500000 0.200000 0.800000",
        "1 0.750000 0.250000 0.500000 0.500000",
    ]
    assert (out / "labels/val/empty.txt").read_text() == ""
    assert (out / "images/val/sub/b.jpg").read_bytes() == (folder / "sub/b.jpg").read_bytes()

    expected = {f"images/{part}/{name}": found for part, labels in parts.items() for name, found in labels.items()}
    labels = ims.read_yolo(out)
    same(labels, expected, scores=False)
    ims.write_yolo({"train": labels}, out, tmp_path / "again")  # its images are in folders called "images" already
    same(ims.read_yolo(tmp_path / "again"), {f"images/train/{name}": found for name, found in expected.items()}, False)


def test_yolo_boxes_stay_inside_the_image(photos, tmp_path):
    folder, _ = photos
    outside = detections(((-10, 50, 100, 120), 1, "dog"), ((300, 0, 400, 50), 1, "dog"))
    ims.write_yolo({"train": {"a.jpg": outside}}, folder, tmp_path / "out")
    assert (tmp_path / "out/labels/train/a.txt").read_text() == "0 0.250000 0.750000 0.500000 0.500000\n"


def test_yolo_refuses_what_would_lose_or_misplace_files(photos, tmp_path):
    folder, parts = photos
    Image.new("RGB", (9, 9)).save(folder / "a.png")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="same label file"):
        ims.write_yolo({"train": {"a.jpg": detections(), "a.png": detections()}}, folder, out)
    for name in ("../photos/a.jpg", str(folder / "a.jpg")):
        with pytest.raises(ValueError, match="within the folder"):
            ims.write_yolo({"train": {name: detections()}}, folder, out)
    assert not out.exists()
    ims.write_yolo(parts, folder, out)
    with pytest.raises(FileExistsError):
        ims.write_yolo(parts, folder, out)


@pytest.mark.parametrize(
    "text",
    [
        "names: ['driver''s dog', \"traffic light\",\n  cat]\nnc: 3",
        "nc: 3\nnames:\n  0: driver's dog\n  1: traffic light  # comment\n\n  2: 'cat'\ntrain: x",
        "names:\n- driver's dog\n- traffic light\n- cat\nval: y",
        "names: [driver's dog, traffic light, cat]",
        None,
    ],
)
def test_yolo_from_other_tools(tmp_path, text):
    """The usual ways to write data.yaml, the train/images layout, an outline, and an image without a label file."""
    for folder in ("train/images", "train/labels", "previews"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("train/images/a.jpg", "train/images/b.jpg", "previews/c.jpg"):
        Image.new("RGB", (200, 100)).save(tmp_path / name)
    (tmp_path / "train/labels/a.txt").write_text("1 0.5 0.5 0.5 1\n\n2 0.1 0.1 0.2 0.1 0.2 0.3\n")
    if text:
        (tmp_path / "data.yaml").write_text(text)
    labels = ims.read_yolo(tmp_path, None if text else ["driver's dog", "traffic light", "cat"])
    boxes = detections(((50, 0, 150, 100), 1, "traffic light"), ((20, 10, 40, 30), 1, "cat"))
    same(labels, {"train/images/a.jpg": boxes, "train/images/b.jpg": detections()})


def test_yolo_reports_what_it_cannot_read(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (20, 10)).save(tmp_path / "images/a.jpg")
    with pytest.raises(FileNotFoundError, match="classes"):
        ims.read_yolo(tmp_path)
    with pytest.raises(ValueError, match="no label files"):
        ims.read_yolo(tmp_path, ["dog"])
    for line in ("1 0.5 0.5 0.5 0.5", "dog 0.5 0.5 0.5 0.5", "0 0.5 0.5 0.5", "0 0.5 0.5 0.5 0.5 0.9", "nan 1 1 1 1"):
        (tmp_path / "labels/a.txt").write_text(line)
        with pytest.raises(ValueError, match="a.txt"):
            ims.read_yolo(tmp_path, ["dog"])
    (tmp_path / "data.yaml").write_text("nc: 1\nnames: {0: dog}\n")
    with pytest.raises(ValueError, match="classes"):
        ims.read_yolo(tmp_path)
