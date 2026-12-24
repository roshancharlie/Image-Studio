"""Read and write the label files that training and labelling tools use: COCO and YOLO.

Boxes always belong to the upright image, as `load` returns it.
"""

import json
import re
import shutil
from collections.abc import Sequence
from os import PathLike
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .detect import Detections
from .image import image_names, upright_size

# A value in data.yaml: in double quotes, in single quotes, or plain.
_VALUE = r""""(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^\s,\[\]{}"'#][^,\[\]{}\n#]*"""


def write_coco(parts: dict[str, dict[str, Detections]], folder: str | PathLike, out: str | PathLike) -> None:
    """Write one COCO file for each part, such as out/train.json, for the images in `folder`.

    `parts` is what `split` returns, or {"all": labels}. All parts number the classes in the same way. Scores are kept.
    `masks` are written as uncompressed run-length data, which Label Studio cannot import.
    """
    numbers = {label: number for number, label in enumerate(_classes(parts), 1)}
    texts = {}
    for part, labels in parts.items():
        path = Path(out, f"{part}.json")
        if path.exists():
            raise FileExistsError(f"{str(path)!r} exists and may hold corrected labels: use another folder")
        images, annotations = [], []
        for image_id, (name, found) in enumerate(labels.items(), 1):
            width, height = upright_size(Path(folder, name))
            images.append({"id": image_id, "file_name": name, "width": width, "height": height})
            masks = [None] * len(found.labels) if found.masks is None else found.masks
            if found.masks is not None and np.shape(masks) != (len(found.labels), height, width):
                raise ValueError(f"{name!r}: masks must be {(len(found.labels), height, width)}, not {np.shape(masks)}")
            for box, score, label, mask in zip(found.boxes, found.scores, found.labels, masks):
                left, top, right, bottom = box.tolist()
                sides = [round(n, 2) for n in (left, top, right - left, bottom - top)]
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": numbers[label],
                        "bbox": sides,
                        "area": round(sides[2] * sides[3], 2) if mask is None else int(np.count_nonzero(mask)),
                        "iscrowd": 0,
                        "segmentation": [] if mask is None else _runs(mask),
                        "score": round(float(score), 4),
                    }
                )
        categories = [{"id": number, "name": label} for label, number in numbers.items()]
        texts[path] = json.dumps({"images": images, "annotations": annotations, "categories": categories})
    Path(out).mkdir(parents=True, exist_ok=True)
    for path, text in texts.items():
        path.write_text(text, "utf-8")


def read_coco(path: str | PathLike, masks: bool = False) -> dict[str, Detections]:
    """Read the boxes of a COCO file. Returns {file name in the COCO file: Detections}, with score 1 where it has none.

    Boxes around a whole crowd (`iscrowd`) are left out, because they are not one object.
    `masks=True` also reads the outlines (polygons or run-length data) of an image if all its objects have one.
    Every mask is as large as its image, so this can need much memory.
    """
    data = json.loads(Path(path).read_text("utf-8-sig"))
    names = {category["id"]: category["name"] for category in data["categories"]}
    found = {image["id"]: [] for image in data["images"]}
    for item in data["annotations"]:
        if not item.get("iscrowd"):
            left, top, width, height = item["bbox"]
            box = left, top, left + width, top + height
            score, label = item.get("score", 1), names[item["category_id"]]
            found[item["image_id"]].append((box, score, label, item.get("segmentation")))
    labels = {}
    for image in data["images"]:
        items = sorted(found[image["id"]], key=lambda item: -item[1])  # masks must be in the order of `_detections`
        labels[image["file_name"]] = _detections([item[:3] for item in items])
        outlines = [item[3] for item in items]
        if masks and outlines and all(isinstance(outline, (dict, list)) and outline for outline in outlines):
            labels[image["file_name"]].masks = _masks(outlines, image)
    return labels


def write_yolo(parts: dict[str, dict[str, Detections]], folder: str | PathLike, out: str | PathLike) -> None:
    """Write a dataset for training into the new folder `out`: data.yaml, and copies of the images with their labels.

    `parts` is what `split` returns. Ultralytics trains only if both "train" and "val" have images. YOLO files have no
    scores, so doubtful boxes look like all others: review first.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):  # old copies would mix training and test images
        raise FileExistsError(f"{str(out)!r} is not empty: delete it or use another folder")
    classes = _classes(parts)
    files = {}
    for part, labels in parts.items():
        for name, found in labels.items():
            if PurePosixPath(name).is_absolute() or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"{name!r} is not a path within the folder")
            copy = f"images/{part}/{name}"
            target = _label_name(copy)
            if target in files:
                raise ValueError(f"{name!r} and {files[target][0]!r} need the same label file: rename one of them")
            files[target] = name, copy, _rows(found, classes, upright_size(Path(folder, name)))
    for target, (name, copy, rows) in files.items():
        for path in (out / copy, out / target):
            path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(folder, name), out / copy)
        (out / target).write_text(rows, "utf-8")
    # Last, so that an export that stopped halfway cannot be trained on. JSON strings are valid YAML.
    lines = [f"{part}: images/{part}" for part, labels in parts.items() if labels]
    lines.append(f"names: {json.dumps(classes, ensure_ascii=False)}")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")


def read_yolo(folder: str | PathLike, classes: Sequence[str] | None = None) -> dict[str, Detections]:
    """Read a YOLO dataset. Returns {path within the folder: Detections}, such as "images/train/1.jpg", with score 1.

    `classes` are the names in the order of their numbers. By default they are read from data.yaml. Outlines
    (segmentation) become boxes. An image without a label file counts as an image without objects.
    """
    names = _yaml_names(Path(folder, "data.yaml")) if classes is None else dict(enumerate(classes))
    labels, seen = {}, False
    for name in image_names(folder):
        target = _label_name(name)
        if target is None:
            continue
        file = Path(folder, target)
        lines = file.read_text("utf-8-sig").splitlines() if file.exists() else []
        seen |= file.exists()
        size = upright_size(Path(folder, name))
        labels[name] = _detections([_parse(line, names, size, file) for line in lines if line.strip()])
    if not seen:
        raise ValueError(f"no label files in {str(folder)!r}: images/a.jpg needs labels/a.txt")
    return labels


def _classes(parts: dict[str, dict[str, Detections]]) -> list[str]:
    return sorted({label for labels in parts.values() for found in labels.values() for label in found.labels})


def _detections(items: list[tuple]) -> Detections:
    """From (box, score, label) of each object."""
    items = sorted(items, key=lambda item: -item[1])
    boxes, scores, labels = zip(*items) if items else ((), (), ())
    return Detections(np.array(boxes, float).reshape(-1, 4), np.array(scores, float), list(labels))


def _runs(mask: np.ndarray) -> dict:
    """COCO run-length data: down one column after another, how many pixels are False, then True, and so on."""
    flat = np.ravel(mask, order="F").astype(bool)
    changes = np.flatnonzero(np.diff(flat, prepend=False))
    return {"size": list(mask.shape), "counts": np.diff(changes, prepend=0, append=flat.size).tolist()}


def _masks(outlines: list, image: dict) -> np.ndarray:
    """One mask for each outline: a list of polygons, or run-length data."""
    name = image["file_name"]
    # Polygons have no size of their own. Files with only run-length data may leave out the image's.
    if all(isinstance(outline, dict) for outline in outlines):
        size = outlines[0].get("size")
    else:
        size = [image.get("height"), image.get("width")]
    # Checked before `zeros`, which would take any amount of memory. Pillow opens no image above twice its limit.
    limit = 2 * (Image.MAX_IMAGE_PIXELS or float("inf"))
    if not (
        isinstance(size, list)
        and len(size) == 2
        and all(isinstance(n, int) and n > 0 for n in size)
        and size[0] * size[1] <= limit
    ):
        raise ValueError(f"{name!r}: outlines cannot be read for an image of height and width {size}")
    height, width = size
    masks = np.zeros((len(outlines), height, width), bool)
    for mask, outline in zip(masks, outlines):
        if isinstance(outline, list):
            for points in outline:
                _fill(mask, points, name)
            continue
        counts = outline.get("counts")
        counts = _counts(counts) if isinstance(counts, str) else counts
        # Checked before `repeat`, for the same reason.
        if not (
            outline.get("size") == size
            and isinstance(counts, list)
            and all(isinstance(n, int) and n >= 0 for n in counts)
            and sum(counts) == height * width
        ):
            raise ValueError(f"{name!r}: the run-length data does not fit a {width} x {height} image")
        mask[:] = np.repeat(np.arange(len(counts)) % 2 == 1, counts).reshape(width, height).T
    return masks


def _fill(mask: np.ndarray, points: list, name: str) -> None:
    """Add the pixels whose centre is inside the polygon [x1, y1, x2, y2, ...] to the mask."""
    # The bound also refuses NaN and infinity. Corners a little outside the image are usual.
    if not (
        isinstance(points, list)
        and len(points) >= 6
        and len(points) % 2 == 0
        and all(isinstance(n, (int, float)) and abs(n) < 1e9 for n in points)
    ):
        raise ValueError(f"{name!r}: a polygon needs 3 or more points, as numbers [x1, y1, x2, y2, ...]")
    height, width = mask.shape
    corners = np.array(points, float).reshape(-1, 2)
    flips = np.zeros((height, width + 1), bool)  # where each row goes into or out of the polygon
    for (x1, y1), (x2, y2) in zip(corners, np.roll(corners, -1, axis=0)):
        first, end = np.clip(np.ceil(np.sort([y1, y2]) - 0.5), 0, height).astype(int)
        if first < end:
            rows = np.arange(first, end)
            x = x1 + (rows + 0.5 - y1) * ((x2 - x1) / (y2 - y1))
            flips[rows, np.clip(np.ceil(x - 0.5), 0, width).astype(int)] ^= True
    # OR: the polygons of one object are parts of it, not holes.
    mask |= np.logical_xor.accumulate(flips, axis=1)[:, :width]


def _counts(text: str) -> list[int]:
    """The counts in a compressed run-length string, as maskApi.c of the COCO API writes them. [] if it is damaged.

    Each character holds 5 bits of a number, lowest first, and says if more follow. The 4th and later counts are
    stored as the difference from the count two places before.
    """
    counts, value, shift = [], 0, 0
    for char in text:
        bits = ord(char) - 48
        if not 0 <= bits < 64 or shift > 60:
            return []
        value |= (bits & 31) << shift
        shift += 5
        if not bits & 32:
            if bits & 16:  # the number is negative
                value -= 1 << shift
            counts.append(value + (counts[-2] if len(counts) > 2 else 0))
            value = shift = 0
    return [] if shift else counts


def _label_name(image: str) -> str | None:
    """images/train/a.jpg has its labels in labels/train/a.txt: the last folder called "images" counts."""
    path = PurePosixPath(image)
    folders = list(path.parts[:-1])
    if "images" not in folders:
        return None
    folders[len(folders) - 1 - folders[::-1].index("images")] = "labels"
    return PurePosixPath(*folders, path.stem + ".txt").as_posix()


def _rows(found: Detections, classes: list[str], size: tuple[int, int]) -> str:
    """One line for each box: class number, centre x and y, width and height, as shares of the image."""
    boxes = (found.boxes / np.tile(size, 2)).clip(0, 1)
    rows = ""
    for (left, top, right, bottom), label in zip(boxes.tolist(), found.labels):
        if right > left and bottom > top:
            place = (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
            rows += f"{classes.index(label)} " + " ".join(f"{n:.6f}" for n in place) + "\n"
    return rows


def _parse(line: str, names: dict[int, str], size: tuple[int, int], file: Path) -> tuple:
    try:
        number, *place = map(float, line.split())
        label = names[int(number)]
    except (ValueError, KeyError):
        raise ValueError(f"{file}: no class name for this line: {line!r}") from None
    if len(place) == 4:
        x, y, width, height = place
        corners = np.array([[x - width / 2, y - height / 2], [x + width / 2, y + height / 2]])
    elif len(place) >= 6 and len(place) % 2 == 0:
        corners = np.reshape(place, (-1, 2))
    else:
        raise ValueError(f"{file}: neither a box nor an outline: {line!r}")
    return (*(corners.min(axis=0) * size), *(corners.max(axis=0) * size)), 1, label


def _yaml_names(path: Path) -> dict[int, str]:
    """The class names in data.yaml, in any of the usual forms: [a, b], or a line "0: a" or "- a" for each."""
    if not path.exists():
        raise FileNotFoundError(f"{str(path)!r} not found: give the class names as `classes`")
    section = re.search(r"^names:(.*(?:\n(?:[ \t\-\]].*)?)*)", path.read_text("utf-8-sig"), re.MULTILINE)
    body = section[1].strip() if section else ""
    if body.startswith("["):
        found = [("", value) for value in re.findall(_VALUE, body)]
    else:
        found = re.findall(rf"^\s*(?:(\d+)\s*:|-)\s+({_VALUE})", body, re.MULTILINE)
    if not found:
        raise ValueError(f"cannot read the class names in {str(path)!r}: give them as `classes`")
    return {int(number or i): _unquote(value.strip()) for i, (number, value) in enumerate(found)}


def _unquote(value: str) -> str:
    if value[0] == '"':
        return json.loads(value)
    return value[1:-1].replace("''", "'") if value[0] == "'" else value
