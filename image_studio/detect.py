"""Find objects and their outlines with RF-DETR, faces with YuNet and number plates with D-FINE."""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from .enhance import _starts
from .image import ImageInput, flatten, load, to_rgb
from .models import run, session, sigmoid

_MODELS = {"light": "rf-detr-nano", "heavy": "rf-detr-large"}
_SLICE = 640  # side of the pieces; 320 found more small objects, but was four times slower and wrong more often

# The position in this list is the class number the model returns. Empty numbers were never used by COCO.
_CLASSES = """
,person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,,stop sign,parking meter,bench,
bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,,backpack,umbrella,,,handbag,tie,suitcase,frisbee,skis,
snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,,wine glass,cup,fork,
knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,,
dining table,,,toilet,,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,,book,clock,
vase,scissors,teddy bear,hair drier,toothbrush
""".replace("\n", "").split(",")


@dataclass
class Detections:
    """Item i of each field describes object i, best score first."""
    boxes: np.ndarray  # (n, 4): left, top, right, bottom in pixels of the upright image, as `load` returns it
    scores: np.ndarray  # (n,): 0 to 1
    labels: list[str]
    ids: np.ndarray | None = None  # (n,): the same number for the same object in every frame, set by `track`
    masks: np.ndarray | None = None  # (n, height, width): True where the object is, set by `segment`


def detect(
    image: ImageInput, classes: str | Sequence[str] | None = None, quality: str = "light", min_score: float = 0.5,
    sliced: bool = False,
) -> Detections:
    """Find everyday objects: the 80 COCO classes, such as person, car, dog or laptop. `classes` keeps only those.

    `sliced=True` also searches overlapping pieces, for small objects in photos well over 640 pixels. Much slower.
    """
    if quality not in _MODELS:
        raise ValueError(f"quality must be one of {list(_MODELS)}, not {quality!r}")
    if sliced:
        return _in_slices(flatten(to_rgb(load(image))), _MODELS[quality], classes, min_score)
    return _objects(image, _MODELS[quality], classes, min_score)


def _in_slices(photo: Image.Image, model: str, classes: str | Sequence[str] | None, min_score: float) -> Detections:
    """Search the whole photo and overlapping pieces of it. Objects cut off by a piece are left to the others."""
    found = _objects(photo, model, classes, min_score)
    if max(photo.size) <= _SLICE:
        return found
    boxes, scores, labels = [found.boxes], [found.scores], list(found.labels)
    for top in _starts(photo.height, _SLICE, _SLICE // 5):
        for left in _starts(photo.width, _SLICE, _SLICE // 5):
            area = (left, top, min(left + _SLICE, photo.width), min(top + _SLICE, photo.height))
            piece = _objects(photo.crop(area), model, classes, min_score)
            corners = piece.boxes + (left, top, left, top)
            whole = np.flatnonzero(~_cut_off(corners, area, photo.size))
            boxes.append(corners[whole])
            scores.append(piece.scores[whole])
            labels += [piece.labels[i] for i in whole]
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    # Moving each class to its own place keeps, for example, a person and the bicycle under them apart.
    apart = np.array([_CLASSES.index(label) for label in labels], float)[:, None] * 2 * max(photo.size)
    keep = _drop_overlaps(boxes + apart, scores, limit=0.5)
    return Detections(boxes[keep], scores[keep], [labels[i] for i in keep])


def _cut_off(boxes: np.ndarray, area: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    """Which boxes touch (within 2 pixels) a side of `area` that is not also a side of the whole photo."""
    inside = np.array(area) != (0, 0, *size)
    return ((abs(boxes - area) < 2) & inside).any(axis=1)


def segment(image: ImageInput, classes: str | Sequence[str] | None = None, min_score: float = 0.5) -> Detections:
    """Find the same objects as `detect`, with the outline of each in `masks`.

    The outlines are rough: the model draws them on 78 x 78 cells, whatever the size of the photo.
    """
    return _objects(image, "rf-detr-seg-nano", classes, min_score)


def _objects(image: ImageInput, model: str, classes: str | Sequence[str] | None, min_score: float) -> Detections:
    known = set(filter(None, _CLASSES))
    wanted = {classes} if isinstance(classes, str) else known if classes is None else set(classes)
    if unknown := wanted - known:
        raise ValueError(f"unknown classes {sorted(unknown)}. Known: {', '.join(sorted(known))}")

    photo = flatten(to_rgb(load(image)))
    boxes, logits, *outlines = (output[0] for output in run(session(model), photo))
    scores = sigmoid(logits.max(axis=1))
    labels = [_CLASSES[number] if number < len(_CLASSES) else "" for number in logits.argmax(axis=1)]
    keep = [i for i in np.argsort(-scores) if scores[i] >= min_score and labels[i] in wanted]
    found = Detections(_corners(boxes[keep], photo), scores[keep], [labels[i] for i in keep])
    if outlines:
        found.masks = np.zeros((len(keep), photo.height, photo.width), bool)
        for mask, i in zip(found.masks, keep):  # one at a time: enlarged decimals need far more memory than a mask
            mask[:] = np.asarray(Image.fromarray(outlines[0][i]).resize(photo.size, Image.Resampling.BILINEAR)) > 0
    return found


def detect_faces(image: ImageInput, min_score: float = 0.6) -> Detections:
    """Find faces from about 10 pixels wide. It says where a face is, never whose it is."""
    boxes, scores, _ = _faces(flatten(to_rgb(load(image))), min_score)
    return Detections(boxes, scores, ["face"] * len(scores))


def detect_plates(image: ImageInput, min_score: float = 0.3) -> Detections:
    """Find the number plates of vehicles. It says where a plate is, not what it says, and it does miss plates."""
    photo = flatten(to_rgb(load(image)))
    scores, boxes = (output[0] for output in run(session("plates"), photo, normalize=((0, 0, 0), (1, 1, 1))))
    sure = scores[:, 0] >= min_score
    boxes, scores = _corners(boxes[sure], photo), scores[sure, 0]
    keep = _drop_overlaps(boxes, scores)
    return Detections(boxes[keep], scores[keep], ["number plate"] * len(keep))


def _corners(boxes: np.ndarray, photo: Image.Image) -> np.ndarray:
    """Turn boxes given as centre and size, 0 to 1, into left, top, right, bottom in pixels."""
    center, size = boxes[:, :2], boxes[:, 2:]
    return np.hstack([center - size / 2, center + size / 2]).clip(0, 1) * np.tile(photo.size, 2)


def _faces(photo: Image.Image, min_score: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes, scores and five points per face: the eyes, the nose tip and the mouth corners, left to right."""
    # The model knows faces of 10 to 300 pixels: the small copy finds close-ups, the large one finds a crowd.
    found = [_faces_at(photo, side, min_score) for side in (640, min(1920, 2 * max(photo.size)))]
    boxes, scores, points = (np.concatenate(parts) for parts in zip(*found))
    keep = _drop_overlaps(boxes, scores)
    return boxes[keep], scores[keep], points[keep]


def _faces_at(photo: Image.Image, longest_side: int, min_score: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    resized = ImageOps.contain(photo, (longest_side, longest_side), Image.Resampling.BILINEAR)
    width, height = resized.size
    # The model halves the image five times, so both sides must be multiples of 32. It expects BGR, 0 to 255.
    padded = np.zeros((-(-height // 32) * 32, -(-width // 32) * 32, 3), np.float32)
    padded[:height, :width] = np.asarray(resized)[..., ::-1]
    net = session("yunet")
    names = [output.name for output in net.get_outputs()]
    out = dict(zip(names, net.run(None, {net.get_inputs()[0].name: padded.transpose(2, 0, 1)[None]})))

    boxes, scores, points = [], [], []
    for stride in (8, 16, 32):
        score = np.sqrt(out[f"cls_{stride}"].clip(0, 1) * out[f"obj_{stride}"].clip(0, 1))[0, :, 0]
        keep = np.flatnonzero(score >= min_score)
        row, column = np.divmod(keep, padded.shape[1] // stride)
        offset = out[f"bbox_{stride}"][0, keep]
        center = (np.stack([column, row], axis=1) + offset[:, :2]) * stride
        half = np.exp(offset[:, 2:]) * stride / 2
        boxes.append(np.hstack([center - half, center + half]))
        scores.append(score[keep])
        cell = np.stack([column, row], axis=1)[:, None]
        points.append((cell + out[f"kps_{stride}"][0, keep].reshape(-1, 5, 2)) * stride)
    scale = np.divide(photo.size, resized.size)
    corners = np.concatenate(boxes) * np.tile(scale, 2)
    return corners.clip(0, np.tile(photo.size, 2)), np.concatenate(scores), np.concatenate(points) * scale


def _drop_overlaps(boxes: np.ndarray, scores: np.ndarray, limit: float = 0.3) -> list[int]:
    """Keep the best box of every group that overlaps by more than `limit` (non-maximum suppression)."""
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best, order = order[0], order[1:]
        keep.append(int(best))
        shared = shared_area(boxes[best], boxes[order])
        order = order[shared <= limit * (areas[best] + areas[order] - shared)]
    return keep


def shared_area(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """The area `box` has in common with each of `others`."""
    sides = np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    return sides.clip(0).prod(axis=1)
