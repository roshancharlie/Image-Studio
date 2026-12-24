"""Find anything you can name, with Grounding DINO."""

import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from .detect import Detections, _corners, _drop_overlaps
from .image import ImageInput, load_rgb
from .models import IMAGENET, fetch, session, sigmoid

_SIDE = 800  # the model takes only pictures of this width and height
_START, _END, _STOP = 101, 102, 1012  # the model's numbers for the start and end of a text, and for "."


def find(image: ImageInput, names: str | Sequence[str], min_score: float = 0.5) -> Detections:
    """Find things by their English name, such as "helmet" or ["wheel", "number plate"]. Each name takes its own run.

    It goes mostly by the main word: "blue car" can find a car, or something like it, in another colour.
    """
    names = [names] if isinstance(names, str) else list(dict.fromkeys(names))
    texts = [_pieces(name) for name in names]
    photo = load_rgb(image)
    pixels, seen = _fit(photo)
    net = session("grounding-dino", "cpu")  # this 8-bit copy was not tested on a GPU

    boxes, scores, labels = [np.zeros((0, 4))], [np.zeros(0)], []
    for name, text in zip(names, texts):  # together they confuse this copy: it then found 1 object in 5
        ids = np.array([[_START, *text, _STOP, _END]])
        logits, places = net.run(
            ["logits", "pred_boxes"],
            {
                "pixel_values": pixels,
                "pixel_mask": seen,
                "input_ids": ids,
                "token_type_ids": np.zeros_like(ids),
                "attention_mask": np.ones_like(ids),
            },
        )
        sure = sigmoid(logits[0, :, 1 : 1 + len(text)]).max(axis=1)
        some = sure >= min_score
        found, sure = _corners(places[0][some], photo), sure[some]
        keep = _drop_overlaps(found, sure, limit=0.7)
        boxes.append(found[keep])
        scores.append(sure[keep])
        labels += [name] * len(keep)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    order = np.argsort(-scores)
    return Detections(boxes[order], scores[order], [labels[i] for i in order])


def _fit(photo: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """The photo in the top left of the model's square, and a mask that says where it is."""
    scale = _SIDE / max(photo.size)
    width, height = (max(1, round(side * scale)) for side in photo.size)
    mean, spread = np.array(IMAGENET, np.float32)
    pixels, seen = np.zeros((1, 3, _SIDE, _SIDE), np.float32), np.zeros((1, _SIDE, _SIDE), np.int64)
    small = np.asarray(photo.resize((width, height), Image.Resampling.BILINEAR), np.float32) / 255
    pixels[0, :, :height, :width] = ((small - mean) / spread).transpose(2, 0, 1)
    seen[0, :height, :width] = 1
    return pixels, seen


@lru_cache(maxsize=None)
def _vocabulary() -> dict[str, int]:
    return {piece: i for i, piece in enumerate(fetch("grounding-dino-words").read_text("utf-8").split("\n"))}


def _pieces(name: str) -> list[int]:
    """The numbers of the longest known pieces of each word, as BERT splits them: "forklift" is fork + ##lift."""
    known, ids = _vocabulary(), []
    plain = "".join(c for c in unicodedata.normalize("NFD", name.lower()) if unicodedata.category(c) != "Mn")
    for word in re.findall(r"[^\W_]+|[^\w\s.?]", plain):  # "." and "?" would end the name
        start = 0
        while start < len(word):
            prefix = "##" if start else ""
            end = next((end for end in range(len(word), start, -1) if prefix + word[start:end] in known), None)
            if end is None:
                raise ValueError(f"cannot read {word!r} in {name!r}: use English words")
            ids.append(known[prefix + word[start:end]])
            start = end
    if not ids:
        raise ValueError(f"{name!r} is not a name")
    return ids
