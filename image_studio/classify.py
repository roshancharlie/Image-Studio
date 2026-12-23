"""Score labels the caller writes against an image: CLIP ViT-B/32 (light) or SigLIP 2 base (heavy)."""
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from .image import ImageInput, flatten, load, to_rgb
from .models import CLIP, fetch, run, session, softmax
from .video import shots

# How strongly each model separates its similarity scores, as trained (SigLIP 2: exp(4.7245) from Google's weights).
_SCALE = {"light": 100.0, "heavy": 112.67}


def classify(image: ImageInput, labels: Sequence[str], quality: str = "light") -> dict[str, float]:
    """How well each label fits the image, best first. Scores add up to 1: the labels compete with each other."""
    texts = _label_features(labels, quality)
    scores = softmax(_SCALE[quality] * texts @ _image_features(flatten(to_rgb(load(image))), quality))
    return dict(sorted(zip(labels, scores.tolist()), key=lambda pair: -pair[1]))


@dataclass
class Scene:
    start: float  # seconds of its first frame
    end: float  # seconds of its last frame
    scores: dict[str, float]  # as `classify` gives them, best first


def scenes(
    frames: Iterable[tuple[float, ImageInput]], labels: Sequence[str], quality: str = "light", every: float = 1.0
) -> list[Scene]:
    """Split a video into scenes at hard cuts and classify each scene with `labels`.

    Give it every frame, as `read_video(path)` yields them without `fps`: cuts are found between neighbouring frames.
    One frame per `every` seconds of each scene is classified and the results are averaged.
    """
    texts = _label_features(labels, quality)
    found = []
    start = due = features = last = None

    def close():
        scores = softmax(_SCALE[quality] * texts @ (features / np.linalg.norm(features)))
        found.append(Scene(start, last, dict(sorted(zip(labels, scores.tolist()), key=lambda pair: -pair[1]))))

    # Frames from `read_video` are already upright RGB: converting each one again would double the time.
    ready = (
        (seconds, image if isinstance(image, Image.Image) and image.mode == "RGB" else flatten(to_rgb(load(image))))
        for seconds, image in frames
    )
    for seconds, frame, first in shots(ready):
        if first:
            if last is not None:
                close()
            start = due = seconds
            features = 0
        if seconds >= due:
            features = features + _image_features(frame, quality)
            due = seconds + every
        last = seconds
    if last is not None:
        close()
    return found


def _label_features(labels: Sequence[str], quality: str) -> np.ndarray:
    if quality not in _SCALE:
        raise ValueError(f"quality must be one of {list(_SCALE)}, not {quality!r}")
    if isinstance(labels, str) or not labels:
        raise ValueError("labels must be a list of at least one label")
    return _text_features(tuple(_prompt(label) for label in labels), quality)


def _prompt(label: str) -> str:
    # "a photo of the beach." scored best of six forms on 397 scenes with both models; a label's own article is kept.
    return f"a photo of {label}." if re.match(r"(a|an|the)\s", label, re.IGNORECASE) else f"a photo of the {label}."


def _image_features(photo: Image.Image, quality: str) -> np.ndarray:
    if quality == "light":  # CLIP: shortest side to 224, middle square
        square = ImageOps.fit(photo, (224, 224), Image.Resampling.BICUBIC)
        features = run(session("clip-image"), square, CLIP, (224, 224))[0][0]
    else:  # SigLIP: the whole image squashed to 224 x 224
        features = run(session("siglip-image"), photo, ((0.5,) * 3, (0.5,) * 3), (224, 224))[1][0]
    return features / np.linalg.norm(features)


@lru_cache(maxsize=64)
def _text_features(texts: tuple[str, ...], quality: str) -> np.ndarray:
    if quality == "light":
        ids = [_clip_ids(text) for text in texts]
        longest = max(map(len, ids))
        ids = np.array([row + [_CLIP_END] * (longest - len(row)) for row in ids])  # the model stops at the first end
        features = session("clip-text").run(None, {"input_ids": ids})[0]
    else:
        ids = np.array([(_gemma_ids(text) + [0] * 64)[:64] for text in texts])  # trained with 64 tokens, padded with 0
        features = session("siglip-text").run(None, {"input_ids": ids})[1]
    return features / np.linalg.norm(features, axis=1, keepdims=True)


# CLIP's byte-level BPE, written from OpenAI's description: lowercase, split into words, encode each word's bytes.
_CLIP_START, _CLIP_END = 49406, 49407
_CLIP_WORDS = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+", re.IGNORECASE)


@lru_cache(maxsize=1)
def _clip_vocabulary() -> tuple[dict[str, int], dict[tuple[str, str], int], list[str]]:
    # Printable bytes stand for themselves; the others are moved past 255 so that every byte is a visible character.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    byte_chars = [chr(b) for b in printable] + [chr(256 + i) for i in range(len(others))]
    byte_order = printable + others
    to_char = [""] * 256
    for byte, char in zip(byte_order, byte_chars):
        to_char[byte] = char
    lines = fetch("clip-merges").read_text("utf-8").split("\n")[1:49152 - 256 - 2 + 1]
    merges = [tuple(line.split()) for line in lines]
    words = byte_chars + [c + "</w>" for c in byte_chars] + ["".join(pair) for pair in merges]
    return {word: i for i, word in enumerate(words)}, {pair: i for i, pair in enumerate(merges)}, to_char


def _clip_ids(text: str) -> list[int]:
    vocabulary, ranks, to_char = _clip_vocabulary()
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).lower()
    ids = []
    for word in _CLIP_WORDS.findall(text):
        chars = [to_char[b] for b in word.encode("utf-8")]
        ids += [vocabulary[part] for part in _merge(chars[:-1] + [chars[-1] + "</w>"], ranks)]
    return [_CLIP_START, *ids[:75], _CLIP_END]  # 77 tokens at most


@lru_cache(maxsize=1)
def _gemma_vocabulary() -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    model = json.loads(fetch("siglip-tokenizer").read_text("utf-8"))["model"]
    return model["vocab"], {tuple(pair): i for i, pair in enumerate(model["merges"])}


def _gemma_ids(text: str) -> list[int]:
    """SigLIP 2's Gemma BPE: spaces become "▁", unknown letters become their bytes, and it ends with <eos>.

    SigLIP 2 was trained on lowercase text; capitals cost 9 points on ImageNet (transformers issue 49139)."""
    vocabulary, ranks = _gemma_vocabulary()
    ids = []
    for part in _merge(list(text.lower().replace(" ", "▁")), ranks):
        known = part in vocabulary
        ids += [vocabulary[part]] if known else [vocabulary[f"<0x{b:02X}>"] for b in part.encode("utf-8")]
    return ids + [1]


def _merge(parts: list[str], ranks: dict[tuple[str, str], int]) -> list[str]:
    """Join the neighbours whose pair was learned first, until no learned pair is left."""
    while len(parts) > 1:
        rank, i = min((ranks.get(pair, len(ranks)), i) for i, pair in enumerate(zip(parts, parts[1:])))
        if rank == len(ranks):
            break
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return parts
