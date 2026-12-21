"""Measure sharpness and exposure, and find duplicate images."""
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from PIL import Image

from .image import ImageInput, flatten, load, to_rgb

# The 8 lowest frequencies of a 32-point DCT: the coarse structure that survives resizing and compression.
_DCT = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + 0.5))


class Exposure(NamedTuple):
    """All from 0 to 1."""
    brightness: float  # average
    dark: float  # share of pixels that are nearly black
    bright: float  # share of pixels that are nearly white


def sharpness(image: ImageInput) -> float:
    """Higher is sharper. Compare photos of the same kind: a plain wall scores low even in perfect focus.

    Measured with the longest side at 1024 pixels at most, so blur that disappears at that size is not seen.
    """
    gray = _gray(image)
    gray.thumbnail((1024, 1024))
    if min(gray.size) < 3:
        raise ValueError("the image is too small to measure sharpness")
    p = np.asarray(gray, np.float32)
    edges = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1]
    return float(edges.var())


def exposure(image: ImageInput) -> Exposure:
    """Numbers, not a verdict: a night scene is dark on purpose."""
    pixels = np.asarray(_gray(image))
    return Exposure(float(pixels.mean() / 255), float((pixels <= 5).mean()), float((pixels >= 250).mean()))


def find_duplicates(images: Sequence[ImageInput], max_distance: int = 6) -> list[list[int]]:
    """Group the positions of images that look the same, even when resized or recompressed.

    `max_distance` is how many of 64 fingerprint bits may differ. Mirrored, rotated and cropped copies are
    not matched.
    """
    # shortcut: compares every pair, add an index above about 50,000 images
    prints = np.array([_fingerprint(image) for image in images])
    grouped = np.zeros(len(prints), bool)
    groups = []
    for i in range(len(prints)):
        if grouped[i]:
            continue
        near = ((prints != prints[i]).sum(axis=1) <= max_distance) & ~grouped
        grouped |= near
        if near.sum() > 1:
            groups.append(np.flatnonzero(near).tolist())
    return groups


def _gray(image: ImageInput) -> Image.Image:
    return flatten(to_rgb(load(image))).convert("L")


def _fingerprint(image: ImageInput) -> np.ndarray:
    """64 bits: which coarse frequencies are above the median (a perceptual hash)."""
    pixels = np.asarray(_gray(image).resize((32, 32), Image.Resampling.LANCZOS), np.float64)
    frequencies = (_DCT @ pixels @ _DCT.T).ravel()
    return frequencies > np.median(frequencies)
