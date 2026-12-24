"""Measure sharpness and exposure, find duplicate images, and check a folder for both."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from os import PathLike
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from .image import ImageInput, flatten, image_names, load, to_rgb

_SAME = 6  # copies differ in at most this many of 64 fingerprint bits

# Limits of `check_folder`. On 180 real photos the first three each marked at most 2% of the good ones.
_BLURRY = 30  # sharpness
_DARK = 0.2  # average brightness
_BRIGHT = 0.3  # the darkest 1% are above it; even a small object on a white background keeps some dark parts
# These two were chosen, not measured.
_ODD_SIZE = 10  # times more or fewer pixels than the middle photo of the folder
_NARROW = 3  # times longer than wide, or wider than long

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


def find_duplicates(
    images: Sequence[ImageInput], max_distance: int = _SAME, turned: bool = False
) -> list[list[int]]:
    """Group the positions of images that look the same, even when resized or recompressed.

    `max_distance` is how many of 64 fingerprint bits may differ. `turned=True` also finds copies that are mirrored,
    upside down or on their side. Cropped copies are not matched.
    """
    return _groups(np.array([fingerprints(image)[:8 if turned else 1] for image in images]), max_distance)


def check_folder(folder: str | PathLike) -> dict[str, list[str]]:
    """List the photos in a folder and its subfolders that may need a look, each with its problems.

    The problems are "blurry", "dark", "bright", "narrow", "small" or "large" (next to the other photos), "copy of ..."
    and "unreadable: ...". Of copies, the one with the most pixels is not listed.
    """
    names = image_names(folder)
    with ThreadPoolExecutor(4) as threads:  # reading photos is the slow part; more would hold too many in memory
        problems, sizes, prints = zip(*threads.map(_look, [Path(folder, name) for name in names]))

    middle = np.median([size for size in sizes if size] or [0])
    for found, size in zip(problems, sizes):
        if size and size * _ODD_SIZE < middle:
            found.append("small")
        elif size > middle * _ODD_SIZE:
            found.append("large")
    for i, best in _copies(sizes, prints):
        problems[i].append(f"copy of {names[best]}")
    return {name: found for name, found in zip(names, problems) if found}


def _copies(sizes: Sequence[int], prints: Sequence[np.ndarray | None]) -> list[tuple[int, int]]:
    """The position of each copy, with that of the largest photo that looks the same."""
    readable = [i for i, size in enumerate(sizes) if size]
    pairs = []
    for group in _groups(np.array([prints[i][:1] for i in readable]), _SAME):
        same = [readable[i] for i in group]
        best = max(same, key=sizes.__getitem__)
        pairs += [(i, best) for i in same if i != best]
    return pairs


def _look(path: Path) -> tuple[list[str], int, np.ndarray | None]:
    """The problems one photo has by itself, its number of pixels (0 when it cannot be read) and its fingerprints."""
    try:
        gray = _gray(path)
    except Exception as error:  # a damaged photo can raise almost anything
        return [f"unreadable: {error}"], 0, None
    width, height = gray.size
    gray.thumbnail((1024, 1024))
    dark = exposure(gray).brightness < _DARK
    bright = np.percentile(gray, 1) / 255 > _BRIGHT
    faint = dark or bright or min(gray.size) < 3  # too little contrast, or too small, to tell blur from sharp
    problems = {
        "blurry": not faint and sharpness(gray) < _BLURRY,
        "dark": dark,
        "bright": bright,
        "narrow": max(width, height) > _NARROW * min(width, height),
    }
    return [problem for problem, present in problems.items() if present], width * height, fingerprints(gray)


def _groups(prints: np.ndarray, max_distance: int) -> list[list[int]]:
    """The positions of fingerprints that are nearly the same."""
    # shortcut: compares every pair, add an index above about 50,000 images
    grouped = np.zeros(len(prints), bool)
    groups = []
    for i in range(len(prints)):
        if grouped[i]:
            continue
        near = alike(prints, i, max_distance) & ~grouped
        grouped |= near
        if near.sum() > 1:
            groups.append(np.flatnonzero(near).tolist())
    return groups


def alike(prints: np.ndarray, i: int, max_distance: int = _SAME) -> np.ndarray:
    """Which images look like image `i` in any of its positions. `prints` holds the `fingerprints` of each."""
    # Each equal bit adds 1 to the product and each different one takes 1 away. Much faster than comparing them.
    return (prints[:, 0] @ prints[i].T >= 64 - 2 * max_distance).any(axis=1)


def _gray(image: ImageInput) -> Image.Image:
    return flatten(to_rgb(load(image))).convert("L")


def fingerprints(image: ImageInput) -> np.ndarray:
    """64 bits, as 1 or -1, for each way to turn and mirror the image, first as it is (a perceptual hash).

    A bit says whether a coarse frequency is above the median. Mirroring only changes the sign of every second
    frequency, and swapping the sides swaps the two directions.
    """
    pixels = np.asarray(_gray(image).resize((32, 32), Image.Resampling.LANCZOS), np.float64)
    upright = _DCT @ pixels @ _DCT.T
    mirror = (-1) ** np.arange(8)
    turned = [side * down * across for side in (upright, upright.T) for down in (1, mirror[:, None])
              for across in (1, mirror)]
    frequencies = np.reshape(turned, (8, 64))
    return np.where(frequencies > np.median(frequencies, axis=1, keepdims=True), 1, -1).astype(np.float32)
