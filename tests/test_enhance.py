import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import enhance


@pytest.fixture
def nearest_models(monkeypatch):
    """Models that repeat each pixel: tiling is right only if the result equals repeating the whole image."""
    tiles = []

    def model(scale, side):
        def run(_, feed):
            tile = feed["input"]
            assert tile.shape == (1, 3, side, side) and tile.dtype == np.float32
            tiles.append(tile)
            return [tile.repeat(scale, axis=2).repeat(scale, axis=3)]

        return SimpleNamespace(run=run)

    models = {"plksr-x2": model(2, 512), "plksr-x4": model(4, 256)}
    monkeypatch.setattr(enhance, "session", models.get)
    return tiles


@pytest.mark.parametrize("scale, size, count", [(2, (1200, 700), 6), (4, (300, 260), 4), (2, (10, 7), 1)])
def test_tiles_blend_back_into_the_whole_image(nearest_models, scale, size, count):
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), np.uint8)
    out = ims.upscale(Image.fromarray(pixels), scale)
    assert out.size == (size[0] * scale, size[1] * scale)
    assert np.array_equal(np.asarray(out), pixels.repeat(scale, 0).repeat(scale, 1))
    assert len(nearest_models) == count


def test_tiles_overlap_enough_and_end_at_the_edge():
    assert enhance._starts(512, 512) == [0]
    assert enhance._starts(1200, 512) == [0, 480, 688]
    starts = enhance._starts(5000, 256)
    assert starts[-1] == 5000 - 256 and all(b - a <= 256 - enhance._OVERLAP for a, b in itertools.pairwise(starts))


def test_fade_drops_shared_edges_only():
    weight = enhance._fade(64, True, False, 1)
    assert (weight[:8] == 0).all() and (weight[24:] == 1).all() and np.all(np.diff(weight[8:24]) > 0)
    assert (enhance._fade(64, False, False, 2) == 1).all()


def test_the_colours_of_the_photo_are_kept(monkeypatch):
    """A model that adds a tint and detail: the tint goes, the detail stays."""
    detail = np.tile([[0.1, -0.1], [-0.1, 0.1]], (512, 512)).astype(np.float32)

    def run(_, feed):
        return [feed["input"].repeat(4, axis=2).repeat(4, axis=3) + detail + np.float32(0.08)]

    monkeypatch.setattr(enhance, "session", lambda name: SimpleNamespace(run=run))
    out = np.asarray(ims.upscale(Image.new("RGB", (20, 10), (100, 120, 140)), 4), int)
    assert np.abs(out[0, :2] - [[126, 146, 166], [75, 95, 115]]).max() <= 1
    assert np.abs(out.mean((0, 1)) - [100, 120, 140]).max() < 1


def test_scale_must_be_2_or_4():
    with pytest.raises(ValueError, match="scale"):
        ims.upscale(Image.new("RGB", (8, 8)), 3)
