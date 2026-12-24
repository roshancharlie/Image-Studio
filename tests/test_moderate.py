import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims

moderation = importlib.import_module("image_studio.moderate")  # the package exports a function of the same name


@pytest.mark.parametrize(
    "chances, level",
    [
        ([0.97, 0.01, 0.01, 0.01], "neutral"),
        ([0.40, 0.30, 0.20, 0.10], "low"),  # unsure which level, but probably not neutral
        ([0.10, 0.30, 0.35, 0.25], "medium"),
        ([0.02, 0.03, 0.05, 0.90], "high"),
    ],
)
def test_level_is_the_highest_that_is_likely(monkeypatch, chances, level):
    shapes = []

    def run(names, inputs):
        shapes.append(inputs["input"].shape)
        return [np.log([chances])]

    fake = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input", shape=["batch", 3, "height", "width"])], run=run
    )
    monkeypatch.setattr(moderation, "session", lambda name: fake)

    result = ims.moderate(Image.new("RGB", (60, 40)))

    assert result.level == level
    assert result[1:] == pytest.approx([sum(chances[1:]), sum(chances[2:]), chances[3]])
    assert shapes == [(1, 3, 448, 448)]
