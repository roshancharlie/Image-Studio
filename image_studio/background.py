"""Background removal with ISNet (light) or BiRefNet lite (heavy)."""

import numpy as np
from PIL import Image, ImageChops

from .image import ImageInput, flatten, load, to_rgb
from .models import IMAGENET, run, session, sigmoid

_MODELS = {"light": "isnet", "heavy": "birefnet-lite"}
_DEVICES = ("auto", "cpu")


def remove_background(
    image: ImageInput,
    background: str | tuple | None = None,
    quality: str = "light",
    device: str = "auto",
    half: bool = False,
) -> Image.Image:
    """Cut out the subject. Returns RGBA, or RGB on top of `background` when a colour is given.

    `device`: "auto" uses the GPU when it can, "cpu" never does. `half=True` runs the heavy model in 16-bit, which
    needs about half the GPU memory.
    """
    if quality not in _MODELS:
        raise ValueError(f"quality must be one of {list(_MODELS)}, not {quality!r}")
    if device not in _DEVICES:
        raise ValueError(f"device must be one of {list(_DEVICES)}, not {device!r}")
    if half and quality != "heavy":
        raise ValueError('half=True needs quality="heavy"')
    original = to_rgb(load(image)).convert("RGBA")
    net = session(_MODELS[quality] + ("-fp16" if half else ""), device)
    # A transparent input keeps its own transparency.
    mask = ImageChops.multiply(_mask(original.convert("RGB"), quality, net), original.getchannel("A"))

    original.putalpha(mask)
    if background is not None:
        return flatten(original, background)
    # Multiplied by the transparency and back: a saved cutout would still hold the whole background otherwise.
    return original.convert("RGBa").convert("RGBA")


def _mask(image: Image.Image, quality: str, net) -> Image.Image:
    normalize = ((0.5, 0.5, 0.5), (1, 1, 1)) if quality == "light" else IMAGENET
    output = run(net, image, normalize)[0].squeeze()
    # ISNet returns probabilities, BiRefNet returns logits.
    probability = output.clip(0, 1) if quality == "light" else sigmoid(output)
    return Image.fromarray((probability * 255).round().astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR)
