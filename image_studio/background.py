"""Background removal with ISNet (light) or BiRefNet lite (heavy)."""
import numpy as np
from PIL import Image, ImageChops

from .image import ImageInput, flatten, load, to_rgb
from .models import IMAGENET, run, session, sigmoid

_MODELS = {"light": "isnet", "heavy": "birefnet-lite"}


def remove_background(image: ImageInput, background: str | tuple | None = None, quality: str = "light") -> Image.Image:
    """Cut out the subject. Returns RGBA, or RGB on top of `background` when a colour is given."""
    if quality not in _MODELS:
        raise ValueError(f"quality must be one of {list(_MODELS)}, not {quality!r}")
    original = to_rgb(load(image)).convert("RGBA")
    # A transparent input keeps its own transparency.
    mask = ImageChops.multiply(_mask(original.convert("RGB"), quality), original.getchannel("A"))

    original.putalpha(mask)
    return original if background is None else flatten(original, background)


def _mask(image: Image.Image, quality: str) -> Image.Image:
    normalize = ((0.5, 0.5, 0.5), (1, 1, 1)) if quality == "light" else IMAGENET
    output = run(session(_MODELS[quality]), image, normalize)[0].squeeze()
    # ISNet returns probabilities, BiRefNet returns logits.
    probability = output.clip(0, 1) if quality == "light" else sigmoid(output)
    return Image.fromarray((probability * 255).round().astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR)
