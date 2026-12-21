"""Background removal with ISNet (light) or BiRefNet lite (heavy)."""
import numpy as np
from PIL import Image, ImageChops

from .image import ImageInput, load
from .models import session

_MODELS = {"light": "isnet", "heavy": "birefnet-lite"}
_SIZE = (1024, 1024)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def remove_background(image: ImageInput, background: str | tuple | None = None, quality: str = "light") -> Image.Image:
    """Cut out the subject. Returns RGBA, or RGB on top of `background` when a colour is given."""
    if quality not in _MODELS:
        raise ValueError(f"quality must be one of {list(_MODELS)}, not {quality!r}")
    original = load(image).convert("RGBA")
    # A transparent input keeps its own transparency.
    mask = ImageChops.multiply(_mask(original.convert("RGB"), quality), original.getchannel("A"))

    if background is None:
        original.putalpha(mask)
        return original
    result = Image.new("RGB", original.size, background)
    result.paste(original, mask=mask)
    return result


def _mask(image: Image.Image, quality: str) -> Image.Image:
    pixels = np.asarray(image.resize(_SIZE, Image.Resampling.BILINEAR), np.float32) / 255
    pixels = pixels - 0.5 if quality == "light" else (pixels - _IMAGENET_MEAN) / _IMAGENET_STD
    net = session(_MODELS[quality])
    output = net.run(None, {net.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0].squeeze()
    # ISNet returns probabilities, BiRefNet returns logits.
    probability = output.clip(0, 1) if quality == "light" else 1 / (1 + np.exp(-output))
    return Image.fromarray((probability * 255).round().astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR)
