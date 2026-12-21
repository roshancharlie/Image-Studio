"""Rate how sexual an image is, with Freepik's four-level model."""
from typing import NamedTuple

from .image import ImageInput, flatten, load, to_rgb
from .models import CLIP, run, session, softmax

_LEVELS = ("neutral", "low", "medium", "high")


class Moderation(NamedTuple):
    """`low`, `medium` and `high` are the chance, 0 to 1, that the image is at that level or above it."""
    level: str  # the highest level with a chance of at least 0.5, else "neutral"
    low: float
    medium: float
    high: float


def moderate(image: ImageInput) -> Moderation:
    """Rate sexual content only. Violence, gore and hate symbols are not covered."""
    logits = run(session("nsfw"), flatten(to_rgb(load(image))), CLIP, (448, 448))[0][0]
    at_least = softmax(logits)[::-1].cumsum()[::-1]  # neutral, low, medium, high
    level = _LEVELS[int((at_least >= 0.5).sum()) - 1]
    return Moderation(level, *at_least[1:].clip(0, 1).tolist())
