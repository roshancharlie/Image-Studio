"""Tell whether two pictures show the same person, by face or by the whole body. Nothing is stored between calls."""
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps

from .detect import Detections, _faces
from .image import ImageInput, flatten, load, to_rgb
from .models import IMAGENET, session

# Where the eyes, nose tip and mouth corners sit in the 112x112 faces that face models are trained on (ArcFace).
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                      [70.7299, 92.2041]])
# Measured on 2,400 hard pairs (CPLFW turned heads, CALFW age gaps): at 0.30, 0.5% of strangers pass and 89% of real
# matches do. Faces smaller or blurrier than the limits below were right far less often, so they are not named.
_MATCH = 0.30
_LEAST_EYES = 15  # pixels between the eyes
_LEAST_QUALITY = 19.0  # length of AdaFace's raw output; about the weakest 7% of faces in those sets


def match_face(image: ImageInput, gallery: Mapping[str, ImageInput | Sequence[ImageInput]],
               min_score: float = 0.6) -> Detections:
    """Find the faces in `image` and name the ones that match a person in `gallery`.

    `gallery` maps each name to one or more photos of that person, which the caller collected with their consent. Each
    face gets the best match's name, "unknown" when nobody in the gallery matches, or "unsure" when the face is too
    small or unclear to judge. `scores` are the similarities to the best match, from -1 to 1. Nothing is kept: pass
    the gallery on every call.
    """
    people = {name: _person(name, photos) for name, photos in gallery.items()}
    if not people:
        raise ValueError("the gallery is empty")
    photo = flatten(to_rgb(load(image)))
    boxes, _, points = _faces(photo, min_score)
    names, similarities = [], []
    for five in points:
        vector, quality = _face_vector(photo, five)
        name, similarity = max(((n, float(vector @ v)) for n, v in people.items()), key=lambda pair: pair[1])
        if _eye_distance(five) < _LEAST_EYES or quality < _LEAST_QUALITY:
            name = "unsure"
        elif similarity < _MATCH:
            name = "unknown"
        names.append(name)
        similarities.append(similarity)
    return Detections(boxes, np.array(similarities, np.float32), names)


def _person(name: str, photos: ImageInput | Sequence[ImageInput]) -> np.ndarray:
    """One vector per enrolled person: the average over their photos, using the largest face in each."""
    photos = photos if isinstance(photos, (list, tuple)) else [photos]
    vectors = []
    for photo in photos:
        photo = flatten(to_rgb(load(photo)))
        boxes, _, points = _faces(photo, 0.6)
        if not len(boxes):
            raise ValueError(f"no face found in a photo of {name!r}")
        five = points[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
        vector, quality = _face_vector(photo, five)
        if _eye_distance(five) < _LEAST_EYES or quality < _LEAST_QUALITY:
            raise ValueError(f"the face in a photo of {name!r} is too small or unclear to compare; use a sharper one")
        vectors.append(vector)
    return _unit(np.sum(vectors, axis=0))


def _face_vector(photo: Image.Image, points: np.ndarray) -> tuple[np.ndarray, float]:
    """AdaFace's vector for one face, from the face and its mirror image, and its quality (the raw length)."""
    face = _align(photo, points)
    pixels = np.stack([np.asarray(face), np.asarray(ImageOps.mirror(face))]).astype(np.float32)
    raw = session("adaface").run(None, {"input": (pixels / 255 - 0.5).transpose(0, 3, 1, 2) / 0.5})[0]
    return _unit(_unit(raw[0]) + _unit(raw[1])), float(np.linalg.norm(raw[0]))


def same_person(a: ImageInput, b: ImageInput) -> float:
    """How alike two pictures of whole people are, from -1 to 1, by build and clothes; no face or name is used.

    Meant for crops of one person each, such as the boxes `detect` finds, from different frames or cameras.
    On VIPeR (632 people, two cameras) 0.44 let 1% of strangers and 70% of real pairs through.
    """
    first, second = (_body_vector(flatten(to_rgb(load(crop)))) for crop in (a, b))
    return float(first @ second)


def _body_vector(crop: Image.Image) -> np.ndarray:
    mean, spread = IMAGENET
    pixels = (np.asarray(crop.resize((128, 256), Image.Resampling.BILINEAR), np.float32) / 255 - mean) / spread
    raw = session("youtu-reid").run(None, {"input": pixels.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    return _unit(raw.reshape(-1))


def _eye_distance(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[1] - points[0]))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn, uniform scale and shift that best move `source` onto `target` (Umeyama, 1991): target ~ A p + t."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    s, d = source - source_mean, target - target_mean
    u, sizes, vt = np.linalg.svd(d.T @ s / len(source))
    sign = np.diag([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])  # a turn, never a mirror image
    turn = u @ sign @ vt
    scale = (sizes * np.diag(sign)).sum() / s.var(0).sum()
    return scale * turn, target_mean - scale * turn @ source_mean


def _align(photo: Image.Image, points: np.ndarray, size: int = 112) -> Image.Image:
    """Cut out a face so that its five points land on the template, as face models expect."""
    a, t = _similarity(points, _TEMPLATE * size / 112)
    inverse = np.linalg.inv(a)
    # Pillow puts pixel centres at x + 0.5; the points and the template put them at whole numbers.
    shift = inverse @ (-t - 0.5) + 0.5
    return photo.transform((size, size), Image.Transform.AFFINE, (*inverse[0], shift[0], *inverse[1], shift[1]),
                           Image.Resampling.BILINEAR)
