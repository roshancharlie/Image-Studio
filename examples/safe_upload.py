"""Make an uploaded photo safe to publish: python examples/safe_upload.py upload.jpg safe.jpg"""

import sys

from PIL import Image

import image_studio as ims

if len(sys.argv) != 3:
    sys.exit(__doc__)
source, target = sys.argv[1:]

with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as upload:  # refuses every other kind of file
    if upload.width * upload.height > 50_000_000:  # known before the pixels are read, which could fill the memory
        sys.exit(f"Refused: {upload.width} x {upload.height} pixels is too large")
    photo = ims.load(upload)  # turned upright
photo.thumbnail((2000, 2000))

level = ims.moderate(photo).level  # sexual content only, and it makes mistakes: let a person check refused photos
if level in ("medium", "high"):
    sys.exit(f"Refused: rated {level} for sexual content")

ims.save(photo, target, max_bytes=1_000_000)  # without GPS position and camera details
print(f"Saved {target}, {photo.width} x {photo.height}, rated {level}")
