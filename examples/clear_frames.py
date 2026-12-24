"""Save the sharpest frame of every second of a video: python examples/clear_frames.py clip.mp4 frames"""

import sys
from itertools import groupby
from pathlib import Path

import image_studio as ims

if len(sys.argv) != 3:
    sys.exit(__doc__)
video, folder = sys.argv[1], Path(sys.argv[2])

last = None
for second, frames in groupby(ims.read_video(video, fps=10), key=lambda frame: int(frame[0])):
    best = max((image for _, image in frames), key=ims.sharpness)
    if last is not None and ims.find_duplicates([last, best]):
        continue  # nothing has changed since the last one saved
    folder.mkdir(exist_ok=True)
    ims.save(best, folder / f"{second:05}.jpg")
    print(f"{second} s, sharpness {ims.sharpness(best):.0f}")  # under about 30 is blurry
    last = best
