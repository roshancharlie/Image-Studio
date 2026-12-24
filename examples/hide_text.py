"""Black out e-mail addresses and phone numbers in a screenshot: python examples/hide_text.py screen.png safe.png"""

import re
import sys

import numpy as np

import image_studio as ims

# An @, or 7 digits with at most spaces and signs between them. This also hides dates and order numbers: too much is
# better than too little.
PRIVATE = re.compile(r"@|(\d[\s().+/-]*){7}")

if len(sys.argv) != 3:
    sys.exit(__doc__)
source, target = sys.argv[1:]

found = ims.read_text(source, min_score=0)  # also the lines it is unsure about
boxes = []
for corners, text in zip(found.boxes, found.texts):
    if PRIVATE.search(text):
        boxes.append([*corners.min(axis=0), *corners.max(axis=0)])  # the whole line

ims.save(ims.blur(source, np.array(boxes), style="solid"), target)
print(f"Hid {len(boxes)} of {len(found.texts)} lines. Text it did not find is still visible: look at {target}")
