"""Find the best min_score for your photos: python examples/choose_min_score.py photos corrected.json"""

import sys

import image_studio as ims

if len(sys.argv) != 3:
    sys.exit(__doc__)
folder, corrected = sys.argv[1:]

truth = ims.read_coco(corrected)  # your own corrected labels: docs/text-and-labels.md shows how to make them
labels = ims.annotate(folder, min_score=0.1)
print("min_score  boxes right  objects found")
for limit in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    kept = {}
    for name, found in labels.items():
        count = (found.scores >= limit).sum()  # the best come first
        kept[name] = ims.Detections(found.boxes[:count], found.scores[:count], found.labels[:count])
    right, wrong, missed = map(sum, zip(*ims.compare(kept, truth).values()))
    print(f"{limit:9}  {right / max(1, right + wrong):11.0%}  {right / max(1, right + missed):13.0%}")
