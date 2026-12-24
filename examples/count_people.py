"""See who crosses the middle, and where people were: python examples/count_people.py street.mp4 heat.png"""

import sys

import image_studio as ims

if len(sys.argv) != 3:
    sys.exit(__doc__)
video, target = sys.argv[1:]

times, found, first = [], [], None
for seconds, image in ims.read_video(video, fps=10):
    first = first or image
    times.append(seconds)
    found.append(ims.detect(image, "person", min_score=0.1))  # `track` needs the weak boxes too
tracks = list(ims.track(found))

middle = first.width / 2  # a line from top to bottom: move it to where people walk past in your video
for person, frame, entered in ims.crossings(tracks, (middle, 0), (middle, first.height)):
    print(f"{times[frame]:.1f} s: person {person} went {'left' if entered else 'right'}")

ims.heatmap(first, tracks).save(target)  # only useful if the camera stood still
print(f"Saved {target}")
