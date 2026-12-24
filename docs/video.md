# Video, tracking and measurement

All examples use `import image_studio as ims`.
See [what a function accepts](install.md#models-and-inputs). Back to the [README](../README.md).

## Read video, track, count

To split a video into scenes and name them, see [`scenes`](detection.md#classify-images).

`ims.read_video(path, fps=None)`
Yields `(seconds, image)` one frame at a time, so a long video needs no more memory than a short one. Seconds start at 0
for the first frame. `fps` keeps at most that many frames per second. Needs `pip install ".[video]"`. Sideways phone
videos come out upright, damaged parts are skipped with a warning, and only local files are opened.

```python
for seconds, image in ims.read_video("street.mp4", fps=10):
    print(seconds, image.size)
```

`ims.write_video(path, frames, sound=None, quality=20)`
Saves `(seconds, image)` pairs, as `read_video` yields them, as an H.264 video ending in .mp4, .mov or .mkv. Each frame
keeps its own time. `sound` is a video or sound file whose sound is added, saved as stereo; that of a video stays in
time with its picture, and it ends with the last frame. A lower `quality` number looks better and makes a larger file:
18 is hard to tell from the original, 28 is small. An existing file is replaced only once the new one is complete.

```python
frames = ((seconds, ims.adjust(image, brightness=1.2)) for seconds, image in ims.read_video("in.mp4"))
ims.write_video("bright.mp4", frames, sound="in.mp4")
```

`ims.track(frames, min_score=0.5, max_gap=30)`
Takes one `Detections` per frame, in order, and yields the same detections with `ids` set: the same object keeps the
same id. An object needs `min_score` once to get an id. Weaker boxes only continue an object that is already followed,
so detect with a low `min_score` such as 0.1. An object hidden for more than `max_gap` frames gets a new id. Matching
uses position only, not looks.

```python
times, found = [], []
for seconds, image in ims.read_video("street.mp4", fps=10):
    times.append(seconds)
    found.append(ims.detect(image, "person", min_score=0.1))
tracks = list(ims.track(found))
print(tracks[0].ids)
```

The next functions use `tracks` and `times` from this example. The number of ids is not the number of people: someone
hidden for long comes back with a new id, and in a crowd an id can jump to the person in front. Use every frame if you
can.

`ims.paths(tracks) -> {id: (frames, points)}`
Where each object was: frame numbers from 0, and its (x, y) in each. An object is where it touches the ground, the
bottom centre of its box.

```python
frames, points = ims.paths(tracks)[1]
```

`ims.draw(image, tracks[i], trails=...)` draws them. Give it the paths of the frames up to this one, here the last 30:
`ims.paths(tracks)` would also show where each object goes next. Read the video with the same `fps` as above.

```python
video = enumerate(ims.read_video("street.mp4", fps=10))
frames = ((seconds, ims.draw(image, tracks[i], ims.paths(tracks[max(0, i - 29):i + 1])))
          for i, (seconds, image) in video)
ims.write_video("trails.mp4", frames)
```

A trail is broken where the object was missed, and shown only while the object is. It follows the bottom of the box, so
it jumps when something hides the legs. It is drawn on the picture, so it is also off when the camera moves. Objects of
one label share a colour.

`ims.count_crossings(tracks, start, end, by_class=False) -> Crossings(entered, exited)`
Counts crossings of the line from `start` to `end`, both (x, y) in pixels. Looking from `start` to `end`, going from
left to right is entering. For a line drawn from left to right that means downwards. Swap the points to swap the
directions. An object counts once it was clearly on both sides, by a tenth of its height, so one that stands on the line
is not counted again and again. Walking around the end of the line does not count.

```python
entered, exited = ims.count_crossings(tracks, (0, 400), (1280, 400))
```

`by_class=True` returns `{label: Crossings}` instead, without the classes that never crossed. Detect the classes you
want to count, such as `["car", "bus"]`.

```python
ims.count_crossings(tracks, (0, 400), (1280, 400), by_class=True)    # {"car": Crossings(7, 5), "bus": Crossings(2, 1)}
```

An id counts under the label it had in most frames, the first seen in a tie. `track` never changes the label of an id:
a car that is then seen as a truck gets a new id. Its crossing can then be missed, or counted once under each label.

`ims.crossings(tracks, start, end) -> [Crossing(id, frame, entered)]`
The same crossings one by one, in order of time. `frame` is the first frame, from 0, where the object was clearly past
the line, so it comes late for one that stops on the line or is hidden there. `entered` is `False` for the other
direction.

```python
for id, frame, entered in ims.crossings(tracks, (0, 400), (1280, 400)):
    print(id, "in" if entered else "out", f"at {times[frame]:.1f} s")
```

Place the line where people are not hidden. On crowded videos, counts from `track` came out lower than counts from
hand-made labels.

`ims.in_zone(tracks, zone, wait=1) -> list[ndarray]`
For each frame, the ids inside the polygon `zone`, a list of (x, y) corners.

Boxes shake, so an object at the edge seems to go in and out. With `wait`, going in or out counts only if it lasts that
many sightings in a row, and then from the first of them. On made-up paths with the shake of real boxes, at 30 frames a
second, `wait=10` removed 9 of 10 false visits and lost 10 of 1,747 real ones. Shorter visits are lost.

```python
zone = [(100, 200), (500, 200), (500, 600), (100, 600)]
ims.in_zone(tracks, zone, wait=10)
```

`ims.time_in_zone(tracks, zone, times, wait=1) -> {id: seconds}`
Seconds each object spent in the zone, all visits added up. The time between two sightings counts when the object was
inside at both. `wait` works as in `in_zone`.

```python
ims.time_in_zone(tracks, zone, times)      # {1: 4.2, 3: 0.8}
```

`ims.heatmap(image, tracks)`
Returns the image tinted where objects were, from blue over green and yellow to red for the busiest place.
`image` is a frame of the video, the same size as the ones you searched.

```python
seconds, image = next(ims.read_video("street.mp4"))
ims.heatmap(image, tracks).save("heat.png")
```

It shows time, not visitors: every frame an object is seen in counts the same, so one person who stands still can
outshine many who walk past. The colours are relative to the busiest place, so do not compare them between two videos.
It is only useful if the camera stands still.
Every object in `tracks` counts, so detect only the classes you want: chairs and traffic lights never move.

## Hide faces in a video

```
image-studio blur in.mp4 safe.mp4 --faces
```

`ims.blur_video(path, find, style="blur")`
Yields `(seconds, image)` with hidden what `find(image)` gives boxes for, for `write_video`. A detector misses a face in
some frames, and the face then flashes through. So each frame also hides what was found in the 5 frames before and after
it. Needs `pip install ".[cpu,video]"`.

```python
def faces(image):
    return ims.detect_faces(image, min_score=0.3).boxes

ims.write_video("safe.mp4", ims.blur_video("in.mp4", faces), sound="in.mp4")
```

How often a face was still covered (at least 90% of its box) after we removed it from some frames in a row, on 6 phone
videos at 30 frames a second that were not used to choose the 5:

| Frames missed in a row | 1 to 3 | 5 | 10 | 20 |
|---|---|---|---|---|
| Faces covered | 100% | 96% | 71% | 38% |

- **Watch the result before you publish it.** A face that is never found, such as a small or turned one, stays visible.
- More of the picture is hidden: 5.9% instead of 1.6%. Things that look like a face to the detector are hidden too,
  now and then as a blurred patch up to a third of the picture, such as on bare ground.
- The video is read twice. 10 seconds of 480x640 took under a minute on a laptop, and a
  minute of 1080x1920 about 12 minutes (faces only, on the processor).

## Make a wide video vertical

`ims.reframe(path, size=(1080, 1920))`
Yields `(seconds, image)` cropped to the shape of `size`. The crop follows faces, then people whose face is not seen,
then other objects, and stays in the middle when nothing is found. It is planned a whole shot ahead, so it keeps still
when it can, moves gently, and jumps only at cuts. Tall videos can be made wide the same way. Needs
`pip install ".[cpu,video]"`.

```python
ims.write_video("tall.mp4", ims.reframe("wide.mp4", size=(1080, 1920)), sound="wide.mp4")
```

How often the main person's face (or body, if no face is seen) was fully inside a 9:16 crop, on six short clips. The
last two were not looked at while the method was chosen:

| Clip | Centre crop | `reframe` |
|---|---|---|
| Film, 9 shots | 9% | 86% |
| Two people | 0% | 99% |
| People walking | 72% | 96% |
| Wide group dance | 80% | 66% |
| Classroom | 17% | 81% |
| Second dance (8 moments only) | 12% | 25% |

- **Watch the result before you publish it.** In wide shots of many small people there is no clear main person, and a
  centre crop can be better.
- It does not know who is speaking. Two people far apart do not both fit: it stays with the larger one.
- Fades between shots are not seen as cuts, so the camera slides through them.
- The file is read twice. 45 seconds of 720p film took 57 seconds on a laptop processor (i7-14650HX).

## Measure speed and area

A picture has no scale. Mark four or more points on flat ground whose real positions you know, such as the corners of a
crosswalk or a sheet of paper, and give both lists in the same order.

`ims.calibrate(points, metres) -> ndarray`
Returns the 3x3 matrix that turns pixels into metres on the ground. `points` are pixels, `metres` the real (x, y)
positions from any corner. No three points on one line. Put the marks around what you measure: outside them, small
mistakes grow fast. More than four marks is better.

```python
marks = [(420, 710), (980, 705), (760, 430), (560, 432)]
ground = ims.calibrate(marks, [(0, 0), (7, 0), (7, 20), (0, 20)])    # 7 m x 20 m
```

`ims.speed(tracks, calibration, times, size, window=1.5) -> {id: Speed}`
Speed in km/h of each tracked object on the calibrated ground. `size` is the (width, height) of the frames. `Speed` has
`frames`, `kmh` and `error` (plus or minus km/h, large means do not trust it), one item per sighting. The value is nan
where it cannot be known: seen too briefly, or cut off by the edge of the picture. `window` is the seconds around each
sighting used for the fit: longer shakes less, but reacts later.

```python
speeds = ims.speed(tracks, ground, times, size=image.size)
frames, kmh, error = speeds[1]
```

`ims.area(shape, calibration=None) -> float`
Area of a flat shape. `shape` is a polygon (list of (x, y) corners) or a mask as large as the picture (bool, or uint8
where 128 and above is inside). Square metres with `calibration`, pixels without.

```python
ims.area([(500, 600), (700, 600), (690, 520), (520, 520)], ground)    # about 17 square metres
ims.area(mask, ground)
```

`ims.camera_shift(reference, frame) -> tuple[float, float] | None`
How far the picture moved from `reference` to `frame`, as (x, y) pixels, or None if it cannot tell. Use it to check that
the camera still stands where it stood when you placed the marks. Compare with that frame, not with the one before, or
a slow drift stays unseen. Both pictures must have the same size.

```python
moved = ims.camera_shift(first_frame, image)
if moved is None or max(map(abs, moved)) > 1:
    print("the camera moved: place the marks again")
```

- On 774 made-up pairs cut from 81 photos, with moving objects on up to 30% of the picture, noise and other light, it
  noticed every move of 2 to 100 pixels, and never took a still camera for a moved one. Moves up to 40 pixels were
  measured to within 1 pixel. Not tried on a real camera that was knocked.
- None also means that the camera turned or zoomed, or that there is too little to see, such as a plain wall or a clear
  sky. A turn of 0.1 degrees or a zoom of 0.2% is not noticed. If clouds fill the picture, or the only thing to see
  on a plain wall is one moving object, the answer can be wrong.
- The camera must stand still and the ground must be flat. On a sloping road, speeds came out up to 9 km/h too low.
- These are estimates, not evidence against a driver. In tests on KITTI, the median error was 1.3 km/h within 20 m and
  1.8 km/h at 20 to 40 m. Beyond 40 m speeds were not reliable. One car that was hidden again and again came out at 76
  instead of 12 km/h, with a very large `error`: use `error` to drop bad values.
- A length measured 5% wrong makes speeds 5% wrong and areas 5% to 10% wrong.
- Lenses bend straight lines, so areas outside the marks can be 7% to 10% wrong.
