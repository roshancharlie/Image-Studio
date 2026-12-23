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

<!-- write_video and reframe go here -->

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

`ims.count_crossings(tracks, start, end) -> Crossings(entered, exited)`
Counts crossings of the line from `start` to `end`, both (x, y) in pixels. Looking from `start` to `end`, going from
left to right is entering. For a line drawn from left to right that means downwards. Swap the points to swap the
directions. An object counts once it was clearly on both sides, by a tenth of its height, so one that stands on the line
is not counted again and again. Walking around the end of the line does not count.

```python
entered, exited = ims.count_crossings(tracks, (0, 400), (1280, 400))
```

Place the line where people are not hidden. On crowded videos, counts from `track` came out lower than counts from
hand-made labels.

`ims.in_zone(tracks, zone) -> list[ndarray]`
For each frame, the ids inside the polygon `zone`, a list of (x, y) corners.

```python
zone = [(100, 200), (500, 200), (500, 600), (100, 600)]
ims.in_zone(tracks, zone)
```

`ims.time_in_zone(tracks, zone, times) -> {id: seconds}`
Seconds each object spent in the zone, all visits added up. The time between two sightings counts when the object was
inside at both.

```python
ims.time_in_zone(tracks, zone, times)      # {1: 4.2, 3: 0.8}
```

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

- The camera must stand still and the ground must be flat. On a sloping road, speeds came out up to 9 km/h too low.
- These are estimates, not evidence against a driver. In tests on KITTI, the median error was 1.3 km/h within 20 m and
  1.8 km/h at 20 to 40 m. Beyond 40 m speeds were not reliable. One car that was hidden again and again came out at 76
  instead of 12 km/h, with a very large `error`: use `error` to drop bad values.
- A length measured 5% wrong makes speeds 5% wrong and areas 5% to 10% wrong.
- Lenses bend straight lines, so areas outside the marks can be 7% to 10% wrong.
