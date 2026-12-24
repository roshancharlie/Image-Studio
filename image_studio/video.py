"""Read and write video files."""

import logging
import os
import tempfile
from collections.abc import Iterable, Iterator
from fractions import Fraction
from os import PathLike, fspath
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

_TICKS = 90_000  # time steps per second in written videos, fine enough for every common frame rate
_BT709 = 1  # the number the H.264 standard gives the colours of HD video


def read_video(path: str | PathLike, fps: float | None = None) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds since the first frame, upright RGB image), one frame at a time. `fps` keeps at most that many.

    Each frame has its own time because phones do not film at a steady rate.
    """
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be above 0, not {fps}")
    with _open(path) as container:
        stream = container.streams.best("video")
        if stream is None:
            raise ValueError(f"{path} has no video")
        start, due = None, 0.0
        for number, frame in enumerate(_decode(container, stream)):
            # Raw streams such as .h264 carry no times, only a rate.
            time = number / float(stream.guessed_rate or 25) if frame.time is None else frame.time
            start = time if start is None else start
            seconds = time - start
            if fps:
                position = (seconds + 0.001) * fps  # some formats round times to a millisecond
                if position < due:
                    continue
                due = int(position) + 1
            image = frame.to_image()
            yield seconds, image.rotate(frame.rotation, expand=True) if frame.rotation else image


def write_video(
    path: str | PathLike,
    frames: Iterable[tuple[float, Image.Image]],
    sound: str | PathLike | None = None,
    quality: int = 20,
) -> None:
    """Save (seconds, image) pairs, as `read_video` yields them, as an H.264 video. `path` ends in .mp4, .mov or .mkv.

    `sound` is a video or sound file whose sound is added: that of a video in time with its own first frame. It is
    saved as stereo and ends with the last frame. Lower `quality` numbers look better and make larger files: 18 is hard
    to tell from the original, 28 is small. An odd width or height loses one pixel.
    """
    path = Path(path)
    if path.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError(f"the video must end in .mp4, .mov or .mkv, not {path.suffix!r}")
    av = _av()
    # Work on a private file and move it when done: `path` may be the video that `frames` is still reading.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        partial = os.path.join(folder, path.name)
        with av.open(partial, "w") as container:
            _write(av, container, frames, sound, quality)
        os.replace(partial, path)


def _write(av, container, frames, sound, quality) -> None:
    video = container.add_stream("libx264", rate=30, options={"crf": str(quality), "preset": "veryfast"})
    codec = video.codec_context  # the rate above is a label: each frame's own time counts
    codec.time_base = Fraction(1, _TICKS)
    codec.pix_fmt = "yuv420p"  # the only colour layout every player shows; it needs even sides
    codec.colorspace = codec.color_primaries = codec.color_trc = _BT709
    codec.color_range = 1  # limited, as players expect
    codec.thread_type = "AUTO"  # frame threads: PyAV's default, slices, was up to 4 times slower
    audio = iter(()) if sound is None else _sound(av, container, sound)
    heard = next(audio, None)  # now, because every stream must be known before the first frame is written
    last = -1
    for seconds, image in frames:
        size = (image.width // 2 * 2, image.height // 2 * 2)
        if last < 0:
            codec.width, codec.height = size
        elif size != (codec.width, codec.height):
            raise ValueError(f"all frames must have the same size: got {size} after {(codec.width, codec.height)}")
        image = image.convert("RGB")
        frame = av.VideoFrame.from_image(image if image.size == size else image.crop((0, 0, *size)))
        frame = frame.reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")
        frame.pts, frame.time_base = round(seconds * _TICKS), codec.time_base
        if frame.pts <= last:
            raise ValueError(f"the times of the frames must go up: got {seconds} s after {last / _TICKS} s")
        last = frame.pts
        container.mux(video.encode(frame))
        while heard and heard[0] <= seconds:  # side by side, so that players find sound and picture close together
            container.mux(heard[1])
            heard = next(audio, None)
    if last < 0:
        raise ValueError("there are no frames to write")
    container.mux(video.encode())


def _sound(av, container, path) -> Iterator[tuple[float, list]]:
    """Yield (seconds, packets) of the sound of a video, as AAC, on the clock of `read_video`."""
    with _open(path) as source:  # `read_video` counts from the first frame, which can come after the first sound
        seen = source.streams.best("video")
        first = next(_decode(source, seen), None) if seen else None
        start = first.time or 0 if first else 0
    with _open(path) as source:
        heard = source.streams.best("audio")
        if heard is None:
            return
        # Always 48 kHz stereo: the encoder refuses some rates, and WAV files that do not name their layout.
        stream = container.add_stream("aac", rate=48_000, layout="stereo")
        resampler = av.AudioResampler("fltp", "stereo", 48_000)
        seconds = 0.0
        for frame in _decode(source, heard):
            seconds = frame.time - start
            if seconds < 0:
                continue
            frame.pts = round(seconds / frame.time_base)
            yield seconds, [packet for part in resampler.resample(frame) for packet in stream.encode(part)]
        yield seconds, stream.encode()


def _av():
    try:
        import av
    except ImportError:
        raise ImportError('Video needs PyAV: pip install "av>=17.1"') from None
    return av


def _open(path: str | PathLike):
    # Local files only: an uploaded playlist must not make the server open web addresses.
    return _av().open(fspath(path), options={"protocol_whitelist": "file"})


def _decode(container, stream) -> Iterator:
    """Yield every readable frame. A damaged part, such as the end of a cut-off recording, is skipped."""
    from av.error import InvalidDataError

    for packet in container.demux(stream):
        try:
            frames = packet.decode()
        except InvalidDataError:
            log.warning("Skipped a damaged part of %s", container.name)
            continue
        yield from frames


# A cut: the frame differs from the one before by at least _CUT_LEAST, and by _CUT_RATIO times its neighbours' average.
_CUT_LEAST, _CUT_RATIO, _AROUND = 15.0, 3.0, 2
_SHORTEST_SCENE = 0.5  # seconds; a cut sooner after the last one is a flash, not a new scene


def shots(frames: Iterable[tuple[float, Image.Image]]) -> Iterator[tuple[float, Image.Image, bool]]:
    """Yield every (seconds, RGB image) again, with True for the first frame after a hard cut and the very first one."""
    waiting, changes, previous, start = [], [], None, None

    def decided():
        nonlocal start
        seconds, frame = waiting.pop(0)
        cut = _is_cut(changes, len(changes) - 1 - len(waiting))
        first = start is None or cut and seconds - start >= _SHORTEST_SCENE
        start = seconds if first else start
        return seconds, frame, first

    for seconds, frame in frames:
        small = _small(frame)
        same_size = previous is not None and small.shape == previous.shape
        changes.append(_change(small, previous) if same_size else 0.0 if previous is None else 255.0)
        previous = small
        waiting.append((seconds, frame))
        # A frame's cut is decided once _AROUND frames after it are known; only those few frames are kept.
        if len(waiting) > _AROUND:
            yield decided()
    while waiting:
        yield decided()


def _small(frame: Image.Image) -> np.ndarray:
    return np.asarray(frame.reduce(8).convert("HSV"), np.int16)  # the average of each 8 x 8 block


def _change(a: np.ndarray, b: np.ndarray) -> float:
    """How much a frame differs from the one before: mean change of hue, saturation and brightness, 0 to 255."""
    return float(np.abs(a - b).mean())


def _is_cut(changes: list[float], i: int) -> bool:
    around = changes[max(1, i - _AROUND) : i] + changes[i + 1 : i + 1 + _AROUND]
    return i > 0 and changes[i] >= _CUT_LEAST and changes[i] >= _CUT_RATIO * max(np.mean(around) if around else 0, 1e-6)
