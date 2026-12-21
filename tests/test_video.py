import re
import sys
from fractions import Fraction

import numpy as np
import pytest

from image_studio.video import read_video

RED, BLUE = (200, 30, 30), (30, 30, 200)


@pytest.fixture
def clip(tmp_path):
    """Write a real video: blue, with a red square that starts top left and moves 8 pixels right per frame."""
    av = pytest.importorskip("av")

    def write(milliseconds, name="clip.mp4", rotation=0, codec_name="mpeg4", pix_fmt="yuv420p"):
        path = tmp_path / name
        with av.open(str(path), "w") as container:
            stream = container.add_stream(codec_name, rate=30)
            codec = stream.codec_context
            codec.width, codec.height, codec.pix_fmt, codec.bit_rate = 320, 160, pix_fmt, 4_000_000
            codec.time_base = Fraction(1, 1000)
            if rotation:
                stream.set_display_rotation(rotation)
            for number, time in enumerate(milliseconds):
                pixels = np.full((160, 320, 3), BLUE, np.uint8)
                pixels[:40, number * 8:number * 8 + 40] = RED
                frame = av.VideoFrame.from_ndarray(pixels, "rgb24")
                frame.pts, frame.time_base = time, codec.time_base
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return path

    return write


def is_colour(image, point, colour):
    return np.abs(np.subtract(image.getpixel(point), colour)).max() < 25


def test_frames_come_in_order_with_their_own_times(clip):
    times = [0, 33, 67, 150, 400]  # an uneven rate, as phones film
    frames = list(read_video(clip(times)))

    assert [seconds for seconds, _ in frames] == pytest.approx([t / 1000 for t in times])
    for number, (_, image) in enumerate(frames):
        assert (image.mode, image.size) == ("RGB", (320, 160))
        assert is_colour(image, (number * 8 + 20, 20), RED) and is_colour(image, (number * 8 + 60, 20), BLUE)


def test_times_start_at_zero(clip):
    assert next(read_video(clip([500, 533])))[0] == 0


@pytest.mark.parametrize("name", ["clip.mp4", "clip.mkv"])  # mkv rounds times to a millisecond
def test_fps_thins_evenly(clip, name):
    path = clip([round(n * 1000 / 30) for n in range(30)], name)

    assert [s for s, _ in read_video(path, fps=10)] == pytest.approx([n / 10 for n in range(10)], abs=0.002)
    assert len(list(read_video(path, fps=15))) == 15
    assert len(list(read_video(path, fps=60))) == 30  # never invents frames


def test_fps_after_a_pause_does_not_catch_up(clip):
    path = clip([0, 33, 2000, 2033, 2067, 2100])
    assert [s for s, _ in read_video(path, fps=10)] == pytest.approx([0, 2, 2.1], abs=0.002)


@pytest.mark.parametrize("rotation, corner", [(90, (20, 300)), (-90, (140, 20)), (180, (300, 140))])
def test_sideways_video_comes_out_upright(clip, rotation, corner):
    _, image = next(read_video(clip([0], rotation=rotation)))

    assert image.size == ((320, 160) if rotation == 180 else (160, 320))
    assert is_colour(image, corner, RED)  # where the top left corner goes, turning anticlockwise


def test_file_is_closed_when_the_caller_stops_early(clip):
    path = clip(range(0, 1000, 33))
    frames = read_video(path)
    next(frames)
    frames.close()
    path.unlink()  # Windows refuses this while the file is open


def test_raw_stream_without_times_uses_its_rate(clip):
    seconds = [s for s, _ in read_video(clip(range(0, 330, 33), "clip.m4v"))]
    assert seconds == sorted(set(seconds)) and len(seconds) == 10


def test_a_damaged_part_does_not_end_the_video(clip, caplog):
    path = clip(range(0, 990, 33), "clip.mkv", codec_name="mjpeg", pix_fmt="yuvj420p")
    data = bytearray(path.read_bytes())
    start, end = (match.start() for match in list(re.finditer(b"\xff\xd8.*?\xff\xd9", data, re.DOTALL))[10:12])
    size = end - start - 50  # leave the file's own bytes between the frames
    data[start:start + size] = bytes(size)
    path.write_bytes(data)

    assert len(list(read_video(path))) == 29
    assert "damaged" in caplog.text


def test_clear_errors(clip, tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    with pytest.raises(ValueError, match="fps must be above 0"):
        next(read_video("any.mp4", fps=0))

    sound = tmp_path / "sound.wav"
    with av.open(str(sound), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=8000, layout="mono")
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), "s16", "mono")
        frame.sample_rate = 8000
        container.mux(stream.encode(frame))
    with pytest.raises(ValueError, match="has no video"):
        next(read_video(sound))

    with pytest.raises(av.error.ArgumentError):  # refused, not tried: that would be a ConnectionError
        next(read_video("http://127.0.0.1:9/clip.mp4"))

    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match=r"image-studio\[video\]"):
        next(read_video("any.mp4"))
