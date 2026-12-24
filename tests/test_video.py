import re
import sys
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from image_studio.video import read_video, write_video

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
                pixels[:40, number * 8 : number * 8 + 40] = RED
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
    data[start : start + size] = bytes(size)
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
    with pytest.raises(ImportError, match='pip install "av'):
        next(read_video("any.mp4"))


def flash_and_beep(path, late, rate):
    """A video with one white frame and a beep, both 1 second after the sound starts. The picture starts `late`."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        video, audio = container.add_stream("mpeg4", rate=30), container.add_stream("aac", rate=rate, layout="mono")
        codec = video.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.time_base = 64, 64, "yuv420p", Fraction(1, 1000)
        for number in range(45):
            time = late + number / 30
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 255 * (abs(time - 1) < 0.01), np.uint8), "rgb24")
            frame.pts, frame.time_base = round(time * 1000), codec.time_base
            container.mux(video.encode(frame))
        container.mux(video.encode())
        wave = np.sin(np.arange(2 * rate) * 0.13).astype(np.float32) * (abs(np.arange(2 * rate) - rate - 1000) < 1000)
        for start in range(0, 2 * rate - 1024, 1024):
            frame = av.AudioFrame.from_ndarray(wave[None, start : start + 1024].copy(), "fltp", "mono")
            frame.rate, frame.pts, frame.time_base = rate, start, Fraction(1, rate)
            container.mux(audio.encode(frame))
        container.mux(audio.encode())


@pytest.mark.parametrize("late, rate", [(0, 48000), (0.5, 48000), (0, 44100), (0.5, 44100)])
def test_written_sound_stays_with_the_picture(tmp_path, late, rate):
    av = pytest.importorskip("av")
    source, copy = tmp_path / "source.mp4", tmp_path / "copy.mp4"
    flash_and_beep(source, late, rate)
    write_video(copy, read_video(source), sound=source)

    flash = [seconds for seconds, image in read_video(copy) if np.asarray(image).mean() > 128]
    with av.open(str(copy)) as container:
        beep = next(
            f.time + np.argmax(abs(f.to_ndarray()[0]) > 0.2) / f.rate
            for f in container.decode(audio=0)
            if abs(f.to_ndarray()).max() > 0.2
        )
    assert flash == pytest.approx([1 - late], abs=0.001) and beep == pytest.approx(1 - late, abs=1 / 30)


def test_written_frames_keep_their_times_and_colours(clip, tmp_path):
    source, copy = clip([0, 33, 67, 150, 400]), tmp_path / "copy.mp4"
    write_video(copy, read_video(source), sound=source)  # the clip has no sound: that is fine
    frames = list(read_video(copy))
    assert [seconds for seconds, _ in frames] == pytest.approx([0, 0.033, 0.067, 0.15, 0.4], abs=1e-4)
    assert is_colour(frames[4][1], (52, 20), RED) and is_colour(frames[4][1], (200, 100), BLUE)
    av = pytest.importorskip("av")
    with av.open(str(copy)) as container:
        assert container.streams.video[0].codec_context.colorspace == 1  # without this tag players show other colours


def test_a_video_can_be_written_over_itself(clip):
    path = clip([0, 33, 67])
    write_video(path, read_video(path))
    assert len(list(read_video(path))) == 3 and len(list(path.parent.iterdir())) == 1


def test_a_lower_quality_number_makes_a_larger_video(tmp_path):
    pytest.importorskip("av")
    noise = np.random.default_rng(0).integers(0, 256, (5, 64, 64, 3), np.uint8)
    size = {}
    for quality in (18, 20, 40):
        write_video(
            tmp_path / f"{quality}.mp4", [(i / 30, Image.fromarray(n)) for i, n in enumerate(noise)], quality=quality
        )
        size[quality] = (tmp_path / f"{quality}.mp4").stat().st_size
    assert size[18] > size[20] > 2 * size[40]


def test_a_failed_write_leaves_the_old_file(tmp_path):
    pytest.importorskip("av")
    path = tmp_path / "old.mp4"
    path.write_bytes(b"old")
    small, large = Image.new("RGB", (64, 64)), Image.new("RGB", (128, 64))
    for frames in ([], [(0, small), (0, small)], [(0, small), (1, large)]):
        with pytest.raises(ValueError):
            write_video(path, frames)
    with pytest.raises(ValueError):
        write_video(tmp_path / "clip.gif", [(0, small)])
    assert path.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1


def test_sound_from_a_video_without_a_readable_frame(tmp_path):
    av = pytest.importorskip("av")
    source, copy = tmp_path / "source.mkv", tmp_path / "copy.mp4"
    with av.open(str(source), "w") as container:
        picture = container.add_stream("mpeg4", rate=10).codec_context
        picture.width, picture.height, picture.pix_fmt = 64, 64, "yuv420p"
        stream = container.add_stream("aac", rate=48_000, layout="stereo")
        for number in range(20):
            sound = av.AudioFrame.from_ndarray(np.zeros((2, 1024), np.float32), format="fltp", layout="stereo")
            sound.sample_rate, sound.pts = 48_000, number * 1024
            container.mux(stream.encode(sound))
        container.mux(stream.encode())
    write_video(copy, [(number / 10, Image.new("RGB", (64, 64))) for number in range(3)], sound=source)
    with av.open(str(copy)) as container:
        assert [stream.type for stream in container.streams] == ["video", "audio"]
