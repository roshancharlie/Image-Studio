"""Read the frames of a video file."""
import logging
from collections.abc import Iterator
from os import PathLike, fspath

from PIL import Image

log = logging.getLogger(__name__)


def read_video(path: str | PathLike, fps: float | None = None) -> Iterator[tuple[float, Image.Image]]:
    """Yield (seconds since the first frame, upright RGB image), one frame at a time. `fps` keeps at most that many.

    Each frame has its own time because phones do not film at a steady rate.
    """
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be above 0, not {fps}")
    try:
        import av
    except ImportError:
        raise ImportError('Reading video needs PyAV. Install "image-studio[video]".') from None

    # Local files only: an uploaded playlist must not make the server open web addresses.
    with av.open(fspath(path), options={"protocol_whitelist": "file"}) as container:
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
