"""The `image-studio` command: the most used functions for a photo, folder or video, without writing Python."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

from .background import remove_background
from .blur import blur, blur_video
from .detect import _CLASSES, detect, detect_faces, detect_plates, segment
from .edit import save
from .enhance import upscale
from .find import _pieces, find
from .image import image_names, load
from .inpaint import erase
from .quality import check_folder
from .reframe import reframe
from .video import write_video

_KEPT = {".jpg", ".jpeg", ".png", ".webp", ".avif"}  # other formats, such as BMP and TIFF, are saved as PNG
_JPEG = {".jpg", ".jpeg"}  # cannot be transparent
# Files that `blur` reads as a video.
_VIDEOS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm", ".3gp", ".mts", ".wmv", ".mpg"}


def main(arguments: list[str] | None = None) -> int:
    """Run one command. Returns the exit code: 0, or 1 when a file failed."""
    sys.stdout.reconfigure(errors="backslashreplace")  # Windows logs cannot hold every file name, such as Hindi ones
    options = _parser().parse_args(arguments)
    try:
        return options.run(options)
    except (OSError, ValueError, ImportError) as error:
        print(f"image-studio: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="image-studio", description="Edit or check a photo or a folder of photos.")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(
        name: str,
        run: Callable,
        about: str,
        what: str = "a photo, or a folder with photos",
        where: str = "where to save: a file for a file, a folder for a folder",
    ):
        added = commands.add_parser(name, help=about, description=about)
        added.add_argument("input", type=Path, help=what)
        added.add_argument("output", type=Path, help=where)
        added.add_argument("--overwrite", action="store_true", help="replace results that exist; normally skipped")
        added.set_defaults(run=run)
        return added

    about = "Save photos in another format, without GPS position, camera details and comments."
    change = command("convert", _convert, about, where="the folder to save into")
    change.add_argument("--to", choices=["jpg", "png", "webp", "avif"], required=True)
    change.add_argument("--quality", type=int, choices=range(1, 101), default=85, metavar="1-100", help="normally 85")
    change.add_argument("--max-bytes", type=int, help="lower the quality until the file fits; never resizes")

    about = "Hide faces, number plates or objects. What it never finds stays visible: check the result."
    hide = command("blur", _blur, about, "a photo, a folder with photos (videos in it are left out), or a video")
    hide.add_argument("--faces", action="store_true")
    hide.add_argument("--plates", action="store_true", help="number plates")
    hide.add_argument("--objects", type=_names, default=[], help="such as person,car (the 80 COCO classes)")
    hide.add_argument("--find", type=_list, default=[], help="any English names, such as helmet,number plate")
    hide.add_argument("--sliced", action="store_true", help="find small --objects in large photos; much slower")
    hide.add_argument("--style", choices=["blur", "pixelate", "solid"], default="blur")

    cut = command("remove-background", _remove_background, "Cut out the subject.")
    cut.add_argument(
        "--background", type=_colour, help="a colour such as white or #ff8800; normally transparent, saved as PNG"
    )
    cut.add_argument("--quality", choices=["light", "heavy"], default="light")

    gone = command("erase", _erase, "Remove objects and fill the gap.")
    gone.add_argument("--objects", type=_names, required=True, help="such as person,car (the 80 COCO classes)")
    gone.add_argument("--quality", choices=["light", "heavy"], default="light")

    larger = command("upscale", _upscale, "Make photos 2 or 4 times larger.")
    larger.add_argument("--scale", type=int, choices=[2, 4], default=2)

    tall = command("reframe", _reframe, "Make a wide video vertical by following the people in it.", "a video file")
    tall.add_argument("--size", type=_size, default=(1080, 1920), help="width x height, normally 1080x1920")

    about = "List photos that may need a look: blurry, dark, copies, damaged. Changes nothing."
    check = commands.add_parser("check", help=about, description=about)
    check.add_argument("input", type=Path, help="a folder with photos")
    check.set_defaults(run=_check)
    return parser


def _list(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError(f"{text!r} has no names")
    return names


def _names(text: str) -> list[str]:
    names = _list(text)
    if not set(names) <= set(filter(None, _CLASSES)):
        raise argparse.ArgumentTypeError(f"{text!r}: use names from {', '.join(sorted(filter(None, _CLASSES)))}")
    return names


def _colour(text: str) -> str:
    try:
        ImageColor.getrgb(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return text


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = map(int, text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a size such as 1080x1920") from None
    return width, height


def _blur(options) -> int:
    if not (options.faces or options.plates or options.objects or options.find):
        raise ValueError("say what to hide: --faces, --plates, --objects person,car or --find helmet")
    if options.sliced and not options.objects:
        raise ValueError("--sliced needs --objects")
    for name in options.find:
        _pieces(name)  # a name that cannot be read stops the run once, not at every photo

    def boxes(photo, **faces):
        found = [detect_faces(photo, **faces).boxes] if options.faces else []
        found += [detect_plates(photo).boxes] if options.plates else []
        found += [detect(photo, options.objects, sliced=options.sliced).boxes] if options.objects else []
        found += [find(photo, options.find).boxes] if options.find else []
        return np.concatenate(found)

    def edit(photo):
        found = boxes(photo)
        return blur(photo, found, options.style), f"{len(found)} hidden"

    if options.input.is_file() and options.input.suffix.lower() in _VIDEOS:
        # A lower score than for photos: what the 5 frames of `blur_video` were measured with.
        return _blur_video(options, lambda image: boxes(image, min_score=0.3))
    return _each(options, edit)


def _blur_video(options, boxes: Callable[[Image.Image], np.ndarray]) -> int:
    if not _wants_video(options):
        return 0
    hits = []  # for each frame, whether anything was found in it

    def look(image):
        found = boxes(image)
        hits.append(len(found) > 0)
        return found

    write_video(options.output, blur_video(options.input, look, options.style), sound=options.input)
    if any(hits):
        print(f"{options.output}: found something to hide in {sum(hits)} of {len(hits)} frames")
    else:
        print(f"{options.output}: saved, but NOTHING was found in any of {len(hits)} frames, so nothing is hidden")
    print("Watch the video: what is never found, such as a small or turned face, stays visible.")
    return 0


def _wants_video(options) -> bool:
    """Whether to make the video: not when the result exists already. Makes its folder. The original is refused."""
    source, target = options.input, options.output
    # `samefile`: on macOS, a.MP4 and a.mp4 are one file but two names.
    if target.exists() and target.samefile(source):
        raise ValueError(f"the original {source} would be replaced by its result; choose another output")
    if target.is_dir():
        raise ValueError(f"{target} must be a file name such as result.mp4, because {source} is a file")
    if target.exists() and not options.overwrite:
        print(f"{target}: skipped, it exists already")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    return True


def _remove_background(options) -> int:
    def edit(photo):
        return remove_background(photo, options.background, options.quality), "done"

    return _each(options, edit, transparent=options.background is None)


def _erase(options) -> int:
    def edit(photo):
        masks = segment(photo, options.objects).masks
        grow = max(4, max(photo.size) // 150)  # half a cell of the rough outlines
        return erase(photo, masks.any(axis=0), options.quality, grow), f"{len(masks)} erased"

    return _each(options, edit)


def _convert(options) -> int:
    how = {"quality": options.quality, "max_bytes": options.max_bytes}
    return _each(options, lambda photo: (photo, "done"), suffix=f".{options.to}", **how)


def _upscale(options) -> int:
    return _each(options, lambda photo: (upscale(photo, options.scale), "done"))


def _reframe(options) -> int:
    if not options.input.is_file():
        raise ValueError(f"{options.input} is not a video file")
    if not _wants_video(options):
        return 0
    write_video(options.output, reframe(options.input, options.size), sound=options.input)
    print(f"{options.output}: done")
    return 0


def _check(options) -> int:
    if not options.input.is_dir():
        raise ValueError(f"{options.input} is not a folder")
    found = check_folder(options.input)
    for name, problems in found.items():
        print(f"{name}: {', '.join(problems)}")
    print(f"{len(found)} photos may need a look")
    return 0


def _each(
    options,
    edit: Callable[[Image.Image], tuple[Image.Image, str]],
    transparent: bool = False,
    suffix: str | None = None,
    **saving,
) -> int:
    """Edit every photo and save it. One that fails is reported and does not stop the others."""
    failed = skipped = 0
    jobs = _jobs(options.input, options.output, transparent, suffix)
    for source, target in jobs:
        if target.exists() and not options.overwrite:
            print(f"{target}: skipped, it exists already")
            skipped += 1
            continue
        try:
            result, note = edit(load(source))
            target.parent.mkdir(parents=True, exist_ok=True)
            save(result, target, **saving)
        except ImportError:
            raise  # nothing will work without the missing package
        except Exception as error:  # noqa: BLE001 - a damaged photo can raise almost anything
            print(f"{source}: FAILED, nothing saved: {error}", file=sys.stderr)
            failed += 1
        else:
            print(f"{target}: {note}", flush=True)
    print(f"{len(jobs) - failed - skipped} saved, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


def _jobs(source: Path, target: Path, transparent: bool, suffix: str | None) -> list[tuple[Path, Path]]:
    """Each photo and where its result goes. The originals are never a target.

    With `suffix`, every result gets it, and `target` is a folder also for one photo.
    """
    if source.is_dir():
        if target.resolve().is_relative_to(source.resolve()):
            raise ValueError("the output folder must be outside the input folder")
        names = map(Path, image_names(source))
        jobs = [(source / name, target / _result_name(name, transparent, suffix)) for name in names]
    else:
        jobs = [(source, _target_of_one(source, target, transparent, suffix))]
    _refuse_clashes(jobs)
    return jobs


def _target_of_one(source: Path, target: Path, transparent: bool, suffix: str | None) -> Path:
    if not source.exists():
        raise ValueError(f"{source} does not exist")
    known = Image.registered_extensions()
    if suffix:
        if target.is_file() or target.suffix.lower() in known:
            raise ValueError(f"{target} must be a folder: the result gets the name of the photo")
        return target / source.with_suffix(suffix).name
    if target.is_dir() or not target.suffix:
        raise ValueError(f"{target} must be a file name such as result.png, because {source} is a file")
    if target.suffix.lower() not in known:
        raise ValueError(f"unknown image extension {target.suffix!r} in {target}")
    if transparent and target.suffix.lower() in _JPEG:
        raise ValueError("JPEG has no transparency: save as .png or .webp, or give a --background colour")
    return target


def _result_name(name: Path, transparent: bool, suffix: str | None) -> Path:
    extension = name.suffix.lower()
    if suffix or extension not in _KEPT or (transparent and extension in _JPEG):
        return name.with_suffix(suffix or ".png")
    return name


def _refuse_clashes(jobs: list[tuple[Path, Path]]) -> None:
    """Stop if a result would replace an original or another result."""
    originals, taken = {photo.resolve() for photo, _ in jobs}, {}
    for photo, result in jobs:
        # `samefile`: on macOS, a.JPG and a.jpg are one file but two names.
        if result.resolve() in originals or (result.exists() and result.samefile(photo)):
            raise ValueError(f"the original {result} would be replaced by a result; choose another output")
        if (other := taken.setdefault(str(result).lower(), photo)) != photo:
            raise ValueError(f"{other} and {photo} would both be saved as {result}; rename one")


if __name__ == "__main__":
    sys.exit(main())
